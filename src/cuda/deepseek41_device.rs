//! DeepSeek-V4.1-Flash-1214 (`deepseek41`) device runtime components.
//!
//! Provides:
//! - [`DeepSeek41EngramRuntime`]: streams rows from the 110.6 GB `IQ4_NL`
//!   `per_layer_token_embd.weight` Engram/PLE table via [`EngramBackingStore`] using 64-bit
//!   (`u64`) byte offsets, bounded L1 caching, and batched `io_uring` / `pread` I/O.
//! - [`DeepSeek41Device`]: NVRTC-compiled CUDA runtime for 4-stream Sinkhorn-20 mHC (`f32`),
//!   `f32` RMSNorm (`layer_norm_rms_epsilon = 1e-20`), CSA2/Absorbed MLA (`kv_source_layers`),
//!   sliding window (128), and Lightning Sparse Indexer (`top_k = 512`).

use crate::{
    Config, Error, Result,
    backend::{Backend, Capabilities, MemoryUsage, ModelInfo},
    cuda::{
        CompileOptions, CudaContext, CudaFunction, CudaOptions, CudaSlice, CudaStream,
        DeviceTensor, LaunchConfig, PushKernelArg, cache,
        engram_store::{EngramBackingStore, EngramGatherStats, EngramRowFormat},
        failure,
        moe_cache::MoeExpertCache,
        nvrtc, sys,
    },
    gguf::{Gguf, GgufType, Storage, Tensor},
    reference::state::{State, greedy},
    tokenizer::Tokenizer,
    transformer::{DeepSeek41Config, invalid},
};
use std::{
    collections::HashMap,
    fs::File,
    os::unix::fs::FileExt,
    path::Path,
    sync::Arc,
};

/// Default L1 row-cache budget for `per_layer_token_embd.weight` streaming (4 GiB).
pub const DEFAULT_L1_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Streaming `IQ4_NL` Engram/PLE runtime for `deepseek41`.
///
/// Maps input token history through `engram_token_map`, hashes N-grams (`2..=ple_ngram_size`)
/// per head using `ple_layer_multipliers`, `ple_head_offsets`, and `ple_head_vocab_sizes` in
/// pure 64-bit (`u64`) arithmetic, and streams the resulting `IQ4_NL` rows from disk through
/// [`EngramBackingStore`] (bounded L1 cache + batched `io_uring`/`pread`).
pub struct DeepSeek41EngramRuntime {
    store: EngramBackingStore,
    row_dim: usize,
    ple_layers: Vec<usize>,
    ple_ngram_size: usize,
    ple_heads_per_ngram: usize,
    heads_per_layer: usize,
    ple_eos_token_id: i32,
    ple_layer_multipliers: Vec<u64>,
    per_layer_multipliers: bool,
    ple_head_offsets: Vec<u64>,
    ple_head_vocab_sizes: Vec<u64>,
    per_layer_heads: bool,
    engram_token_map: Vec<u32>,
    last_stats: EngramGatherStats,
}

impl DeepSeek41EngramRuntime {
    /// Creates a `deepseek41` Engram runtime backed by an `IQ4_NL` [`EngramBackingStore`].
    pub(crate) fn new(config: &DeepSeek41Config, store: EngramBackingStore) -> Result<Self> {
        let EngramRowFormat::Iq4Nl { row_dim } = store.format() else {
            return Err(Error::Invalid(
                "DeepSeek41EngramRuntime requires an IQ4_NL EngramBackingStore".into(),
            ));
        };
        if config.ple_layers.is_empty() {
            return Err(Error::Invalid(
                "DeepSeek41EngramRuntime requires non-empty ple_layers".into(),
            ));
        }
        if config.ple_ngram_size < 2 {
            return Err(Error::Invalid(format!(
                "DeepSeek41EngramRuntime requires ple_ngram_size >= 2, got {}",
                config.ple_ngram_size
            )));
        }
        if config.ple_heads_per_ngram == 0 {
            return Err(Error::Invalid(
                "DeepSeek41EngramRuntime requires ple_heads_per_ngram >= 1".into(),
            ));
        }
        let num_ple_layers = config.ple_layers.len();
        let num_ngrams = config.ple_ngram_size - 1;
        let heads_per_layer = num_ngrams
            .checked_mul(config.ple_heads_per_ngram)
            .ok_or_else(|| Error::Invalid("deepseek41 PLE heads_per_layer overflow".into()))?;

        let mult_len = config.ple_layer_multipliers.len();
        let per_layer_multipliers = if mult_len == num_ple_layers * config.ple_ngram_size {
            true
        } else if mult_len == config.ple_ngram_size {
            false
        } else {
            return Err(Error::Invalid(format!(
                "deepseek41 ple_layer_multipliers len {mult_len} must equal {} or {}",
                config.ple_ngram_size,
                num_ple_layers * config.ple_ngram_size
            )));
        };

        let off_len = config.ple_head_offsets.len();
        let vocab_len = config.ple_head_vocab_sizes.len();
        if off_len != vocab_len {
            return Err(Error::Invalid(format!(
                "deepseek41 ple_head_offsets len {off_len} != ple_head_vocab_sizes len {vocab_len}"
            )));
        }
        let per_layer_heads = if off_len == num_ple_layers * heads_per_layer {
            true
        } else if off_len == heads_per_layer {
            false
        } else {
            return Err(Error::Invalid(format!(
                "deepseek41 ple_head_offsets len {off_len} must equal {} or {}",
                heads_per_layer,
                num_ple_layers * heads_per_layer
            )));
        };
        if config.ple_head_vocab_sizes.contains(&0) {
            return Err(Error::Invalid(
                "deepseek41 ple_head_vocab_sizes entries must be > 0".into(),
            ));
        }

        Ok(Self {
            store,
            row_dim,
            ple_layers: config.ple_layers.clone(),
            ple_ngram_size: config.ple_ngram_size,
            ple_heads_per_ngram: config.ple_heads_per_ngram,
            heads_per_layer,
            ple_eos_token_id: config.ple_eos_token_id,
            ple_layer_multipliers: config.ple_layer_multipliers.clone(),
            per_layer_multipliers,
            ple_head_offsets: config.ple_head_offsets.clone(),
            ple_head_vocab_sizes: config.ple_head_vocab_sizes.clone(),
            per_layer_heads,
            engram_token_map: config.engram_token_map.clone(),
            last_stats: EngramGatherStats::default(),
        })
    }

    /// Opens an `IQ4_NL` `per_layer_token_embd.weight` shard file directly at 64-bit `base_offset`.
    pub(crate) fn from_gguf_path(
        config: &DeepSeek41Config,
        shard_path: &Path,
        base_offset: u64,
        num_rows: u64,
        row_dim: usize,
        l1_budget_bytes: usize,
    ) -> Result<Self> {
        let store = EngramBackingStore::open_iq4_nl(
            shard_path,
            base_offset,
            num_rows,
            row_dim,
            l1_budget_bytes,
        )?;
        Self::new(config, store)
    }

    /// Constructs the streaming runtime directly from a deferred `per_layer_token_embd.weight`
    /// GGUF tensor without reading the 110.6 GB table into host RAM.
    #[allow(dead_code)]
    pub(crate) fn from_deferred_tensor(
        config: &DeepSeek41Config,
        tensor: &Tensor,
        l1_budget_bytes: usize,
    ) -> Result<Self> {
        let Storage::DeferredPacked {
            file,
            kind,
            offset,
            ..
        } = &tensor.storage
        else {
            return Err(Error::Invalid(
                "per_layer_token_embd.weight must remain Storage::DeferredPacked".into(),
            ));
        };
        if *kind != GgufType::Iq4Nl as u32 {
            return Err(Error::Invalid(format!(
                "deepseek41 per_layer_token_embd.weight expected IQ4_NL (20), got kind {kind}"
            )));
        }
        if tensor.dims.len() < 2 {
            return Err(Error::Invalid(format!(
                "deepseek41 per_layer_token_embd.weight expected 2D dims, got {:?}",
                tensor.dims
            )));
        }
        let row_dim = tensor.dims[0];
        let num_rows = tensor.dims[1] as u64;
        let cloned = file
            .lock()
            .map_err(|_| Error::Backend("poisoned GGUF stream file lock".into()))?
            .try_clone()?;
        let store = EngramBackingStore::from_file_iq4_nl(
            cloned,
            *offset,
            num_rows,
            row_dim,
            l1_budget_bytes,
        )?;
        Self::new(config, store)
    }

    #[inline]
    pub fn is_ple_layer(&self, layer: usize) -> bool {
        self.ple_layer_slot(layer).is_some()
    }

    #[inline]
    pub fn ple_layer_slot(&self, layer: usize) -> Option<usize> {
        self.ple_layers.iter().position(|&l| l == layer)
    }

    #[inline]
    pub fn heads_per_layer(&self) -> usize {
        self.heads_per_layer
    }

    #[inline]
    pub fn row_dim(&self) -> usize {
        self.row_dim
    }

    #[inline]
    fn map_token(&self, tok: u32) -> u32 {
        self.engram_token_map
            .get(tok as usize)
            .copied()
            .unwrap_or(tok)
    }

    /// Computes the 64-bit (`u64`) Engram table row indices for `layer` given `token_history`
    /// (with the current token at `token_history.last()`).
    ///
    /// Returns an empty `Vec` if `layer` is not in `ple_layers`.
    pub fn compute_layer_row_ids(&self, layer: usize, token_history: &[u32]) -> Result<Vec<u64>> {
        let Some(layer_slot) = self.ple_layer_slot(layer) else {
            return Ok(Vec::new());
        };
        if token_history.is_empty() {
            return Err(Error::Invalid(
                "DeepSeek41EngramRuntime requires non-empty token_history".into(),
            ));
        }

        let eos_raw = if self.ple_eos_token_id >= 0 {
            Some(self.ple_eos_token_id as u32)
        } else {
            None
        };
        let pad_tok = eos_raw.map(|e| self.map_token(e)).unwrap_or(0) as u64;

        let last_idx = token_history.len() - 1;
        let mut ctx = vec![0u64; self.ple_ngram_size];
        ctx[0] = self.map_token(token_history[last_idx]) as u64;
        let mut cut = false;
        for s in 1..self.ple_ngram_size {
            let prev = if !cut && last_idx >= s {
                Some(token_history[last_idx - s])
            } else {
                None
            };
            if prev.is_none() || eos_raw.is_some_and(|eos| prev == Some(eos)) {
                cut = true;
            }
            ctx[s] = if cut {
                pad_tok
            } else {
                self.map_token(prev.unwrap()) as u64
            };
        }

        let mult_base = if self.per_layer_multipliers {
            layer_slot * self.ple_ngram_size
        } else {
            0
        };
        let mults = &self.ple_layer_multipliers[mult_base..mult_base + self.ple_ngram_size];
        let head_base = if self.per_layer_heads {
            layer_slot * self.heads_per_layer
        } else {
            0
        };

        let mut row_ids = Vec::with_capacity(self.heads_per_layer);
        for n in 2..=self.ple_ngram_size {
            let mut mixed = ctx[0].wrapping_mul(mults[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(mults[j]);
            }
            let ngram_base = (n - 2) * self.ple_heads_per_ngram;
            for g in 0..self.ple_heads_per_ngram {
                let h_i = ngram_base + g;
                let table_idx = head_base + h_i;
                let vocab_sz = self.ple_head_vocab_sizes[table_idx];
                let offset = self.ple_head_offsets[table_idx];
                let row_id = offset
                    .checked_add(mixed % vocab_sz)
                    .ok_or_else(|| Error::Invalid("deepseek41 PLE row_id overflow".into()))?;
                row_ids.push(row_id);
            }
        }
        Ok(row_ids)
    }

    /// Streams and dequantizes the `IQ4_NL` per-layer Engram embeddings for `layer` given
    /// `token_history`, returning `[heads_per_layer * row_dim]` `f32` values (or an empty `Vec`
    /// if `layer` is not in `ple_layers`).
    pub fn fetch_layer_ple(&mut self, layer: usize, token_history: &[u32]) -> Result<Vec<f32>> {
        let row_ids = self.compute_layer_row_ids(layer, token_history)?;
        if row_ids.is_empty() {
            self.last_stats = EngramGatherStats::default();
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; row_ids.len() * self.row_dim];
        let stats = self.store.gather_iq4_nl_rows(&row_ids, &mut out)?;
        self.last_stats = stats;
        Ok(out)
    }

    #[inline]
    pub fn last_stats(&self) -> EngramGatherStats {
        self.last_stats
    }

    #[inline]
    pub fn store(&self) -> &EngramBackingStore {
        &self.store
    }

    #[inline]
    pub fn store_mut(&mut self) -> &mut EngramBackingStore {
        &mut self.store
    }
}

// =============================================================================
// DeepSeek-V4.1 4-Stream Sinkhorn-20 mHC + CSA2/MLA + Sparse Indexer Device
// =============================================================================

const DEEPSEEK41_KERNELS: &[&str] = &[
    "ds41_rms_norm_f32",
    "ds41_matvec_f32",
    "ds41_mhc_sinkhorn20_f32",
    "ds41_mhc_pre_mix_f32",
    "ds41_mhc_post_mix_f32",
    "ds41_mla_rope_and_cache_f32",
    "ds41_apply_rope_q_only_f32",
    "ds41_mla_rope_and_cache_inplace_f32",
    "ds41_apply_rope_q_inplace_f32",
    "ds41_indexer_norm_store_f32",
    "ds41_indexer_score_f32",
    "ds41_indexer_select_topk_f32",
    "ds41_csa2_mla_attend_f32",
    "ds41_clamped_swiglu_f32",
    "ds41_axpy_f32",
    "ds41_engram_apply_f32",
];

/// Default VRAM ceiling for RTX 5090 (32 GiB) leaving 4 GiB headroom for driver & scratch.
pub const DEFAULT_VRAM_BUDGET_BYTES: usize = 28 * 1024 * 1024 * 1024;
/// Default Host RAM ceiling for 125 GiB DDR5 workstations leaving generous OS/page-cache headroom.
pub const DEFAULT_RAM_BUDGET_BYTES: usize = 64 * 1024 * 1024 * 1024;

/// 3-tier memory budget plan (`VRAM LRU -> Host RAM -> Disk`) for `deepseek41` MoE experts.
///
/// Guarantees that loading a 233 GB 5-shard model (`110.6 GB` Engram + `~114 GB` 384-expert MoE
/// + `~7.4B` dense weights) strictly stays within both GPU VRAM and host RAM ceilings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepSeek41TierPlan {
    pub vram_static_per_layer: usize,
    pub vram_dynamic_per_layer: usize,
    pub vram_slots_per_layer: usize,
    pub ram_experts_per_layer: usize,
    pub disk_experts_per_layer: usize,
    pub estimated_vram_bytes: usize,
    pub estimated_ram_bytes: usize,
}

impl DeepSeek41TierPlan {
    /// Computes per-layer Tier 0 (VRAM static + LRU), Tier 1 (Host RAM), and Tier 2 (Disk)
    /// expert counts that strictly respect `vram_budget_bytes` and `ram_budget_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        moe_layers: usize,
        experts_per_layer: usize,
        expert_bytes: usize,
        dense_vram_bytes: usize,
        vram_budget_bytes: usize,
        ram_budget_bytes: usize,
        engram_l1_bytes: usize,
    ) -> Self {
        if moe_layers == 0 || experts_per_layer == 0 || expert_bytes == 0 {
            return Self {
                vram_static_per_layer: 0,
                vram_dynamic_per_layer: 0,
                vram_slots_per_layer: 0,
                ram_experts_per_layer: 0,
                disk_experts_per_layer: 0,
                estimated_vram_bytes: dense_vram_bytes,
                estimated_ram_bytes: engram_l1_bytes,
            };
        }

        // Reserve 1 single-expert scratch slot per MoE layer for cold unpromoted hits.
        let scratch_vram = moe_layers.saturating_mul(expert_bytes);
        let avail_vram = vram_budget_bytes
            .saturating_sub(dense_vram_bytes)
            .saturating_sub(scratch_vram);
        let total_vram_slots = avail_vram / expert_bytes;
        let vram_slots_per_layer = (total_vram_slots / moe_layers).min(experts_per_layer);

        // Split VRAM slots: half static-pinned hot experts, half dynamic TinyLFU LRU slots.
        let vram_static_per_layer = vram_slots_per_layer / 2;
        let vram_dynamic_per_layer = vram_slots_per_layer - vram_static_per_layer;

        let remaining_after_static = experts_per_layer.saturating_sub(vram_static_per_layer);
        let avail_ram = ram_budget_bytes.saturating_sub(engram_l1_bytes);
        let total_ram_experts = avail_ram / expert_bytes;
        let ram_experts_per_layer = (total_ram_experts / moe_layers).min(remaining_after_static);
        let disk_experts_per_layer = remaining_after_static.saturating_sub(ram_experts_per_layer);

        let estimated_vram_bytes = dense_vram_bytes
            .saturating_add(scratch_vram)
            .saturating_add(
                vram_slots_per_layer
                    .saturating_mul(moe_layers)
                    .saturating_mul(expert_bytes),
            );
        let estimated_ram_bytes = engram_l1_bytes.saturating_add(
            ram_experts_per_layer
                .saturating_mul(moe_layers)
                .saturating_mul(expert_bytes),
        );

        Self {
            vram_static_per_layer,
            vram_dynamic_per_layer,
            vram_slots_per_layer,
            ram_experts_per_layer,
            disk_experts_per_layer,
            estimated_vram_bytes,
            estimated_ram_bytes,
        }
    }
}

/// Telemetry counters for one 3-tier offloaded MoE layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepSeek41MoeStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub disk_hits: u64,
    pub promotions: u64,
    pub evictions: u64,
}

/// Backing storage for one quantized MoE expert (`gate`, `up`, `down`) across Tier 1 (Host RAM)
/// and Tier 2 (Disk `pread` with 64-bit `u64` byte offsets).
pub enum DeepSeek41ExpertSource {
    /// Tier 1: packed quantized bytes resident in host DDR5 RAM.
    Ram {
        gate: Vec<u8>,
        up: Vec<u8>,
        down: Vec<u8>,
    },
    /// Tier 2: packed quantized bytes stored in a single backing file (zero RAM).
    Disk {
        file: Arc<File>,
        gate_offset: u64,
        gate_len: usize,
        up_offset: u64,
        up_len: usize,
        down_offset: u64,
        down_len: usize,
    },
    /// Tier 2 (multi-shard): packed quantized bytes where gate/up/down may live in distinct shards.
    DiskSplit {
        gate_file: Arc<File>,
        gate_offset: u64,
        gate_len: usize,
        up_file: Arc<File>,
        up_offset: u64,
        up_len: usize,
        down_file: Arc<File>,
        down_offset: u64,
        down_len: usize,
    },
}

impl DeepSeek41ExpertSource {
    fn lengths(&self) -> (usize, usize, usize) {
        match self {
            Self::Ram { gate, up, down } => (gate.len(), up.len(), down.len()),
            Self::Disk {
                gate_len,
                up_len,
                down_len,
                ..
            }
            | Self::DiskSplit {
                gate_len,
                up_len,
                down_len,
                ..
            } => (*gate_len, *up_len, *down_len),
        }
    }

    fn is_ram(&self) -> bool {
        matches!(self, Self::Ram { .. })
    }

    fn read_into(
        &self,
        gate_dst: &mut [u8],
        up_dst: &mut [u8],
        down_dst: &mut [u8],
    ) -> Result<()> {
        match self {
            Self::Ram { gate, up, down } => {
                gate_dst.copy_from_slice(gate);
                up_dst.copy_from_slice(up);
                down_dst.copy_from_slice(down);
                Ok(())
            }
            Self::Disk {
                file,
                gate_offset,
                up_offset,
                down_offset,
                ..
            } => {
                file.read_exact_at(gate_dst, *gate_offset)?;
                file.read_exact_at(up_dst, *up_offset)?;
                file.read_exact_at(down_dst, *down_offset)?;
                Ok(())
            }
            Self::DiskSplit {
                gate_file,
                gate_offset,
                up_file,
                up_offset,
                down_file,
                down_offset,
                ..
            } => {
                gate_file.read_exact_at(gate_dst, *gate_offset)?;
                up_file.read_exact_at(up_dst, *up_offset)?;
                down_file.read_exact_at(down_dst, *down_offset)?;
                Ok(())
            }
        }
    }
}

/// Host specification for attaching one 3-tier offloaded 384-expert MoE layer to [`DeepSeek41Device`].
pub struct DeepSeek41MoeLayerHost {
    pub ffn_norm: Vec<f32>,
    pub w_router: Vec<f32>,
    pub exp_probs_b: Option<Vec<f32>>,
    pub shared_gate: Vec<f32>,
    pub shared_up: Vec<f32>,
    pub shared_down: Vec<f32>,
    /// Per-projection GGML type discriminants for routed experts (e.g. `19` = `IQ1_S`, `16` = `IQ2_XXS`).
    pub gate_kind: u32,
    pub up_kind: u32,
    pub down_kind: u32,
    pub experts: Vec<DeepSeek41ExpertSource>,
    pub static_hot_ids: Vec<u16>,
    pub dynamic_vram_slots: usize,
}

/// Device-native (quantized or `F32`) specification for attaching one MoE layer from a GGUF
/// without expanding dense router/shared-expert projections to `f32`.
struct DeepSeek41MoeLayerDevice {
    ffn_norm: CudaSlice<f32>,
    w_router: DeviceTensor,
    exp_probs_b: Option<Vec<f32>>,
    shared_gate: DeviceTensor,
    shared_up: DeviceTensor,
    shared_down: DeviceTensor,
    gate_kind: u32,
    up_kind: u32,
    down_kind: u32,
    experts: Vec<DeepSeek41ExpertSource>,
    static_hot_ids: Vec<u16>,
    dynamic_vram_slots: usize,
    ram_expert_cap: usize,
}

struct DevExpertSlot {
    gate: CudaSlice<u8>,
    up: CudaSlice<u8>,
    down: CudaSlice<u8>,
}

struct DevOffloadedMoeLayer {
    ffn_norm: CudaSlice<f32>,
    w_router: DeviceTensor,
    exp_probs_b: Option<Vec<f32>>,
    shared_gate: DeviceTensor,
    shared_up: DeviceTensor,
    shared_down: DeviceTensor,
    gate_kind: i32,
    up_kind: i32,
    down_kind: i32,
    cache: MoeExpertCache,
    static_vram: HashMap<usize, DevExpertSlot>,
    dynamic_vram: Vec<DevExpertSlot>,
    scratch_vram: DevExpertSlot,
    staging_gate: Vec<u8>,
    staging_up: Vec<u8>,
    staging_down: Vec<u8>,
    sources: Vec<DeepSeek41ExpertSource>,
    ram_expert_cap: usize,
    ram_experts_loaded: usize,
    stats: DeepSeek41MoeStats,
}

fn device_tensor_from_f32(
    stream: &Arc<CudaStream>,
    values: &[f32],
    rows: usize,
    cols: usize,
) -> Result<DeviceTensor> {
    let raw = unsafe {
        std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values))
    };
    let bytes = stream.clone_htod(raw).map_err(failure)?;
    Ok(DeviceTensor {
        bytes,
        kind: 0,
        width: cols as i32,
        rows: rows as i32,
        #[cfg(feature = "qtip-research")]
        qtip: None,
    })
}

fn upload_optional_device_tensor(
    tensors: &mut HashMap<String, Tensor>,
    names: &[String],
    stream: &Arc<CudaStream>,
    staging: &mut Vec<u8>,
) -> Result<Option<DeviceTensor>> {
    for name in names {
        if let Some(t) = tensors.remove(name) {
            return Ok(Some(DeviceTensor::upload_with_staging(t, stream, staging)?));
        }
    }
    Ok(None)
}

fn upload_required_device_tensor(
    tensors: &mut HashMap<String, Tensor>,
    names: &[String],
    stream: &Arc<CudaStream>,
    staging: &mut Vec<u8>,
) -> Result<DeviceTensor> {
    upload_optional_device_tensor(tensors, names, stream, staging)?
        .ok_or_else(|| invalid(format!("deepseek41: missing required tensor (tried {:?})", names)))
}

/// Host-side `f32` weights for one 4-stream Manifold-Constrained Hyper-Connections (mHC) block.
#[derive(Clone, Debug)]
pub struct DeepSeek41MhcWeightsHost {
    /// `[S * D]` RMSNorm weight applied to the flattened `S`-stream residual.
    pub norm: Vec<f32>,
    /// `[S, S * D]` dynamic pre-mix projection.
    pub phi_pre: Vec<f32>,
    /// `[S, S * D]` dynamic post-mix projection.
    pub phi_post: Vec<f32>,
    /// `[S * S, S * D]` dynamic residual-mix projection (projected via Sinkhorn-20).
    pub phi_res: Vec<f32>,
    /// `[S]` static pre-mix bias.
    pub b_pre: Vec<f32>,
    /// `[S]` static post-mix bias.
    pub b_post: Vec<f32>,
    /// `[S * S]` static residual-mix bias.
    pub b_res: Vec<f32>,
    pub alpha_pre: f32,
    pub alpha_post: f32,
    pub alpha_res: f32,
}

/// Host-side `f32` weights for one CSA2/MLA + Sparse Indexer + mHC attention layer.
#[derive(Clone, Debug)]
pub struct DeepSeek41AttnLayerWeightsHost {
    /// `None` if this layer computes & appends its own KV latent cache;
    /// `Some(src)` if this layer reuses `src`'s KV latent cache (`kv_source_layers`).
    pub kv_source_layer: Option<usize>,
    /// `None` if this layer computes & appends its own indexer K cache & top-k selection;
    /// `Some(src)` if this layer reuses `src`'s selected token indices (`indexer_source_layers`).
    pub indexer_source_layer: Option<usize>,
    pub mhc: DeepSeek41MhcWeightsHost,
    /// `[D]` pre-attention RMSNorm weight.
    pub attn_norm: Vec<f32>,
    /// `[q_lora_rank, D]` query LoRA down-projection.
    pub w_q_a: Vec<f32>,
    /// `[q_lora_rank]` query LoRA RMSNorm weight.
    pub q_a_norm: Vec<f32>,
    /// `[head_count * kv_lora_rank, q_lora_rank]` absorbed query nope projection.
    pub w_q_abs: Vec<f32>,
    /// `[head_count * rope_dim, q_lora_rank]` decoupled query RoPE projection.
    pub w_q_rope: Vec<f32>,
    /// `[kv_lora_rank + rope_dim, D]` KV latent + RoPE key projection (present when `kv_source_layer.is_none()`).
    pub w_kv_a: Option<Vec<f32>>,
    /// `[kv_lora_rank]` compressed KV latent RMSNorm weight (present when `kv_source_layer.is_none()`).
    pub kv_a_norm: Option<Vec<f32>>,
    /// `[head_count, value_length, kv_lora_rank]` per-head V up-projection.
    pub w_uv: Vec<f32>,
    /// `[D, head_count * value_length]` output projection.
    pub w_o: Vec<f32>,
    /// `[indexer_head_count * indexer_key_length, q_lora_rank]` sparse indexer Q projection.
    pub idx_w_q: Vec<f32>,
    /// `[indexer_head_count, D]` sparse indexer per-head weight projection.
    pub idx_w_weights: Vec<f32>,
    /// `[indexer_key_length, D]` sparse indexer K projection (present when `indexer_source_layer.is_none()`).
    pub idx_w_k: Option<Vec<f32>>,
    /// `[indexer_key_length]` sparse indexer K RMSNorm weight (present when `indexer_source_layer.is_none()`).
    pub idx_k_norm: Option<Vec<f32>>,
}

enum DevMhcPhi {
    Split {
        pre: DeviceTensor,
        post: DeviceTensor,
        res: DeviceTensor,
    },
    /// Combined `[2*S + S*S, S*D]` projection (`blk.{l}.hc_attn_fn.weight`).
    Combined(DeviceTensor),
}

impl DevMhcPhi {
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Split { pre, post, res } => pre.bytes.len() + post.bytes.len() + res.bytes.len(),
            Self::Combined(w) => w.bytes.len(),
        }
    }
}

struct DevMhc {
    norm: Option<CudaSlice<f32>>,
    phi: DevMhcPhi,
    b_pre: CudaSlice<f32>,
    b_post: CudaSlice<f32>,
    b_res: CudaSlice<f32>,
    alpha_pre: f32,
    alpha_post: f32,
    alpha_res: f32,
}

impl DevMhc {
    fn vram_bytes(&self) -> usize {
        self.norm.as_ref().map(|n| n.len() * 4).unwrap_or(0)
            + self.phi.vram_bytes()
            + (self.b_pre.len() + self.b_post.len() + self.b_res.len()) * 4
    }
}

enum DevAttnOutput {
    Direct(DeviceTensor),
    GroupedLowRank {
        out_a: DeviceTensor,
        out_b: DeviceTensor,
        group_count: usize,
        lora_rank: usize,
    },
}

impl DevAttnOutput {
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Direct(w) => w.bytes.len(),
            Self::GroupedLowRank { out_a, out_b, .. } => out_a.bytes.len() + out_b.bytes.len(),
        }
    }
}

struct DevEngramLayer {
    kv: DeviceTensor,
    gate: CudaSlice<f32>,
}

impl DevEngramLayer {
    fn vram_bytes(&self) -> usize {
        self.kv.bytes.len() + self.gate.len() * 4
    }
}

struct DevAttnLayer {
    kv_source_layer: Option<usize>,
    indexer_source_layer: Option<usize>,
    indexer_k_source_layer: Option<usize>,
    mhc: DevMhc,
    ffn_mhc: Option<DevMhc>,
    engram: Option<DevEngramLayer>,
    attn_norm: CudaSlice<f32>,
    w_q_a: DeviceTensor,
    q_a_norm: CudaSlice<f32>,
    w_q_abs: DeviceTensor,
    w_q_rope: Option<DeviceTensor>,
    w_kv_a: Option<DeviceTensor>,
    kv_a_norm: Option<CudaSlice<f32>>,
    w_uv: Option<CudaSlice<f32>>,
    w_o: DevAttnOutput,
    attn_sinks: Option<CudaSlice<f32>>,
    idx_w_q: Option<DeviceTensor>,
    idx_w_weights: Option<DeviceTensor>,
    idx_w_k: Option<DeviceTensor>,
    idx_k_norm: Option<CudaSlice<f32>>,
    /// `[max_seq_len, kv_lora_rank (+ rope_dim)]` compressed KV latent (+ optional k_rope) cache (`f32`).
    latent_cache: Option<CudaSlice<f32>>,
    /// `[max_seq_len, indexer_key_length]` sparse indexer key cache (`f32`).
    idx_k_cache: Option<CudaSlice<f32>>,
    /// `[max_seq_len]` selected token indices for the current position (owned when `idx_w_q.is_some()`).
    sel_indices: Option<CudaSlice<i32>>,
    /// `[1]` selected token count for the current position.
    sel_count_d: Option<CudaSlice<i32>>,
    last_sel_count: usize,
}

impl DevAttnLayer {
    fn vram_bytes(&self) -> usize {
        self.mhc.vram_bytes()
            + self.ffn_mhc.as_ref().map(DevMhc::vram_bytes).unwrap_or(0)
            + self.engram.as_ref().map(DevEngramLayer::vram_bytes).unwrap_or(0)
            + self.attn_norm.len() * 4
            + self.w_q_a.bytes.len()
            + self.q_a_norm.len() * 4
            + self.w_q_abs.bytes.len()
            + self.w_q_rope.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
            + self.w_kv_a.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
            + self.kv_a_norm.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.w_uv.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.w_o.vram_bytes()
            + self.attn_sinks.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.idx_w_q.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
            + self.idx_w_weights.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
            + self.idx_w_k.as_ref().map(|t| t.bytes.len()).unwrap_or(0)
            + self.idx_k_norm.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.latent_cache.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.idx_k_cache.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.sel_indices.as_ref().map(|v| v.len() * 4).unwrap_or(0)
            + self.sel_count_d.as_ref().map(|v| v.len() * 4).unwrap_or(0)
    }
}

struct DeepSeek41Work {
    res_in: CudaSlice<f32>,
    res_out: CudaSlice<f32>,
    mhc_unit_norm: CudaSlice<f32>,
    mhc_x_norm: CudaSlice<f32>,
    mhc_all_lin: CudaSlice<f32>,
    mhc_pre_lin: CudaSlice<f32>,
    mhc_post_lin: CudaSlice<f32>,
    mhc_res_lin: CudaSlice<f32>,
    h_pre: CudaSlice<f32>,
    h_pre_override: CudaSlice<f32>,
    h_post: CudaSlice<f32>,
    h_res: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    engram_in: CudaSlice<f32>,
    engram_kv_out: CudaSlice<f32>,
    x_attn: CudaSlice<f32>,
    q_a: CudaSlice<f32>,
    q_a_norm: CudaSlice<f32>,
    q_abs: CudaSlice<f32>,
    q_rope: CudaSlice<f32>,
    kv_a: CudaSlice<f32>,
    idx_k_raw: CudaSlice<f32>,
    idx_q: CudaSlice<f32>,
    idx_w: CudaSlice<f32>,
    idx_scores: CudaSlice<f32>,
    full_sel_indices: CudaSlice<i32>,
    full_sel_count_d: CudaSlice<i32>,
    out_v: CudaSlice<f32>,
    out_o_mid: CudaSlice<f32>,
    group_ids: CudaSlice<i32>,
    attn_out: CudaSlice<f32>,
    // 3-tier offloaded MoE + shared expert workspace
    moe_in: CudaSlice<f32>,
    moe_x_norm: CudaSlice<f32>,
    moe_router_logits: CudaSlice<f32>,
    moe_gate: CudaSlice<f32>,
    moe_up: CudaSlice<f32>,
    moe_down: CudaSlice<f32>,
    moe_acc: CudaSlice<f32>,
    moe_ids: CudaSlice<i32>,
}

/// CUDA runtime for `deepseek41` 4-stream Sinkhorn-20 mHC + CSA2/MLA + Sparse Indexer
/// + 3-tier offloaded 384-expert MoE (`VRAM LRU -> Host RAM -> Disk`).
pub struct DeepSeek41Device {
    config: DeepSeek41Config,
    max_seq_len: usize,
    _cuda: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    layers: Vec<DevAttnLayer>,
    moe_layers: Vec<Option<DevOffloadedMoeLayer>>,
    work: DeepSeek41Work,
    engram: Option<DeepSeek41EngramRuntime>,
}

fn compile_deepseek41_functions(
    cuda: &Arc<CudaContext>,
    cache_dir: Option<&Path>,
) -> Result<HashMap<&'static str, CudaFunction>> {
    let major = cuda
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(failure)?;
    let minor = cuda
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(failure)?;
    let opts = CompileOptions {
        fmad: Some(false),
        options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
        ..Default::default()
    };
    let ptx = cache::compile(cache_dir, include_str!("deepseek41.cu"), opts.clone())?;
    let module = cuda.load_module(ptx).map_err(failure)?;
    let mut functions = HashMap::with_capacity(DEEPSEEK41_KERNELS.len() + 1);
    for &name in DEEPSEEK41_KERNELS {
        functions.insert(name, module.load_function(name).map_err(failure)?);
    }
    // Load Palito's universal quantized `matvec` and `embedding` kernels (IQ1_S=19, IQ2_XXS=16, IQ4_NL=20, Q6_K, BF16, etc.)
    let ptx_common = cache::compile(cache_dir, include_str!("kernels.cu"), opts)?;
    let mod_common = cuda.load_module(ptx_common).map_err(failure)?;
    functions.insert("matvec", mod_common.load_function("matvec").map_err(failure)?);
    functions.insert(
        "embedding",
        mod_common.load_function("embedding").map_err(failure)?,
    );
    Ok(functions)
}

impl DeepSeek41Device {
    /// Initializes a `DeepSeek41Device` from already-uploaded device attention layers (quantized
    /// or `F32`) on `cuda`/`stream`, honoring `cache_dir` for NVRTC PTX caching.
    fn from_device_layers(
        cuda: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        cache_dir: Option<&Path>,
        config: DeepSeek41Config,
        layers: Vec<DevAttnLayer>,
        max_seq_len: usize,
    ) -> Result<Self> {
        if config.hyper_connection_count == 0 || config.hyper_connection_count > 8 {
            return Err(Error::Invalid(format!(
                "deepseek41 hyper_connection_count must be in 1..=8, got {}",
                config.hyper_connection_count
            )));
        }
        if layers.len() != config.block_count {
            return Err(Error::Invalid(format!(
                "deepseek41 expected {} layers, got {}",
                config.block_count,
                layers.len()
            )));
        }
        if max_seq_len == 0 {
            return Err(Error::Invalid("deepseek41 max_seq_len must be > 0".into()));
        }

        let functions = compile_deepseek41_functions(&cuda, cache_dir)?;
        let d = config.embedding_length;
        let s = config.hyper_connection_count;
        let h = config.head_count;
        let rq = config.q_lora_rank;
        let rkv = config.kv_lora_rank;
        let dr = config.rope_dimension_count;
        let dv = config.value_length;
        let ih = config.indexer_head_count;
        let id = config.indexer_key_length;
        let lat_stride = rkv + dr;
        let moe_inter = config
            .expert_feed_forward_length
            .max(config.expert_shared_feed_forward_length)
            .max(config.feed_forward_length)
            .max(1);
        let n_exp = config.expert_count.max(1);
        let moe_layers = (0..layers.len()).map(|_| None).collect();

        let max_o_mid = layers
            .iter()
            .filter_map(|l| match &l.w_o {
                DevAttnOutput::GroupedLowRank {
                    group_count,
                    lora_rank,
                    ..
                } => Some(group_count * lora_rank),
                DevAttnOutput::Direct(_) => None,
            })
            .max()
            .unwrap_or(1);
        let max_groups = layers
            .iter()
            .filter_map(|l| match &l.w_o {
                DevAttnOutput::GroupedLowRank { group_count, .. } => Some(*group_count),
                DevAttnOutput::Direct(_) => None,
            })
            .max()
            .unwrap_or(1);
        let max_engram_in = layers
            .iter()
            .filter_map(|l| l.engram.as_ref().map(|e| e.kv.width as usize))
            .max()
            .unwrap_or(1);
        let group_ids_host: Vec<i32> = (0..max_groups as i32).collect();
        let group_ids = stream.clone_htod(&group_ids_host).map_err(failure)?;
        let mhc_unit_norm = stream.clone_htod(&vec![1.0f32; (s * d).max(1)]).map_err(failure)?;

        let alloc_f32 = |n: usize| -> Result<CudaSlice<f32>> {
            stream.alloc_zeros::<f32>(n.max(1)).map_err(failure)
        };
        let alloc_i32 = |n: usize| -> Result<CudaSlice<i32>> {
            stream.alloc_zeros::<i32>(n.max(1)).map_err(failure)
        };

        let work = DeepSeek41Work {
            res_in: alloc_f32(s * d)?,
            res_out: alloc_f32(s * d)?,
            mhc_unit_norm,
            mhc_x_norm: alloc_f32(s * d)?,
            mhc_all_lin: alloc_f32(2 * s + s * s)?,
            mhc_pre_lin: alloc_f32(s)?,
            mhc_post_lin: alloc_f32(s)?,
            mhc_res_lin: alloc_f32(s * s)?,
            h_pre: alloc_f32(s)?,
            h_pre_override: alloc_f32(s)?,
            h_post: alloc_f32(s)?,
            h_res: alloc_f32(s * s)?,
            mixed: alloc_f32(d)?,
            engram_in: alloc_f32(max_engram_in)?,
            engram_kv_out: alloc_f32((s + 1) * d)?,
            x_attn: alloc_f32(d)?,
            q_a: alloc_f32(rq)?,
            q_a_norm: alloc_f32(rq)?,
            q_abs: alloc_f32(h * rkv)?,
            q_rope: alloc_f32(h * dr)?,
            kv_a: alloc_f32(lat_stride)?,
            idx_k_raw: alloc_f32(id)?,
            idx_q: alloc_f32(ih * id)?,
            idx_w: alloc_f32(ih)?,
            idx_scores: alloc_f32(max_seq_len)?,
            full_sel_indices: alloc_i32(max_seq_len)?,
            full_sel_count_d: alloc_i32(1)?,
            out_v: alloc_f32(h * dv)?,
            out_o_mid: alloc_f32(max_o_mid)?,
            group_ids,
            attn_out: alloc_f32(d)?,
            moe_in: alloc_f32(d)?,
            moe_x_norm: alloc_f32(d)?,
            moe_router_logits: alloc_f32(n_exp)?,
            moe_gate: alloc_f32(moe_inter)?,
            moe_up: alloc_f32(moe_inter)?,
            moe_down: alloc_f32(d)?,
            moe_acc: alloc_f32(d)?,
            moe_ids: alloc_i32(1)?,
        };

        Ok(Self {
            config,
            max_seq_len,
            _cuda: cuda,
            stream,
            functions,
            layers,
            moe_layers,
            work,
            engram: None,
        })
    }

    fn dense_vram_bytes(&self) -> usize {
        let layers_bytes: usize = self.layers.iter().map(DevAttnLayer::vram_bytes).sum();
        let work_floats = self.work.res_in.len()
            + self.work.res_out.len()
            + self.work.mhc_unit_norm.len()
            + self.work.mhc_x_norm.len()
            + self.work.mhc_all_lin.len()
            + self.work.mhc_pre_lin.len()
            + self.work.mhc_post_lin.len()
            + self.work.mhc_res_lin.len()
            + self.work.h_pre.len()
            + self.work.h_pre_override.len()
            + self.work.h_post.len()
            + self.work.h_res.len()
            + self.work.mixed.len()
            + self.work.engram_in.len()
            + self.work.engram_kv_out.len()
            + self.work.x_attn.len()
            + self.work.q_a.len()
            + self.work.q_a_norm.len()
            + self.work.q_abs.len()
            + self.work.q_rope.len()
            + self.work.kv_a.len()
            + self.work.idx_k_raw.len()
            + self.work.idx_q.len()
            + self.work.idx_w.len()
            + self.work.idx_scores.len()
            + self.work.full_sel_indices.len()
            + self.work.full_sel_count_d.len()
            + self.work.out_v.len()
            + self.work.out_o_mid.len()
            + self.work.group_ids.len()
            + self.work.attn_out.len()
            + self.work.moe_in.len()
            + self.work.moe_x_norm.len()
            + self.work.moe_router_logits.len()
            + self.work.moe_gate.len()
            + self.work.moe_up.len()
            + self.work.moe_down.len()
            + self.work.moe_acc.len()
            + self.work.moe_ids.len();
        layers_bytes + work_floats * 4
    }

    /// Initializes a `DeepSeek41Device` on CUDA device 0 from host `f32` attention + mHC weights.
    #[allow(dead_code)]
    pub(crate) fn from_synthetic_f32(
        config: DeepSeek41Config,
        layers_host: Vec<DeepSeek41AttnLayerWeightsHost>,
        max_seq_len: usize,
    ) -> Result<Self> {
        nvrtc::ensure_libraries().map_err(Error::Backend)?;
        let cuda = CudaContext::new(0).map_err(failure)?;
        let stream = cuda.default_stream();

        let d = config.embedding_length;
        let s = config.hyper_connection_count;
        let h = config.head_count;
        let rq = config.q_lora_rank;
        let rkv = config.kv_lora_rank;
        let dr = config.rope_dimension_count;
        let dv = config.value_length;
        let ih = config.indexer_head_count;
        let id = config.indexer_key_length;
        let lat_stride = rkv + dr;

        let upload = |v: &[f32]| -> Result<CudaSlice<f32>> {
            stream.clone_htod(v).map_err(failure)
        };
        let alloc_f32 = |n: usize| -> Result<CudaSlice<f32>> {
            stream.alloc_zeros::<f32>(n.max(1)).map_err(failure)
        };
        let alloc_i32 = |n: usize| -> Result<CudaSlice<i32>> {
            stream.alloc_zeros::<i32>(n.max(1)).map_err(failure)
        };

        let mut layers = Vec::with_capacity(layers_host.len());
        for (l_idx, lw) in layers_host.iter().enumerate() {
            if let Some(src) = lw.kv_source_layer
                && src >= l_idx
            {
                return Err(Error::Invalid(format!(
                    "deepseek41 layer {l_idx} kv_source_layer {src} must precede layer"
                )));
            }
            if let Some(src) = lw.indexer_source_layer
                && src >= l_idx
            {
                return Err(Error::Invalid(format!(
                    "deepseek41 layer {l_idx} indexer_source_layer {src} must precede layer"
                )));
            }
            let (w_kv_a, kv_a_norm, latent_cache) = if lw.kv_source_layer.is_none() {
                let w = lw.w_kv_a.as_deref().ok_or_else(|| {
                    Error::Invalid(format!("layer {l_idx} missing w_kv_a"))
                })?;
                let n = lw.kv_a_norm.as_deref().ok_or_else(|| {
                    Error::Invalid(format!("layer {l_idx} missing kv_a_norm"))
                })?;
                (
                    Some(device_tensor_from_f32(&stream, w, rkv + dr, d)?),
                    Some(upload(n)?),
                    Some(alloc_f32(max_seq_len * lat_stride)?),
                )
            } else {
                (None, None, None)
            };

            let (idx_w_k, idx_k_norm, idx_k_cache, sel_indices, sel_count_d) =
                if lw.indexer_source_layer.is_none() {
                    let wk = lw.idx_w_k.as_deref().ok_or_else(|| {
                        Error::Invalid(format!("layer {l_idx} missing idx_w_k"))
                    })?;
                    let kn = lw.idx_k_norm.as_deref().ok_or_else(|| {
                        Error::Invalid(format!("layer {l_idx} missing idx_k_norm"))
                    })?;
                    (
                        Some(device_tensor_from_f32(&stream, wk, id, d)?),
                        Some(upload(kn)?),
                        Some(alloc_f32(max_seq_len * id)?),
                        Some(alloc_i32(max_seq_len)?),
                        Some(alloc_i32(1)?),
                    )
                } else {
                    (None, None, None, None, None)
                };

            layers.push(DevAttnLayer {
                kv_source_layer: lw.kv_source_layer,
                indexer_source_layer: lw.indexer_source_layer,
                indexer_k_source_layer: None,
                mhc: DevMhc {
                    norm: Some(upload(&lw.mhc.norm)?),
                    phi: DevMhcPhi::Split {
                        pre: device_tensor_from_f32(&stream, &lw.mhc.phi_pre, s, s * d)?,
                        post: device_tensor_from_f32(&stream, &lw.mhc.phi_post, s, s * d)?,
                        res: device_tensor_from_f32(&stream, &lw.mhc.phi_res, s * s, s * d)?,
                    },
                    b_pre: upload(&lw.mhc.b_pre)?,
                    b_post: upload(&lw.mhc.b_post)?,
                    b_res: upload(&lw.mhc.b_res)?,
                    alpha_pre: lw.mhc.alpha_pre,
                    alpha_post: lw.mhc.alpha_post,
                    alpha_res: lw.mhc.alpha_res,
                },
                ffn_mhc: None,
                engram: None,
                attn_norm: upload(&lw.attn_norm)?,
                w_q_a: device_tensor_from_f32(&stream, &lw.w_q_a, rq, d)?,
                q_a_norm: upload(&lw.q_a_norm)?,
                w_q_abs: device_tensor_from_f32(&stream, &lw.w_q_abs, h * rkv, rq)?,
                w_q_rope: Some(device_tensor_from_f32(&stream, &lw.w_q_rope, h * dr, rq)?),
                w_kv_a,
                kv_a_norm,
                w_uv: Some(upload(&lw.w_uv)?),
                w_o: DevAttnOutput::Direct(device_tensor_from_f32(&stream, &lw.w_o, d, h * dv)?),
                attn_sinks: None,
                idx_w_q: if lw.indexer_source_layer.is_none() {
                    Some(device_tensor_from_f32(&stream, &lw.idx_w_q, ih * id, rq)?)
                } else {
                    None
                },
                idx_w_weights: if lw.indexer_source_layer.is_none() {
                    Some(device_tensor_from_f32(&stream, &lw.idx_w_weights, ih, d)?)
                } else {
                    None
                },
                idx_w_k,
                idx_k_norm,
                latent_cache,
                idx_k_cache,
                sel_indices,
                sel_count_d,
                last_sel_count: 0,
            });
        }

        Self::from_device_layers(cuda, stream, None, config, layers, max_seq_len)
    }

    #[inline]
    pub fn attach_engram(&mut self, engram: DeepSeek41EngramRuntime) {
        self.engram = Some(engram);
    }

    #[inline]
    pub fn engram_mut(&mut self) -> Option<&mut DeepSeek41EngramRuntime> {
        self.engram.as_mut()
    }

    /// Runs the pure-`f32` RMSNorm CUDA kernel directly (preserves `eps = 1e-20` without `f16` underflow).
    pub fn run_rms_norm_f32(&self, x: &[f32], gamma: &[f32], eps: f32) -> Result<Vec<f32>> {
        if x.len() != gamma.len() || x.is_empty() {
            return Err(Error::Invalid("run_rms_norm_f32: mismatched or empty slices".into()));
        }
        let width = x.len() as i32;
        let x_d = self.stream.clone_htod(x).map_err(failure)?;
        let g_d = self.stream.clone_htod(gamma).map_err(failure)?;
        let mut y_d = self.stream.alloc_zeros::<f32>(x.len()).map_err(failure)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = self.stream.launch_builder(&self.functions["ds41_rms_norm_f32"]);
        args.arg(&x_d).arg(&g_d).arg(&mut y_d).arg(&width).arg(&eps);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        self.stream.clone_dtoh(&y_d).map_err(failure)
    }

    /// Runs the pure-`f32` 4-stream Sinkhorn-20 mHC routing kernel directly.
    #[allow(clippy::too_many_arguments)]
    pub fn run_mhc_sinkhorn20_f32(
        &self,
        pre_lin: &[f32],
        post_lin: &[f32],
        res_lin: &[f32],
        alpha_pre: f32,
        alpha_post: f32,
        alpha_res: f32,
        b_pre: &[f32],
        b_post: &[f32],
        b_res: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let s = self.config.hyper_connection_count;
        if pre_lin.len() != s || post_lin.len() != s || res_lin.len() != s * s {
            return Err(Error::Invalid("run_mhc_sinkhorn20_f32: invalid logit dims".into()));
        }
        let pre_d = self.stream.clone_htod(pre_lin).map_err(failure)?;
        let post_d = self.stream.clone_htod(post_lin).map_err(failure)?;
        let res_d = self.stream.clone_htod(res_lin).map_err(failure)?;
        let bp_d = self.stream.clone_htod(b_pre).map_err(failure)?;
        let bq_d = self.stream.clone_htod(b_post).map_err(failure)?;
        let br_d = self.stream.clone_htod(b_res).map_err(failure)?;
        let mut h_pre_d = self.stream.alloc_zeros::<f32>(s).map_err(failure)?;
        let mut h_post_d = self.stream.alloc_zeros::<f32>(s).map_err(failure)?;
        let mut h_res_d = self.stream.alloc_zeros::<f32>(s * s).map_err(failure)?;

        let s_i = s as i32;
        let iters_i = self.config.sinkhorn_iterations as i32;
        let eps = self.config.sinkhorn_epsilon;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = self
            .stream
            .launch_builder(&self.functions["ds41_mhc_sinkhorn20_f32"]);
        args.arg(&pre_d)
            .arg(&post_d)
            .arg(&res_d)
            .arg(&bp_d)
            .arg(&bq_d)
            .arg(&br_d)
            .arg(&alpha_pre)
            .arg(&alpha_post)
            .arg(&alpha_res)
            .arg(&mut h_pre_d)
            .arg(&mut h_post_d)
            .arg(&mut h_res_d)
            .arg(&s_i)
            .arg(&iters_i)
            .arg(&eps);
        unsafe { args.launch(cfg) }.map_err(failure)?;

        let h_pre = self.stream.clone_dtoh(&h_pre_d).map_err(failure)?;
        let h_post = self.stream.clone_dtoh(&h_post_d).map_err(failure)?;
        let h_res = self.stream.clone_dtoh(&h_res_d).map_err(failure)?;
        Ok((h_pre, h_post, h_res))
    }

    fn launch_rms_norm(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        let w_i = width as i32;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(func);
        args.arg(x).arg(gamma).arg(y).arg(&w_i).arg(&eps);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn launch_device_matvec(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        w: &DeviceTensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
        ids: &CudaSlice<i32>,
    ) -> Result<()> {
        Self::launch_quant_matvec(stream, func, &w.bytes, w.kind, x, y, cols, rows, ids)
    }

    /// Executes one `deepseek41` layer's 4-stream Sinkhorn-20 mHC + CSA2/MLA + Sparse Indexer
    /// attention forward pass at sequence position `pos`, updating `res_hc` (`[S * D]`) in place
    /// and returning the number of attended tokens selected by sliding window + sparse indexer.
    pub fn forward_attention_and_mhc(
        &mut self,
        layer: usize,
        pos: usize,
        res_hc: &mut [f32],
    ) -> Result<usize> {
        let (sel_count, _) = self.forward_attention_and_mhc_with_pre(layer, pos, res_hc, None)?;
        Ok(sel_count)
    }

    /// Computes mHC dynamic routing weights (`h_pre`, `h_post`, `h_res`) from `work.res_in`
    /// using `mhc`, writing them into `work.{h_pre, h_post, h_res}` and returning `h_pre`.
    fn launch_mhc_mixes(
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        config: &DeepSeek41Config,
        mhc: &DevMhc,
        work: &mut DeepSeek41Work,
    ) -> Result<Vec<f32>> {
        let d = config.embedding_length;
        let s = config.hyper_connection_count;
        let rms_eps = config.layer_norm_rms_epsilon;
        let f_rms = &functions["ds41_rms_norm_f32"];
        let f_mv = &functions["matvec"];

        let mhc_norm = mhc.norm.as_ref().unwrap_or(&work.mhc_unit_norm);
        Self::launch_rms_norm(
            stream,
            f_rms,
            &work.res_in,
            mhc_norm,
            &mut work.mhc_x_norm,
            s * d,
            rms_eps,
        )?;
        match &mhc.phi {
            DevMhcPhi::Split { pre, post, res } => {
                Self::launch_device_matvec(
                    stream,
                    f_mv,
                    pre,
                    &work.mhc_x_norm,
                    &mut work.mhc_pre_lin,
                    s,
                    s * d,
                    &work.moe_ids,
                )?;
                Self::launch_device_matvec(
                    stream,
                    f_mv,
                    post,
                    &work.mhc_x_norm,
                    &mut work.mhc_post_lin,
                    s,
                    s * d,
                    &work.moe_ids,
                )?;
                Self::launch_device_matvec(
                    stream,
                    f_mv,
                    res,
                    &work.mhc_x_norm,
                    &mut work.mhc_res_lin,
                    s * s,
                    s * d,
                    &work.moe_ids,
                )?;
            }
            DevMhcPhi::Combined(w_fn) => {
                Self::launch_device_matvec(
                    stream,
                    f_mv,
                    w_fn,
                    &work.mhc_x_norm,
                    &mut work.mhc_all_lin,
                    2 * s + s * s,
                    s * d,
                    &work.moe_ids,
                )?;
                stream
                    .memcpy_dtod(&work.mhc_all_lin.slice(0..s), &mut work.mhc_pre_lin)
                    .map_err(failure)?;
                stream
                    .memcpy_dtod(
                        &work.mhc_all_lin.slice(s..2 * s),
                        &mut work.mhc_post_lin,
                    )
                    .map_err(failure)?;
                stream
                    .memcpy_dtod(
                        &work.mhc_all_lin.slice(2 * s..2 * s + s * s),
                        &mut work.mhc_res_lin,
                    )
                    .map_err(failure)?;
            }
        }

        let s_i = s as i32;
        let iters_i = config.sinkhorn_iterations as i32;
        let sh_eps = config.sinkhorn_epsilon;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&functions["ds41_mhc_sinkhorn20_f32"]);
        args.arg(&work.mhc_pre_lin)
            .arg(&work.mhc_post_lin)
            .arg(&work.mhc_res_lin)
            .arg(&mhc.b_pre)
            .arg(&mhc.b_post)
            .arg(&mhc.b_res)
            .arg(&mhc.alpha_pre)
            .arg(&mhc.alpha_post)
            .arg(&mhc.alpha_res)
            .arg(&mut work.h_pre)
            .arg(&mut work.h_post)
            .arg(&mut work.h_res)
            .arg(&s_i)
            .arg(&iters_i)
            .arg(&sh_eps);
        unsafe { args.launch(cfg) }.map_err(failure)?;

        let mut h_pre_host = vec![0.0f32; s];
        stream
            .memcpy_dtoh(&work.h_pre, &mut h_pre_host)
            .map_err(failure)?;
        Ok(h_pre_host)
    }

    /// Executes one `deepseek41` layer's 4-stream Sinkhorn-20 mHC + CSA2/MLA + Sparse Indexer
    /// attention forward pass, optionally overriding the pre-mix weights with `pre_override`
    /// (for single-pass lagged mHC where each sublayer collapses using the previous sublayer's
    /// `h_pre`). Returns `(selected_tokens, attn_h_pre)`.
    pub fn forward_attention_and_mhc_with_pre(
        &mut self,
        layer: usize,
        pos: usize,
        res_hc: &mut [f32],
        pre_override: Option<&[f32]>,
    ) -> Result<(usize, Vec<f32>)> {
        let d = self.config.embedding_length;
        let s = self.config.hyper_connection_count;
        if layer >= self.layers.len() {
            return Err(Error::Invalid(format!(
                "deepseek41 layer {layer} out of range (block_count={})",
                self.layers.len()
            )));
        }
        if pos >= self.max_seq_len {
            return Err(Error::Invalid(format!(
                "deepseek41 pos {pos} >= max_seq_len {}",
                self.max_seq_len
            )));
        }
        if res_hc.len() != s * d {
            return Err(Error::Invalid(format!(
                "deepseek41 res_hc len {} != S*D ({})",
                res_hc.len(),
                s * d
            )));
        }
        if let Some(ov) = pre_override
            && ov.len() != s
        {
            return Err(Error::Invalid(format!(
                "deepseek41 pre_override len {} != S ({s})",
                ov.len()
            )));
        }

        self.stream
            .memcpy_htod(res_hc, &mut self.work.res_in)
            .map_err(failure)?;

        let h = self.config.head_count;
        let rq = self.config.q_lora_rank;
        let rkv = self.config.kv_lora_rank;
        let dr = self.config.rope_dimension_count;
        let dv = self.config.value_length;
        let ih = self.config.indexer_head_count;
        let id = self.config.indexer_key_length;
        let rms_eps = self.config.layer_norm_rms_epsilon;
        let comp_ratio = self.config.compress_ratios.get(layer).copied().unwrap_or(0);
        let rope_base = if comp_ratio != 0 {
            self.config.compress_rope_freq_base
        } else {
            self.config.rope_freq_base
        };
        let rope_scale = if self.config.rope_scaling_type.as_deref() == Some("yarn") {
            1.0f32
        } else {
            self.config.rope_scaling_factor
        };

        let f_rms = &self.functions["ds41_rms_norm_f32"];
        let f_mv = &self.functions["matvec"];

        // 1. mHC RMSNorm + dynamic projections + Sinkhorn-20 (all in pure f32)
        let attn_h_pre = {
            let l = &self.layers[layer];
            let attn_h_pre = Self::launch_mhc_mixes(
                &self.stream,
                &self.functions,
                &self.config,
                &l.mhc,
                &mut self.work,
            )?;

            // 2. mHC Pre-Mix -> mixed [D]
            let s_i = s as i32;
            let d_i = d as i32;
            let pre_buf = if let Some(ov) = pre_override {
                self.stream
                    .memcpy_htod(ov, &mut self.work.h_pre_override)
                    .map_err(failure)?;
                &self.work.h_pre_override
            } else {
                &self.work.h_pre
            };
            let cfg_pre = LaunchConfig {
                grid_dim: ((d as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_pre = self
                .stream
                .launch_builder(&self.functions["ds41_mhc_pre_mix_f32"]);
            args_pre
                .arg(&self.work.res_in)
                .arg(pre_buf)
                .arg(&mut self.work.mixed)
                .arg(&d_i)
                .arg(&s_i);
            unsafe { args_pre.launch(cfg_pre) }.map_err(failure)?;

            // 3. Attention RMSNorm + Query LoRA + absorbed Q + RoPE Q
            Self::launch_rms_norm(
                &self.stream,
                f_rms,
                &self.work.mixed,
                &l.attn_norm,
                &mut self.work.x_attn,
                d,
                rms_eps,
            )?;
            Self::launch_device_matvec(
                &self.stream,
                f_mv,
                &l.w_q_a,
                &self.work.x_attn,
                &mut self.work.q_a,
                rq,
                d,
                &self.work.moe_ids,
            )?;
            Self::launch_rms_norm(
                &self.stream,
                f_rms,
                &self.work.q_a,
                &l.q_a_norm,
                &mut self.work.q_a_norm,
                rq,
                rms_eps,
            )?;
            Self::launch_device_matvec(
                &self.stream,
                f_mv,
                &l.w_q_abs,
                &self.work.q_a_norm,
                &mut self.work.q_abs,
                h * rkv,
                rq,
                &self.work.moe_ids,
            )?;
            if let Some(w_q_rope) = &l.w_q_rope {
                Self::launch_device_matvec(
                    &self.stream,
                    f_mv,
                    w_q_rope,
                    &self.work.q_a_norm,
                    &mut self.work.q_rope,
                    h * dr,
                    rq,
                    &self.work.moe_ids,
                )?;
            }
            attn_h_pre
        };

        // 4. KV Latent Cache (own or shared from kv_source_layer) + RoPE
        let kv_source = self.layers[layer].kv_source_layer;
        let kv_layer = kv_source.unwrap_or(layer);
        let has_separate_rope = self.layers[layer].w_q_rope.is_some();
        let pos_i = pos as i32;
        let h_i = h as i32;
        let rkv_i = rkv as i32;
        let dr_i = dr as i32;

        if kv_source.is_none() {
            let l = &mut self.layers[layer];
            let w_kv_a = l.w_kv_a.as_ref().unwrap();
            let kv_a_norm = l.kv_a_norm.as_ref().unwrap();
            let latent_cache = l.latent_cache.as_mut().unwrap();
            let kv_rows = w_kv_a.rows as usize;
            Self::launch_device_matvec(
                &self.stream,
                &self.functions["matvec"],
                w_kv_a,
                &self.work.x_attn,
                &mut self.work.kv_a,
                kv_rows,
                d,
                &self.work.moe_ids,
            )?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            if has_separate_rope {
                let mut args = self
                    .stream
                    .launch_builder(&self.functions["ds41_mla_rope_and_cache_f32"]);
                args.arg(&self.work.kv_a)
                    .arg(kv_a_norm)
                    .arg(&mut self.work.q_rope)
                    .arg(latent_cache)
                    .arg(&pos_i)
                    .arg(&h_i)
                    .arg(&rkv_i)
                    .arg(&dr_i)
                    .arg(&rms_eps)
                    .arg(&rope_base)
                    .arg(&rope_scale);
                unsafe { args.launch(cfg) }.map_err(failure)?;
            } else {
                let mut args = self
                    .stream
                    .launch_builder(&self.functions["ds41_mla_rope_and_cache_inplace_f32"]);
                args.arg(&self.work.kv_a)
                    .arg(kv_a_norm)
                    .arg(&mut self.work.q_abs)
                    .arg(latent_cache)
                    .arg(&pos_i)
                    .arg(&h_i)
                    .arg(&rkv_i)
                    .arg(&dr_i)
                    .arg(&rms_eps)
                    .arg(&rope_base)
                    .arg(&rope_scale);
                unsafe { args.launch(cfg) }.map_err(failure)?;
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            if has_separate_rope {
                let mut args = self
                    .stream
                    .launch_builder(&self.functions["ds41_apply_rope_q_only_f32"]);
                args.arg(&mut self.work.q_rope)
                    .arg(&pos_i)
                    .arg(&h_i)
                    .arg(&dr_i)
                    .arg(&rope_base)
                    .arg(&rope_scale);
                unsafe { args.launch(cfg) }.map_err(failure)?;
            } else {
                let inv_zero = 0i32;
                let mut args = self
                    .stream
                    .launch_builder(&self.functions["ds41_apply_rope_q_inplace_f32"]);
                args.arg(&mut self.work.q_abs)
                    .arg(&pos_i)
                    .arg(&h_i)
                    .arg(&rkv_i)
                    .arg(&dr_i)
                    .arg(&rope_base)
                    .arg(&rope_scale)
                    .arg(&inv_zero);
                unsafe { args.launch(cfg) }.map_err(failure)?;
            }
        }

        // 5. Sparse Indexer + Sliding Window Selection
        // Three modes:
        // - Own indexer (`idx_w_q.is_some()`): scores against own or shared `idx_k_cache`, writes own `sel_indices`
        // - Consumer (`indexer_source_layer.is_some()`): reuses source layer's `sel_indices`
        // - Dense/unindexed (e.g. layers 0..1 before first indexer): selects all `0..=pos` into `work.full_sel_indices`
        let has_own_indexer =
            self.layers[layer].idx_w_q.is_some() && self.layers[layer].idx_w_weights.is_some();
        let idx_source = self.layers[layer].indexer_source_layer;
        let idx_k_source = self.layers[layer].indexer_k_source_layer;
        let mut use_full_sel = false;

        let sel_count_host = if has_own_indexer {
            let id_i = id as i32;
            let cfg1 = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };

            // Step 5a: update own idx_k_cache if this layer owns idx_w_k
            if self.layers[layer].idx_w_k.is_some() {
                let l = &mut self.layers[layer];
                let idx_w_k = l.idx_w_k.as_ref().unwrap();
                let idx_k_norm = l.idx_k_norm.as_ref().unwrap();
                let idx_k_cache = l.idx_k_cache.as_mut().unwrap();
                let k_in_width = idx_w_k.width as usize;
                let k_in_buf = if k_in_width == d {
                    &self.work.x_attn
                } else {
                    &self.work.kv_a
                };
                Self::launch_device_matvec(
                    &self.stream,
                    &self.functions["matvec"],
                    idx_w_k,
                    k_in_buf,
                    &mut self.work.idx_k_raw,
                    id,
                    k_in_width,
                    &self.work.moe_ids,
                )?;
                let mut args_k = self
                    .stream
                    .launch_builder(&self.functions["ds41_indexer_norm_store_f32"]);
                args_k
                    .arg(&self.work.idx_k_raw)
                    .arg(idx_k_norm)
                    .arg(&mut *idx_k_cache)
                    .arg(&pos_i)
                    .arg(&id_i)
                    .arg(&rms_eps);
                unsafe { args_k.launch(cfg1) }.map_err(failure)?;
            }

            // Step 5b: compute idx_q and idx_w
            {
                let l = &self.layers[layer];
                let idx_w_q = l.idx_w_q.as_ref().unwrap();
                let idx_w_weights = l.idx_w_weights.as_ref().unwrap();
                Self::launch_device_matvec(
                    &self.stream,
                    &self.functions["matvec"],
                    idx_w_q,
                    &self.work.q_a_norm,
                    &mut self.work.idx_q,
                    ih * id,
                    rq,
                    &self.work.moe_ids,
                )?;
                Self::launch_device_matvec(
                    &self.stream,
                    &self.functions["matvec"],
                    idx_w_weights,
                    &self.work.x_attn,
                    &mut self.work.idx_w,
                    ih,
                    d,
                    &self.work.moe_ids,
                )?;
            }

            // Step 5c: score against own or shared idx_k_cache
            let n_vis = pos + 1;
            let win_start = n_vis.saturating_sub(self.config.sliding_window);
            if win_start > self.config.indexer_top_k {
                let k_layer = idx_k_source.unwrap_or(layer);
                let idx_k_cache = self.layers[k_layer]
                    .idx_k_cache
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("indexer_k_source_layer has no idx_k_cache".into()))?;
                let ws_i = win_start as i32;
                let ih_i = ih as i32;
                let cfg_sc = LaunchConfig {
                    grid_dim: ((win_start as u32).div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_sc = self
                    .stream
                    .launch_builder(&self.functions["ds41_indexer_score_f32"]);
                args_sc
                    .arg(&self.work.idx_q)
                    .arg(&self.work.idx_w)
                    .arg(idx_k_cache)
                    .arg(&mut self.work.idx_scores)
                    .arg(&ws_i)
                    .arg(&ih_i)
                    .arg(&id_i);
                unsafe { args_sc.launch(cfg_sc) }.map_err(failure)?;
            }

            // Step 5d: select top-k + sliding window into own sel_indices
            let l = &mut self.layers[layer];
            let sel_indices = l.sel_indices.as_mut().unwrap();
            let sel_count_d = l.sel_count_d.as_mut().unwrap();
            let sw_i = self.config.sliding_window as i32;
            let tk_i = self.config.indexer_top_k as i32;
            let mut args_sel = self
                .stream
                .launch_builder(&self.functions["ds41_indexer_select_topk_f32"]);
            args_sel
                .arg(&mut self.work.idx_scores)
                .arg(sel_indices)
                .arg(sel_count_d)
                .arg(&pos_i)
                .arg(&sw_i)
                .arg(&tk_i);
            unsafe { args_sel.launch(cfg1) }.map_err(failure)?;

            let expected = n_vis.min(self.config.sliding_window + self.config.indexer_top_k);
            l.last_sel_count = expected;
            expected
        } else if let Some(src) = idx_source {
            let expected = self.layers[src].last_sel_count;
            self.layers[layer].last_sel_count = expected;
            expected
        } else {
            // Unindexed dense layer (e.g. layers 0..1 before first indexer_source_layer): attend to all 0..=pos
            use_full_sel = true;
            let n_vis = pos + 1;
            let sw_i = self.max_seq_len as i32;
            let tk_i = 0i32;
            let cfg1 = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_sel = self
                .stream
                .launch_builder(&self.functions["ds41_indexer_select_topk_f32"]);
            args_sel
                .arg(&mut self.work.idx_scores)
                .arg(&mut self.work.full_sel_indices)
                .arg(&mut self.work.full_sel_count_d)
                .arg(&pos_i)
                .arg(&sw_i)
                .arg(&tk_i);
            unsafe { args_sel.launch(cfg1) }.map_err(failure)?;
            self.layers[layer].last_sel_count = n_vis;
            n_vis
        };

        // 6. CSA2 Indexed Absorbed MLA Attention + optional W_uv + W_o (Direct or GroupedLowRank)
        {
            let latent_cache = self.layers[kv_layer]
                .latent_cache
                .as_ref()
                .ok_or_else(|| Error::Invalid("kv_source_layer has no latent_cache".into()))?;
            let (sel_indices, sel_count_d) = if use_full_sel {
                (&self.work.full_sel_indices, &self.work.full_sel_count_d)
            } else {
                let idx_layer = idx_source.unwrap_or(layer);
                let si = self.layers[idx_layer]
                    .sel_indices
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("indexer_source_layer has no sel_indices".into()))?;
                let sc = self.layers[idx_layer]
                    .sel_count_d
                    .as_ref()
                    .ok_or_else(|| Error::Invalid("indexer_source_layer has no sel_count_d".into()))?;
                (si, sc)
            };
            let l = &self.layers[layer];

            let kl_i = self.config.key_length as i32;
            let dv_i = dv as i32;
            let dr_attn_i = if has_separate_rope { dr_i } else { 0i32 };
            let has_w_uv_i = if l.w_uv.is_some() { 1i32 } else { 0i32 };
            let w_uv_arg = l.w_uv.as_ref().unwrap_or(&self.work.q_abs);
            let has_sinks_i = if l.attn_sinks.is_some() { 1i32 } else { 0i32 };
            let sinks_arg = l.attn_sinks.as_ref().unwrap_or(&self.work.q_abs);
            let smem_bytes = ((5 * rkv + 8) * std::mem::size_of::<f32>()) as u32;
            let cfg_attn = LaunchConfig {
                grid_dim: (h as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem_bytes,
            };
            let mut args_attn = self
                .stream
                .launch_builder(&self.functions["ds41_csa2_mla_attend_f32"]);
            args_attn
                .arg(&self.work.q_abs)
                .arg(&self.work.q_rope)
                .arg(latent_cache)
                .arg(w_uv_arg)
                .arg(sinks_arg)
                .arg(sel_indices)
                .arg(sel_count_d)
                .arg(&mut self.work.out_v)
                .arg(&rkv_i)
                .arg(&dr_attn_i)
                .arg(&kl_i)
                .arg(&dv_i)
                .arg(&has_w_uv_i)
                .arg(&has_sinks_i);
            unsafe { args_attn.launch(cfg_attn) }.map_err(failure)?;

            // When V == K with in-place trailing RoPE (real GGUF `attn_kv`), undo RoPE at `pos`
            // on the attention output before `w_o` (matches llama.cpp `attn_derope`).
            if !has_separate_rope && l.w_uv.is_none() && dr > 0 && dr <= dv {
                let inv_one = 1i32;
                let cfg_derope = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_derope = self
                    .stream
                    .launch_builder(&self.functions["ds41_apply_rope_q_inplace_f32"]);
                args_derope
                    .arg(&mut self.work.out_v)
                    .arg(&pos_i)
                    .arg(&h_i)
                    .arg(&dv_i)
                    .arg(&dr_i)
                    .arg(&rope_base)
                    .arg(&rope_scale)
                    .arg(&inv_one);
                unsafe { args_derope.launch(cfg_derope) }.map_err(failure)?;
            }

            match &l.w_o {
                DevAttnOutput::Direct(w_o) => {
                    Self::launch_device_matvec(
                        &self.stream,
                        &self.functions["matvec"],
                        w_o,
                        &self.work.out_v,
                        &mut self.work.attn_out,
                        d,
                        h * dv,
                        &self.work.moe_ids,
                    )?;
                }
                DevAttnOutput::GroupedLowRank {
                    out_a,
                    out_b,
                    group_count,
                    lora_rank,
                } => {
                    let w_i = out_a.width;
                    let r_i = *lora_rank as i32;
                    let one = 1i32;
                    let cfg_oa = LaunchConfig {
                        grid_dim: (*lora_rank as u32, *group_count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args_oa = self
                        .stream
                        .launch_builder(&self.functions["matvec"]);
                    args_oa
                        .arg(&out_a.bytes)
                        .arg(&out_a.kind)
                        .arg(&self.work.out_v)
                        .arg(&mut self.work.out_o_mid)
                        .arg(&w_i)
                        .arg(&r_i)
                        .arg(&self.work.group_ids)
                        .arg(&one)
                        .arg(&one);
                    unsafe { args_oa.launch(cfg_oa) }.map_err(failure)?;

                    Self::launch_device_matvec(
                        &self.stream,
                        &self.functions["matvec"],
                        out_b,
                        &self.work.out_o_mid,
                        &mut self.work.attn_out,
                        d,
                        group_count * lora_rank,
                        &self.work.moe_ids,
                    )?;
                }
            }
        }

        // 7. mHC Post-Mix -> res_out [S, D]
        let d_i = d as i32;
        let s_i = s as i32;
        let cfg_post = LaunchConfig {
            grid_dim: ((d as u32).div_ceil(256), s as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args_post = self
            .stream
            .launch_builder(&self.functions["ds41_mhc_post_mix_f32"]);
        args_post
            .arg(&self.work.res_in)
            .arg(&self.work.attn_out)
            .arg(&self.work.h_res)
            .arg(&self.work.h_post)
            .arg(&mut self.work.res_out)
            .arg(&d_i)
            .arg(&s_i);
        unsafe { args_post.launch(cfg_post) }.map_err(failure)?;

        self.stream
            .memcpy_dtoh(&self.work.res_out, res_hc)
            .map_err(failure)?;

        Ok((sel_count_host, attn_h_pre))
    }

    /// Applies the Engram residual update (`engram_kv` + `engram_gate`) to the `S`-stream
    /// residual `res_hc` (`[S * D]`) in place for PLE `layer`, using fetched `ple` (`[6144]`).
    pub fn apply_engram(&mut self, layer: usize, ple: &[f32], res_hc: &mut [f32]) -> Result<()> {
        let d = self.config.embedding_length;
        let s = self.config.hyper_connection_count;
        if layer >= self.layers.len() {
            return Err(Error::Invalid(format!(
                "apply_engram: layer {layer} out of range"
            )));
        }
        let Some(eng) = &self.layers[layer].engram else {
            return Ok(());
        };
        let in_dim = eng.kv.width as usize;
        if ple.len() != in_dim {
            return Err(Error::Invalid(format!(
                "apply_engram: ple len {} != engram_kv width {in_dim}",
                ple.len()
            )));
        }
        if res_hc.len() != s * d {
            return Err(Error::Invalid(format!(
                "apply_engram: res_hc len {} != S*D ({})",
                res_hc.len(),
                s * d
            )));
        }

        self.stream
            .memcpy_htod(ple, &mut self.work.engram_in.slice_mut(0..in_dim))
            .map_err(failure)?;
        self.stream
            .memcpy_htod(res_hc, &mut self.work.res_in)
            .map_err(failure)?;

        Self::launch_device_matvec(
            &self.stream,
            &self.functions["matvec"],
            &eng.kv,
            &self.work.engram_in,
            &mut self.work.engram_kv_out,
            (s + 1) * d,
            in_dim,
            &self.work.moe_ids,
        )?;

        let d_i = d as i32;
        let s_i = s as i32;
        let rms_eps = self.config.layer_norm_rms_epsilon;
        let cfg = LaunchConfig {
            grid_dim: (s as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = self
            .stream
            .launch_builder(&self.functions["ds41_engram_apply_f32"]);
        args.arg(&mut self.work.res_in)
            .arg(&self.work.engram_kv_out)
            .arg(&eng.gate)
            .arg(&d_i)
            .arg(&s_i)
            .arg(&rms_eps);
        unsafe { args.launch(cfg) }.map_err(failure)?;

        self.stream
            .memcpy_dtoh(&self.work.res_in, res_hc)
            .map_err(failure)?;
        Ok(())
    }

    /// Executes one `deepseek41` layer's 4-stream FFN/MoE Hyper-Connections (`hc_ffn_*`) +
    /// 3-tier offloaded MoE forward pass, updating `res_hc` (`[S * D]`) in place and returning
    /// `ffn_h_pre` (`[S]`) for the next sublayer's lagged pre-mix.
    pub fn forward_moe_and_mhc(
        &mut self,
        layer: usize,
        res_hc: &mut [f32],
        pre_override: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let d = self.config.embedding_length;
        let s = self.config.hyper_connection_count;
        if layer >= self.layers.len() {
            return Err(Error::Invalid(format!(
                "forward_moe_and_mhc: layer {layer} out of range"
            )));
        }
        if res_hc.len() != s * d {
            return Err(Error::Invalid(format!(
                "forward_moe_and_mhc: res_hc len {} != S*D ({})",
                res_hc.len(),
                s * d
            )));
        }

        if self.layers[layer].ffn_mhc.is_none() {
            let stream0 = res_hc[..d].to_vec();
            let moe_out = self.forward_moe_layer(layer, &stream0)?;
            for i in 0..d {
                res_hc[i] += moe_out[i];
            }
            let mut id_pre = vec![0.0f32; s];
            id_pre[0] = 1.0;
            return Ok(id_pre);
        }

        self.stream
            .memcpy_htod(res_hc, &mut self.work.res_in)
            .map_err(failure)?;

        let ffn_h_pre = {
            let ffn_mhc = self.layers[layer].ffn_mhc.as_ref().unwrap();
            let ffn_h_pre = Self::launch_mhc_mixes(
                &self.stream,
                &self.functions,
                &self.config,
                ffn_mhc,
                &mut self.work,
            )?;

            let s_i = s as i32;
            let d_i = d as i32;
            let pre_buf = if let Some(ov) = pre_override {
                self.stream
                    .memcpy_htod(ov, &mut self.work.h_pre_override)
                    .map_err(failure)?;
                &self.work.h_pre_override
            } else {
                &self.work.h_pre
            };
            let cfg_pre = LaunchConfig {
                grid_dim: ((d as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_pre = self
                .stream
                .launch_builder(&self.functions["ds41_mhc_pre_mix_f32"]);
            args_pre
                .arg(&self.work.res_in)
                .arg(pre_buf)
                .arg(&mut self.work.mixed)
                .arg(&d_i)
                .arg(&s_i);
            unsafe { args_pre.launch(cfg_pre) }.map_err(failure)?;
            ffn_h_pre
        };

        let mut mixed_host = vec![0.0f32; d];
        self.stream
            .memcpy_dtoh(&self.work.mixed, &mut mixed_host)
            .map_err(failure)?;

        let moe_out = self.forward_moe_layer(layer, &mixed_host)?;

        self.stream
            .memcpy_htod(&moe_out, &mut self.work.attn_out)
            .map_err(failure)?;

        let d_i = d as i32;
        let s_i = s as i32;
        let cfg_post = LaunchConfig {
            grid_dim: ((d as u32).div_ceil(256), s as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args_post = self
            .stream
            .launch_builder(&self.functions["ds41_mhc_post_mix_f32"]);
        args_post
            .arg(&self.work.res_in)
            .arg(&self.work.attn_out)
            .arg(&self.work.h_res)
            .arg(&self.work.h_post)
            .arg(&mut self.work.res_out)
            .arg(&d_i)
            .arg(&s_i);
        unsafe { args_post.launch(cfg_post) }.map_err(failure)?;

        self.stream
            .memcpy_dtoh(&self.work.res_out, res_hc)
            .map_err(failure)?;

        Ok(ffn_h_pre)
    }

    /// DeepSeek-V3/V4 group-limited sigmoid top-k routing.
    ///
    /// Selects `expert_group_used_count` groups out of `expert_group_count` using the sum of the
    /// top-2 biased scores per group, then picks the top `expert_used_count` experts within those
    /// groups and returns `(expert_id, normalized_scaled_weight)` pairs.
    pub(crate) fn route_experts_cpu(
        config: &DeepSeek41Config,
        scores: &[f32],
        biased_scores: &[f32],
    ) -> Vec<(usize, f32)> {
        let n_exp = scores.len();
        let top_k = config.expert_used_count.min(n_exp);
        if top_k == 0 {
            return Vec::new();
        }
        let n_groups = config.expert_group_count.max(1);
        let topk_groups = config.expert_group_used_count.clamp(1, n_groups);

        let allowed_mask: Vec<bool> = if n_groups > 1 && topk_groups < n_groups && n_exp % n_groups == 0 {
            let group_size = n_exp / n_groups;
            let mut group_scores: Vec<(usize, f32)> = (0..n_groups)
                .map(|g| {
                    let base = g * group_size;
                    let mut top1 = f32::NEG_INFINITY;
                    let mut top2 = f32::NEG_INFINITY;
                    for i in base..base + group_size {
                        let v = biased_scores[i];
                        if v >= top1 {
                            top2 = top1;
                            top1 = v;
                        } else if v > top2 {
                            top2 = v;
                        }
                    }
                    let gs = if group_size >= 2 { top1 + top2 } else { top1 };
                    (g, gs)
                })
                .collect();
            group_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut mask = vec![false; n_exp];
            for &(g, _) in group_scores.iter().take(topk_groups) {
                let base = g * group_size;
                for item in &mut mask[base..base + group_size] {
                    *item = true;
                }
            }
            mask
        } else {
            vec![true; n_exp]
        };

        let mut candidates: Vec<(usize, f32)> = (0..n_exp)
            .filter(|&e| allowed_mask[e])
            .map(|e| (e, biased_scores[e]))
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut selected: Vec<(usize, f32)> = candidates
            .into_iter()
            .take(top_k)
            .map(|(e, _)| (e, scores[e]))
            .collect();

        if config.expert_weights_norm {
            let sum: f32 = selected.iter().map(|&(_, w)| w).sum();
            let inv = 1.0 / (sum + 1e-20);
            for (_, w) in &mut selected {
                *w *= inv;
            }
        }
        let scale = config.expert_weights_scale;
        if (scale - 1.0).abs() > f32::EPSILON {
            for (_, w) in &mut selected {
                *w *= scale;
            }
        }
        selected
    }

    fn launch_quant_matvec(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        w: &CudaSlice<u8>,
        kind: i32,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        width: usize,
        rows: usize,
        ids: &CudaSlice<i32>,
    ) -> Result<()> {
        let w_i = width as i32;
        let r_i = rows as i32;
        let zero = 0i32;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(func);
        args.arg(w)
            .arg(&kind)
            .arg(x)
            .arg(y)
            .arg(&w_i)
            .arg(&r_i)
            .arg(ids)
            .arg(&zero)
            .arg(&zero);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn launch_clamped_swiglu(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        gate: &mut CudaSlice<f32>,
        up: &CudaSlice<f32>,
        count: usize,
        clamp_val: f32,
    ) -> Result<()> {
        let c_i = count as i32;
        let cfg = LaunchConfig {
            grid_dim: ((count as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(func);
        args.arg(gate).arg(up).arg(&c_i).arg(&clamp_val);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn launch_axpy(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        let c_i = count as i32;
        let cfg = LaunchConfig {
            grid_dim: ((count as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(func);
        args.arg(dst).arg(src).arg(&scale).arg(&c_i);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    /// Attaches a 3-tier offloaded (`VRAM LRU -> Host RAM -> Disk`) MoE layer backed by
    /// [`MoeExpertCache`] (`src/cuda/moe_cache.rs`) from host `f32` router/shared-expert weights.
    pub fn attach_moe_layer(&mut self, layer: usize, host: DeepSeek41MoeLayerHost) -> Result<()> {
        let d = self.config.embedding_length;
        let sh_inter = self.config.expert_shared_feed_forward_length;
        let n_exp = self.config.expert_count;
        let ffn_norm = self.stream.clone_htod(&host.ffn_norm).map_err(failure)?;
        let w_router = device_tensor_from_f32(&self.stream, &host.w_router, n_exp, d)?;
        let shared_gate = device_tensor_from_f32(&self.stream, &host.shared_gate, sh_inter, d)?;
        let shared_up = device_tensor_from_f32(&self.stream, &host.shared_up, sh_inter, d)?;
        let shared_down = device_tensor_from_f32(&self.stream, &host.shared_down, d, sh_inter)?;
        self.attach_moe_layer_device(
            layer,
            DeepSeek41MoeLayerDevice {
                ffn_norm,
                w_router,
                exp_probs_b: host.exp_probs_b,
                shared_gate,
                shared_up,
                shared_down,
                gate_kind: host.gate_kind,
                up_kind: host.up_kind,
                down_kind: host.down_kind,
                experts: host.experts,
                static_hot_ids: host.static_hot_ids,
                dynamic_vram_slots: host.dynamic_vram_slots,
                ram_expert_cap: 0,
            },
        )
    }

    fn attach_moe_layer_device(
        &mut self,
        layer: usize,
        dev: DeepSeek41MoeLayerDevice,
    ) -> Result<()> {
        if layer >= self.moe_layers.len() {
            return Err(Error::Invalid(format!(
                "attach_moe_layer: layer {layer} out of range (block_count={})",
                self.moe_layers.len()
            )));
        }
        let n_exp = dev.experts.len();
        if n_exp != self.config.expert_count || n_exp == 0 {
            return Err(Error::Invalid(format!(
                "attach_moe_layer: expected {} experts, got {n_exp}",
                self.config.expert_count
            )));
        }
        let (gate_len, up_len, down_len) = dev.experts[0].lengths();
        let alloc_slot = |stream: &Arc<CudaStream>| -> Result<DevExpertSlot> {
            Ok(DevExpertSlot {
                gate: stream.alloc_zeros::<u8>(gate_len.max(1)).map_err(failure)?,
                up: stream.alloc_zeros::<u8>(up_len.max(1)).map_err(failure)?,
                down: stream.alloc_zeros::<u8>(down_len.max(1)).map_err(failure)?,
            })
        };

        let mut staging_gate = vec![0u8; gate_len];
        let mut staging_up = vec![0u8; up_len];
        let mut staging_down = vec![0u8; down_len];

        let cache = MoeExpertCache::new(n_exp, &dev.static_hot_ids, dev.dynamic_vram_slots);
        let mut static_vram = HashMap::with_capacity(cache.static_hot_ids().len());
        for &eid in cache.static_hot_ids() {
            let idx = eid as usize;
            dev.experts[idx].read_into(&mut staging_gate, &mut staging_up, &mut staging_down)?;
            let mut slot = alloc_slot(&self.stream)?;
            self.stream
                .memcpy_htod(&staging_gate, &mut slot.gate)
                .map_err(failure)?;
            self.stream
                .memcpy_htod(&staging_up, &mut slot.up)
                .map_err(failure)?;
            self.stream
                .memcpy_htod(&staging_down, &mut slot.down)
                .map_err(failure)?;
            static_vram.insert(idx, slot);
        }

        let mut dynamic_vram = Vec::with_capacity(dev.dynamic_vram_slots);
        for _ in 0..dev.dynamic_vram_slots {
            dynamic_vram.push(alloc_slot(&self.stream)?);
        }
        let scratch_vram = alloc_slot(&self.stream)?;

        let ram_experts_loaded = dev.experts.iter().filter(|s| s.is_ram()).count();
        self.moe_layers[layer] = Some(DevOffloadedMoeLayer {
            ffn_norm: dev.ffn_norm,
            w_router: dev.w_router,
            exp_probs_b: dev.exp_probs_b,
            shared_gate: dev.shared_gate,
            shared_up: dev.shared_up,
            shared_down: dev.shared_down,
            gate_kind: dev.gate_kind as i32,
            up_kind: dev.up_kind as i32,
            down_kind: dev.down_kind as i32,
            cache,
            static_vram,
            dynamic_vram,
            scratch_vram,
            staging_gate,
            staging_up,
            staging_down,
            sources: dev.experts,
            ram_expert_cap: dev.ram_expert_cap,
            ram_experts_loaded,
            stats: DeepSeek41MoeStats::default(),
        });
        Ok(())
    }

    /// Executes one 3-tier offloaded (`VRAM LRU -> Host RAM -> Disk`) MoE + shared-expert FFN
    /// forward pass for `layer` on input residual `x_in` (`[D]`), returning `[D]` output.
    pub fn forward_moe_layer(&mut self, layer: usize, x_in: &[f32]) -> Result<Vec<f32>> {
        let d = self.config.embedding_length;
        let inter = self.config.expert_feed_forward_length;
        let sh_inter = self.config.expert_shared_feed_forward_length;
        let n_exp = self.config.expert_count;
        let rms_eps = self.config.layer_norm_rms_epsilon;
        if x_in.len() != d {
            return Err(Error::Invalid(format!(
                "forward_moe_layer: x_in len {} != D ({d})",
                x_in.len()
            )));
        }
        if layer >= self.moe_layers.len() || self.moe_layers[layer].is_none() {
            return Err(Error::Invalid(format!(
                "forward_moe_layer: layer {layer} has no attached MoE runtime"
            )));
        }

        self.stream
            .memcpy_htod(x_in, &mut self.work.moe_in)
            .map_err(failure)?;
        self.stream
            .memset_zeros(&mut self.work.moe_acc)
            .map_err(failure)?;

        let f_rms = &self.functions["ds41_rms_norm_f32"];
        let f_qmv = &self.functions["matvec"];
        let f_swiglu = &self.functions["ds41_clamped_swiglu_f32"];
        let f_axpy = &self.functions["ds41_axpy_f32"];

        let moe = self.moe_layers[layer].as_mut().unwrap();

        // 1. Pre-FFN pure-f32 RMSNorm + Router logits (supports quantized or F32 router)
        Self::launch_rms_norm(
            &self.stream,
            f_rms,
            &self.work.moe_in,
            &moe.ffn_norm,
            &mut self.work.moe_x_norm,
            d,
            rms_eps,
        )?;
        Self::launch_device_matvec(
            &self.stream,
            f_qmv,
            &moe.w_router,
            &self.work.moe_x_norm,
            &mut self.work.moe_router_logits,
            n_exp,
            d,
            &self.work.moe_ids,
        )?;

        let mut logits_host = vec![0.0f32; n_exp];
        self.stream
            .memcpy_dtoh(&self.work.moe_router_logits, &mut logits_host)
            .map_err(failure)?;

        let scores: Vec<f32> = if self.config.expert_gating_func == 4 {
            // LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: sqrt(log(1 + exp(v)))
            logits_host
                .iter()
                .map(|&v| {
                    let sp = if v > 20.0 {
                        v
                    } else if v < -20.0 {
                        v.exp()
                    } else {
                        v.exp().ln_1p()
                    };
                    sp.max(0.0).sqrt()
                })
                .collect()
        } else {
            logits_host.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
        };
        let biased: Vec<f32> = if let Some(b) = &moe.exp_probs_b {
            scores.iter().zip(b.iter()).map(|(&s, &bi)| s + bi).collect()
        } else {
            scores.clone()
        };
        let selected = Self::route_experts_cpu(&self.config, &scores, &biased);

        // 2. Execute each selected expert across Tier 0 (VRAM) -> Tier 1 (Host RAM) -> Tier 2 (Disk)
        let mut batch_counts: Vec<(u16, u16)> = Vec::with_capacity(selected.len());
        let gate_kind = moe.gate_kind;
        let up_kind = moe.up_kind;
        let down_kind = moe.down_kind;
        for &(eid, weight) in &selected {
            batch_counts.push((eid as u16, 1));

            if moe.cache.is_static_pinned(eid as u16) {
                moe.stats.vram_hits += 1;
                let slot = &moe.static_vram[&eid];
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &slot.gate, gate_kind, &self.work.moe_x_norm,
                    &mut self.work.moe_gate, d, inter, &self.work.moe_ids,
                )?;
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &slot.up, up_kind, &self.work.moe_x_norm,
                    &mut self.work.moe_up, d, inter, &self.work.moe_ids,
                )?;
                Self::launch_clamped_swiglu(
                    &self.stream, f_swiglu, &mut self.work.moe_gate, &self.work.moe_up,
                    inter, self.config.swiglu_clamp_exp,
                )?;
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &slot.down, down_kind, &self.work.moe_gate,
                    &mut self.work.moe_down, inter, d, &self.work.moe_ids,
                )?;
            } else if let Some(dyn_slot) = moe.cache.dynamic_slot_of(eid as u16) {
                moe.stats.vram_hits += 1;
                let slot = &moe.dynamic_vram[dyn_slot];
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &slot.gate, gate_kind, &self.work.moe_x_norm,
                    &mut self.work.moe_gate, d, inter, &self.work.moe_ids,
                )?;
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &slot.up, up_kind, &self.work.moe_x_norm,
                    &mut self.work.moe_up, d, inter, &self.work.moe_ids,
                )?;
                Self::launch_clamped_swiglu(
                    &self.stream, f_swiglu, &mut self.work.moe_gate, &self.work.moe_up,
                    inter, self.config.swiglu_clamp_exp,
                )?;
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &slot.down, down_kind, &self.work.moe_gate,
                    &mut self.work.moe_down, inter, d, &self.work.moe_ids,
                )?;
            } else {
                // Tier 1 (Host RAM) or Tier 2 (Disk pread) -> reusable single-expert VRAM scratch
                let was_ram = moe.sources[eid].is_ram();
                if was_ram {
                    moe.stats.ram_hits += 1;
                } else {
                    moe.stats.disk_hits += 1;
                }
                moe.sources[eid].read_into(
                    &mut moe.staging_gate,
                    &mut moe.staging_up,
                    &mut moe.staging_down,
                )?;
                if !was_ram && moe.ram_experts_loaded < moe.ram_expert_cap {
                    moe.sources[eid] = DeepSeek41ExpertSource::Ram {
                        gate: moe.staging_gate.clone(),
                        up: moe.staging_up.clone(),
                        down: moe.staging_down.clone(),
                    };
                    moe.ram_experts_loaded += 1;
                }
                self.stream
                    .memcpy_htod(&moe.staging_gate, &mut moe.scratch_vram.gate)
                    .map_err(failure)?;
                self.stream
                    .memcpy_htod(&moe.staging_up, &mut moe.scratch_vram.up)
                    .map_err(failure)?;
                self.stream
                    .memcpy_htod(&moe.staging_down, &mut moe.scratch_vram.down)
                    .map_err(failure)?;

                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &moe.scratch_vram.gate, gate_kind, &self.work.moe_x_norm,
                    &mut self.work.moe_gate, d, inter, &self.work.moe_ids,
                )?;
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &moe.scratch_vram.up, up_kind, &self.work.moe_x_norm,
                    &mut self.work.moe_up, d, inter, &self.work.moe_ids,
                )?;
                Self::launch_clamped_swiglu(
                    &self.stream, f_swiglu, &mut self.work.moe_gate, &self.work.moe_up,
                    inter, self.config.swiglu_clamp_exp,
                )?;
                Self::launch_quant_matvec(
                    &self.stream, f_qmv, &moe.scratch_vram.down, down_kind, &self.work.moe_gate,
                    &mut self.work.moe_down, inter, d, &self.work.moe_ids,
                )?;
            }

            Self::launch_axpy(
                &self.stream,
                f_axpy,
                &mut self.work.moe_acc,
                &self.work.moe_down,
                weight,
                d,
            )?;
        }

        // 3. Update TinyLFU MoeExpertCache and promote admitted cold experts into dynamic VRAM LRU
        let promotions = moe.cache.record_and_plan_promotions(&batch_counts);
        for op in promotions {
            let eid = op.expert_id as usize;
            moe.sources[eid].read_into(
                &mut moe.staging_gate,
                &mut moe.staging_up,
                &mut moe.staging_down,
            )?;
            let slot = &mut moe.dynamic_vram[op.dynamic_slot];
            self.stream
                .memcpy_htod(&moe.staging_gate, &mut slot.gate)
                .map_err(failure)?;
            self.stream
                .memcpy_htod(&moe.staging_up, &mut slot.up)
                .map_err(failure)?;
            self.stream
                .memcpy_htod(&moe.staging_down, &mut slot.down)
                .map_err(failure)?;
            moe.stats.promotions += 1;
            if op.evicted_expert_id.is_some() {
                moe.stats.evictions += 1;
            }
        }

        // 4. Shared expert (always VRAM-resident, natively quantized or F32)
        if self.config.expert_shared_count > 0 && sh_inter > 0 {
            Self::launch_device_matvec(
                &self.stream,
                f_qmv,
                &moe.shared_gate,
                &self.work.moe_x_norm,
                &mut self.work.moe_gate,
                sh_inter,
                d,
                &self.work.moe_ids,
            )?;
            Self::launch_device_matvec(
                &self.stream,
                f_qmv,
                &moe.shared_up,
                &self.work.moe_x_norm,
                &mut self.work.moe_up,
                sh_inter,
                d,
                &self.work.moe_ids,
            )?;
            Self::launch_clamped_swiglu(
                &self.stream,
                f_swiglu,
                &mut self.work.moe_gate,
                &self.work.moe_up,
                sh_inter,
                self.config.swiglu_clamp_shexp,
            )?;
            Self::launch_device_matvec(
                &self.stream,
                f_qmv,
                &moe.shared_down,
                &self.work.moe_gate,
                &mut self.work.moe_down,
                d,
                sh_inter,
                &self.work.moe_ids,
            )?;
            Self::launch_axpy(
                &self.stream,
                f_axpy,
                &mut self.work.moe_acc,
                &self.work.moe_down,
                1.0,
                d,
            )?;
        }

        let mut out = vec![0.0f32; d];
        self.stream
            .memcpy_dtoh(&self.work.moe_acc, &mut out)
            .map_err(failure)?;
        Ok(out)
    }

    /// Returns 3-tier offloading telemetry (`VRAM`, `RAM`, `Disk` hits & LRU promotions) for `layer`.
    pub fn moe_stats(&self, layer: usize) -> Option<DeepSeek41MoeStats> {
        self.moe_layers.get(layer)?.as_ref().map(|m| m.stats)
    }
}

// =============================================================================
// Full `Backend` Adapter for `general.architecture == "deepseek41"` GGUF models
// =============================================================================

fn read_small_tensor_f32(tensor: &Tensor) -> Result<Vec<f32>> {
    match &tensor.storage {
        Storage::F32(_) | Storage::Packed { .. } => tensor.to_f32_vec(),
        Storage::DeferredPacked {
            file,
            kind,
            offset,
            length,
            ..
        } => {
            let mut raw = vec![0u8; *length];
            let f = file
                .lock()
                .map_err(|_| failure("poisoned GGUF stream file lock"))?;
            f.read_exact_at(&mut raw, *offset)?;
            drop(f);
            let tmp = Tensor {
                dims: tensor.dims.clone(),
                storage: Storage::Packed {
                    kind: *kind,
                    bytes: raw,
                },
                accelerated: false,
                int8_kernels: false,
                block_elements: 0,
            };
            tmp.to_f32_vec()
        }
    }
}

fn clone_deferred_file(tensor: &Tensor) -> Result<(Arc<File>, u32, u64, usize)> {
    match &tensor.storage {
        Storage::DeferredPacked {
            file,
            kind,
            offset,
            length,
            ..
        } => {
            let cloned = file
                .lock()
                .map_err(|_| failure("poisoned GGUF stream file lock"))?
                .try_clone()?;
            Ok((Arc::new(cloned), *kind, *offset, *length))
        }
        _ => Err(invalid(
            "deepseek41: expected Storage::DeferredPacked for offloaded MoE expert tensor",
        )),
    }
}

fn env_mb_or(var: &str, default_bytes: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(default_bytes)
}

/// Native CUDA `Backend` implementation for `general.architecture == "deepseek41"` with
/// 3-tier offloaded 384-expert MoE (`VRAM LRU -> Host RAM -> Disk`) and streaming `IQ4_NL` Engram.
pub(in crate::cuda) struct DeepSeek41Cuda {
    device: DeepSeek41Device,
    embedding: DeviceTensor,
    output_norm: CudaSlice<f32>,
    output: Option<DeviceTensor>,
    logits_d: CudaSlice<f32>,
    x_final_d: CudaSlice<f32>,
    x_norm_d: CudaSlice<f32>,
    token_history: Vec<u32>,
    logits: Vec<f32>,
    state: State,
    info: ModelInfo,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    tier_plan: DeepSeek41TierPlan,
}

/// Opens a multi-shard `deepseek41` GGUF model on CUDA with automatic 3-tier offloading
/// (`VRAM LRU -> Host RAM -> Disk`) and zero full-table RAM loading of `per_layer_token_embd.weight`.
pub(in crate::cuda) fn open(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn Backend>> {
    config.validate()?;
    nvrtc::ensure_libraries().map_err(failure)?;

    // Strictly deferred open: keeps 110.6 GB Engram table and 114 GB MoE tensors on disk.
    let mut gguf = Gguf::open_deferred(path)?;
    let ds41 = DeepSeek41Config::from_metadata(&gguf.metadata)?;
    let tokenizer = Tokenizer::from_metadata(&gguf.metadata);

    let mut eog = Vec::new();
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(crate::gguf::Value::Integer(id)) = gguf.metadata.get(key) {
            let tok = *id as i32;
            if !eog.contains(&tok) {
                eog.push(tok);
            }
        }
    }

    // Initialize requested CUDA device and stream (honoring `options.device` and `options.kernel_cache_dir`).
    let cuda = CudaContext::new(options.device).map_err(failure)?;
    let stream = cuda.default_stream();
    let mut staging = Vec::new();

    // Auto-cap context length on <= 32 GiB GPUs so running without `--context` never OOMs on the
    // model's 1M trained `context_length`.
    let (_free_vram_init, total_vram_bytes) =
        cudarc::driver::result::mem_get_info().map_err(failure)?;
    let mut max_seq_len = (config.context_tokens as usize).min(ds41.context_length);
    if max_seq_len > 16384 && total_vram_bytes <= 33 * 1024 * 1024 * 1024 {
        max_seq_len = 4096;
    }

    let mut weight_bytes_total = 0u64;
    let mut tensor_types: Vec<String> = Vec::new();
    for t in gguf.tensors.values() {
        let (len, kind_id) = match &t.storage {
            Storage::F32(v) => ((v.len() * 4) as u64, 0u32),
            Storage::Packed { kind, bytes } => (bytes.len() as u64, *kind),
            Storage::DeferredPacked { kind, length, .. } => (*length as u64, *kind),
        };
        weight_bytes_total = weight_bytes_total.saturating_add(len);
        let kind_name = crate::gguf::layout(kind_id)
            .map(|(_, _, n)| n.to_owned())
            .unwrap_or_else(|_| format!("type_{kind_id}"));
        if !tensor_types.contains(&kind_name) {
            tensor_types.push(kind_name);
        }
    }

    // Stream `per_layer_token_embd.weight` via `EngramBackingStore` (default 4 GiB L1 budget).
    let engram_l1_bytes = env_mb_or("PALITO_DS41_ENGRAM_L1_MB", DEFAULT_L1_BUDGET_BYTES);
    let engram = if let Some(ple_tensor) = gguf.tensors.remove("per_layer_token_embd.weight") {
        Some(DeepSeek41EngramRuntime::from_deferred_tensor(
            &ds41,
            &ple_tensor,
            engram_l1_bytes,
        )?)
    } else {
        None
    };

    // Build attention + mHC layers from GGUF tensors keeping 2D dense projections natively quantized
    // (`DeviceTensor`) in VRAM without ever allocating F32 zero fallback matrices.
    let d = ds41.embedding_length;
    let s = ds41.hyper_connection_count;
    let h = ds41.head_count;
    let rq = ds41.q_lora_rank;
    let rkv = ds41.kv_lora_rank;
    let dr = ds41.rope_dimension_count;
    let dv = ds41.value_length;
    let id = ds41.indexer_key_length;

    let take_f32_or_default = |tensors: &mut HashMap<String, Tensor>,
                               names: &[String],
                               default_len: usize,
                               default_val: f32|
     -> Result<Vec<f32>> {
        for name in names {
            if let Some(t) = tensors.remove(name) {
                return read_small_tensor_f32(&t);
            }
        }
        Ok(vec![default_val; default_len])
    };
    let upload_f32 = |v: &[f32]| -> Result<CudaSlice<f32>> {
        stream.clone_htod(v).map_err(failure)
    };
    let alloc_f32 = |n: usize| -> Result<CudaSlice<f32>> {
        stream.alloc_zeros::<f32>(n.max(1)).map_err(failure)
    };
    let alloc_i32 = |n: usize| -> Result<CudaSlice<i32>> {
        stream.alloc_zeros::<i32>(n.max(1)).map_err(failure)
    };

    let mut attn_layers = Vec::with_capacity(ds41.block_count);
    let mut last_kv_owner: Option<usize> = None;
    let mut last_idx_owner: Option<usize> = None;
    let mut last_idx_k_owner: Option<usize> = None;
    for l in 0..ds41.block_count {
        // Hyper-Connections (real GGUF `hc_attn_fn/base/scale` or synthetic `mhc_attn_phi_*`)
        let mhc = if let Some(w_fn) = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.hc_attn_fn.weight")],
            &stream,
            &mut staging,
        )? {
            let base = take_f32_or_default(
                &mut gguf.tensors,
                &[format!("blk.{l}.hc_attn_base.weight")],
                2 * s + s * s,
                0.0,
            )?;
            let scale = take_f32_or_default(
                &mut gguf.tensors,
                &[format!("blk.{l}.hc_attn_scale.weight")],
                3,
                1.0,
            )?;
            if base.len() < 2 * s + s * s || scale.len() < 3 {
                return Err(invalid(format!(
                    "deepseek41 layer {l}: invalid hc_attn_base ({}) or hc_attn_scale ({})",
                    base.len(),
                    scale.len()
                )));
            }
            let norm = if let Some(nt) = gguf.tensors.remove(&format!("blk.{l}.mhc_attn_norm.weight")) {
                Some(upload_f32(&read_small_tensor_f32(&nt)?)?)
            } else {
                None
            };
            DevMhc {
                norm,
                phi: DevMhcPhi::Combined(w_fn),
                b_pre: upload_f32(&base[0..s])?,
                b_post: upload_f32(&base[s..2 * s])?,
                b_res: upload_f32(&base[2 * s..2 * s + s * s])?,
                alpha_pre: scale[0],
                alpha_post: scale[1],
                alpha_res: scale[2],
            }
        } else {
            let norm = if let Some(nt) = gguf.tensors.remove(&format!("blk.{l}.mhc_attn_norm.weight")) {
                Some(upload_f32(&read_small_tensor_f32(&nt)?)?)
            } else {
                None
            };
            DevMhc {
                norm,
                phi: DevMhcPhi::Split {
                    pre: upload_required_device_tensor(
                        &mut gguf.tensors,
                        &[format!("blk.{l}.mhc_attn_phi_pre.weight")],
                        &stream,
                        &mut staging,
                    )?,
                    post: upload_required_device_tensor(
                        &mut gguf.tensors,
                        &[format!("blk.{l}.mhc_attn_phi_post.weight")],
                        &stream,
                        &mut staging,
                    )?,
                    res: upload_required_device_tensor(
                        &mut gguf.tensors,
                        &[format!("blk.{l}.mhc_attn_phi_res.weight")],
                        &stream,
                        &mut staging,
                    )?,
                },
                b_pre: upload_f32(&take_f32_or_default(
                    &mut gguf.tensors,
                    &[format!("blk.{l}.mhc_attn_b_pre.bias")],
                    s,
                    0.0,
                )?)?,
                b_post: upload_f32(&take_f32_or_default(
                    &mut gguf.tensors,
                    &[format!("blk.{l}.mhc_attn_b_post.bias")],
                    s,
                    0.0,
                )?)?,
                b_res: upload_f32(&take_f32_or_default(
                    &mut gguf.tensors,
                    &[format!("blk.{l}.mhc_attn_b_res.bias")],
                    s * s,
                    0.0,
                )?)?,
                alpha_pre: 1.0,
                alpha_post: 1.0,
                alpha_res: 1.0,
            }
        };

        let ffn_mhc = if let Some(w_fn) = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.hc_ffn_fn.weight")],
            &stream,
            &mut staging,
        )? {
            let base = take_f32_or_default(
                &mut gguf.tensors,
                &[format!("blk.{l}.hc_ffn_base.weight")],
                2 * s + s * s,
                0.0,
            )?;
            let scale = take_f32_or_default(
                &mut gguf.tensors,
                &[format!("blk.{l}.hc_ffn_scale.weight")],
                3,
                1.0,
            )?;
            if base.len() < 2 * s + s * s || scale.len() < 3 {
                return Err(invalid(format!(
                    "deepseek41 layer {l}: invalid hc_ffn_base ({}) or hc_ffn_scale ({})",
                    base.len(),
                    scale.len()
                )));
            }
            let norm = if let Some(nt) = gguf.tensors.remove(&format!("blk.{l}.mhc_ffn_norm.weight")) {
                Some(upload_f32(&read_small_tensor_f32(&nt)?)?)
            } else {
                None
            };
            Some(DevMhc {
                norm,
                phi: DevMhcPhi::Combined(w_fn),
                b_pre: upload_f32(&base[0..s])?,
                b_post: upload_f32(&base[s..2 * s])?,
                b_res: upload_f32(&base[2 * s..2 * s + s * s])?,
                alpha_pre: scale[0],
                alpha_post: scale[1],
                alpha_res: scale[2],
            })
        } else {
            None
        };

        let engram_layer = if let Some(kv) = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.engram_kv.weight")],
            &stream,
            &mut staging,
        )? {
            let gate_t = gguf
                .tensors
                .remove(&format!("blk.{l}.engram_gate.weight"))
                .ok_or_else(|| invalid(format!("deepseek41 layer {l}: missing engram_gate.weight")))?;
            let gate = upload_f32(&read_small_tensor_f32(&gate_t)?)?;
            if kv.rows as usize != (s + 1) * d || gate.len() != s * d {
                return Err(invalid(format!(
                    "deepseek41 layer {l}: invalid engram_kv rows {} (expected {}) or engram_gate len {} (expected {})",
                    kv.rows,
                    (s + 1) * d,
                    gate.len(),
                    s * d
                )));
            }
            Some(DevEngramLayer { kv, gate })
        } else {
            None
        };

        let attn_norm = upload_f32(&take_f32_or_default(
            &mut gguf.tensors,
            &[format!("blk.{l}.attn_norm.weight")],
            d,
            1.0,
        )?)?;
        let w_q_a = upload_required_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.attn_q_a.weight")],
            &stream,
            &mut staging,
        )?;
        let q_a_norm = upload_f32(&take_f32_or_default(
            &mut gguf.tensors,
            &[format!("blk.{l}.attn_q_a_norm.weight")],
            rq,
            1.0,
        )?)?;
        let w_q_abs = upload_required_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.attn_q_b.weight")],
            &stream,
            &mut staging,
        )?;
        let w_q_rope = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.attn_q_rope.weight")],
            &stream,
            &mut staging,
        )?;

        // KV latent projection (`blk.{l}.attn_kv.weight` in real GGUF or `attn_kv_a_mqa.weight`)
        let w_kv_a = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[
                format!("blk.{l}.attn_kv.weight"),
                format!("blk.{l}.attn_kv_a_mqa.weight"),
            ],
            &stream,
            &mut staging,
        )?;
        let (kv_src, kv_a_norm, latent_cache) = if w_kv_a.is_some() {
            let lat_stride = if w_q_rope.is_some() { rkv + dr } else { rkv };
            last_kv_owner = Some(l);
            (
                None,
                Some(upload_f32(&take_f32_or_default(
                    &mut gguf.tensors,
                    &[format!("blk.{l}.attn_kv_a_norm.weight")],
                    rkv,
                    1.0,
                )?)?),
                Some(alloc_f32(max_seq_len * lat_stride)?),
            )
        } else {
            let src = ds41
                .kv_source_layers
                .iter()
                .copied()
                .filter(|&src| src < l)
                .next_back()
                .or(last_kv_owner)
                .ok_or_else(|| invalid(format!("deepseek41 layer {l}: missing attn_kv and no prior kv_source_layer")))?;
            (Some(src), None, None)
        };

        let w_uv = if let Some(uv_t) = gguf.tensors.remove(&format!("blk.{l}.attn_v_b.weight")) {
            Some(upload_f32(&read_small_tensor_f32(&uv_t)?)?)
        } else {
            None
        };

        // Output projection: grouped low-rank (`attn_output_a` + `attn_output_b`) or direct (`attn_output`)
        let w_o = if let Some(out_a) = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.attn_output_a.weight")],
            &stream,
            &mut staging,
        )? {
            let out_b = upload_required_device_tensor(
                &mut gguf.tensors,
                &[format!("blk.{l}.attn_output_b.weight")],
                &stream,
                &mut staging,
            )?;
            let out_a_width = out_a.width as usize;
            let out_a_rows = out_a.rows as usize;
            if out_a_width == 0 || (h * dv) % out_a_width != 0 {
                return Err(invalid(format!(
                    "deepseek41 layer {l}: attn_output_a width {out_a_width} does not divide h*dv ({})",
                    h * dv
                )));
            }
            let group_count = (h * dv) / out_a_width;
            if group_count == 0 || out_a_rows % group_count != 0 {
                return Err(invalid(format!(
                    "deepseek41 layer {l}: attn_output_a rows {out_a_rows} not divisible by group_count {group_count}"
                )));
            }
            let lora_rank = out_a_rows / group_count;
            if out_b.width as usize != group_count * lora_rank || out_b.rows as usize != d {
                return Err(invalid(format!(
                    "deepseek41 layer {l}: attn_output_b dims ({}, {}) incompatible with ({}, {d})",
                    out_b.width,
                    out_b.rows,
                    group_count * lora_rank
                )));
            }
            DevAttnOutput::GroupedLowRank {
                out_a,
                out_b,
                group_count,
                lora_rank,
            }
        } else {
            DevAttnOutput::Direct(upload_required_device_tensor(
                &mut gguf.tensors,
                &[format!("blk.{l}.attn_output.weight")],
                &stream,
                &mut staging,
            )?)
        };

        let attn_sinks = if let Some(st) = gguf.tensors.remove(&format!("blk.{l}.attn_sinks.weight")) {
            Some(upload_f32(&read_small_tensor_f32(&st)?)?)
        } else {
            None
        };

        // Sparse Indexer (real GGUF `indexer.*` or synthetic `attn_idx_*`)
        let idx_w_q = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[
                format!("blk.{l}.indexer.attn_q_b.weight"),
                format!("blk.{l}.attn_idx_q.weight"),
            ],
            &stream,
            &mut staging,
        )?;
        let idx_w_weights = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[
                format!("blk.{l}.indexer.proj.weight"),
                format!("blk.{l}.attn_idx_w.weight"),
            ],
            &stream,
            &mut staging,
        )?;
        let idx_w_k = upload_optional_device_tensor(
            &mut gguf.tensors,
            &[
                format!("blk.{l}.indexer.attn_k.weight"),
                format!("blk.{l}.attn_idx_k.weight"),
            ],
            &stream,
            &mut staging,
        )?;
        let (idx_src, idx_k_src, idx_k_norm, idx_k_cache, sel_indices, sel_count_d) =
            if idx_w_q.is_some() && idx_w_weights.is_some() {
                let (k_src, k_norm, k_cache) = if idx_w_k.is_some() {
                    last_idx_k_owner = Some(l);
                    (
                        None,
                        Some(upload_f32(&take_f32_or_default(
                            &mut gguf.tensors,
                            &[
                                format!("blk.{l}.indexer.k_norm.weight"),
                                format!("blk.{l}.attn_idx_k_norm.weight"),
                            ],
                            id,
                            1.0,
                        )?)?),
                        Some(alloc_f32(max_seq_len * id)?),
                    )
                } else {
                    (last_idx_k_owner, None, None)
                };
                last_idx_owner = Some(l);
                (
                    None,
                    k_src,
                    k_norm,
                    k_cache,
                    Some(alloc_i32(max_seq_len)?),
                    Some(alloc_i32(1)?),
                )
            } else {
                let src = ds41
                    .indexer_source_layers
                    .iter()
                    .copied()
                    .filter(|&src| src < l)
                    .next_back()
                    .or(last_idx_owner);
                (src, None, None, None, None, None)
            };

        attn_layers.push(DevAttnLayer {
            kv_source_layer: kv_src,
            indexer_source_layer: idx_src,
            indexer_k_source_layer: idx_k_src,
            mhc,
            ffn_mhc,
            engram: engram_layer,
            attn_norm,
            w_q_a,
            q_a_norm,
            w_q_abs,
            w_q_rope,
            w_kv_a,
            kv_a_norm,
            w_uv,
            w_o,
            attn_sinks,
            idx_w_q,
            idx_w_weights,
            idx_w_k,
            idx_k_norm,
            latent_cache,
            idx_k_cache,
            sel_indices,
            sel_count_d,
            last_sel_count: 0,
        });
    }

    let mut device = DeepSeek41Device::from_device_layers(
        cuda,
        stream,
        options.kernel_cache_dir.as_deref(),
        ds41.clone(),
        attn_layers,
        max_seq_len,
    )?;
    if let Some(eng) = engram {
        device.attach_engram(eng);
    }

    // Upload token_embd, output_norm, and output natively quantized using chunked staging.
    let emb_tensor = gguf
        .tensors
        .remove("token_embd.weight")
        .ok_or_else(|| invalid("deepseek41: missing token_embd.weight"))?;
    let embedding = DeviceTensor::upload_with_staging(emb_tensor, &device.stream, &mut staging)?;

    let out_norm_vec = take_f32_or_default(&mut gguf.tensors, &["output_norm.weight".into()], d, 1.0)?;
    let output_norm = device.stream.clone_htod(&out_norm_vec).map_err(failure)?;
    let output = if let Some(out_t) = gguf.tensors.remove("output.weight") {
        Some(DeviceTensor::upload_with_staging(out_t, &device.stream, &mut staging)?)
    } else {
        None
    };

    let vocab = ds41.vocab_size;
    let logits_d = device.stream.alloc_zeros::<f32>(vocab).map_err(failure)?;
    let x_final_d = device.stream.alloc_zeros::<f32>(d).map_err(failure)?;
    let x_norm_d = device.stream.alloc_zeros::<f32>(d).map_err(failure)?;

    // Upload per-layer MoE dense components (norms, routers, shared experts) natively quantized
    // first so our VRAM accounting reflects exact allocated bytes before sizing MoE VRAM slots.
    let moe_layer_indices: Vec<usize> = (0..ds41.block_count)
        .filter(|&l| gguf.tensors.contains_key(&format!("blk.{l}.ffn_gate_exps.weight")))
        .collect();
    struct MoeDenseUploaded {
        layer: usize,
        ffn_norm: CudaSlice<f32>,
        w_router: DeviceTensor,
        exp_probs_b: Option<Vec<f32>>,
        shared_gate: DeviceTensor,
        shared_up: DeviceTensor,
        shared_down: DeviceTensor,
    }
    let mut moe_dense = Vec::with_capacity(moe_layer_indices.len());
    let mut moe_dense_vram_bytes = 0usize;
    for &l in &moe_layer_indices {
        let ffn_norm_vec = take_f32_or_default(&mut gguf.tensors, &[format!("blk.{l}.ffn_norm.weight")], d, 1.0)?;
        let ffn_norm = device.stream.clone_htod(&ffn_norm_vec).map_err(failure)?;
        let w_router = upload_required_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.ffn_gate_inp.weight")],
            &device.stream,
            &mut staging,
        )?;
        let exp_probs_b = if let Some(b_t) = gguf.tensors.remove(&format!("blk.{l}.exp_probs_b.bias")) {
            Some(read_small_tensor_f32(&b_t)?)
        } else {
            None
        };
        let shared_gate = upload_required_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.ffn_gate_shexp.weight")],
            &device.stream,
            &mut staging,
        )?;
        let shared_up = upload_required_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.ffn_up_shexp.weight")],
            &device.stream,
            &mut staging,
        )?;
        let shared_down = upload_required_device_tensor(
            &mut gguf.tensors,
            &[format!("blk.{l}.ffn_down_shexp.weight")],
            &device.stream,
            &mut staging,
        )?;
        moe_dense_vram_bytes += ffn_norm.len() * 4
            + w_router.bytes.len()
            + shared_gate.bytes.len()
            + shared_up.bytes.len()
            + shared_down.bytes.len();
        moe_dense.push(MoeDenseUploaded {
            layer: l,
            ffn_norm,
            w_router,
            exp_probs_b,
            shared_gate,
            shared_up,
            shared_down,
        });
    }

    // Query actual free GPU VRAM via `cuMemGetInfo` and compute exact dense VRAM already allocated
    // so `DeepSeek41TierPlan` strictly respects real device headroom (Review Focus #5).
    let (free_vram_bytes, _total_vram_bytes) =
        cudarc::driver::result::mem_get_info().map_err(failure)?;
    let dense_vram_actual = device.dense_vram_bytes()
        + embedding.bytes.len()
        + output_norm.len() * 4
        + output.as_ref().map(|o| o.bytes.len()).unwrap_or(0)
        + (vocab + 2 * d) * 4
        + moe_dense_vram_bytes;
    let safety_margin = 3 * 1024 * 1024 * 1024usize;
    let avail_for_moe_from_driver = free_vram_bytes.saturating_sub(safety_margin);
    let effective_vram_budget = (options.memory_limit_bytes as usize)
        .min(DEFAULT_VRAM_BUDGET_BYTES)
        .min(dense_vram_actual.saturating_add(avail_for_moe_from_driver));
    let ram_budget = env_mb_or("PALITO_DS41_HOST_RAM_MB", DEFAULT_RAM_BUDGET_BYTES);

    let mut expert_bytes_est = 0usize;
    for &l in &moe_layer_indices {
        let mut layer_exp_bytes = 0usize;
        for proj in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
            if let Some(t) = gguf.tensors.get(&format!("blk.{l}.{proj}")) {
                let total_len = match &t.storage {
                    Storage::DeferredPacked { length, .. } => *length,
                    Storage::Packed { bytes, .. } => bytes.len(),
                    Storage::F32(v) => v.len() * 4,
                };
                layer_exp_bytes += total_len / ds41.expert_count.max(1);
            }
        }
        expert_bytes_est = expert_bytes_est.max(layer_exp_bytes);
    }
    let tier_plan = DeepSeek41TierPlan::compute(
        moe_layer_indices.len(),
        ds41.expert_count,
        expert_bytes_est.max(1),
        dense_vram_actual,
        effective_vram_budget,
        ram_budget,
        engram_l1_bytes,
    );

    // Attach 3-tier offloaded MoE layers (`VRAM LRU -> Host RAM -> Disk`) with per-projection kinds.
    // By default, experts are loaded lazily on demand into Tier-1 Host RAM (up to
    // `ram_experts_per_layer`) and promoted into dynamic VRAM LRU slots (`vram_slots_per_layer`)
    // so startup never stalls preloading 60+ GiB of cold experts from disk/NAS.
    let eager_preload =
        std::env::var("PALITO_DS41_PRELOAD_EXPERTS").ok().as_deref() == Some("1");
    for dense in moe_dense {
        let l = dense.layer;
        let gate_t = gguf
            .tensors
            .remove(&format!("blk.{l}.ffn_gate_exps.weight"))
            .ok_or_else(|| invalid(format!("deepseek41: missing blk.{l}.ffn_gate_exps.weight")))?;
        let up_t = gguf
            .tensors
            .remove(&format!("blk.{l}.ffn_up_exps.weight"))
            .ok_or_else(|| invalid(format!("deepseek41: missing blk.{l}.ffn_up_exps.weight")))?;
        let down_t = gguf
            .tensors
            .remove(&format!("blk.{l}.ffn_down_exps.weight"))
            .ok_or_else(|| invalid(format!("deepseek41: missing blk.{l}.ffn_down_exps.weight")))?;

        let (g_file, g_kind, g_off, g_total) = clone_deferred_file(&gate_t)?;
        let (u_file, u_kind, u_off, u_total) = clone_deferred_file(&up_t)?;
        let (dn_file, dn_kind, dn_off, dn_total) = clone_deferred_file(&down_t)?;
        let g_exp = g_total / ds41.expert_count;
        let u_exp = u_total / ds41.expert_count;
        let dn_exp = dn_total / ds41.expert_count;

        let mut sources = Vec::with_capacity(ds41.expert_count);
        for e in 0..ds41.expert_count {
            let ge_off = g_off + (e as u64) * (g_exp as u64);
            let ue_off = u_off + (e as u64) * (u_exp as u64);
            let de_off = dn_off + (e as u64) * (dn_exp as u64);
            if eager_preload
                && e >= tier_plan.vram_static_per_layer
                && e < tier_plan.vram_static_per_layer + tier_plan.ram_experts_per_layer
            {
                // Tier 1: Host RAM (strictly bounded by `ram_budget`)
                let mut g_buf = vec![0u8; g_exp];
                let mut u_buf = vec![0u8; u_exp];
                let mut d_buf = vec![0u8; dn_exp];
                g_file.read_exact_at(&mut g_buf, ge_off)?;
                u_file.read_exact_at(&mut u_buf, ue_off)?;
                dn_file.read_exact_at(&mut d_buf, de_off)?;
                sources.push(DeepSeek41ExpertSource::Ram {
                    gate: g_buf,
                    up: u_buf,
                    down: d_buf,
                });
            } else {
                // Tier 2 Disk (promoted lazily into Host RAM & dynamic VRAM LRU on demand)
                sources.push(DeepSeek41ExpertSource::DiskSplit {
                    gate_file: Arc::clone(&g_file),
                    gate_offset: ge_off,
                    gate_len: g_exp,
                    up_file: Arc::clone(&u_file),
                    up_offset: ue_off,
                    up_len: u_exp,
                    down_file: Arc::clone(&dn_file),
                    down_offset: de_off,
                    down_len: dn_exp,
                });
            }
        }

        let (static_hot_ids, dynamic_vram_slots) = if eager_preload {
            (
                (0..tier_plan.vram_static_per_layer as u16).collect(),
                tier_plan.vram_dynamic_per_layer,
            )
        } else {
            (Vec::new(), tier_plan.vram_slots_per_layer)
        };
        device.attach_moe_layer_device(
            l,
            DeepSeek41MoeLayerDevice {
                ffn_norm: dense.ffn_norm,
                w_router: dense.w_router,
                exp_probs_b: dense.exp_probs_b,
                shared_gate: dense.shared_gate,
                shared_up: dense.shared_up,
                shared_down: dense.shared_down,
                gate_kind: g_kind,
                up_kind: u_kind,
                down_kind: dn_kind,
                experts: sources,
                static_hot_ids,
                dynamic_vram_slots,
                ram_expert_cap: tier_plan.ram_experts_per_layer,
            },
        )?;
    }

    let info = ModelInfo {
        backend: "cuda-deepseek41-3tier".into(),
        revision: env!("CARGO_PKG_VERSION").into(),
        architecture: "deepseek41".into(),
        tensor_types,
        weight_bytes: weight_bytes_total,
        parameters: 748_000_000_000,
        context_tokens: max_seq_len as u32,
        batch_tokens: config.batch_tokens,
        vocab_tokens: vocab as u32,
        capabilities: Capabilities {
            token_step: true,
            chunked_prefill: true,
        },
    };

    Ok(Box::new(DeepSeek41Cuda {
        device,
        embedding,
        output_norm,
        output,
        logits_d,
        x_final_d,
        x_norm_d,
        token_history: Vec::new(),
        logits: vec![0.0f32; vocab],
        state: State::default(),
        info,
        tokenizer,
        eog,
        tier_plan,
    }))
}

impl Backend for DeepSeek41Cuda {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer.as_ref().map_err(failure)?.tokenize(text)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer.as_ref().map_err(failure)?.detokenize(tokens)
    }

    fn reset(&mut self) -> Result<()> {
        self.token_history.clear();
        self.state = State::default();
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.state.begin(tokens, position, &self.info)?;
        let d = self.device.config.embedding_length;
        let s = self.device.config.hyper_connection_count;
        let vocab = self.device.config.vocab_size;

        let mut last_hidden = vec![0.0f32; d];
        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = (position as usize) + idx;
            let tok_u32 = tok.max(0) as u32;
            self.token_history.push(tok_u32);

            // Replicate initial token embedding across the S=4 mHC streams using Palito's universal
            // quantized `embedding` CUDA kernel (supports F32, F16, BF16, Q6_K, Q8_0, IQ4_NL, etc.).
            let mut res_hc = vec![0.0f32; s * d];
            if (tok_u32 as usize) < vocab {
                let d_i = d as i32;
                let tok_i = tok_u32 as i32;
                let cfg_emb = LaunchConfig {
                    grid_dim: ((d as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_emb = self
                    .device
                    .stream
                    .launch_builder(&self.device.functions["embedding"]);
                args_emb
                    .arg(&self.embedding.bytes)
                    .arg(&self.embedding.kind)
                    .arg(&mut self.x_final_d)
                    .arg(&d_i)
                    .arg(&tok_i);
                unsafe { args_emb.launch(cfg_emb) }.map_err(failure)?;

                let mut tok_emb = vec![0.0f32; d];
                self.device
                    .stream
                    .memcpy_dtoh(&self.x_final_d, &mut tok_emb)
                    .map_err(failure)?;
                for st in 0..s {
                    res_hc[st * d..(st + 1) * d].copy_from_slice(&tok_emb);
                }
            }

            let mut identity_pre = vec![0.0f32; s];
            identity_pre[0] = 1.0;
            let mut pre_prev: Option<Vec<f32>> = None;

            for l in 0..self.device.config.block_count {
                // Stream Engram PLE rows and apply Engram residual update on PLE layers ([1, 14]).
                let ple = if let Some(engram) = self.device.engram_mut()
                    && engram.is_ple_layer(l)
                {
                    Some(engram.fetch_layer_ple(l, &self.token_history)?)
                } else {
                    None
                };
                if let Some(ple) = ple {
                    self.device.apply_engram(l, &ple, &mut res_hc)?;
                }

                // Single-pass mHC: attention collapses with `pre_prev` (identity/stream 0 on layer 0).
                let attn_pre_in = pre_prev.as_deref().unwrap_or(&identity_pre);
                let (_, attn_h_pre) = self.device.forward_attention_and_mhc_with_pre(
                    l,
                    pos,
                    &mut res_hc,
                    Some(attn_pre_in),
                )?;

                if self.device.moe_layers[l].is_some() {
                    // FFN collapses with `attn_h_pre`; its `ffn_h_pre` becomes `pre_prev` for next layer.
                    let ffn_h_pre = self.device.forward_moe_and_mhc(
                        l,
                        &mut res_hc,
                        Some(&attn_h_pre),
                    )?;
                    pre_prev = Some(ffn_h_pre);
                } else {
                    pre_prev = Some(attn_h_pre);
                }
            }

            // Final collapse: no hc_head in DeepSeek-V4.1, collapse with last FFN's `pre_prev`.
            if let Some(ref pre) = pre_prev {
                last_hidden.fill(0.0);
                for st in 0..s {
                    let w = pre[st];
                    let src = &res_hc[st * d..(st + 1) * d];
                    for i in 0..d {
                        last_hidden[i] += w * src[i];
                    }
                }
            } else {
                last_hidden.copy_from_slice(&res_hc[..d]);
            }
        }

        // Final RMSNorm (eps = 1e-20 in pure f32) + LM head projection.
        self.device
            .stream
            .memcpy_htod(&last_hidden, &mut self.x_final_d)
            .map_err(failure)?;
        DeepSeek41Device::launch_rms_norm(
            &self.device.stream,
            &self.device.functions["ds41_rms_norm_f32"],
            &self.x_final_d,
            &self.output_norm,
            &mut self.x_norm_d,
            d,
            self.device.config.layer_norm_rms_epsilon,
        )?;
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        DeepSeek41Device::launch_quant_matvec(
            &self.device.stream,
            &self.device.functions["matvec"],
            &head.bytes,
            head.kind,
            &self.x_norm_d,
            &mut self.logits_d,
            head.width as usize,
            head.rows as usize,
            &self.device.work.moe_ids,
        )?;
        self.device
            .stream
            .memcpy_dtoh(&self.logits_d, &mut self.logits)
            .map_err(failure)?;
        self.device.stream.synchronize().map_err(failure)?;
        if self.logits.iter().any(|x| !x.is_finite()) {
            return Err(failure("nonfinite deepseek41 logits; request poisoned"));
        }
        self.state.finish(tokens.len());
        Ok(())
    }

    fn logits(&self) -> Result<&[f32]> {
        self.state.logits(&self.logits)
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        greedy(self.logits()?)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        let logits_bytes = 4 * self.info.vocab_tokens as u64;
        Some(MemoryUsage {
            allocation_domain: "cuda-3tier-offload",
            weights_allocated_bytes: self.tier_plan.estimated_vram_bytes as u64,
            kv_allocated_bytes: 0,
            kv_live_bytes: 0,
            workspace_allocated_bytes: 0,
            logits_allocated_bytes: logits_bytes,
            token_state_allocated_bytes: 0,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: self.tier_plan.estimated_ram_bytes as u64,
            numerical_reservation_bytes: self.tier_plan.estimated_vram_bytes as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::dequant_iq4_nl_row;
    use half::f16;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::path::PathBuf;

    fn make_test_config(
        ple_layers: Vec<usize>,
        ngram_size: usize,
        heads_per_ngram: usize,
        eos_token_id: i32,
        multipliers: Vec<u64>,
        head_offsets: Vec<u64>,
        head_vocab_sizes: Vec<u64>,
        engram_token_map: Vec<u32>,
    ) -> DeepSeek41Config {
        DeepSeek41Config {
            block_count: 40,
            nextn_predict_layers: 1,
            context_length: 163840,
            embedding_length: 4096,
            vocab_size: 129280,
            feed_forward_length: 12288,
            leading_dense_block_count: 1,
            head_count: 32,
            head_count_kv: 32,
            key_length: 192,
            value_length: 128,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            layer_norm_rms_epsilon: 1e-20,
            sliding_window: 128,
            kv_source_layers: vec![2, 8, 14, 20],
            indexer_source_layers: vec![2, 8, 14, 20],
            indexer_head_count: 64,
            indexer_key_length: 128,
            indexer_top_k: 512,
            rope_dimension_count: 64,
            rope_freq_base: 10000.0,
            compress_rope_freq_base: 10000.0,
            compress_ratios: vec![],
            rope_scaling_type: None,
            rope_scaling_factor: 1.0,
            rope_original_context_length: None,
            expert_count: 384,
            expert_used_count: 6,
            expert_shared_count: 1,
            expert_feed_forward_length: 1536,
            expert_shared_feed_forward_length: 1536,
            expert_group_count: 8,
            expert_group_used_count: 4,
            expert_weights_scale: 1.0,
            expert_weights_norm: true,
            expert_gating_func: 2,
            swiglu_clamp_exp: 7.0,
            swiglu_clamp_shexp: 7.0,
            hyper_connection_count: 4,
            sinkhorn_iterations: 20,
            sinkhorn_epsilon: 1e-6,
            ple_layers,
            ple_embedding_length: 256,
            ple_ngram_size: ngram_size,
            ple_heads_per_ngram: heads_per_ngram,
            ple_conv_kernel: 4,
            ple_eos_token_id: eos_token_id,
            ple_layer_multipliers: multipliers,
            ple_head_offsets: head_offsets,
            ple_head_vocab_sizes: head_vocab_sizes,
            engram_token_map,
        }
    }

    fn make_iq4_nl_row(seed: u64, row_dim: usize) -> Vec<u8> {
        let blocks = row_dim / 32;
        let mut raw = Vec::with_capacity(blocks * 18);
        for b in 0..blocks {
            let scale = f16::from_f32(0.05 * (((seed + b as u64) % 17) as f32 + 1.0));
            raw.extend_from_slice(&scale.to_le_bytes());
            for j in 0..16u8 {
                let lo = ((seed.wrapping_add(b as u64 * 7).wrapping_add(j as u64)) & 0x0f) as u8;
                let hi = ((seed.wrapping_mul(3).wrapping_add(b as u64).wrapping_add(j as u64 * 5))
                    & 0x0f) as u8;
                raw.push(lo | (hi << 4));
            }
        }
        raw
    }

    fn temp_sparse_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "palito_ds41_engram_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn engram_iq4_nl_64bit_offset_fetch_and_ngram_hashing() {
        // Real DeepSeek-V4.1-Flash-1214 row geometry: 256 elems in IQ4_NL = 144 bytes/row.
        const ROW_DIM: usize = 256;
        const ROW_BYTES: u64 = 144;
        // Place base_offset strictly past 4 GiB (u32::MAX + 1 + 4096) to prove zero u32 truncation.
        const BASE_OFFSET: u64 = (1u64 << 32) + 4096;
        // Place table rows up to row_id ~ 10_000_000 so file_off exceeds 5.7 GiB.
        const NUM_ROWS: u64 = 10_000_512;

        // Two PLE layers [1, 14], ngram_size = 3 (2-grams + 3-grams), 2 heads per ngram -> 4 heads/layer.
        let ple_layers = vec![1, 14];
        let ngram_size = 3usize;
        let heads_per_ngram = 2usize;
        let eos_token_id = 1i32;
        // Per-layer multipliers (2 layers * 3 = 6 entries).
        let multipliers = vec![
            1000003, 1000033, 1000037, // layer 1
            2000003, 2000029, 2000039, // layer 14
        ];
        // Per-layer head offsets & vocab sizes (2 layers * 4 heads = 8 entries).
        // Layer 14 offsets start at 9_999_000 so base_offset + row_id * 144 > 5.7 GiB.
        let head_offsets = vec![
            0, 100, 200, 300, // layer 1
            9_999_000, 9_999_100, 9_999_200, 9_999_300, // layer 14
        ];
        let head_vocab_sizes = vec![97, 89, 83, 79, 97, 89, 83, 79];
        // Token map: raw tokens 5 and 9 both map to canonical id 42; EOS (1) maps to 1.
        let engram_token_map = vec![0, 1, 10, 20, 30, 42, 60, 70, 80, 42];

        let cfg = make_test_config(
            ple_layers,
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            multipliers.clone(),
            head_offsets.clone(),
            head_vocab_sizes.clone(),
            engram_token_map.clone(),
        );

        let path = temp_sparse_path("64bit_iq4nl");
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("create sparse test file");
        let logical_len = BASE_OFFSET + NUM_ROWS * ROW_BYTES;
        file.set_len(logical_len).expect("set sparse file len > 5.7 GiB");

        // History A: [2, 3, 5] -> mapped [10, 20, 42], ctx = [42, 20, 10]
        // History B: [2, 3, 9] -> mapped [10, 20, 42], identical ctx because 5 & 9 share canonical id 42.
        // History C: [2, 1, 5] -> EOS cut at index 1! ctx = [42, 1, 1].
        let hist_a: &[u32] = &[2, 3, 5];
        let hist_b: &[u32] = &[2, 3, 9];
        let hist_c: &[u32] = &[2, 1, 5];

        // Compute expected row IDs independently for layer 14 (slot 1) on hist_a and hist_c.
        let expected_rows = |slot: usize, ctx: [u64; 3]| -> Vec<u64> {
            let m = &multipliers[slot * 3..(slot + 1) * 3];
            let h_base = slot * 4;
            let mut rows = Vec::with_capacity(4);
            for n in 2..=3 {
                let mut mixed = ctx[0].wrapping_mul(m[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(m[j]);
                }
                let ng_base = (n - 2) * heads_per_ngram;
                for g in 0..heads_per_ngram {
                    let idx = h_base + ng_base + g;
                    rows.push(head_offsets[idx] + (mixed % head_vocab_sizes[idx]));
                }
            }
            rows
        };

        let rows_l1_a = expected_rows(0, [42, 20, 10]);
        let rows_l14_a = expected_rows(1, [42, 20, 10]);
        let rows_l14_c = expected_rows(1, [42, 1, 1]);

        // Write distinct IQ4_NL payloads at every expected 64-bit file offset (> 4 GiB and > 5.7 GiB).
        for &r in rows_l1_a.iter().chain(rows_l14_a.iter()).chain(rows_l14_c.iter()) {
            let raw = make_iq4_nl_row(r, ROW_DIM);
            let off = BASE_OFFSET + r * ROW_BYTES;
            assert!(off > (1u64 << 32), "offset {off} must exceed 4 GiB");
            file.write_all_at(&raw, off).expect("write IQ4_NL row at 64-bit offset");
        }
        drop(file);

        let mut rt = DeepSeek41EngramRuntime::from_gguf_path(
            &cfg,
            &path,
            BASE_OFFSET,
            NUM_ROWS,
            ROW_DIM,
            1024 * 1024, // 1 MiB L1 budget
        )
        .expect("open DeepSeek41EngramRuntime");

        // Non-PLE layers return empty Vec.
        assert!(rt.fetch_layer_ple(0, hist_a).unwrap().is_empty());
        assert!(rt.fetch_layer_ple(2, hist_a).unwrap().is_empty());

        // Verify row IDs match independent formula.
        assert_eq!(rt.compute_layer_row_ids(1, hist_a).unwrap(), rows_l1_a);
        assert_eq!(rt.compute_layer_row_ids(14, hist_a).unwrap(), rows_l14_a);
        assert_eq!(rt.compute_layer_row_ids(14, hist_b).unwrap(), rows_l14_a);
        assert_eq!(rt.compute_layer_row_ids(14, hist_c).unwrap(), rows_l14_c);

        // Cold fetch on layer 14 (> 5.7 GiB offsets).
        let ple_a = rt.fetch_layer_ple(14, hist_a).expect("fetch layer 14 cold");
        assert_eq!(ple_a.len(), 4 * ROW_DIM);
        let cold_stats = rt.last_stats();
        assert_eq!(cold_stats.l1_hits, 0);
        assert_eq!(cold_stats.l3_misses, 4);

        // Verify bit-exact IQ4_NL dequantization for every head.
        for (h, &r) in rows_l14_a.iter().enumerate() {
            let raw = make_iq4_nl_row(r, ROW_DIM);
            let mut expected = vec![0.0f32; ROW_DIM];
            dequant_iq4_nl_row(&raw, &mut expected);
            assert_eq!(
                &ple_a[h * ROW_DIM..(h + 1) * ROW_DIM],
                &expected[..],
                "head {h} row {r} mismatch"
            );
        }

        // Canonical-equivalent history B hits 100% L1 and returns identical floats.
        let ple_b = rt.fetch_layer_ple(14, hist_b).expect("fetch layer 14 warm");
        assert_eq!(ple_b, ple_a);
        let warm_stats = rt.last_stats();
        assert_eq!(warm_stats.l1_hits, 4);
        assert_eq!(warm_stats.l3_misses, 0);

        // EOS-cut history C fetches distinct rows accurately.
        let ple_c = rt.fetch_layer_ple(14, hist_c).expect("fetch layer 14 eos-cut");
        assert_eq!(ple_c.len(), 4 * ROW_DIM);
        for (h, &r) in rows_l14_c.iter().enumerate() {
            let raw = make_iq4_nl_row(r, ROW_DIM);
            let mut expected = vec![0.0f32; ROW_DIM];
            dequant_iq4_nl_row(&raw, &mut expected);
            assert_eq!(&ple_c[h * ROW_DIM..(h + 1) * ROW_DIM], &expected[..]);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn engram_64bit_offset_arithmetic_110gb_table_bounds() {
        // Real 110.6 GB table geometry: 256 elems * 768,022,850 rows in IQ4_NL (144 B/row).
        const ROW_DIM: usize = 256;
        const ROW_BYTES: u64 = 144;
        const NUM_ROWS_110GB: u64 = 768_022_850;
        const BASE_OFFSET: u64 = 1_048_576; // 1 MiB GGUF header offset

        let path = temp_sparse_path("110gb_bounds");
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("create 110.6 GB sparse file");
        let total_len = BASE_OFFSET + NUM_ROWS_110GB * ROW_BYTES;
        assert_eq!(total_len, 110_596_338_976);
        file.set_len(total_len).expect("set 110.6 GB sparse len");

        // Write last valid row at row_id = 768_022_849 (offset = 110,596,338,832 B).
        let last_row_id = NUM_ROWS_110GB - 1;
        let last_row_off = BASE_OFFSET + last_row_id * ROW_BYTES;
        assert_eq!(last_row_off, 110_596_338_832);
        let raw_last = make_iq4_nl_row(last_row_id, ROW_DIM);
        file.write_all_at(&raw_last, last_row_off)
            .expect("write final row at 110.6 GB offset");
        drop(file);

        // Configure a head whose offset + vocab lands directly on `last_row_id` (vocab_size = 1).
        let cfg = make_test_config(
            vec![1],
            2,
            1,
            -1,
            vec![1, 3],
            vec![last_row_id],
            vec![1],
            vec![],
        );

        let mut rt = DeepSeek41EngramRuntime::from_gguf_path(
            &cfg,
            &path,
            BASE_OFFSET,
            NUM_ROWS_110GB,
            ROW_DIM,
            64 * 1024,
        )
        .expect("open 110.6 GB sparse runtime");

        assert_eq!(
            rt.store().row_file_offset(0, last_row_id).unwrap(),
            last_row_off
        );
        // Out-of-bounds row must fail cleanly.
        assert!(rt.store().row_file_offset(0, NUM_ROWS_110GB).is_err());
        // Empty token history must fail cleanly.
        assert!(rt.fetch_layer_ple(1, &[]).is_err());

        let ple = rt.fetch_layer_ple(1, &[12, 34]).expect("fetch row at 110.6 GB");
        let mut expected = vec![0.0f32; ROW_DIM];
        dequant_iq4_nl_row(&raw_last, &mut expected);
        assert_eq!(ple, expected);

        let _ = std::fs::remove_file(&path);
    }

    mod mhc_and_csa2 {
        use super::*;

        fn deterministic_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
            let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
            (0..len)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32) / ((1u32 << 31) as f32); // [0, 1)
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        }

        fn cpu_rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
            let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0f32 / (mean_sq + eps).sqrt();
            x.iter().zip(gamma.iter()).map(|(&v, &g)| v * inv * g).collect()
        }

        fn cpu_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
            let mut out = vec![0.0f32; rows];
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row[c] * x[c];
                }
                out[r] = acc;
            }
            out
        }

        fn cpu_sigmoid(x: f32) -> f32 {
            1.0f32 / (1.0f32 + (-x).exp())
        }

        fn cpu_sinkhorn20(
            raw: &[f32],
            s: usize,
            iters: usize,
            eps: f32,
        ) -> Vec<f32> {
            let mut m = vec![0.0f32; s * s];
            for i in 0..s {
                let row = &raw[i * s..(i + 1) * s];
                let row_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut rsum = 0.0f32;
                for j in 0..s {
                    let e = (row[j] - row_max).exp();
                    m[i * s + j] = e;
                    rsum += e;
                }
                for j in 0..s {
                    m[i * s + j] = m[i * s + j] / rsum + eps;
                }
            }
            for j in 0..s {
                let col_sum: f32 = (0..s).map(|i| m[i * s + j]).sum::<f32>() + eps;
                for i in 0..s {
                    m[i * s + j] /= col_sum;
                }
            }
            for _ in 1..iters {
                for i in 0..s {
                    let row_sum: f32 = (0..s).map(|j| m[i * s + j]).sum::<f32>() + eps;
                    for j in 0..s {
                        m[i * s + j] /= row_sum;
                    }
                }
                for j in 0..s {
                    let col_sum: f32 = (0..s).map(|i| m[i * s + j]).sum::<f32>() + eps;
                    for i in 0..s {
                        m[i * s + j] /= col_sum;
                    }
                }
            }
            m
        }

        fn cpu_rope_neox_inplace(x: &mut [f32], pos: usize, rope_dim: usize, freq_base: f32, scale: f32) {
            let half = rope_dim / 2;
            let p = (pos as f32) / scale;
            for i in 0..half {
                let freq = freq_base.powf((-2.0f32 * (i as f32)) / (rope_dim as f32));
                let angle = p * freq;
                let cs = angle.cos();
                let sn = angle.sin();
                let x0 = x[i];
                let x1 = x[i + half];
                x[i] = x0 * cs - x1 * sn;
                x[i + half] = x0 * sn + x1 * cs;
            }
        }

        fn make_small_csa2_config() -> DeepSeek41Config {
            DeepSeek41Config {
                block_count: 4,
                nextn_predict_layers: 0,
                context_length: 32,
                embedding_length: 32,
                vocab_size: 64,
                feed_forward_length: 64,
                leading_dense_block_count: 1,
                head_count: 4,
                head_count_kv: 4,
                key_length: 24,
                value_length: 16,
                q_lora_rank: 16,
                kv_lora_rank: 16,
                layer_norm_rms_epsilon: 1e-20,
                sliding_window: 4,
                kv_source_layers: vec![0, 2],
                indexer_source_layers: vec![0, 2],
                indexer_head_count: 4,
                indexer_key_length: 16,
                indexer_top_k: 3,
                rope_dimension_count: 8,
                rope_freq_base: 10000.0,
                compress_rope_freq_base: 10000.0,
                compress_ratios: vec![],
                rope_scaling_type: None,
                rope_scaling_factor: 1.0,
                rope_original_context_length: None,
                expert_count: 8,
                expert_used_count: 2,
                expert_shared_count: 1,
                expert_feed_forward_length: 32,
                expert_shared_feed_forward_length: 32,
                expert_group_count: 2,
                expert_group_used_count: 1,
                expert_weights_scale: 1.0,
                expert_weights_norm: true,
            expert_gating_func: 2,
                swiglu_clamp_exp: 7.0,
                swiglu_clamp_shexp: 7.0,
                hyper_connection_count: 4,
                sinkhorn_iterations: 20,
                sinkhorn_epsilon: 1e-6,
                ple_layers: vec![],
                ple_embedding_length: 32,
                ple_ngram_size: 2,
                ple_heads_per_ngram: 1,
                ple_conv_kernel: 4,
                ple_eos_token_id: -1,
                ple_layer_multipliers: vec![],
                ple_head_offsets: vec![],
                ple_head_vocab_sizes: vec![],
                engram_token_map: vec![],
            }
        }

        fn make_synthetic_layer_weights(
            cfg: &DeepSeek41Config,
            layer_idx: usize,
            kv_source_layer: Option<usize>,
            indexer_source_layer: Option<usize>,
        ) -> DeepSeek41AttnLayerWeightsHost {
            let d = cfg.embedding_length;
            let s = cfg.hyper_connection_count;
            let h = cfg.head_count;
            let rq = cfg.q_lora_rank;
            let rkv = cfg.kv_lora_rank;
            let dr = cfg.rope_dimension_count;
            let dv = cfg.value_length;
            let ih = cfg.indexer_head_count;
            let id = cfg.indexer_key_length;
            let seed = (layer_idx as u64 + 1) * 10007;

            DeepSeek41AttnLayerWeightsHost {
                kv_source_layer,
                indexer_source_layer,
                mhc: DeepSeek41MhcWeightsHost {
                    norm: vec![1.0f32; s * d],
                    phi_pre: deterministic_vec(seed + 1, s * (s * d), 0.15),
                    phi_post: deterministic_vec(seed + 2, s * (s * d), 0.15),
                    phi_res: deterministic_vec(seed + 3, (s * s) * (s * d), 0.15),
                    b_pre: deterministic_vec(seed + 4, s, 0.25),
                    b_post: deterministic_vec(seed + 5, s, 0.25),
                    b_res: deterministic_vec(seed + 6, s * s, 0.5),
                    alpha_pre: 0.5,
                    alpha_post: 0.5,
                    alpha_res: 0.5,
                },
                attn_norm: vec![1.0f32; d],
                w_q_a: deterministic_vec(seed + 10, rq * d, 0.15),
                q_a_norm: vec![1.0f32; rq],
                w_q_abs: deterministic_vec(seed + 11, (h * rkv) * rq, 0.15),
                w_q_rope: deterministic_vec(seed + 12, (h * dr) * rq, 0.15),
                w_kv_a: if kv_source_layer.is_none() {
                    Some(deterministic_vec(seed + 13, (rkv + dr) * d, 0.15))
                } else {
                    None
                },
                kv_a_norm: if kv_source_layer.is_none() {
                    Some(vec![1.0f32; rkv])
                } else {
                    None
                },
                w_uv: deterministic_vec(seed + 14, h * dv * rkv, 0.15),
                w_o: deterministic_vec(seed + 15, d * (h * dv), 0.15),
                idx_w_q: deterministic_vec(seed + 16, (ih * id) * rq, 0.15),
                idx_w_weights: deterministic_vec(seed + 17, ih * d, 0.15),
                idx_w_k: if indexer_source_layer.is_none() {
                    Some(deterministic_vec(seed + 18, id * d, 0.15))
                } else {
                    None
                },
                idx_k_norm: if indexer_source_layer.is_none() {
                    Some(vec![1.0f32; id])
                } else {
                    None
                },
            }
        }

        #[test]
        fn sinkhorn20_f32_stability_and_doubly_stochastic() {
            let cfg = make_small_csa2_config();
            let layers: Vec<_> = (0..cfg.block_count)
                .map(|l| make_synthetic_layer_weights(&cfg, l, None, None))
                .collect();
            let dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), layers, 16)
                .expect("init DeepSeek41Device");

            // 1. RMSNorm with eps = 1e-20 on exact zeros and tiny sub-f16 values (1e-12).
            let gamma = vec![1.0f32; 64];
            let zeros = vec![0.0f32; 64];
            let out_zero = dev.run_rms_norm_f32(&zeros, &gamma, 1e-20).expect("rms_norm zero");
            assert!(out_zero.iter().all(|v| v.is_finite() && *v == 0.0));

            let tiny = vec![1e-12f32; 64];
            let out_tiny = dev.run_rms_norm_f32(&tiny, &gamma, 1e-20).expect("rms_norm tiny");
            let ref_tiny = cpu_rms_norm(&tiny, &gamma, 1e-20);
            for (i, (&g, &c)) in out_tiny.iter().zip(ref_tiny.iter()).enumerate() {
                assert!(g.is_finite(), "tiny rms_norm[{i}] not finite: {g}");
                assert!(
                    (g - c).abs() < 1e-5,
                    "tiny rms_norm[{i}] gpu={g} cpu={c} (f16 underflow would diverge!)"
                );
            }

            // 2. Sinkhorn-20 on normal + extreme logits (+/- 100.0).
            let s = cfg.hyper_connection_count;
            let b_zero_s = vec![0.0f32; s];
            let b_zero_ss = vec![0.0f32; s * s];

            for logits_res in [
                deterministic_vec(42, s * s, 2.0),
                vec![
                    100.0, -100.0, 50.0, -50.0,
                    -80.0, 90.0, -10.0, 30.0,
                    0.0, 0.0, 0.0, 0.0,
                    -100.0, -100.0, -100.0, 100.0,
                ],
            ] {
                let (h_pre, h_post, h_res) = dev
                    .run_mhc_sinkhorn20_f32(
                        &[0.1, -0.2, 0.3, -0.4],
                        &[-0.5, 0.25, 0.0, 0.75],
                        &logits_res,
                        1.0,
                        1.0,
                        1.0,
                        &b_zero_s,
                        &b_zero_s,
                        &b_zero_ss,
                    )
                    .expect("sinkhorn20");

                let ref_res = cpu_sinkhorn20(&logits_res, s, 20, 1e-6);
                assert!(h_pre.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 1.0));
                assert!(h_post.iter().all(|v| v.is_finite() && *v > 0.0 && *v < 2.0));
                assert!(h_res.iter().all(|v| v.is_finite() && *v >= 0.0));

                for (i, (&g, &c)) in h_res.iter().zip(ref_res.iter()).enumerate() {
                    assert!(
                        (g - c).abs() < 1e-5,
                        "sinkhorn20[{i}] gpu={g} cpu={c}"
                    );
                }

                // Doubly-stochastic check on normal logits (and bounded on extreme).
                if logits_res[0].abs() < 10.0 {
                    for i in 0..s {
                        let rsum: f32 = (0..s).map(|j| h_res[i * s + j]).sum();
                        let csum: f32 = (0..s).map(|j| h_res[j * s + i]).sum();
                        assert!((rsum - 1.0).abs() < 1e-4, "row {i} sum = {rsum}");
                        assert!((csum - 1.0).abs() < 1e-4, "col {i} sum = {csum}");
                    }
                }
            }
        }

        #[test]
        fn csa2_mla_kv_source_sliding_window_and_sparse_indexer_parity() {
            let cfg = make_small_csa2_config();
            let layer_specs = [
                (None, None),       // layer 0: KV + indexer source
                (Some(0), Some(0)), // layer 1: shares KV + indexer from layer 0
                (None, None),       // layer 2: KV + indexer source
                (Some(2), Some(2)), // layer 3: shares KV + indexer from layer 2
            ];
            let layers_host: Vec<_> = layer_specs
                .iter()
                .enumerate()
                .map(|(l, &(kv_src, idx_src))| {
                    make_synthetic_layer_weights(&cfg, l, kv_src, idx_src)
                })
                .collect();

            let mut dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), layers_host.clone(), 16)
                .expect("init DeepSeek41Device");

            // Pure-Rust CPU reference state.
            let d = cfg.embedding_length;
            let s = cfg.hyper_connection_count;
            let h = cfg.head_count;
            let rq = cfg.q_lora_rank;
            let rkv = cfg.kv_lora_rank;
            let dr = cfg.rope_dimension_count;
            let dv = cfg.value_length;
            let ih = cfg.indexer_head_count;
            let id = cfg.indexer_key_length;
            let lat_stride = rkv + dr;
            let attn_scale = 1.0f32 / (cfg.key_length as f32).sqrt();

            let mut cpu_kv_caches = vec![vec![0.0f32; 16 * lat_stride]; cfg.block_count];
            let mut cpu_idx_k_caches = vec![vec![0.0f32; 16 * id]; cfg.block_count];
            let mut cpu_sel_caches: Vec<Vec<usize>> = vec![Vec::new(); cfg.block_count];

            for pos in 0..12usize {
                let mut res_gpu = deterministic_vec(9000 + pos as u64, s * d, 0.5);
                let mut res_cpu = res_gpu.clone();

                for l in 0..cfg.block_count {
                    let w = &layers_host[l];

                    // --- GPU forward ---
                    let sel_count_gpu = dev
                        .forward_attention_and_mhc(l, pos, &mut res_gpu)
                        .expect("forward_attention_and_mhc");

                    // --- CPU reference forward ---
                    // 1. mHC RMSNorm + routing + Sinkhorn-20
                    let x_norm = cpu_rms_norm(&res_cpu, &w.mhc.norm, cfg.layer_norm_rms_epsilon);
                    let pre_lin = cpu_matvec(&w.mhc.phi_pre, &x_norm, s, s * d);
                    let post_lin = cpu_matvec(&w.mhc.phi_post, &x_norm, s, s * d);
                    let res_lin = cpu_matvec(&w.mhc.phi_res, &x_norm, s * s, s * d);
                    let h_pre: Vec<f32> = (0..s)
                        .map(|i| {
                            cpu_sigmoid(w.mhc.alpha_pre * pre_lin[i] + w.mhc.b_pre[i])
                                + cfg.sinkhorn_epsilon
                        })
                        .collect();
                    let h_post: Vec<f32> = (0..s)
                        .map(|i| 2.0 * cpu_sigmoid(w.mhc.alpha_post * post_lin[i] + w.mhc.b_post[i]))
                        .collect();
                    let res_raw: Vec<f32> = (0..s * s)
                        .map(|i| w.mhc.alpha_res * res_lin[i] + w.mhc.b_res[i])
                        .collect();
                    let h_res = cpu_sinkhorn20(
                        &res_raw,
                        s,
                        cfg.sinkhorn_iterations,
                        cfg.sinkhorn_epsilon,
                    );

                    // 2. mHC pre-mix
                    let mut mixed = vec![0.0f32; d];
                    for c in 0..d {
                        for st in 0..s {
                            mixed[c] += h_pre[st] * res_cpu[st * d + c];
                        }
                    }

                    // 3. Attention RMSNorm + Q LoRA
                    let x_attn = cpu_rms_norm(&mixed, &w.attn_norm, cfg.layer_norm_rms_epsilon);
                    let q_a = cpu_matvec(&w.w_q_a, &x_attn, rq, d);
                    let q_a_n = cpu_rms_norm(&q_a, &w.q_a_norm, cfg.layer_norm_rms_epsilon);
                    let q_abs = cpu_matvec(&w.w_q_abs, &q_a_n, h * rkv, rq);
                    let mut q_rope = cpu_matvec(&w.w_q_rope, &q_a_n, h * dr, rq);
                    for head in 0..h {
                        cpu_rope_neox_inplace(
                            &mut q_rope[head * dr..(head + 1) * dr],
                            pos,
                            dr,
                            cfg.rope_freq_base,
                            cfg.rope_scaling_factor,
                        );
                    }

                    // 4. KV latent cache (own or shared from kv_source_layer)
                    let kv_layer = w.kv_source_layer.unwrap_or(l);
                    if w.kv_source_layer.is_none() {
                        let kv_a = cpu_matvec(w.w_kv_a.as_ref().unwrap(), &x_attn, rkv + dr, d);
                        let c_kv = cpu_rms_norm(
                            &kv_a[..rkv],
                            w.kv_a_norm.as_ref().unwrap(),
                            cfg.layer_norm_rms_epsilon,
                        );
                        let mut k_rope = kv_a[rkv..rkv + dr].to_vec();
                        cpu_rope_neox_inplace(
                            &mut k_rope,
                            pos,
                            dr,
                            cfg.rope_freq_base,
                            cfg.rope_scaling_factor,
                        );
                        cpu_kv_caches[l][pos * lat_stride..pos * lat_stride + rkv]
                            .copy_from_slice(&c_kv);
                        cpu_kv_caches[l][pos * lat_stride + rkv..pos * lat_stride + lat_stride]
                            .copy_from_slice(&k_rope);
                    }

                    // 5. Sparse indexer + sliding window selection (own or shared)
                    let selected: Vec<usize> = if let Some(idx_src) = w.indexer_source_layer {
                        cpu_sel_caches[idx_src].clone()
                    } else {
                        let k_raw = cpu_matvec(w.idx_w_k.as_ref().unwrap(), &x_attn, id, d);
                        let k_n = cpu_rms_norm(
                            &k_raw,
                            w.idx_k_norm.as_ref().unwrap(),
                            cfg.layer_norm_rms_epsilon,
                        );
                        cpu_idx_k_caches[l][pos * id..(pos + 1) * id].copy_from_slice(&k_n);

                        let q_idx = cpu_matvec(&w.idx_w_q, &q_a_n, ih * id, rq);
                        let w_idx = cpu_matvec(&w.idx_w_weights, &x_attn, ih, d);

                        let n_vis = pos + 1;
                        let win_start = n_vis.saturating_sub(cfg.sliding_window);
                        let mut sel = Vec::new();
                        if win_start <= cfg.indexer_top_k {
                            sel.extend(0..n_vis);
                        } else {
                            let mut scored: Vec<(usize, f32)> = (0..win_start)
                                .map(|t| {
                                    let kt = &cpu_idx_k_caches[l][t * id..(t + 1) * id];
                                    let mut sc = 0.0f32;
                                    for head in 0..ih {
                                        let qh = &q_idx[head * id..(head + 1) * id];
                                        let dot: f32 =
                                            qh.iter().zip(kt.iter()).map(|(a, b)| a * b).sum();
                                        sc += w_idx[head] * dot.max(0.0);
                                    }
                                    (t, sc)
                                })
                                .collect();
                            scored.sort_by(|a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            let mut top: Vec<usize> = scored
                                .into_iter()
                                .take(cfg.indexer_top_k)
                                .map(|(t, _)| t)
                                .collect();
                            top.sort_unstable();
                            sel.extend(top);
                            sel.extend(win_start..n_vis);
                        }
                        cpu_sel_caches[l] = sel.clone();
                        sel
                    };

                    let expected_sel = (pos + 1).min(cfg.sliding_window + cfg.indexer_top_k);
                    assert_eq!(sel_count_gpu, expected_sel, "layer {l} pos {pos} sel_count");
                    assert_eq!(selected.len(), expected_sel);

                    // 6. Indexed Absorbed MLA attention + W_uv + W_o
                    let mut out_v = vec![0.0f32; h * dv];
                    for head in 0..h {
                        let qa_h = &q_abs[head * rkv..(head + 1) * rkv];
                        let qr_h = &q_rope[head * dr..(head + 1) * dr];
                        let mut logits = Vec::with_capacity(selected.len());
                        let mut max_l = f32::NEG_INFINITY;
                        for &t in &selected {
                            let c_kv = &cpu_kv_caches[kv_layer][t * lat_stride..t * lat_stride + rkv];
                            let k_r = &cpu_kv_caches[kv_layer]
                                [t * lat_stride + rkv..t * lat_stride + lat_stride];
                            let d_nope: f32 =
                                qa_h.iter().zip(c_kv.iter()).map(|(a, b)| a * b).sum();
                            let d_rope: f32 =
                                qr_h.iter().zip(k_r.iter()).map(|(a, b)| a * b).sum();
                            let lg = (d_nope + d_rope) * attn_scale;
                            if lg > max_l {
                                max_l = lg;
                            }
                            logits.push(lg);
                        }
                        let exps: Vec<f32> = logits.iter().map(|&lg| (lg - max_l).exp()).collect();
                        let sum_exp: f32 = exps.iter().sum();
                        let mut o_lat = vec![0.0f32; rkv];
                        for (&t, &e) in selected.iter().zip(exps.iter()) {
                            let p = e / sum_exp;
                            let c_kv = &cpu_kv_caches[kv_layer][t * lat_stride..t * lat_stride + rkv];
                            for i in 0..rkv {
                                o_lat[i] += p * c_kv[i];
                            }
                        }
                        let w_uv_h = &w.w_uv[head * dv * rkv..(head + 1) * dv * rkv];
                        let ov_h = cpu_matvec(w_uv_h, &o_lat, dv, rkv);
                        out_v[head * dv..(head + 1) * dv].copy_from_slice(&ov_h);
                    }
                    let attn_out = cpu_matvec(&w.w_o, &out_v, d, h * dv);

                    // 7. mHC post-mix: next_res[dst] = h_post[dst] * attn_out + sum_src h_res[src, dst] * res_cpu[src]
                    let mut next_res = vec![0.0f32; s * d];
                    for dst in 0..s {
                        for c in 0..d {
                            let mut acc = h_post[dst] * attn_out[c];
                            for src in 0..s {
                                acc += h_res[src * s + dst] * res_cpu[src * d + c];
                            }
                            next_res[dst * d + c] = acc;
                        }
                    }
                    res_cpu = next_res;

                    let max_err = res_gpu
                        .iter()
                        .zip(res_cpu.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err < 1e-4,
                        "layer {l} pos {pos} max_err={max_err}"
                    );
                }
            }
        }
    }

    mod offloaded_moe_e2e {
        use super::*;
        use crate::kernels::{dequant_iq1_s_row, dequant_iq2_xxs_row};
        use std::fs::File;
        use std::io::Write;

        fn deterministic_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
            let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                out.push((u * 2.0 - 1.0) * scale);
            }
            out
        }

        fn make_quant_matrix_bytes(kind: u32, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
            assert_eq!(cols % 256, 0);
            let block_bytes = match kind {
                16 => 66usize, // IQ2_XXS
                19 => 50usize, // IQ1_S
                _ => panic!("unsupported test kind {kind}"),
            };
            let blocks_per_row = cols / 256;
            let mut raw = vec![0u8; rows * blocks_per_row * block_bytes];
            let mut st = seed.wrapping_add(0x517cc1b727220a95);
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let off = (r * blocks_per_row + b) * block_bytes;
                    let d = f16::from_f32(0.02 * (((r + b + seed as usize) % 7) as f32 + 1.0));
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for k in 2..block_bytes {
                        st = st.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                        raw[off + k] = (st >> 24) as u8;
                    }
                }
            }
            raw
        }

        fn cpu_quant_matvec(kind: u32, raw: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
            let block_bytes = match kind {
                16 => 66usize,
                19 => 50usize,
                _ => panic!("unsupported kind {kind}"),
            };
            let row_bytes = (cols / 256) * block_bytes;
            let mut row_f32 = vec![0.0f32; cols];
            let mut out = vec![0.0f32; rows];
            for r in 0..rows {
                let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                match kind {
                    16 => dequant_iq2_xxs_row(slice, &mut row_f32),
                    19 => dequant_iq1_s_row(slice, &mut row_f32),
                    _ => unreachable!(),
                }
                out[r] = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
            out
        }

        fn cpu_rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
            let sq: f32 = x.iter().map(|&v| v * v).sum();
            let inv = 1.0 / (sq / x.len() as f32 + eps).sqrt();
            x.iter().zip(gamma.iter()).map(|(&v, &g)| v * inv * g).collect()
        }

        fn cpu_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
            let mut y = vec![0.0f32; rows];
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                y[r] = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
            y
        }

        fn cpu_sigmoid(x: f32) -> f32 {
            1.0 / (1.0 + (-x).exp())
        }

        fn cpu_clamped_swiglu(gate: &[f32], up: &[f32], clamp: f32) -> Vec<f32> {
            gate.iter()
                .zip(up.iter())
                .map(|(&g, &u)| {
                    let gc = if clamp > 0.0 { g.clamp(-clamp, clamp) } else { g };
                    let uc = if clamp > 0.0 { u.clamp(-clamp, clamp) } else { u };
                    let silu = gc / (1.0 + (-gc).exp());
                    silu * uc
                })
                .collect()
        }

        fn make_2layer_moe_config() -> DeepSeek41Config {
            DeepSeek41Config {
                block_count: 2,
                nextn_predict_layers: 0,
                context_length: 32,
                embedding_length: 256,
                vocab_size: 64,
                feed_forward_length: 256,
                leading_dense_block_count: 0,
                head_count: 2,
                head_count_kv: 2,
                key_length: 24,
                value_length: 16,
                q_lora_rank: 32,
                kv_lora_rank: 16,
                layer_norm_rms_epsilon: 1e-20,
                sliding_window: 4,
                kv_source_layers: vec![],
                indexer_source_layers: vec![],
                indexer_head_count: 2,
                indexer_key_length: 16,
                indexer_top_k: 4,
                rope_dimension_count: 8,
                rope_freq_base: 10000.0,
                compress_rope_freq_base: 10000.0,
                compress_ratios: vec![],
                rope_scaling_type: None,
                rope_scaling_factor: 1.0,
                rope_original_context_length: None,
                expert_count: 16,
                expert_used_count: 6,
                expert_shared_count: 1,
                expert_feed_forward_length: 256,
                expert_shared_feed_forward_length: 256,
                expert_group_count: 4,
                expert_group_used_count: 2,
                expert_weights_scale: 1.0,
                expert_weights_norm: true,
            expert_gating_func: 2,
                swiglu_clamp_exp: 7.0,
                swiglu_clamp_shexp: 7.0,
                hyper_connection_count: 4,
                sinkhorn_iterations: 20,
                sinkhorn_epsilon: 1e-6,
                ple_layers: vec![],
                ple_embedding_length: 0,
                ple_ngram_size: 0,
                ple_heads_per_ngram: 0,
                ple_conv_kernel: 0,
                ple_eos_token_id: -1,
                ple_layer_multipliers: vec![],
                ple_head_offsets: vec![],
                ple_head_vocab_sizes: vec![],
                engram_token_map: vec![],
            }
        }

        fn make_attn_layer(cfg: &DeepSeek41Config, seed_base: u64) -> DeepSeek41AttnLayerWeightsHost {
            let d = cfg.embedding_length;
            let s = cfg.hyper_connection_count;
            let h = cfg.head_count;
            let rq = cfg.q_lora_rank;
            let rkv = cfg.kv_lora_rank;
            let dr = cfg.rope_dimension_count;
            let dv = cfg.value_length;
            let ih = cfg.indexer_head_count;
            let id = cfg.indexer_key_length;
            DeepSeek41AttnLayerWeightsHost {
                kv_source_layer: None,
                indexer_source_layer: None,
                mhc: DeepSeek41MhcWeightsHost {
                    norm: vec![1.0; s * d],
                    phi_pre: deterministic_vec(seed_base + 1, s * s * d, 0.05),
                    phi_post: deterministic_vec(seed_base + 2, s * s * d, 0.05),
                    phi_res: deterministic_vec(seed_base + 3, s * s * s * d, 0.05),
                    b_pre: vec![0.0; s],
                    b_post: vec![0.0; s],
                    b_res: vec![0.0; s * s],
                    alpha_pre: 0.5,
                    alpha_post: 0.5,
                    alpha_res: 0.5,
                },
                attn_norm: vec![1.0; d],
                w_q_a: deterministic_vec(seed_base + 4, rq * d, 0.05),
                q_a_norm: vec![1.0; rq],
                w_q_abs: deterministic_vec(seed_base + 5, h * rkv * rq, 0.05),
                w_q_rope: deterministic_vec(seed_base + 6, h * dr * rq, 0.05),
                w_kv_a: Some(deterministic_vec(seed_base + 7, (rkv + dr) * d, 0.05)),
                kv_a_norm: Some(vec![1.0; rkv]),
                w_uv: deterministic_vec(seed_base + 8, h * dv * rkv, 0.05),
                w_o: deterministic_vec(seed_base + 9, d * h * dv, 0.05),
                idx_w_q: deterministic_vec(seed_base + 10, ih * id * rq, 0.05),
                idx_w_weights: deterministic_vec(seed_base + 11, ih * d, 0.05),
                idx_w_k: Some(deterministic_vec(seed_base + 12, id * d, 0.05)),
                idx_k_norm: Some(vec![1.0; id]),
            }
        }

        #[test]
        fn two_layer_iq1s_iq2xxs_three_tier_offloaded_moe_parity() {
            let cfg = make_2layer_moe_config();
            let d = cfg.embedding_length;
            let inter = cfg.expert_feed_forward_length;
            let n_exp = cfg.expert_count;
            let s = cfg.hyper_connection_count;

            let attn_layers = vec![
                make_attn_layer(&cfg, 100),
                make_attn_layer(&cfg, 200),
            ];
            let mut dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), attn_layers, 16)
                .expect("init DeepSeek41Device");

            let disk_path = temp_sparse_path("moe_tier2_experts");
            let mut disk_file = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&disk_path)
                .expect("create tier2 disk file");

            // Layer 0: IQ2_XXS (16), Layer 1: IQ1_S (19)
            let layer_kinds = [GgufType::Iq2Xxs as u32, GgufType::Iq1S as u32];
            let mut all_gate_raw = Vec::new();
            let mut all_up_raw = Vec::new();
            let mut all_down_raw = Vec::new();
            let mut all_ffn_norm = Vec::new();
            let mut all_router_w = Vec::new();
            let mut all_router_bias = Vec::new();
            let mut all_sh_gate = Vec::new();
            let mut all_sh_up = Vec::new();
            let mut all_sh_down = Vec::new();

            let mut file_cursor = 0u64;
            for (l_idx, &kind) in layer_kinds.iter().enumerate() {
                let ffn_norm = vec![1.0f32; d];
                // Router weights small + bias engineered so all 3 tiers are hit:
                // Group 0 (experts 0..4): 0,1 static VRAM; 2,3 host RAM
                // Group 2 (experts 8..12): 8..12 disk tier
                let router_w = deterministic_vec(1000 + l_idx as u64, n_exp * d, 0.02);
                let mut router_bias = vec![-2.0f32; n_exp];
                // Group 0 strong: 0 (VRAM static), 1 (VRAM static), 2 (RAM), 3 (RAM)
                router_bias[0] = 3.0;
                router_bias[1] = 2.8;
                router_bias[2] = 2.6;
                router_bias[3] = 2.4;
                // Group 2 strong: 8 (Disk), 9 (Disk), 10 (Disk), 11 (Disk)
                router_bias[8] = 2.9;
                router_bias[9] = 2.7;
                router_bias[10] = 2.5;
                router_bias[11] = 1.5;

                let sh_gate = deterministic_vec(2000 + l_idx as u64, inter * d, 0.05);
                let sh_up = deterministic_vec(2100 + l_idx as u64, inter * d, 0.05);
                let sh_down = deterministic_vec(2200 + l_idx as u64, d * inter, 0.05);

                let mut gate_raw_l = Vec::with_capacity(n_exp);
                let mut up_raw_l = Vec::with_capacity(n_exp);
                let mut down_raw_l = Vec::with_capacity(n_exp);
                let mut sources = Vec::with_capacity(n_exp);

                for e in 0..n_exp {
                    let g = make_quant_matrix_bytes(kind, inter, d, (l_idx * 1000 + e * 3 + 1) as u64);
                    let u = make_quant_matrix_bytes(kind, inter, d, (l_idx * 1000 + e * 3 + 2) as u64);
                    let dn = make_quant_matrix_bytes(kind, d, inter, (l_idx * 1000 + e * 3 + 3) as u64);

                    if e < 8 {
                        sources.push(DeepSeek41ExpertSource::Ram {
                            gate: g.clone(),
                            up: u.clone(),
                            down: dn.clone(),
                        });
                    } else {
                        let g_off = file_cursor;
                        disk_file.write_all(&g).unwrap();
                        file_cursor += g.len() as u64;
                        let u_off = file_cursor;
                        disk_file.write_all(&u).unwrap();
                        file_cursor += u.len() as u64;
                        let dn_off = file_cursor;
                        disk_file.write_all(&dn).unwrap();
                        file_cursor += dn.len() as u64;
                        sources.push(DeepSeek41ExpertSource::Disk {
                            file: Arc::new(File::open(&disk_path).unwrap()),
                            gate_offset: g_off,
                            gate_len: g.len(),
                            up_offset: u_off,
                            up_len: u.len(),
                            down_offset: dn_off,
                            down_len: dn.len(),
                        });
                    }
                    gate_raw_l.push(g);
                    up_raw_l.push(u);
                    down_raw_l.push(dn);
                }
                disk_file.flush().unwrap();

                dev.attach_moe_layer(
                    l_idx,
                    DeepSeek41MoeLayerHost {
                        ffn_norm: ffn_norm.clone(),
                        w_router: router_w.clone(),
                        exp_probs_b: Some(router_bias.clone()),
                        shared_gate: sh_gate.clone(),
                        shared_up: sh_up.clone(),
                        shared_down: sh_down.clone(),
                        gate_kind: kind,
                        up_kind: kind,
                        down_kind: kind,
                        experts: sources,
                        static_hot_ids: vec![0, 1],
                        dynamic_vram_slots: 2,
                    },
                )
                .expect("attach_moe_layer");

                all_gate_raw.push(gate_raw_l);
                all_up_raw.push(up_raw_l);
                all_down_raw.push(down_raw_l);
                all_ffn_norm.push(ffn_norm);
                all_router_w.push(router_w);
                all_router_bias.push(router_bias);
                all_sh_gate.push(sh_gate);
                all_sh_up.push(sh_up);
                all_sh_down.push(sh_down);
            }

            // Run 3 steps so dynamic VRAM LRU promotions trigger on step 2 (window_freq >= 2)
            // and serve VRAM hits on step 3.
            for pos in 0..3usize {
                let mut res_hc = deterministic_vec(5000 + pos as u64, s * d, 0.3);
                for l_idx in 0..2 {
                    // Run attention + mHC first
                    let _ = dev.forward_attention_and_mhc(l_idx, pos, &mut res_hc).unwrap();
                    let pre_moe_stream0 = res_hc[..d].to_vec();

                    // Run 3-tier offloaded MoE on stream 0 residual
                    let moe_gpu = dev.forward_moe_layer(l_idx, &pre_moe_stream0).unwrap();

                    // Pure-Rust CPU reference for MoE
                    let x_norm = cpu_rms_norm(&pre_moe_stream0, &all_ffn_norm[l_idx], cfg.layer_norm_rms_epsilon);
                    let logits = cpu_matvec(&all_router_w[l_idx], &x_norm, n_exp, d);
                    let scores: Vec<f32> = logits.iter().map(|&v| cpu_sigmoid(v)).collect();
                    let biased: Vec<f32> = scores
                        .iter()
                        .zip(all_router_bias[l_idx].iter())
                        .map(|(&sc, &b)| sc + b)
                        .collect();

                    let selected = DeepSeek41Device::route_experts_cpu(&cfg, &scores, &biased);
                    let mut ref_out = vec![0.0f32; d];
                    let kind = layer_kinds[l_idx];
                    for (eid, weight) in selected {
                        let g = cpu_quant_matvec(kind, &all_gate_raw[l_idx][eid], &x_norm, inter, d);
                        let u = cpu_quant_matvec(kind, &all_up_raw[l_idx][eid], &x_norm, inter, d);
                        let h = cpu_clamped_swiglu(&g, &u, cfg.swiglu_clamp_exp);
                        let dn = cpu_quant_matvec(kind, &all_down_raw[l_idx][eid], &h, d, inter);
                        for i in 0..d {
                            ref_out[i] += weight * dn[i];
                        }
                    }
                    // Shared expert
                    let sg = cpu_matvec(&all_sh_gate[l_idx], &x_norm, inter, d);
                    let su = cpu_matvec(&all_sh_up[l_idx], &x_norm, inter, d);
                    let sh = cpu_clamped_swiglu(&sg, &su, cfg.swiglu_clamp_shexp);
                    let sdn = cpu_matvec(&all_sh_down[l_idx], &sh, d, inter);
                    for i in 0..d {
                        ref_out[i] += sdn[i];
                    }

                    let max_rel_err = moe_gpu
                        .iter()
                        .zip(ref_out.iter())
                        .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_rel_err < 1e-3,
                        "layer {l_idx} pos {pos} offloaded MoE max_rel_err={max_rel_err}"
                    );
                    for i in 0..d {
                        res_hc[i] += moe_gpu[i];
                    }
                }
            }

            // Verify all 3 tiers + dynamic VRAM LRU promotions were exercised on both layers.
            for l_idx in 0..2 {
                let st = dev.moe_stats(l_idx).expect("moe_stats");
                assert!(st.vram_hits > 0, "layer {l_idx} expected VRAM hits, got {st:?}");
                assert!(st.ram_hits > 0, "layer {l_idx} expected RAM hits, got {st:?}");
                assert!(st.disk_hits > 0, "layer {l_idx} expected Disk hits, got {st:?}");
                assert!(st.promotions > 0, "layer {l_idx} expected dynamic VRAM promotions, got {st:?}");
            }

            let _ = std::fs::remove_file(&disk_path);
        }

        #[test]
        fn mixed_iq1s_gate_up_iq2xxs_down_moe_parity() {
            let mut cfg = make_2layer_moe_config();
            cfg.block_count = 1;
            let d = cfg.embedding_length;
            let inter = cfg.expert_feed_forward_length;
            let n_exp = cfg.expert_count;

            let attn_layers = vec![make_attn_layer(&cfg, 700)];
            let mut dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), attn_layers, 8)
                .expect("init DeepSeek41Device");

            let gate_kind = GgufType::Iq1S as u32;
            let up_kind = GgufType::Iq1S as u32;
            let down_kind = GgufType::Iq2Xxs as u32;

            let ffn_norm = vec![1.0f32; d];
            let router_w = deterministic_vec(7100, n_exp * d, 0.02);
            let mut router_bias = vec![-1.0f32; n_exp];
            for i in 0..4 {
                router_bias[i] = 2.5 - 0.1 * i as f32;
                router_bias[8 + i] = 2.4 - 0.1 * i as f32;
            }
            let sh_gate = deterministic_vec(7200, inter * d, 0.05);
            let sh_up = deterministic_vec(7300, inter * d, 0.05);
            let sh_down = deterministic_vec(7400, d * inter, 0.05);

            let mut gate_raw = Vec::with_capacity(n_exp);
            let mut up_raw = Vec::with_capacity(n_exp);
            let mut down_raw = Vec::with_capacity(n_exp);
            let mut sources = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let g = make_quant_matrix_bytes(gate_kind, inter, d, (8000 + e * 3 + 1) as u64);
                let u = make_quant_matrix_bytes(up_kind, inter, d, (8000 + e * 3 + 2) as u64);
                let dn = make_quant_matrix_bytes(down_kind, d, inter, (8000 + e * 3 + 3) as u64);
                sources.push(DeepSeek41ExpertSource::Ram {
                    gate: g.clone(),
                    up: u.clone(),
                    down: dn.clone(),
                });
                gate_raw.push(g);
                up_raw.push(u);
                down_raw.push(dn);
            }

            dev.attach_moe_layer(
                0,
                DeepSeek41MoeLayerHost {
                    ffn_norm: ffn_norm.clone(),
                    w_router: router_w.clone(),
                    exp_probs_b: Some(router_bias.clone()),
                    shared_gate: sh_gate.clone(),
                    shared_up: sh_up.clone(),
                    shared_down: sh_down.clone(),
                    gate_kind,
                    up_kind,
                    down_kind,
                    experts: sources,
                    static_hot_ids: vec![0, 1],
                    dynamic_vram_slots: 2,
                },
            )
            .expect("attach mixed-quant MoE layer");

            let x_in = deterministic_vec(7999, d, 0.3);
            let gpu_out = dev.forward_moe_layer(0, &x_in).expect("forward mixed-quant MoE");

            let x_norm = cpu_rms_norm(&x_in, &ffn_norm, cfg.layer_norm_rms_epsilon);
            let logits = cpu_matvec(&router_w, &x_norm, n_exp, d);
            let scores: Vec<f32> = logits.iter().map(|&v| cpu_sigmoid(v)).collect();
            let biased: Vec<f32> = scores.iter().zip(router_bias.iter()).map(|(&s, &b)| s + b).collect();
            let selected = DeepSeek41Device::route_experts_cpu(&cfg, &scores, &biased);

            let mut ref_out = vec![0.0f32; d];
            for (eid, weight) in selected {
                let g = cpu_quant_matvec(gate_kind, &gate_raw[eid], &x_norm, inter, d);
                let u = cpu_quant_matvec(up_kind, &up_raw[eid], &x_norm, inter, d);
                let h = cpu_clamped_swiglu(&g, &u, cfg.swiglu_clamp_exp);
                let dn = cpu_quant_matvec(down_kind, &down_raw[eid], &h, d, inter);
                for i in 0..d {
                    ref_out[i] += weight * dn[i];
                }
            }
            let sg = cpu_matvec(&sh_gate, &x_norm, inter, d);
            let su = cpu_matvec(&sh_up, &x_norm, inter, d);
            let sh = cpu_clamped_swiglu(&sg, &su, cfg.swiglu_clamp_shexp);
            let sdn = cpu_matvec(&sh_down, &sh, d, inter);
            for i in 0..d {
                ref_out[i] += sdn[i];
            }

            let max_rel_err = gpu_out
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0.0f32, f32::max);
            assert!(
                max_rel_err < 1e-3,
                "mixed IQ1_S gate/up + IQ2_XXS down MoE max_rel_err={max_rel_err}"
            );
        }

        #[test]
        fn memory_budget_planner_never_ooms_233gb_model() {
            // Real DeepSeek-V4.1-Flash-1214-UD-IQ1_S footprint:
            // 39 MoE layers * 384 experts, ~7.6 MB per expert (~114 GB total MoE)
            // + 110.6 GB Engram table (streamed on disk with 4 GiB L1 budget)
            // + ~14 GiB dense weights + KV cache
            let plan = DeepSeek41TierPlan::compute(
                39,
                384,
                7_600_000,                  // ~7.6 MB per expert
                14 * 1024 * 1024 * 1024,    // 14 GiB dense + KV in VRAM
                28 * 1024 * 1024 * 1024,    // 28 GiB VRAM budget (< 32 GiB RTX 5090)
                96 * 1024 * 1024 * 1024,    // 96 GiB RAM budget (< 125 GiB DDR5)
                DEFAULT_L1_BUDGET_BYTES,    // 4 GiB Engram L1
            );
            assert!(plan.estimated_vram_bytes <= 28 * 1024 * 1024 * 1024);
            assert!(plan.estimated_ram_bytes <= 96 * 1024 * 1024 * 1024);
            assert!(plan.vram_slots_per_layer >= 16);
            assert!(plan.ram_experts_per_layer > 0);
            assert!(plan.disk_experts_per_layer > 0);
            assert_eq!(
                plan.vram_static_per_layer + plan.ram_experts_per_layer + plan.disk_experts_per_layer,
                384
            );
        }

        #[test]
        fn hc_ffn_single_pass_mhc_and_sqrt_softplus_router_parity() {
            let mut cfg = make_2layer_moe_config();
            cfg.block_count = 1;
            cfg.expert_gating_func = 4; // SQRT_SOFTPLUS
            let d = cfg.embedding_length;
            let s = cfg.hyper_connection_count;
            let inter = cfg.expert_feed_forward_length;
            let n_exp = cfg.expert_count;

            let attn_layers = vec![make_attn_layer(&cfg, 800)];
            let mut dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), attn_layers, 8)
                .expect("init DeepSeek41Device");

            // Attach a Combined `hc_ffn_*` mHC on layer 0.
            let w_fn_host = deterministic_vec(8100, (2 * s + s * s) * s * d, 0.05);
            let b_pre_host = vec![0.4f32, -0.3, 0.1, -0.2];
            let b_post_host = vec![-0.5f32, 0.2, -0.1, 0.3];
            let b_res_host = vec![
                2.5f32, -1.5, -1.2, -0.8,
                -1.1, 2.2, -1.4, -0.9,
                -1.3, -1.0, 2.4, -1.2,
                -0.7, -1.2, -1.1, 2.3,
            ];
            let alpha_pre = 0.05f32;
            let alpha_post = 0.04f32;
            let alpha_res = 0.06f32;
            dev.layers[0].ffn_mhc = Some(DevMhc {
                norm: None,
                phi: DevMhcPhi::Combined(
                    device_tensor_from_f32(&dev.stream, &w_fn_host, 2 * s + s * s, s * d).unwrap(),
                ),
                b_pre: dev.stream.clone_htod(&b_pre_host).unwrap(),
                b_post: dev.stream.clone_htod(&b_post_host).unwrap(),
                b_res: dev.stream.clone_htod(&b_res_host).unwrap(),
                alpha_pre,
                alpha_post,
                alpha_res,
            });

            // Attach F32 MoE layer
            let kind = 0u32;
            let ffn_norm = vec![1.0f32; d];
            let router_w = deterministic_vec(8200, n_exp * d, 0.05);
            let router_bias = deterministic_vec(8201, n_exp, 0.5);
            let sh_gate = deterministic_vec(8202, inter * d, 0.03);
            let sh_up = deterministic_vec(8203, inter * d, 0.03);
            let sh_down = deterministic_vec(8204, d * inter, 0.03);
            let mut sources = Vec::with_capacity(n_exp);
            let mut gate_f32 = Vec::with_capacity(n_exp);
            let mut up_f32 = Vec::with_capacity(n_exp);
            let mut down_f32 = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let gf = deterministic_vec(8300 + e as u64, inter * d, 0.03);
                let uf = deterministic_vec(8400 + e as u64, inter * d, 0.03);
                let dnf = deterministic_vec(8500 + e as u64, d * inter, 0.03);
                let g: Vec<u8> = gf.iter().copied().flat_map(f32::to_le_bytes).collect();
                let u: Vec<u8> = uf.iter().copied().flat_map(f32::to_le_bytes).collect();
                let dn: Vec<u8> = dnf.iter().copied().flat_map(f32::to_le_bytes).collect();
                sources.push(DeepSeek41ExpertSource::Ram {
                    gate: g,
                    up: u,
                    down: dn,
                });
                gate_f32.push(gf);
                up_f32.push(uf);
                down_f32.push(dnf);
            }
            dev.attach_moe_layer(
                0,
                DeepSeek41MoeLayerHost {
                    ffn_norm: ffn_norm.clone(),
                    w_router: router_w.clone(),
                    exp_probs_b: Some(router_bias.clone()),
                    shared_gate: sh_gate.clone(),
                    shared_up: sh_up.clone(),
                    shared_down: sh_down.clone(),
                    gate_kind: kind,
                    up_kind: kind,
                    down_kind: kind,
                    experts: sources,
                    static_hot_ids: vec![0, 1],
                    dynamic_vram_slots: 2,
                },
            )
            .unwrap();

            let mut res_gpu = deterministic_vec(8600, s * d, 0.4);
            let res_in = res_gpu.clone();
            let pre_override = vec![0.6f32, 0.2, 0.15, 0.05];
            let ffn_h_pre_gpu = dev
                .forward_moe_and_mhc(0, &mut res_gpu, Some(&pre_override))
                .expect("forward_moe_and_mhc");

            // CPU reference for hc_ffn + sqrt_softplus MoE
            let unit_norm = vec![1.0f32; s * d];
            let x_norm = cpu_rms_norm(&res_in, &unit_norm, cfg.layer_norm_rms_epsilon);
            let all_lin = cpu_matvec(&w_fn_host, &x_norm, 2 * s + s * s, s * d);
            let h_pre_ref: Vec<f32> = (0..s)
                .map(|i| cpu_sigmoid(alpha_pre * all_lin[i] + b_pre_host[i]) + cfg.sinkhorn_epsilon)
                .collect();
            let h_post_ref: Vec<f32> = (0..s)
                .map(|i| 2.0 * cpu_sigmoid(alpha_post * all_lin[s + i] + b_post_host[i]))
                .collect();
            let res_raw: Vec<f32> = (0..s * s)
                .map(|i| alpha_res * all_lin[2 * s + i] + b_res_host[i])
                .collect();
            let h_res_ref = {
                let mut m = vec![0.0f32; s * s];
                for i in 0..s {
                    let row = &res_raw[i * s..(i + 1) * s];
                    let rmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut rsum = 0.0f32;
                    for j in 0..s {
                        m[i * s + j] = (row[j] - rmax).exp();
                        rsum += m[i * s + j];
                    }
                    for j in 0..s {
                        m[i * s + j] = m[i * s + j] / rsum + cfg.sinkhorn_epsilon;
                    }
                }
                for j in 0..s {
                    let csum: f32 = (0..s).map(|i| m[i * s + j]).sum::<f32>() + cfg.sinkhorn_epsilon;
                    for i in 0..s {
                        m[i * s + j] /= csum;
                    }
                }
                for _ in 1..cfg.sinkhorn_iterations {
                    for i in 0..s {
                        let rsum: f32 = (0..s).map(|j| m[i * s + j]).sum::<f32>() + cfg.sinkhorn_epsilon;
                        for j in 0..s {
                            m[i * s + j] /= rsum;
                        }
                    }
                    for j in 0..s {
                        let csum: f32 = (0..s).map(|i| m[i * s + j]).sum::<f32>() + cfg.sinkhorn_epsilon;
                        for i in 0..s {
                            m[i * s + j] /= csum;
                        }
                    }
                }
                m
            };
            for i in 0..s {
                assert!((ffn_h_pre_gpu[i] - h_pre_ref[i]).abs() < 1e-5);
            }
            let mut mixed = vec![0.0f32; d];
            for c in 0..d {
                for st in 0..s {
                    mixed[c] += pre_override[st] * res_in[st * d + c];
                }
            }
            let moe_xn = cpu_rms_norm(&mixed, &ffn_norm, cfg.layer_norm_rms_epsilon);
            let logits = cpu_matvec(&router_w, &moe_xn, n_exp, d);
            let scores: Vec<f32> = logits.iter().map(|&v| v.exp().ln_1p().sqrt()).collect();
            let biased: Vec<f32> = scores.iter().zip(router_bias.iter()).map(|(&a, &b)| a + b).collect();
            let selected = DeepSeek41Device::route_experts_cpu(&cfg, &scores, &biased);
            let mut moe_ref = vec![0.0f32; d];
            for (eid, w) in selected {
                let g = cpu_matvec(&gate_f32[eid], &moe_xn, inter, d);
                let u = cpu_matvec(&up_f32[eid], &moe_xn, inter, d);
                let h = cpu_clamped_swiglu(&g, &u, cfg.swiglu_clamp_exp);
                let dn = cpu_matvec(&down_f32[eid], &h, d, inter);
                for i in 0..d {
                    moe_ref[i] += w * dn[i];
                }
            }
            let sg = cpu_matvec(&sh_gate, &moe_xn, inter, d);
            let su = cpu_matvec(&sh_up, &moe_xn, inter, d);
            let sh = cpu_clamped_swiglu(&sg, &su, cfg.swiglu_clamp_shexp);
            let sdn = cpu_matvec(&sh_down, &sh, d, inter);
            for i in 0..d {
                moe_ref[i] += sdn[i];
            }
            let mut res_ref = vec![0.0f32; s * d];
            for dst in 0..s {
                for c in 0..d {
                    let mut acc = h_post_ref[dst] * moe_ref[c];
                    for src in 0..s {
                        acc += h_res_ref[src * s + dst] * res_in[src * d + c];
                    }
                    res_ref[dst * d + c] = acc;
                }
            }
            let max_err = res_gpu
                .iter()
                .zip(res_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "hc_ffn + sqrt_softplus max_err={max_err}");
        }

        #[test]
        fn engram_residual_gate_parity() {
            let mut cfg = make_2layer_moe_config();
            cfg.block_count = 1;
            let d = cfg.embedding_length;
            let s = cfg.hyper_connection_count;
            let ple_dim = 48usize;

            let attn_layers = vec![make_attn_layer(&cfg, 900)];
            let mut dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), attn_layers, 8)
                .expect("init DeepSeek41Device");

            let kv_host = deterministic_vec(9100, (s + 1) * d * ple_dim, 0.08);
            let gate_host = deterministic_vec(9101, s * d, 0.5);
            dev.layers[0].engram = Some(DevEngramLayer {
                kv: device_tensor_from_f32(&dev.stream, &kv_host, (s + 1) * d, ple_dim).unwrap(),
                gate: dev.stream.clone_htod(&gate_host).unwrap(),
            });
            dev.work.engram_in = dev.stream.alloc_zeros::<f32>(ple_dim).unwrap();

            let ple = deterministic_vec(9102, ple_dim, 0.6);
            let mut res_gpu = deterministic_vec(9103, s * d, 0.5);
            let res_in = res_gpu.clone();

            dev.apply_engram(0, &ple, &mut res_gpu).expect("apply_engram");

            // CPU reference matching llama.cpp deepseek41 build_engram
            let kv_out = cpu_matvec(&kv_host, &ple, (s + 1) * d, ple_dim);
            let value = &kv_out[s * d..(s + 1) * d];
            let unit = vec![1.0f32; d];
            let mut res_ref = res_in.clone();
            for st in 0..s {
                let x_s = &res_in[st * d..(st + 1) * d];
                let k_s = &kv_out[st * d..(st + 1) * d];
                let g_s = &gate_host[st * d..(st + 1) * d];
                let xn = cpu_rms_norm(x_s, &unit, cfg.layer_norm_rms_epsilon);
                let kn = cpu_rms_norm(k_s, &unit, cfg.layer_norm_rms_epsilon);
                let dot: f32 = (0..d).map(|i| xn[i] * kn[i] * g_s[i]).sum::<f32>() / (d as f32).sqrt();
                let mag = dot.abs().max(1e-6).sqrt();
                let signed = if dot >= 0.0 { mag } else { -mag };
                let gate = cpu_sigmoid(signed);
                for i in 0..d {
                    res_ref[st * d + i] += value[i] * gate;
                }
            }
            let max_err = res_gpu
                .iter()
                .zip(res_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "engram max_err={max_err}");
        }

        #[test]
        fn attn_sinks_and_grouped_low_rank_output_parity() {
            let mut cfg = make_2layer_moe_config();
            cfg.block_count = 1;
            let d = cfg.embedding_length;
            let s = cfg.hyper_connection_count;
            let h = cfg.head_count;
            let dv = cfg.value_length;

            // Construct a device with GroupedLowRank w_o (2 groups) and non-zero attn_sinks.
            let attn_layers = vec![make_attn_layer(&cfg, 950)];
            let mut dev = DeepSeek41Device::from_synthetic_f32(cfg.clone(), attn_layers, 8)
                .expect("init DeepSeek41Device");

            let group_count = 2usize;
            let group_width = (h * dv) / group_count;
            let lora_rank = 16usize;
            let out_a_host = deterministic_vec(9510, group_count * lora_rank * group_width, 0.05);
            let out_b_host = deterministic_vec(9511, d * group_count * lora_rank, 0.05);
            dev.layers[0].w_o = DevAttnOutput::GroupedLowRank {
                out_a: device_tensor_from_f32(
                    &dev.stream,
                    &out_a_host,
                    group_count * lora_rank,
                    group_width,
                )
                .unwrap(),
                out_b: device_tensor_from_f32(
                    &dev.stream,
                    &out_b_host,
                    d,
                    group_count * lora_rank,
                )
                .unwrap(),
                group_count,
                lora_rank,
            };
            dev.work.out_o_mid = dev.stream.alloc_zeros::<f32>(group_count * lora_rank).unwrap();
            let gids: Vec<i32> = (0..group_count as i32).collect();
            dev.work.group_ids = dev.stream.clone_htod(&gids).unwrap();

            // Run once without sinks, then with large positive sinks (which must attenuate attn_out).
            let res_init = deterministic_vec(9520, s * d, 0.4);
            let mut res_no_sink = res_init.clone();
            dev.forward_attention_and_mhc(0, 0, &mut res_no_sink).unwrap();

            let sinks_host = vec![20.0f32; h];
            dev.layers[0].attn_sinks = Some(dev.stream.clone_htod(&sinks_host).unwrap());
            let mut res_with_sink = res_init.clone();
            dev.forward_attention_and_mhc(0, 0, &mut res_with_sink).unwrap();

            // With sink = +20.0, softmax weight on real token is tiny (~exp(-20)), so output must differ significantly.
            let diff = res_no_sink
                .iter()
                .zip(res_with_sink.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff > 1e-3,
                "expected attn_sinks=+20 to noticeably attenuate attention output, got max diff={diff}"
            );

            // Verify GroupedLowRank matvec parity directly against CPU reference.
            let x_in = deterministic_vec(9530, h * dv, 0.5);
            dev.stream.memcpy_htod(&x_in, &mut dev.work.out_v).unwrap();
            let DevAttnOutput::GroupedLowRank {
                ref out_a,
                ref out_b,
                group_count,
                lora_rank,
            } = dev.layers[0].w_o
            else {
                unreachable!()
            };
            let w_i = out_a.width;
            let r_i = lora_rank as i32;
            let one = 1i32;
            let cfg_oa = LaunchConfig {
                grid_dim: (lora_rank as u32, group_count as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_oa = dev.stream.launch_builder(&dev.functions["matvec"]);
            args_oa
                .arg(&out_a.bytes)
                .arg(&out_a.kind)
                .arg(&dev.work.out_v)
                .arg(&mut dev.work.out_o_mid)
                .arg(&w_i)
                .arg(&r_i)
                .arg(&dev.work.group_ids)
                .arg(&one)
                .arg(&one);
            unsafe { args_oa.launch(cfg_oa) }.unwrap();
            DeepSeek41Device::launch_device_matvec(
                &dev.stream,
                &dev.functions["matvec"],
                out_b,
                &dev.work.out_o_mid,
                &mut dev.work.attn_out,
                d,
                group_count * lora_rank,
                &dev.work.moe_ids,
            )
            .unwrap();
            let mut gpu_o = vec![0.0f32; d];
            dev.stream.memcpy_dtoh(&dev.work.attn_out, &mut gpu_o).unwrap();

            let mut cpu_mid = vec![0.0f32; group_count * lora_rank];
            for g in 0..group_count {
                let wa_g = &out_a_host[g * lora_rank * group_width..(g + 1) * lora_rank * group_width];
                let xg = &x_in[g * group_width..(g + 1) * group_width];
                let mg = cpu_matvec(wa_g, xg, lora_rank, group_width);
                cpu_mid[g * lora_rank..(g + 1) * lora_rank].copy_from_slice(&mg);
            }
            let cpu_o = cpu_matvec(&out_b_host, &cpu_mid, d, group_count * lora_rank);
            let max_err = gpu_o
                .iter()
                .zip(cpu_o.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "GroupedLowRank matvec max_err={max_err}");
        }
    }
}
