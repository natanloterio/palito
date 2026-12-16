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
    Error, Result,
    cuda::{
        CompileOptions, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig,
        PushKernelArg, cache,
        engram_store::{EngramBackingStore, EngramGatherStats, EngramRowFormat},
        failure, nvrtc, sys,
    },
    gguf::{GgufType, Storage, Tensor},
    transformer::DeepSeek41Config,
};
use std::{collections::HashMap, path::Path, sync::Arc};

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
    "ds41_indexer_norm_store_f32",
    "ds41_indexer_score_f32",
    "ds41_indexer_select_topk_f32",
    "ds41_csa2_mla_attend_f32",
];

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

struct DevMhc {
    norm: CudaSlice<f32>,
    phi_pre: CudaSlice<f32>,
    phi_post: CudaSlice<f32>,
    phi_res: CudaSlice<f32>,
    b_pre: CudaSlice<f32>,
    b_post: CudaSlice<f32>,
    b_res: CudaSlice<f32>,
    alpha_pre: f32,
    alpha_post: f32,
    alpha_res: f32,
}

struct DevAttnLayer {
    kv_source_layer: Option<usize>,
    indexer_source_layer: Option<usize>,
    mhc: DevMhc,
    attn_norm: CudaSlice<f32>,
    w_q_a: CudaSlice<f32>,
    q_a_norm: CudaSlice<f32>,
    w_q_abs: CudaSlice<f32>,
    w_q_rope: CudaSlice<f32>,
    w_kv_a: Option<CudaSlice<f32>>,
    kv_a_norm: Option<CudaSlice<f32>>,
    w_uv: CudaSlice<f32>,
    w_o: CudaSlice<f32>,
    idx_w_q: CudaSlice<f32>,
    idx_w_weights: CudaSlice<f32>,
    idx_w_k: Option<CudaSlice<f32>>,
    idx_k_norm: Option<CudaSlice<f32>>,
    /// `[max_seq_len, kv_lora_rank + rope_dim]` compressed KV latent + k_rope cache (`f32`).
    latent_cache: Option<CudaSlice<f32>>,
    /// `[max_seq_len, indexer_key_length]` sparse indexer key cache (`f32`).
    idx_k_cache: Option<CudaSlice<f32>>,
    /// `[max_seq_len]` selected token indices for the current position (owned when `indexer_source_layer.is_none()`).
    sel_indices: Option<CudaSlice<i32>>,
    /// `[1]` selected token count for the current position.
    sel_count_d: Option<CudaSlice<i32>>,
    last_sel_count: usize,
}

struct DeepSeek41Work {
    res_in: CudaSlice<f32>,
    res_out: CudaSlice<f32>,
    mhc_x_norm: CudaSlice<f32>,
    mhc_pre_lin: CudaSlice<f32>,
    mhc_post_lin: CudaSlice<f32>,
    mhc_res_lin: CudaSlice<f32>,
    h_pre: CudaSlice<f32>,
    h_post: CudaSlice<f32>,
    h_res: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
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
    out_v: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
}

/// CUDA runtime for `deepseek41` 4-stream Sinkhorn-20 mHC + CSA2/MLA + Sparse Indexer.
pub struct DeepSeek41Device {
    config: DeepSeek41Config,
    max_seq_len: usize,
    _cuda: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    layers: Vec<DevAttnLayer>,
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
    let ptx = cache::compile(
        cache_dir,
        include_str!("deepseek41.cu"),
        CompileOptions {
            fmad: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?;
    let module = cuda.load_module(ptx).map_err(failure)?;
    let mut functions = HashMap::with_capacity(DEEPSEEK41_KERNELS.len());
    for &name in DEEPSEEK41_KERNELS {
        functions.insert(name, module.load_function(name).map_err(failure)?);
    }
    Ok(functions)
}

impl DeepSeek41Device {
    /// Initializes a `DeepSeek41Device` on CUDA device 0 from host `f32` attention + mHC weights.
    #[allow(dead_code)]
    pub(crate) fn from_synthetic_f32(
        config: DeepSeek41Config,
        layers_host: Vec<DeepSeek41AttnLayerWeightsHost>,
        max_seq_len: usize,
    ) -> Result<Self> {
        nvrtc::ensure_libraries().map_err(Error::Backend)?;
        if config.hyper_connection_count == 0 || config.hyper_connection_count > 8 {
            return Err(Error::Invalid(format!(
                "deepseek41 hyper_connection_count must be in 1..=8, got {}",
                config.hyper_connection_count
            )));
        }
        if layers_host.len() != config.block_count {
            return Err(Error::Invalid(format!(
                "deepseek41 expected {} layers, got {}",
                config.block_count,
                layers_host.len()
            )));
        }
        if max_seq_len == 0 {
            return Err(Error::Invalid("deepseek41 max_seq_len must be > 0".into()));
        }

        let cuda = CudaContext::new(0).map_err(failure)?;
        let stream = cuda.default_stream();
        let functions = compile_deepseek41_functions(&cuda, None)?;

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
                    Some(upload(w)?),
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
                        Some(upload(wk)?),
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
                mhc: DevMhc {
                    norm: upload(&lw.mhc.norm)?,
                    phi_pre: upload(&lw.mhc.phi_pre)?,
                    phi_post: upload(&lw.mhc.phi_post)?,
                    phi_res: upload(&lw.mhc.phi_res)?,
                    b_pre: upload(&lw.mhc.b_pre)?,
                    b_post: upload(&lw.mhc.b_post)?,
                    b_res: upload(&lw.mhc.b_res)?,
                    alpha_pre: lw.mhc.alpha_pre,
                    alpha_post: lw.mhc.alpha_post,
                    alpha_res: lw.mhc.alpha_res,
                },
                attn_norm: upload(&lw.attn_norm)?,
                w_q_a: upload(&lw.w_q_a)?,
                q_a_norm: upload(&lw.q_a_norm)?,
                w_q_abs: upload(&lw.w_q_abs)?,
                w_q_rope: upload(&lw.w_q_rope)?,
                w_kv_a,
                kv_a_norm,
                w_uv: upload(&lw.w_uv)?,
                w_o: upload(&lw.w_o)?,
                idx_w_q: upload(&lw.idx_w_q)?,
                idx_w_weights: upload(&lw.idx_w_weights)?,
                idx_w_k,
                idx_k_norm,
                latent_cache,
                idx_k_cache,
                sel_indices,
                sel_count_d,
                last_sel_count: 0,
            });
        }

        let work = DeepSeek41Work {
            res_in: alloc_f32(s * d)?,
            res_out: alloc_f32(s * d)?,
            mhc_x_norm: alloc_f32(s * d)?,
            mhc_pre_lin: alloc_f32(s)?,
            mhc_post_lin: alloc_f32(s)?,
            mhc_res_lin: alloc_f32(s * s)?,
            h_pre: alloc_f32(s)?,
            h_post: alloc_f32(s)?,
            h_res: alloc_f32(s * s)?,
            mixed: alloc_f32(d)?,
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
            out_v: alloc_f32(h * dv)?,
            attn_out: alloc_f32(d)?,
        };

        Ok(Self {
            config,
            max_seq_len,
            _cuda: cuda,
            stream,
            functions,
            layers,
            work,
            engram: None,
        })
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

    fn launch_matvec(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        w: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let r_i = rows as i32;
        let c_i = cols as i32;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(8), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(func);
        args.arg(w).arg(x).arg(y).arg(&r_i).arg(&c_i);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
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
        let rope_base = self.config.rope_freq_base;
        let rope_scale = self.config.rope_scaling_factor;

        let f_rms = &self.functions["ds41_rms_norm_f32"];
        let f_mv = &self.functions["ds41_matvec_f32"];

        // 1. mHC RMSNorm + dynamic projections + Sinkhorn-20 (all in pure f32)
        {
            let l = &self.layers[layer];
            Self::launch_rms_norm(
                &self.stream,
                f_rms,
                &self.work.res_in,
                &l.mhc.norm,
                &mut self.work.mhc_x_norm,
                s * d,
                rms_eps,
            )?;
            Self::launch_matvec(
                &self.stream,
                f_mv,
                &l.mhc.phi_pre,
                &self.work.mhc_x_norm,
                &mut self.work.mhc_pre_lin,
                s,
                s * d,
            )?;
            Self::launch_matvec(
                &self.stream,
                f_mv,
                &l.mhc.phi_post,
                &self.work.mhc_x_norm,
                &mut self.work.mhc_post_lin,
                s,
                s * d,
            )?;
            Self::launch_matvec(
                &self.stream,
                f_mv,
                &l.mhc.phi_res,
                &self.work.mhc_x_norm,
                &mut self.work.mhc_res_lin,
                s * s,
                s * d,
            )?;

            let s_i = s as i32;
            let iters_i = self.config.sinkhorn_iterations as i32;
            let sh_eps = self.config.sinkhorn_epsilon;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = self
                .stream
                .launch_builder(&self.functions["ds41_mhc_sinkhorn20_f32"]);
            args.arg(&self.work.mhc_pre_lin)
                .arg(&self.work.mhc_post_lin)
                .arg(&self.work.mhc_res_lin)
                .arg(&l.mhc.b_pre)
                .arg(&l.mhc.b_post)
                .arg(&l.mhc.b_res)
                .arg(&l.mhc.alpha_pre)
                .arg(&l.mhc.alpha_post)
                .arg(&l.mhc.alpha_res)
                .arg(&mut self.work.h_pre)
                .arg(&mut self.work.h_post)
                .arg(&mut self.work.h_res)
                .arg(&s_i)
                .arg(&iters_i)
                .arg(&sh_eps);
            unsafe { args.launch(cfg) }.map_err(failure)?;

            // 2. mHC Pre-Mix -> mixed [D]
            let d_i = d as i32;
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
                .arg(&self.work.h_pre)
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
            Self::launch_matvec(
                &self.stream,
                f_mv,
                &l.w_q_a,
                &self.work.x_attn,
                &mut self.work.q_a,
                rq,
                d,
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
            Self::launch_matvec(
                &self.stream,
                f_mv,
                &l.w_q_abs,
                &self.work.q_a_norm,
                &mut self.work.q_abs,
                h * rkv,
                rq,
            )?;
            Self::launch_matvec(
                &self.stream,
                f_mv,
                &l.w_q_rope,
                &self.work.q_a_norm,
                &mut self.work.q_rope,
                h * dr,
                rq,
            )?;
        }

        // 4. KV Latent Cache (own or shared from kv_source_layer) + RoPE
        let kv_source = self.layers[layer].kv_source_layer;
        let kv_layer = kv_source.unwrap_or(layer);
        let pos_i = pos as i32;
        let h_i = h as i32;
        let rkv_i = rkv as i32;
        let dr_i = dr as i32;

        if kv_source.is_none() {
            let l = &mut self.layers[layer];
            let w_kv_a = l.w_kv_a.as_ref().unwrap();
            let kv_a_norm = l.kv_a_norm.as_ref().unwrap();
            let latent_cache = l.latent_cache.as_mut().unwrap();
            Self::launch_matvec(
                &self.stream,
                &self.functions["ds41_matvec_f32"],
                w_kv_a,
                &self.work.x_attn,
                &mut self.work.kv_a,
                rkv + dr,
                d,
            )?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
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
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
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
        }

        // 5. Sparse Indexer + Sliding Window Selection (own or shared from indexer_source_layer)
        let idx_source = self.layers[layer].indexer_source_layer;
        let idx_layer = idx_source.unwrap_or(layer);
        let sel_count_host = if idx_source.is_none() {
            let l = &mut self.layers[layer];
            let idx_w_k = l.idx_w_k.as_ref().unwrap();
            let idx_k_norm = l.idx_k_norm.as_ref().unwrap();
            let idx_k_cache = l.idx_k_cache.as_mut().unwrap();
            let sel_indices = l.sel_indices.as_mut().unwrap();
            let sel_count_d = l.sel_count_d.as_mut().unwrap();

            Self::launch_matvec(
                &self.stream,
                &self.functions["ds41_matvec_f32"],
                idx_w_k,
                &self.work.x_attn,
                &mut self.work.idx_k_raw,
                id,
                d,
            )?;
            let id_i = id as i32;
            let cfg1 = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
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

            Self::launch_matvec(
                &self.stream,
                &self.functions["ds41_matvec_f32"],
                &l.idx_w_q,
                &self.work.q_a_norm,
                &mut self.work.idx_q,
                ih * id,
                rq,
            )?;
            Self::launch_matvec(
                &self.stream,
                &self.functions["ds41_matvec_f32"],
                &l.idx_w_weights,
                &self.work.x_attn,
                &mut self.work.idx_w,
                ih,
                d,
            )?;

            let n_vis = pos + 1;
            let win_start = n_vis.saturating_sub(self.config.sliding_window);
            if win_start > self.config.indexer_top_k {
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
        } else {
            let expected = self.layers[idx_layer].last_sel_count;
            self.layers[layer].last_sel_count = expected;
            expected
        };

        // 6. CSA2 Indexed Absorbed MLA Attention + Fused W_uv + W_o
        {
            let latent_cache = self.layers[kv_layer]
                .latent_cache
                .as_ref()
                .ok_or_else(|| Error::Invalid("kv_source_layer has no latent_cache".into()))?;
            let sel_indices = self.layers[idx_layer]
                .sel_indices
                .as_ref()
                .ok_or_else(|| Error::Invalid("indexer_source_layer has no sel_indices".into()))?;
            let sel_count_d = self.layers[idx_layer]
                .sel_count_d
                .as_ref()
                .ok_or_else(|| Error::Invalid("indexer_source_layer has no sel_count_d".into()))?;
            let l = &self.layers[layer];

            let kl_i = self.config.key_length as i32;
            let dv_i = dv as i32;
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
                .arg(&l.w_uv)
                .arg(sel_indices)
                .arg(sel_count_d)
                .arg(&mut self.work.out_v)
                .arg(&rkv_i)
                .arg(&dr_i)
                .arg(&kl_i)
                .arg(&dv_i);
            unsafe { args_attn.launch(cfg_attn) }.map_err(failure)?;

            Self::launch_matvec(
                &self.stream,
                &self.functions["ds41_matvec_f32"],
                &l.w_o,
                &self.work.out_v,
                &mut self.work.attn_out,
                d,
                h * dv,
            )?;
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

        Ok(sel_count_host)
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
            let max_v = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut m: Vec<f32> = raw.iter().map(|&v| (v - max_v).exp()).collect();
            for _ in 0..iters {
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
                        .map(|i| cpu_sigmoid(w.mhc.alpha_pre * pre_lin[i] + w.mhc.b_pre[i]))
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

                    // 7. mHC post-mix
                    let mut next_res = vec![0.0f32; s * d];
                    for i in 0..s {
                        for c in 0..d {
                            let mut acc = h_post[i] * attn_out[c];
                            for j in 0..s {
                                acc += h_res[i * s + j] * res_cpu[j * d + c];
                            }
                            next_res[i * d + c] = acc;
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
}
