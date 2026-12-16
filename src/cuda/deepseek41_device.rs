//! DeepSeek-V4.1-Flash-1214 (`deepseek41`) device runtime components.
//!
//! Currently provides [`DeepSeek41EngramRuntime`], which streams rows from the 110.6 GB
//! `IQ4_NL` `per_layer_token_embd.weight` Engram/PLE table (`256 x 768,022,850`, `144 B/row`)
//! via [`EngramBackingStore`] using 64-bit (`u64`) byte offsets, bounded L1 caching, and
//! batched `io_uring` / `pread` I/O — never loading the full table into host RAM.

use crate::{
    Error, Result,
    cuda::engram_store::{EngramBackingStore, EngramGatherStats, EngramRowFormat},
    gguf::{GgufType, Storage, Tensor},
    transformer::DeepSeek41Config,
};
use std::path::Path;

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
}
