use crate::autotune::bit1::Bit1Matrix;
use crate::autotune::overlay::{OverlayEntry, OverlayFile, VaultReader};
use crate::autotune::telemetry::{InputDomain, TelemetryStore};
use crate::autotune::{BIT1_BLOCK_COLS, VaultFingerprint, sidecar_paths};
use crate::gguf::{Gguf, VaultTensorLoc};
use crate::{Error, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// Policy controlling offline and idle 1-bit auto-tuning and live auto-healing.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TunePolicy {
    pub bottom_percentile: u8,
    pub dense_bottom_percentile: Option<u8>,
    pub moe_bottom_percentile: Option<u8>,
    pub min_tokens: u64,
    pub heal_spike_ratio: f32,
    pub heal_window_tokens: u32,
}

impl Default for TunePolicy {
    fn default() -> Self {
        Self {
            bottom_percentile: 25,
            dense_bottom_percentile: None,
            moe_bottom_percentile: None,
            min_tokens: 1024,
            heal_spike_ratio: 2.0,
            heal_window_tokens: 128,
        }
    }
}

impl TunePolicy {
    pub fn effective_dense_percentile(&self) -> u8 {
        self.dense_bottom_percentile
            .unwrap_or(self.bottom_percentile)
    }

    pub fn effective_moe_percentile(&self) -> u8 {
        self.moe_bottom_percentile.unwrap_or(self.bottom_percentile)
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(p) = self.dense_bottom_percentile
            && p > 90
        {
            return Err(Error::Invalid(format!(
                "TunePolicy::dense_bottom_percentile must be in 0..=90, got {p}"
            )));
        }
        if let Some(p) = self.moe_bottom_percentile
            && p > 90
        {
            return Err(Error::Invalid(format!(
                "TunePolicy::moe_bottom_percentile must be in 0..=90, got {p}"
            )));
        }
        if self.dense_bottom_percentile.is_none()
            && self.moe_bottom_percentile.is_none()
            && !(1..=90).contains(&self.bottom_percentile)
        {
            return Err(Error::Invalid(format!(
                "TunePolicy::bottom_percentile must be in 1..=90, got {}",
                self.bottom_percentile
            )));
        }
        let dense = self.effective_dense_percentile();
        let moe = self.effective_moe_percentile();
        if dense > 90 || moe > 90 {
            return Err(Error::Invalid(format!(
                "TunePolicy effective percentiles must be in 0..=90, got dense={dense}, moe={moe}"
            )));
        }
        if dense == 0 && moe == 0 {
            return Err(Error::Invalid(
                "TunePolicy requires at least one of dense or MoE effective percentile >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Summary returned by `tune_model` after building and atomically saving `.autotune.overlay`.
#[derive(Clone, Debug, Serialize)]
pub struct TuneReport {
    pub model_path: PathBuf,
    pub overlay_path: PathBuf,
    pub tokens_observed: u64,
    pub cold_dense_blocks: usize,
    pub total_dense_blocks: usize,
    pub cold_moe_experts: usize,
    pub total_moe_experts: usize,
    pub estimated_bytes_saved: u64,
}

/// Summary returned by `reset_model` after removing sidecar files.
#[derive(Clone, Debug, Serialize)]
pub struct ResetReport {
    pub model_path: PathBuf,
    pub removed_overlay: bool,
    pub removed_stats: bool,
}

/// Selects the coldest `bottom_percentile` indices from `scores`.
///
/// Returns sorted ascending original indices of the lowest
/// `k = (scores.len() * bottom_percentile as usize) / 100` items, breaking ties
/// deterministically by higher index. Returns an empty `Vec` if `scores.len() < 2`,
/// `k == 0`, or `k >= scores.len()`.
pub fn select_cold_indices(scores: &[f64], bottom_percentile: u8) -> Vec<usize> {
    if scores.len() < 2 {
        return Vec::new();
    }
    let k = scores
        .len()
        .saturating_mul(bottom_percentile as usize)
        / 100;
    if k == 0 || k >= scores.len() {
        return Vec::new();
    }

    let mut indexed: Vec<(usize, f64)> = scores.iter().copied().enumerate().collect();
    indexed.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    let mut selected: Vec<usize> = indexed.into_iter().take(k).map(|(idx, _)| idx).collect();
    selected.sort_unstable();
    selected
}

fn parse_block_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer = layer_str.parse::<usize>().ok()?;
    Some((layer, suffix))
}

fn dense_input_domain(suffix: &str) -> Option<InputDomain> {
    match suffix {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" => Some(InputDomain::AttnNorm),
        "attn_output.weight" => Some(InputDomain::AttnOut),
        "ffn_gate.weight" | "ffn_up.weight" => Some(InputDomain::FfnNorm),
        "ffn_down.weight" => Some(InputDomain::FfnDown),
        _ => None,
    }
}

fn is_moe_expert_suffix(suffix: &str) -> bool {
    matches!(
        suffix,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
    )
}

/// Runs the offline/idle auto-tuning pass for `model_path` using its verified
/// `.autotune.stats` telemetry sidecar, surgically reading only cold dense blocks
/// and cold MoE experts from the read-only `.gguf` Vault and atomically writing
/// `.autotune.overlay`.
pub fn tune_model(model_path: &Path, policy: &TunePolicy) -> Result<TuneReport> {
    policy.validate()?;
    let dense_pct = policy.effective_dense_percentile();
    let moe_pct = policy.effective_moe_percentile();

    let fingerprint = VaultFingerprint::from_file(model_path)?;
    let paths = sidecar_paths(model_path)?;
    let store = TelemetryStore::load_verified(&paths.stats, &fingerprint)?;

    let tokens_observed = store.total_tokens();
    if tokens_observed < policy.min_tokens {
        return Err(Error::Invalid(format!(
            "insufficient telemetry tokens observed ({tokens_observed}) to tune model; at least {} required",
            policy.min_tokens
        )));
    }

    let reader = VaultReader::open(model_path)?;
    let locations = Gguf::read_vault_locations(model_path)?;

    let mut sorted_names: Vec<String> = locations.keys().cloned().collect();
    sorted_names.sort();

    let mut entries = Vec::new();
    let mut cold_dense_blocks = 0usize;
    let mut total_dense_blocks = 0usize;
    let mut cold_moe_experts = 0usize;
    let mut total_moe_experts = 0usize;
    let mut estimated_bytes_saved = 0u64;

    // Collect eligible 3D MoE tensors grouped by layer so cold experts are selected once per layer.
    let mut moe_by_layer: BTreeMap<usize, Vec<(String, String, VaultTensorLoc)>> = BTreeMap::new();

    for name in sorted_names {
        let loc = &locations[&name];
        let Some((layer, suffix)) = parse_block_tensor(&name) else {
            continue;
        };
        if layer >= store.layer_count() {
            continue;
        }
        if crate::gguf::qtip_symbol_bits(loc.kind).is_some() {
            continue;
        }

        if let Some(domain) = dense_input_domain(suffix) {
            let [width, rows] = loc.dims[..] else {
                continue;
            };
            if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
                continue;
            }
            let energy = store.domain_energy(layer, domain);
            if energy.len() != width {
                continue;
            }

            let n_blocks = width / BIT1_BLOCK_COLS;
            total_dense_blocks += n_blocks;
            if dense_pct == 0 {
                continue;
            }

            let mut block_scores = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let start = b * BIT1_BLOCK_COLS;
                let sum: f64 = energy[start..start + BIT1_BLOCK_COLS].iter().sum();
                block_scores.push(sum);
            }

            let cold_indices = select_cold_indices(&block_scores, dense_pct);
            if cold_indices.is_empty() {
                continue;
            }

            let cold_blocks: Vec<u16> = cold_indices
                .iter()
                .map(|&b| {
                    u16::try_from(b)
                        .map_err(|_| Error::Invalid(format!("block index {b} exceeds u16::MAX")))
                })
                .collect::<Result<Vec<_>>>()?;

            let cold_tensor = reader.read_dense_col_blocks(&name, &cold_blocks)?;
            let orig_cold_bytes = cold_tensor.allocated_bytes();
            let weights_f32 = cold_tensor.to_f32_vec()?;

            let mut cold_energy = Vec::with_capacity(cold_indices.len() * BIT1_BLOCK_COLS);
            for &b in &cold_indices {
                let start = b * BIT1_BLOCK_COLS;
                cold_energy.extend_from_slice(&energy[start..start + BIT1_BLOCK_COLS]);
            }

            let bit1 = Bit1Matrix::quantize(
                &weights_f32,
                cold_indices.len() * BIT1_BLOCK_COLS,
                rows,
                &cold_energy,
            )?;
            estimated_bytes_saved = estimated_bytes_saved
                .saturating_add(orig_cold_bytes.saturating_sub(bit1.allocated_bytes()));
            cold_dense_blocks += cold_indices.len();

            let width_u32 = u32::try_from(width)
                .map_err(|_| Error::Invalid(format!("tensor width {width} exceeds u32::MAX")))?;
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| Error::Invalid(format!("tensor rows {rows} exceeds u32::MAX")))?;

            entries.push(OverlayEntry::DenseBlocks {
                tensor_name: name,
                width: width_u32,
                rows: rows_u32,
                cold_blocks,
                bit1,
            });
        } else if is_moe_expert_suffix(suffix) {
            let [width, rows, experts] = loc.dims[..] else {
                continue;
            };
            if width == 0 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 || experts < 2 {
                continue;
            }
            if store.expert_hits(layer).len() != experts {
                continue;
            }
            let suffix_owned = suffix.to_string();
            moe_by_layer
                .entry(layer)
                .or_default()
                .push((name, suffix_owned, loc.clone()));
        }
    }

    for (layer, tensors) in moe_by_layer {
        let hits = store.expert_hits(layer);
        total_moe_experts += hits.len();
        if moe_pct == 0 {
            continue;
        }
        let scores: Vec<f64> = hits.iter().map(|&h| h as f64).collect();
        let cold_indices = select_cold_indices(&scores, moe_pct);

        cold_moe_experts += cold_indices.len();

        if cold_indices.is_empty() {
            continue;
        }

        for (tensor_name, suffix, loc) in tensors {
            let width = loc.dims[0];
            let rows = loc.dims[1];
            let experts = loc.dims[2];

            let uniform_energy;
            let col_energy: &[f64] = match suffix.as_str() {
                "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
                    let dom = store.domain_energy(layer, InputDomain::FfnNorm);
                    if dom.len() == width {
                        dom
                    } else {
                        uniform_energy = vec![1.0f64; width];
                        &uniform_energy
                    }
                }
                _ => {
                    uniform_energy = vec![1.0f64; width];
                    &uniform_energy
                }
            };

            let mut cold_experts = Vec::with_capacity(cold_indices.len());
            for &exp_idx in &cold_indices {
                let exp_u16 = u16::try_from(exp_idx).map_err(|_| {
                    Error::Invalid(format!("expert index {exp_idx} exceeds u16::MAX"))
                })?;
                let exp_tensor = reader.read_moe_expert(&tensor_name, exp_idx)?;
                let orig_exp_bytes = exp_tensor.allocated_bytes();
                let weights_f32 = exp_tensor.to_f32_vec()?;
                let bit1 = Bit1Matrix::quantize(&weights_f32, width, rows, col_energy)?;
                estimated_bytes_saved = estimated_bytes_saved
                    .saturating_add(orig_exp_bytes.saturating_sub(bit1.allocated_bytes()));
                cold_experts.push((exp_u16, bit1));
            }

            let width_u32 = u32::try_from(width)
                .map_err(|_| Error::Invalid(format!("tensor width {width} exceeds u32::MAX")))?;
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| Error::Invalid(format!("tensor rows {rows} exceeds u32::MAX")))?;
            let total_experts_u32 = u32::try_from(experts)
                .map_err(|_| Error::Invalid(format!("expert count {experts} exceeds u32::MAX")))?;

            entries.push(OverlayEntry::MoeExperts {
                tensor_name,
                width: width_u32,
                rows: rows_u32,
                total_experts: total_experts_u32,
                cold_experts,
            });
        }
    }

    let overlay = OverlayFile {
        fingerprint,
        tuned_after_tokens: tokens_observed,
        entries,
    };
    overlay.save_atomic(&paths.overlay)?;

    Ok(TuneReport {
        model_path: model_path.to_path_buf(),
        overlay_path: paths.overlay,
        tokens_observed,
        cold_dense_blocks,
        total_dense_blocks,
        cold_moe_experts,
        total_moe_experts,
        estimated_bytes_saved,
    })
}

fn remove_if_exists(path: &Path) -> Result<bool> {
    match fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

/// Removes the `.autotune.overlay` sidecar for `model_path`, and also removes
/// `.autotune.stats` unless `keep_stats` is `true`. Never modifies the base `.gguf` Vault.
pub fn reset_model(model_path: &Path, keep_stats: bool) -> Result<ResetReport> {
    let paths = sidecar_paths(model_path)?;
    let removed_overlay = remove_if_exists(&paths.overlay)?;
    let removed_stats = if keep_stats {
        false
    } else {
        remove_if_exists(&paths.stats)?
    };
    Ok(ResetReport {
        model_path: model_path.to_path_buf(),
        removed_overlay,
        removed_stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::{
        VaultFingerprint,
        overlay::{OverlayEntry, OverlayFile},
        sidecar_paths,
        telemetry::{InputDomain, LayerTelemetrySpec, TelemetryStore},
    };
    use std::fs;
    use std::path::Path;

    fn build_tunable_gguf(path: &Path) {
        // Layer 0 with:
        // - token_embd.weight [512, 8] (sensitive -> MUST skip)
        // - output.weight [512, 8] (sensitive -> MUST skip)
        // - blk.0.attn_norm.weight [512] (1D norm -> MUST skip)
        // - blk.0.attn_q.weight [512, 4] (eligible: 2 blocks of 256)
        // - blk.0.attn_k.weight [256, 4] (width < 512 -> MUST skip)
        // - blk.0.attn_v.weight [384, 4] (384 % 256 != 0 -> MUST skip)
        // - blk.0.ffn_gate_inp.weight [512, 4] (router -> MUST skip)
        // - blk.0.ffn_gate_exps.weight [256, 4, 4] (MoE -> eligible)
        // - blk.0.ffn_up_exps.weight [256, 4, 4] (MoE -> eligible)
        // - blk.0.ffn_down_exps.weight [256, 4, 4] (MoE -> eligible)
        let tensors: &[(&str, &[u64])] = &[
            ("token_embd.weight", &[512, 8]),
            ("output.weight", &[512, 8]),
            ("blk.0.attn_norm.weight", &[512]),
            ("blk.0.attn_q.weight", &[512, 4]),
            ("blk.0.attn_k.weight", &[256, 4]),
            ("blk.0.attn_v.weight", &[384, 4]),
            ("blk.0.ffn_gate_inp.weight", &[512, 4]),
            ("blk.0.ffn_gate_exps.weight", &[256, 4, 4]),
            ("blk.0.ffn_up_exps.weight", &[256, 4, 4]),
            ("blk.0.ffn_down_exps.weight", &[256, 4, 4]),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for (k, v_str) in [("general.architecture", "qwen3moe")] {
            bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
            bytes.extend_from_slice(k.as_bytes());
            bytes.extend_from_slice(&8u32.to_le_bytes());
            bytes.extend_from_slice(&(v_str.len() as u64).to_le_bytes());
            bytes.extend_from_slice(v_str.as_bytes());
        }
        let blk_key = b"qwen3moe.block_count";
        bytes.extend_from_slice(&(blk_key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(blk_key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());

        let mut data = Vec::new();
        for &(name, dims) in tensors {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for i in 0..dims.iter().product::<u64>() {
                data.extend_from_slice(&(((i % 19) as f32 - 9.0) * 0.1).to_le_bytes());
            }
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn skips_narrow_unaligned_and_sensitive_tensors_and_resets_cleanly() {
        let model = std::env::temp_dir().join(format!("palito-tune-{}.gguf", std::process::id()));
        build_tunable_gguf(&model);
        let paths = sidecar_paths(&model).unwrap();
        let fp = VaultFingerprint::from_file(&model).unwrap();

        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 512,
                attn_out_cols: 512,
                ffn_norm_cols: 512,
                ffn_down_cols: 256,
                experts: 4,
            }],
            128,
        );
        // Make block 0 of AttnNorm hot (energy 100.0) and block 1 cold (energy 0.01)
        let mut act = vec![10.0f32; 512];
        act[256..512].fill(0.1);
        store.record_domain_batch(0, InputDomain::AttnNorm, &act, 512, 1);
        // Make expert 2 the coldest (0 hits), experts 0, 1, 3 hot
        store.record_moe_hits(0, &[0, 0, 1, 1, 3, 3]);
        store.finish_tokens(1024);
        store.save_atomic(&paths.stats).unwrap();

        let policy = TunePolicy {
            bottom_percentile: 50,
            min_tokens: 1024,
            ..TunePolicy::default()
        };
        let report = tune_model(&model, &policy).unwrap();
        assert_eq!(report.cold_dense_blocks, 1); // block 1 of blk.0.attn_q.weight only
        assert_eq!(report.total_dense_blocks, 2);
        assert_eq!(report.cold_moe_experts, 2); // 50% of 4 experts -> 2 coldest (experts 2 and 3 tie-broken)
        assert_eq!(report.total_moe_experts, 4);
        assert!(report.estimated_bytes_saved > 0);
        assert!(paths.overlay.exists());

        // Verify the saved overlay contains the exact expected entries and cold indices.
        let overlay = OverlayFile::load_verified(&paths.overlay, &fp).unwrap();
        assert_eq!(overlay.tuned_after_tokens, 1024);
        assert_eq!(overlay.entries.len(), 4); // attn_q + 3 MoE projections
        let mut dense_names = Vec::new();
        let mut moe_names = Vec::new();
        for entry in &overlay.entries {
            match entry {
                OverlayEntry::DenseBlocks {
                    tensor_name,
                    cold_blocks,
                    ..
                } => {
                    dense_names.push(tensor_name.as_str());
                    assert_eq!(cold_blocks, &[1]);
                }
                OverlayEntry::MoeExperts {
                    tensor_name,
                    cold_experts,
                    ..
                } => {
                    moe_names.push(tensor_name.as_str());
                    let exp_ids: Vec<u16> = cold_experts.iter().map(|(id, _)| *id).collect();
                    assert_eq!(exp_ids, vec![2, 3]);
                }
            }
        }
        assert_eq!(dense_names, vec!["blk.0.attn_q.weight"]);
        assert_eq!(
            moe_names,
            vec![
                "blk.0.ffn_down_exps.weight",
                "blk.0.ffn_gate_exps.weight",
                "blk.0.ffn_up_exps.weight",
            ]
        );

        // Reset with keep_stats = true removes overlay only
        let r1 = reset_model(&model, true).unwrap();
        assert!(r1.removed_overlay);
        assert!(!r1.removed_stats);
        assert!(!paths.overlay.exists());
        assert!(paths.stats.exists());

        // Full reset removes stats too
        let r2 = reset_model(&model, false).unwrap();
        assert!(!r2.removed_overlay);
        assert!(r2.removed_stats);
        assert!(!paths.stats.exists());

        let _ = fs::remove_file(&model);
    }

    #[test]
    fn tune_rejects_insufficient_observed_tokens() {
        let model =
            std::env::temp_dir().join(format!("palito-tune-low-{}.gguf", std::process::id()));
        build_tunable_gguf(&model);
        let paths = sidecar_paths(&model).unwrap();
        let fp = VaultFingerprint::from_file(&model).unwrap();
        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 512,
                attn_out_cols: 512,
                ffn_norm_cols: 512,
                ffn_down_cols: 256,
                experts: 4,
            }],
            128,
        );
        store.finish_tokens(64);
        store.save_atomic(&paths.stats).unwrap();

        let err = tune_model(&model, &TunePolicy::default()).unwrap_err();
        assert!(err.to_string().contains("64"), "{err}");
        assert!(err.to_string().contains("1024"), "{err}");

        let _ = reset_model(&model, false);
        let _ = fs::remove_file(&model);
    }

    #[test]
    fn select_cold_indices_handles_ties_and_edge_cases() {
        // Tie-breaking deterministically by higher index, returned sorted ascending.
        assert_eq!(select_cold_indices(&[2.0, 2.0, 0.0, 2.0], 50), vec![2, 3]);
        assert_eq!(select_cold_indices(&[5.0, 5.0, 5.0, 5.0], 25), vec![3]);
        assert_eq!(
            select_cold_indices(&[10.0, 1.0, 20.0, 2.0, 30.0, 3.0], 50),
            vec![1, 3, 5]
        );
        // Edge cases: len < 2, k == 0, k >= len.
        assert!(select_cold_indices(&[], 50).is_empty());
        assert!(select_cold_indices(&[1.0], 50).is_empty());
        assert!(select_cold_indices(&[1.0, 2.0], 25).is_empty()); // k = (2*25)/100 = 0
        assert!(select_cold_indices(&[1.0, 2.0], 100).is_empty()); // k = 2 >= len
    }

    #[test]
    fn tune_rejects_invalid_percentile_and_stale_fingerprint() {
        let model =
            std::env::temp_dir().join(format!("palito-tune-val-{}.gguf", std::process::id()));
        build_tunable_gguf(&model);
        let paths = sidecar_paths(&model).unwrap();
        let fp = VaultFingerprint::from_file(&model).unwrap();
        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 512,
                attn_out_cols: 512,
                ffn_norm_cols: 512,
                ffn_down_cols: 256,
                experts: 4,
            }],
            128,
        );
        store.finish_tokens(1024);
        store.save_atomic(&paths.stats).unwrap();

        let bad_low = TunePolicy {
            bottom_percentile: 0,
            ..TunePolicy::default()
        };
        assert!(tune_model(&model, &bad_low).is_err());

        let bad_high = TunePolicy {
            bottom_percentile: 91,
            ..TunePolicy::default()
        };
        assert!(tune_model(&model, &bad_high).is_err());

        // Modify Vault file so stats fingerprint becomes stale.
        let mut bytes = fs::read(&model).unwrap();
        bytes.push(0x00);
        fs::write(&model, bytes).unwrap();
        let err = tune_model(&model, &TunePolicy::default()).unwrap_err();
        assert!(
            err.to_string().contains("Vault fingerprint mismatch"),
            "{err}"
        );

        let _ = reset_model(&model, false);
        let _ = fs::remove_file(&model);
    }

    #[test]
    fn decoupled_moe_and_dense_percentiles_allow_moe_only_and_dense_only_tuning() {
        let model = std::env::temp_dir().join(format!(
            "palito-tune-decoupled-{}.gguf",
            std::process::id()
        ));
        build_tunable_gguf(&model);
        let paths = sidecar_paths(&model).unwrap();
        let fp = VaultFingerprint::from_file(&model).unwrap();

        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 512,
                attn_out_cols: 512,
                ffn_norm_cols: 512,
                ffn_down_cols: 256,
                experts: 4,
            }],
            128,
        );
        let mut act = vec![10.0f32; 512];
        act[256..512].fill(0.1);
        store.record_domain_batch(0, InputDomain::AttnNorm, &act, 512, 1);
        store.record_moe_hits(0, &[0, 0, 1, 1, 3, 3]);
        store.finish_tokens(1024);
        store.save_atomic(&paths.stats).unwrap();

        // 1. MoE-only: dense = Some(0), moe = Some(50)
        let moe_only = TunePolicy {
            bottom_percentile: 25,
            dense_bottom_percentile: Some(0),
            moe_bottom_percentile: Some(50),
            min_tokens: 1024,
            ..TunePolicy::default()
        };
        assert_eq!(moe_only.effective_dense_percentile(), 0);
        assert_eq!(moe_only.effective_moe_percentile(), 50);
        let r_moe = tune_model(&model, &moe_only).unwrap();
        assert_eq!(r_moe.cold_dense_blocks, 0);
        assert_eq!(r_moe.total_dense_blocks, 2);
        assert_eq!(r_moe.cold_moe_experts, 2);
        assert_eq!(r_moe.total_moe_experts, 4);
        let ov_moe = OverlayFile::load_verified(&paths.overlay, &fp).unwrap();
        assert!(
            ov_moe
                .entries
                .iter()
                .all(|e| matches!(e, OverlayEntry::MoeExperts { .. }))
        );
        assert_eq!(ov_moe.entries.len(), 3);

        // 2. Dense-only: dense = Some(50), moe = Some(0)
        let dense_only = TunePolicy {
            bottom_percentile: 25,
            dense_bottom_percentile: Some(50),
            moe_bottom_percentile: Some(0),
            min_tokens: 1024,
            ..TunePolicy::default()
        };
        assert_eq!(dense_only.effective_dense_percentile(), 50);
        assert_eq!(dense_only.effective_moe_percentile(), 0);
        let r_dense = tune_model(&model, &dense_only).unwrap();
        assert_eq!(r_dense.cold_dense_blocks, 1);
        assert_eq!(r_dense.total_dense_blocks, 2);
        assert_eq!(r_dense.cold_moe_experts, 0);
        assert_eq!(r_dense.total_moe_experts, 4);
        let ov_dense = OverlayFile::load_verified(&paths.overlay, &fp).unwrap();
        assert!(
            ov_dense
                .entries
                .iter()
                .all(|e| matches!(e, OverlayEntry::DenseBlocks { .. }))
        );
        assert_eq!(ov_dense.entries.len(), 1);

        // 3. Invalid: both 0 or any > 90
        let both_zero = TunePolicy {
            dense_bottom_percentile: Some(0),
            moe_bottom_percentile: Some(0),
            ..TunePolicy::default()
        };
        assert!(matches!(
            tune_model(&model, &both_zero),
            Err(Error::Invalid(_))
        ));

        let dense_too_high = TunePolicy {
            dense_bottom_percentile: Some(91),
            moe_bottom_percentile: Some(50),
            ..TunePolicy::default()
        };
        assert!(matches!(
            tune_model(&model, &dense_too_high),
            Err(Error::Invalid(_))
        ));

        let moe_too_high = TunePolicy {
            dense_bottom_percentile: Some(0),
            moe_bottom_percentile: Some(91),
            ..TunePolicy::default()
        };
        assert!(matches!(
            tune_model(&model, &moe_too_high),
            Err(Error::Invalid(_))
        ));

        let _ = reset_model(&model, false);
        let _ = fs::remove_file(&model);
    }
}
