//! Backend-agnostic 3-tier offloading planner and adaptive LRU MoE Expert Cache.
//! Shared across CUDA (VRAM → Pinned RAM → SSD), Metal (Unified RAM → SSD),
//! and future GPU backends.

use crate::{Error, Result};
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};

fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(format!("layer offload: {}", msg.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerTierPlan {
    pub gpu_layers: usize,
    pub ram_layers: usize,
    pub ssd_layers: usize,
    pub staging_slot_bytes: u64,
}

impl LayerTierPlan {
    pub fn is_all_gpu(&self) -> bool {
        self.ram_layers == 0 && self.ssd_layers == 0
    }
}

/// Plans how transformer layers `0..layer_bytes.len()` are split across
/// VRAM (resident), host RAM (pinned/pageable), and SSD (`Storage::DeferredPacked`).
pub fn plan_layer_tiers(
    layer_bytes: &[u64],
    vram_available: u64,
    ram_available: u64,
    forced_gpu_layers: Option<usize>,
) -> Result<LayerTierPlan> {
    let total = layer_bytes.len();
    if total == 0 {
        return Ok(LayerTierPlan {
            gpu_layers: 0,
            ram_layers: 0,
            ssd_layers: 0,
            staging_slot_bytes: 0,
        });
    }

    let total_weight_bytes: u64 = layer_bytes.iter().copied().fold(0u64, u64::saturating_add);
    let clamped_forced = forced_gpu_layers.map(|n| n.min(total));

    if clamped_forced.is_none_or(|n| n == total) && total_weight_bytes <= vram_available {
        return Ok(LayerTierPlan {
            gpu_layers: total,
            ram_layers: 0,
            ssd_layers: 0,
            staging_slot_bytes: 0,
        });
    }

    let max_layer_bytes = layer_bytes.iter().copied().max().unwrap_or(0);
    let staging_total = max_layer_bytes.saturating_mul(2);
    if staging_total > vram_available {
        return Err(invalid(format!(
            "VRAM available ({vram_available} bytes) cannot fit 2 staging slots ({staging_total} bytes)"
        )));
    }
    let resident_budget = vram_available - staging_total;

    let gpu_layers = if let Some(forced) = clamped_forced {
        let forced_bytes: u64 = layer_bytes[..forced]
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add);
        if forced_bytes > resident_budget {
            return Err(invalid(format!(
                "forced --gpu-layers {forced} needs {forced_bytes} bytes + {staging_total} staging bytes > {vram_available} VRAM available"
            )));
        }
        forced
    } else {
        let mut used = 0u64;
        let mut count = 0usize;
        for &b in layer_bytes {
            if used.saturating_add(b) <= resident_budget {
                used = used.saturating_add(b);
                count += 1;
            } else {
                break;
            }
        }
        count
    };

    let mut ram_used = 0u64;
    let mut ram_layers = 0usize;
    for &b in &layer_bytes[gpu_layers..] {
        if ram_used.saturating_add(b) <= ram_available {
            ram_used = ram_used.saturating_add(b);
            ram_layers += 1;
        } else {
            break;
        }
    }
    let ssd_layers = total - gpu_layers - ram_layers;

    Ok(LayerTierPlan {
        gpu_layers,
        ram_layers,
        ssd_layers,
        staging_slot_bytes: max_layer_bytes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixSpan {
    pub offset: usize,
    pub len: usize,
    pub kind: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSlabLayout {
    pub spans: Vec<MatrixSpan>,
    pub total_bytes: usize,
}

/// Computes an aligned contiguous slab layout for a layer's packed weight matrices.
pub fn build_layer_slab_layout(matrices: &[(usize, u32)], align: usize) -> LayerSlabLayout {
    let align = align.max(1);
    let mut offset = 0usize;
    let mut spans = Vec::with_capacity(matrices.len());
    for &(len, kind) in matrices {
        let rem = offset % align;
        if rem != 0 {
            offset += align - rem;
        }
        spans.push(MatrixSpan { offset, len, kind });
        offset += len;
    }
    let rem = offset % align;
    if rem != 0 {
        offset += align - rem;
    }
    LayerSlabLayout {
        spans,
        total_bytes: offset,
    }
}

/// RAM budget for offloaded MoE experts when the user sets none: available RAM minus
/// 4 GiB, or `None` (no limit) where available RAM cannot be read.
pub fn default_expert_ram_limit() -> Option<u64> {
    Some(available_host_ram_bytes(4 << 30)).filter(|&bytes| bytes > 0)
}

/// Returns available host RAM in bytes minus `safety_margin_bytes` (Linux `/proc/meminfo`).
pub fn available_host_ram_bytes(safety_margin_bytes: u64) -> u64 {
    let Ok(text) = fs::read_to_string(Path::new("/proc/meminfo")) else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            return kb.saturating_mul(1024).saturating_sub(safety_margin_bytes);
        }
    }
    0
}

#[derive(Clone)]
pub struct SsdMatrixSource {
    pub file: Arc<Mutex<fs::File>>,
    pub file_offset: u64,
    pub len: usize,
}

/// Adaptive LRU expert cache table mapping `expert_id -> cache_slot`.
/// Used by CUDA (VRAM ↔ RAM/SSD) and Metal (Unified RAM ↔ SSD) MoE backends.
pub struct MoeExpertCache {
    capacity: usize,
    slot_of_expert: Vec<Option<usize>>,
    expert_in_slot: Vec<Option<usize>>,
    last_used: Vec<u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl MoeExpertCache {
    pub fn new(num_experts: usize, capacity: usize) -> Self {
        let cap = capacity.clamp(1, num_experts.max(1));
        Self {
            capacity: cap,
            slot_of_expert: vec![None; num_experts],
            expert_in_slot: vec![None; cap],
            last_used: vec![0; cap],
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Resolves a batch of `k` expert IDs (for one token) into cache slot indices.
    /// Protects all experts needed by the same token from evicting each other,
    /// returning `(slot_ids, misses_to_upload: Vec<(expert_id, slot)>)`.
    pub fn resolve_token(&mut self, expert_ids: &[i32]) -> (Vec<i32>, Vec<(usize, usize)>) {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;

        let mut slot_ids = vec![-1i32; expert_ids.len()];
        for (i, &eid_i32) in expert_ids.iter().enumerate() {
            let eid = eid_i32 as usize;
            if let Some(slot) = self.slot_of_expert.get(eid).copied().flatten() {
                self.last_used[slot] = tick;
                slot_ids[i] = slot as i32;
                self.hits += 1;
            }
        }

        let mut uploads = Vec::new();
        for (i, &eid_i32) in expert_ids.iter().enumerate() {
            if slot_ids[i] >= 0 {
                continue;
            }
            let eid = eid_i32 as usize;
            if let Some(slot) = self.slot_of_expert.get(eid).copied().flatten() {
                slot_ids[i] = slot as i32;
                continue;
            }
            self.misses += 1;
            let victim = self
                .expert_in_slot
                .iter()
                .position(|e| e.is_none())
                .unwrap_or_else(|| {
                    self.last_used
                        .iter()
                        .enumerate()
                        .min_by_key(|&(_, &ts)| ts)
                        .map(|(s, _)| s)
                        .unwrap_or(0)
                });
            if let Some(old_eid) = self.expert_in_slot[victim].take() {
                self.slot_of_expert[old_eid] = None;
            }
            self.expert_in_slot[victim] = Some(eid);
            self.slot_of_expert[eid] = Some(victim);
            self.last_used[victim] = tick;
            slot_ids[i] = victim as i32;
            uploads.push((eid, victim));
        }

        (slot_ids, uploads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_layers_fit_in_vram_returns_zero_staging() {
        let layers = vec![100u64; 4];
        let plan = plan_layer_tiers(&layers, 500, 1000, None).unwrap();
        assert_eq!(
            plan,
            LayerTierPlan {
                gpu_layers: 4,
                ram_layers: 0,
                ssd_layers: 0,
                staging_slot_bytes: 0,
            }
        );
        assert!(plan.is_all_gpu());
    }

    #[test]
    fn partial_vram_splits_across_vram_ram_and_ssd() {
        let layers = vec![100u64; 8];
        let plan = plan_layer_tiers(&layers, 450, 350, None).unwrap();
        assert_eq!(
            plan,
            LayerTierPlan {
                gpu_layers: 2,
                ram_layers: 3,
                ssd_layers: 3,
                staging_slot_bytes: 100,
            }
        );
        assert!(!plan.is_all_gpu());
    }

    #[test]
    fn forced_gpu_layers_clamps_above_total_and_errors_when_over_vram() {
        let layers = vec![100u64; 4];
        let clamped = plan_layer_tiers(&layers, 500, 1000, Some(99)).unwrap();
        assert_eq!(clamped.gpu_layers, 4);
        assert_eq!(clamped.staging_slot_bytes, 0);

        let err = plan_layer_tiers(&layers, 350, 1000, Some(3)).unwrap_err();
        assert!(err.to_string().contains("forced --gpu-layers 3"));
    }

    #[test]
    fn zero_gpu_layers_and_single_offloaded_layer_plans() {
        let layers = vec![100u64; 4];
        let zero = plan_layer_tiers(&layers, 500, 500, Some(0)).unwrap();
        assert_eq!(zero.gpu_layers, 0);
        assert_eq!(zero.ram_layers, 4);
        assert_eq!(zero.ssd_layers, 0);
        assert_eq!(zero.staging_slot_bytes, 100);

        let one = plan_layer_tiers(&layers, 500, 500, Some(3)).unwrap();
        assert_eq!(one.gpu_layers, 3);
        assert_eq!(one.ram_layers, 1);
        assert_eq!(one.ssd_layers, 0);
    }

    #[test]
    fn slab_layout_aligns_each_matrix_to_256_bytes() {
        let layout = build_layer_slab_layout(&[(100, 8), (300, 12), (17, 14)], 256);
        assert_eq!(layout.spans.len(), 3);
        assert_eq!(layout.spans[0], MatrixSpan { offset: 0, len: 100, kind: 8 });
        assert_eq!(layout.spans[1], MatrixSpan { offset: 256, len: 300, kind: 12 });
        assert_eq!(layout.spans[2], MatrixSpan { offset: 768, len: 17, kind: 14 });
        assert_eq!(layout.total_bytes, 1024);
    }

    #[test]
    fn moe_expert_cache_lru_hits_misses_and_no_self_eviction() {
        let mut cache = MoeExpertCache::new(16, 4);
        let (slots1, up1) = cache.resolve_token(&[2, 5, 9]);
        assert_eq!(slots1, vec![0, 1, 2]);
        assert_eq!(up1, vec![(2, 0), (5, 1), (9, 2)]);
        assert_eq!((cache.hits, cache.misses), (0, 3));

        let (slots2, up2) = cache.resolve_token(&[9, 2, 11]);
        assert_eq!(slots2, vec![2, 0, 3]);
        assert_eq!(up2, vec![(11, 3)]);
        assert_eq!((cache.hits, cache.misses), (2, 4));

        let (slots3, up3) = cache.resolve_token(&[2, 15]);
        assert_eq!(slots3, vec![0, 1]);
        assert_eq!(up3, vec![(15, 1)]);
    }
}
