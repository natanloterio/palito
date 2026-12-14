//! 3-tier dense layer-by-layer offloading (VRAM → Pinned Host RAM → SSD)
//! with double-buffered asynchronous PCIe streaming.

use crate::{Error, Result};
use std::path::Path;

fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(format!("CUDA layer offload: {}", msg.into()))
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

/// Plans how dense transformer layers `0..layer_bytes.len()` are split across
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

    // Fast path: all layers fit in VRAM and caller did not force fewer GPU layers.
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

/// Computes an aligned contiguous slab layout for a layer's packed weight matrices
/// so the entire layer transfers in one `cuMemcpyHtoDAsync` call.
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

/// Returns available host RAM in bytes minus `safety_margin_bytes` (Linux `/proc/meminfo`).
pub fn available_host_ram_bytes(safety_margin_bytes: u64) -> u64 {
    let Ok(text) = std::fs::read_to_string(Path::new("/proc/meminfo")) else {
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
        // VRAM = 450 -> 200 for 2 staging slots, 250 left -> 2 GPU layers.
        // RAM = 350 -> 3 RAM layers. Remaining 3 -> SSD.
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
}
