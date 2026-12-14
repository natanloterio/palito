//! 3-tier dense layer-by-layer offloading (VRAM → Pinned Host RAM → SSD)
//! with double-buffered asynchronous PCIe streaming.

use crate::{Error, Result};
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use std::{
    ffi::c_void,
    fs,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::{Arc, Mutex},
};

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

#[derive(Clone)]
pub struct SsdMatrixSource {
    pub file: Arc<Mutex<fs::File>>,
    pub file_offset: u64,
    pub len: usize,
}

pub enum HostSlabBacking {
    Pinned {
        ptr: *mut u8,
        len: usize,
    },
    Pageable(Vec<u8>),
    Ssd {
        sources: Vec<SsdMatrixSource>,
    },
}

// SAFETY: `Pinned` memory allocated via `cuMemHostAlloc(..., CU_MEMHOSTALLOC_PORTABLE)`
// is host-accessible from any thread and freed only in `Drop` when uniquely owned.
unsafe impl Send for HostSlabBacking {}
unsafe impl Sync for HostSlabBacking {}

impl Drop for HostSlabBacking {
    fn drop(&mut self) {
        if let HostSlabBacking::Pinned { ptr, .. } = self {
            if !ptr.is_null() {
                unsafe {
                    let _ = sys::cuMemFreeHost((*ptr) as *mut c_void);
                }
                *ptr = std::ptr::null_mut();
            }
        }
    }
}

impl HostSlabBacking {
    /// Allocates pinned host memory via `cuMemHostAlloc` (portable), falling back
    /// cleanly to pageable `Vec<u8>` if pinned allocation fails or `try_pinned == false`.
    pub fn alloc_host(len: usize, try_pinned: bool) -> Self {
        if try_pinned && len > 0 {
            let mut raw: *mut c_void = std::ptr::null_mut();
            let status = unsafe {
                sys::cuMemHostAlloc(&mut raw, len, sys::CU_MEMHOSTALLOC_PORTABLE)
            };
            if status == sys::cudaError_enum::CUDA_SUCCESS && !raw.is_null() {
                unsafe {
                    std::ptr::write_bytes(raw.cast::<u8>(), 0, len);
                }
                return Self::Pinned {
                    ptr: raw.cast::<u8>(),
                    len,
                };
            }
        }
        Self::Pageable(vec![0u8; len])
    }

    pub fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Pinned { ptr, len } => Some(unsafe { std::slice::from_raw_parts(*ptr, *len) }),
            Self::Pageable(v) => Some(v.as_slice()),
            Self::Ssd { .. } => None,
        }
    }

    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Pinned { ptr, len } => {
                Some(unsafe { std::slice::from_raw_parts_mut(*ptr, *len) })
            }
            Self::Pageable(v) => Some(v.as_mut_slice()),
            Self::Ssd { .. } => None,
        }
    }
}

pub struct OffloadedLayerSlab {
    pub layout: LayerSlabLayout,
    pub backing: HostSlabBacking,
}

impl OffloadedLayerSlab {
    pub fn from_ram_bytes(layout: LayerSlabLayout, bytes: Vec<u8>, try_pinned: bool) -> Self {
        debug_assert_eq!(bytes.len(), layout.total_bytes);
        if try_pinned {
            let mut backing = HostSlabBacking::alloc_host(bytes.len(), true);
            if let HostSlabBacking::Pinned { .. } = backing {
                if let Some(dst) = backing.as_mut_slice() {
                    dst.copy_from_slice(&bytes);
                }
                return Self { layout, backing };
            }
        }
        Self {
            layout,
            backing: HostSlabBacking::Pageable(bytes),
        }
    }

    pub fn from_ssd(layout: LayerSlabLayout, sources: Vec<SsdMatrixSource>) -> Self {
        debug_assert_eq!(layout.spans.len(), sources.len());
        Self {
            layout,
            backing: HostSlabBacking::Ssd { sources },
        }
    }

    /// Populates `dst[..self.layout.total_bytes]` with this layer's contiguous slab bytes.
    pub fn copy_into_host_buf(&self, dst: &mut [u8]) -> Result<()> {
        let total = self.layout.total_bytes;
        if dst.len() < total {
            return Err(invalid(format!(
                "host bounce buffer too small ({} < {total})",
                dst.len()
            )));
        }
        match &self.backing {
            HostSlabBacking::Pinned { ptr, len } => {
                let src = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                dst[..total].copy_from_slice(&src[..total]);
                Ok(())
            }
            HostSlabBacking::Pageable(v) => {
                dst[..total].copy_from_slice(&v[..total]);
                Ok(())
            }
            HostSlabBacking::Ssd { sources } => {
                for (span, src) in self.layout.spans.iter().zip(sources.iter()) {
                    let mut guard = src
                        .file
                        .lock()
                        .map_err(|_| invalid("poisoned SSD file mutex"))?;
                    guard.seek(SeekFrom::Start(src.file_offset))?;
                    guard.read_exact(&mut dst[span.offset..span.offset + span.len])?;
                }
                Ok(())
            }
        }
    }
}

/// Double-buffered asynchronous PCIe layer streaming runtime.
pub struct LayerStreamRuntime {
    gpu_layers: usize,
    slabs: Vec<OffloadedLayerSlab>,
    staging: [CudaSlice<u8>; 2],
    dma_stream: Arc<CudaStream>,
    dma_done: [CudaEvent; 2],
    compute_done: [CudaEvent; 2],
    slot_used: [bool; 2],
    bounce_host: [HostSlabBacking; 2],
}

impl LayerStreamRuntime {
    pub fn new(
        ctx: &Arc<CudaContext>,
        gpu_layers: usize,
        slabs: Vec<OffloadedLayerSlab>,
        slot_bytes: usize,
    ) -> Result<Self> {
        let dma_stream = ctx
            .new_stream()
            .map_err(|e| Error::Backend(format!("layer_offload dma_stream: {e}")))?;
        let alloc_slot = |stream: &Arc<CudaStream>| -> Result<CudaSlice<u8>> {
            stream
                .alloc_zeros::<u8>(slot_bytes.max(1))
                .map_err(|e| Error::Backend(format!("layer_offload staging alloc: {e}")))
        };
        let staging = [alloc_slot(&dma_stream)?, alloc_slot(&dma_stream)?];
        let flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let mk_ev = || -> Result<CudaEvent> {
            ctx.new_event(flags)
                .map_err(|e| Error::Backend(format!("layer_offload event: {e}")))
        };
        let dma_done = [mk_ev()?, mk_ev()?];
        let compute_done = [mk_ev()?, mk_ev()?];
        let needs_bounce = slabs
            .iter()
            .any(|s| matches!(s.backing, HostSlabBacking::Ssd { .. }));
        let bounce_len = if needs_bounce { slot_bytes } else { 0 };
        let bounce_host = [
            HostSlabBacking::alloc_host(bounce_len, true),
            HostSlabBacking::alloc_host(bounce_len, true),
        ];
        Ok(Self {
            gpu_layers,
            slabs,
            staging,
            dma_stream,
            dma_done,
            compute_done,
            slot_used: [false, false],
            bounce_host,
        })
    }

    #[inline]
    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    #[inline]
    pub fn total_layers(&self) -> usize {
        self.gpu_layers + self.slabs.len()
    }

    #[inline]
    pub fn slot_for_layer(gpu_layers: usize, layer_idx: usize) -> usize {
        (layer_idx - gpu_layers) % 2
    }

    /// Asynchronously prefetches `layer_idx` (`>= gpu_layers`) into its ping-pong VRAM slot.
    pub fn prefetch_layer(&mut self, layer_idx: usize) -> Result<()> {
        let rel = layer_idx
            .checked_sub(self.gpu_layers)
            .ok_or_else(|| invalid("prefetch_layer called for resident GPU layer"))?;
        let slab = self
            .slabs
            .get(rel)
            .ok_or_else(|| invalid("prefetch_layer index out of bounds"))?;
        let slot = rel % 2;

        if self.slot_used[slot] {
            self.dma_stream
                .wait(&self.compute_done[slot])
                .map_err(|e| Error::Backend(format!("layer_offload wait compute_done: {e}")))?;
        }

        let total = slab.layout.total_bytes;
        let host_ptr: *const c_void = match &slab.backing {
            HostSlabBacking::Pinned { ptr, .. } => (*ptr).cast::<c_void>(),
            HostSlabBacking::Pageable(v) => v.as_ptr().cast::<c_void>(),
            HostSlabBacking::Ssd { .. } => {
                // Ensure previous DMA using this bounce buffer completed before overwriting it.
                if self.slot_used[slot] {
                    self.dma_done[slot]
                        .synchronize()
                        .map_err(|e| Error::Backend(format!("layer_offload bounce sync: {e}")))?;
                }
                let dst = self.bounce_host[slot]
                    .as_mut_slice()
                    .ok_or_else(|| invalid("bounce buffer not host-backed"))?;
                slab.copy_into_host_buf(dst)?;
                dst.as_ptr().cast::<c_void>()
            }
        };

        let (dst_ptr, _guard) = self.staging[slot].device_ptr(&self.dma_stream);
        let status = unsafe {
            sys::cuMemcpyHtoDAsync_v2(dst_ptr, host_ptr, total, self.dma_stream.cu_stream())
        };
        if status != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(Error::Backend(format!(
                "layer_offload cuMemcpyHtoDAsync_v2 failed: {status:?}"
            )));
        }
        self.dma_done[slot]
            .record(&self.dma_stream)
            .map_err(|e| Error::Backend(format!("layer_offload record dma_done: {e}")))?;
        Ok(())
    }

    /// Makes `compute_stream` wait for `layer_idx`'s DMA transfer and returns
    /// `(staging_base_device_ptr, &LayerSlabLayout)`.
    pub fn wait_and_bind_layer(
        &self,
        layer_idx: usize,
        compute_stream: &CudaStream,
    ) -> Result<(u64, &LayerSlabLayout)> {
        let rel = layer_idx
            .checked_sub(self.gpu_layers)
            .ok_or_else(|| invalid("wait_and_bind_layer called for resident GPU layer"))?;
        let slab = self
            .slabs
            .get(rel)
            .ok_or_else(|| invalid("wait_and_bind_layer index out of bounds"))?;
        let slot = rel % 2;
        compute_stream
            .wait(&self.dma_done[slot])
            .map_err(|e| Error::Backend(format!("layer_offload wait dma_done: {e}")))?;
        let (ptr, _guard) = self.staging[slot].device_ptr(compute_stream);
        Ok((ptr, &slab.layout))
    }

    /// Records completion of `layer_idx` on `compute_stream` so its staging slot can be reused.
    pub fn mark_layer_done(
        &mut self,
        layer_idx: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let rel = layer_idx
            .checked_sub(self.gpu_layers)
            .ok_or_else(|| invalid("mark_layer_done called for resident GPU layer"))?;
        let slot = rel % 2;
        self.compute_done[slot]
            .record(compute_stream)
            .map_err(|e| Error::Backend(format!("layer_offload record compute_done: {e}")))?;
        self.slot_used[slot] = true;
        Ok(())
    }
}

/// Adaptive LRU expert cache table mapping `expert_id -> vram_slot`.
/// Used by MoE backends to keep hot experts resident in VRAM and stream
/// only cache-miss experts over PCIe instead of entire MoE layers.
pub struct MoeExpertCache {
    capacity: usize,
    /// `slot_of_expert[e] = Some(slot)` when expert `e` is resident in VRAM.
    slot_of_expert: Vec<Option<usize>>,
    /// `expert_in_slot[slot] = Some(e)` for the expert currently occupying `slot`.
    expert_in_slot: Vec<Option<usize>>,
    /// Monotonic last-used timestamp per slot for LRU eviction.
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

    /// Resolves a batch of `k` expert IDs (for one token) into VRAM cache slot indices.
    /// Ensures none of the experts needed by the same token evict each other,
    /// returning `(slot_ids, misses_to_upload: Vec<(expert_id, slot)>)`.
    pub fn resolve_token(&mut self, expert_ids: &[i32]) -> (Vec<i32>, Vec<(usize, usize)>) {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;

        // First pass: mark all hits with the current tick so they are protected from eviction.
        let mut slot_ids = vec![-1i32; expert_ids.len()];
        for (i, &eid_i32) in expert_ids.iter().enumerate() {
            let eid = eid_i32 as usize;
            if let Some(slot) = self.slot_of_expert.get(eid).copied().flatten() {
                self.last_used[slot] = tick;
                slot_ids[i] = slot as i32;
                self.hits += 1;
            }
        }

        // Second pass: allocate LRU slots for misses (skipping slots pinned at `tick`).
        let mut uploads = Vec::new();
        for (i, &eid_i32) in expert_ids.iter().enumerate() {
            if slot_ids[i] >= 0 {
                continue;
            }
            let eid = eid_i32 as usize;
            // Handle duplicate expert IDs within the same token gracefully.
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

    #[test]
    fn pageable_slab_roundtrips_aligned_matrices() {
        let layout = build_layer_slab_layout(&[(16, 8), (24, 12)], 256);
        let mut bytes = vec![0u8; layout.total_bytes];
        bytes[0..16].fill(0xAA);
        bytes[256..280].fill(0x55);
        let slab = OffloadedLayerSlab::from_ram_bytes(layout.clone(), bytes.clone(), false);
        let mut out = vec![0u8; layout.total_bytes];
        slab.copy_into_host_buf(&mut out).unwrap();
        assert_eq!(out, bytes);
    }

    #[test]
    fn ssd_slab_reads_deferred_slices_into_bounce_buffer() {
        let path = std::env::temp_dir().join(format!("palito-ssd-slab-{}.bin", std::process::id()));
        let mut raw = vec![0u8; 600];
        raw[10..26].fill(0x11);
        raw[300..324].fill(0x22);
        fs::write(&path, &raw).unwrap();
        let file = Arc::new(Mutex::new(fs::File::open(&path).unwrap()));

        let layout = build_layer_slab_layout(&[(16, 8), (24, 12)], 256);
        let sources = vec![
            SsdMatrixSource { file: Arc::clone(&file), file_offset: 10, len: 16 },
            SsdMatrixSource { file: Arc::clone(&file), file_offset: 300, len: 24 },
        ];
        let slab = OffloadedLayerSlab::from_ssd(layout.clone(), sources);
        let mut out = vec![0u8; layout.total_bytes];
        slab.copy_into_host_buf(&mut out).unwrap();
        assert!(out[0..16].iter().all(|&b| b == 0x11));
        assert!(out[256..280].iter().all(|&b| b == 0x22));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn slot_index_for_zero_gpu_layers_and_single_offloaded_layer() {
        assert_eq!(LayerStreamRuntime::slot_for_layer(0, 0), 0);
        assert_eq!(LayerStreamRuntime::slot_for_layer(0, 1), 1);
        assert_eq!(LayerStreamRuntime::slot_for_layer(0, 2), 0);
        assert_eq!(LayerStreamRuntime::slot_for_layer(3, 3), 0);
    }

    #[test]
    fn moe_expert_cache_lru_hits_misses_and_no_self_eviction() {
        let mut cache = MoeExpertCache::new(16, 4);
        let (slots1, up1) = cache.resolve_token(&[2, 5, 9]);
        assert_eq!(slots1, vec![0, 1, 2]);
        assert_eq!(up1, vec![(2, 0), (5, 1), (9, 2)]);
        assert_eq!((cache.hits, cache.misses), (0, 3));

        // Second token hits 2 and 9, misses 11 -> goes to free slot 3.
        let (slots2, up2) = cache.resolve_token(&[9, 2, 11]);
        assert_eq!(slots2, vec![2, 0, 3]);
        assert_eq!(up2, vec![(11, 3)]);
        assert_eq!((cache.hits, cache.misses), (2, 4));

        // Third token misses 15 -> evicts LRU slot 1 (expert 5), not 0/2/3.
        let (slots3, up3) = cache.resolve_token(&[2, 15]);
        assert_eq!(slots3, vec![0, 1]);
        assert_eq!(up3, vec![(15, 1)]);
    }
}
