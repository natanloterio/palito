//! CUDA-specific 3-tier offloading backing (`cuMemHostAlloc` pinned RAM,
//! pageable fallback, SSD deferred reads) and double-buffered PCIe `LayerStreamRuntime`.
//! Backend-agnostic planner and `MoeExpertCache` live in `crate::offload`.

pub use crate::offload::{
    LayerSlabLayout, LayerTierPlan, MatrixSpan, MoeExpertCache, SsdMatrixSource,
    available_host_ram_bytes, build_layer_slab_layout, plan_layer_tiers,
};

use crate::{Error, Result};
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};
use std::{
    ffi::c_void,
    io::{Read, Seek, SeekFrom},
    sync::Arc,
};

fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(format!("CUDA layer offload: {}", msg.into()))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, sync::Mutex};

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
}
