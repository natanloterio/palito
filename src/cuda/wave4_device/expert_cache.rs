//! Hot/cold MoE expert placement for memory-capped runs (`--memory-limit`).
//!
//! Every expert of an offloaded layer lives in page-locked, device-mapped host
//! memory, so a kernel can read any expert over PCIe without a host round trip.
//! A fixed number of VRAM slots per layer caches the experts the router picks
//! most often. The MoE kernels take a per-expert pointer table
//! (`w4_matvec_fast_ptrs`), which points either at a VRAM slot or at the mapped
//! host copy; promotions only rewrite that table, so the forward pass never
//! waits on the host to learn which experts were picked.

use super::expert_prefetch::{IN_HOST, IN_VRAM, place_experts};
use super::expert_tier::{TierLayerLayout, TierTensorLayout, align_up_256};
use crate::cuda::split_memory::MappedHostBuffer;
use crate::cuda::{CudaContext, CudaSlice, CudaStream, ExpertSpanLoader, failure};
use crate::expert_io::ReadSpan;
use crate::expert_ram::{ExpertKey, Lease};
use crate::gguf::{Storage, Tensor};
use crate::{Result, transformer::invalid};
use cudarc::driver::{CudaEvent, DevicePtr};
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Count of live `ExpertLayerCache` instances whose VRAM cache does not hold
/// every expert (`n_slots < n_expert`).
static PARTIAL_EXPERT_LAYERS: AtomicUsize = AtomicUsize::new(0);

/// Returns true when at least one live offloaded expert layer caches fewer
/// than all of its experts in VRAM.
pub(in crate::cuda) fn has_partial_expert_cache() -> bool {
    PARTIAL_EXPERT_LAYERS.load(Ordering::Relaxed) > 0
}

/// Maximum number of experts promoted into VRAM across all layers in one
/// 16-token rebalance window, bounding per-window PCIe H2D transfer time.
pub(super) const MAX_SWAPS_PER_WINDOW: usize = 160;

/// Prompt tokens per `MAX_SWAPS_PER_WINDOW` promotions, so that a long prompt adapts the
/// cache as much in a few large chunks as in many of this size.
const TOKENS_PER_SWAP_WINDOW: usize = 512;

/// Most experts to promote after a step that routed `tokens` tokens.
pub(super) fn window_swap_limit(tokens: usize) -> usize {
    MAX_SWAPS_PER_WINDOW * (tokens / TOKENS_PER_SWAP_WINDOW).max(1)
}

/// `u64`s of `FewCache` in qwen4exp_few_moe.cu.
pub(super) const GPU_CACHE_WORDS: usize = 16;
/// What the kernels' scores of a layer add up to after many tokens: 8 experts per token, and
/// each token takes 1% off (`FEW_SCORE_DECAY`).
const GPU_SCORE_SUM: f32 = 800.0;

/// Slow EWMA decay with frequent rebalances (`REBALANCE_EVERY_TOKENS = 16`).
const DECAY: f32 = 0.95;

/// Hysteresis for replacing a resident expert (`victim`) with an uncached expert
/// (`incoming`): requires `score[incoming] >= HYST_RATIO * score[victim] + HYST_MIN`.
const HYST_RATIO: f32 = 1.05;
const HYST_MIN: f32 = 0.05;

/// Candidate promotion of `incoming` (host) into `victim`'s VRAM slot in `layer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SwapProposal {
    pub layer: usize,
    pub rank: usize,
    pub incoming: usize,
    pub victim: usize,
    pub gain: f32,
    pub victim_prior: u16,
}

/// Host backing store for one offloaded expert tensor.
pub(super) enum HostStore {
    /// All `n_expert` experts live in a single device-mapped pinned host buffer.
    Full(MappedHostBuffer<u8>),
    /// Experts stay on SSD and are faulted into `ExpertTier`'s bounded pinned RAM cache.
    /// Cold entries in `OffloadTensor::ptrs` are `0` (never a stale RAM pointer).
    Tiered {
        file_idx: usize,
        file_offset: u64,
        slot_offset: usize,
    },
}

/// One `[width, rows, n_expert]` expert tensor (gate, up, fused gate_up or down).
pub(super) struct OffloadTensor {
    host: HostStore,
    host_ptrs: Vec<u64>,
    slots: Option<CudaSlice<u8>>,
    slots_dptr: u64,
    pub expert_bytes: usize,
    pub kind: i32,
    pub width: i32,
    pub rows: i32,
    /// `[n_expert]` device pointers handed to `w4_matvec_fast_ptrs` (`Full` mode) or
    /// VRAM-only base pointer table with `0` for cold experts (`Tiered` mode).
    pub ptrs: CudaSlice<u64>,
    ptrs_dptr: u64,
    /// `[n_expert]` device pointers for zero-slot doorbell execution: resident
    /// experts point to their VRAM slot, cold experts point to `zero_dptr`.
    host_zptrs: Vec<u64>,
    pub zptrs: CudaSlice<u64>,
    zptrs_dptr: u64,
    zero_dptr: u64,
}

impl OffloadTensor {
    fn load(tensor: Tensor, ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> Result<Self> {
        if tensor.dims.len() != 3 {
            return Err(invalid("offloaded expert tensor must be 3-D"));
        }
        let (width, rows, n_expert) = (tensor.dims[0], tensor.dims[1], tensor.dims[2]);
        let (kind, bytes_len) = match &tensor.storage {
            Storage::DeferredPacked { kind, length, .. } => (*kind, *length),
            Storage::Packed { kind, bytes } => (*kind, bytes.len()),
            Storage::F32(_) => return Err(invalid("offloaded experts must be packed")),
        };
        if bytes_len % n_expert != 0 {
            return Err(invalid("expert tensor bytes are not a whole number of experts"));
        }
        let mut host = MappedHostBuffer::<u8>::alloc_uninit(ctx, bytes_len)?;
        match tensor.storage {
            Storage::DeferredPacked { file, offset, length, name, .. } => {
                use std::os::unix::fs::FileExt;
                let f = file
                    .lock()
                    .map_err(|_| failure("poisoned GGUF stream file lock"))?;
                f.read_exact_at(&mut host.as_mut_slice()[..length], offset)
                    .map_err(|e| invalid(format!("reading {name}: {e}")))?;
            }
            Storage::Packed { bytes, .. } => host.as_mut_slice().copy_from_slice(&bytes),
            Storage::F32(_) => unreachable!(),
        }
        let expert_bytes = bytes_len / n_expert;
        let base = host.device_ptr();
        let host_ptrs: Vec<u64> = (0..n_expert).map(|e| base + (e * expert_bytes) as u64).collect();
        let ptrs = stream.clone_htod(&host_ptrs).map_err(failure)?;
        let ptrs_dptr = ptrs.device_ptr(stream).0;
        let host_zptrs = host_ptrs.clone();
        let zptrs = stream.clone_htod(&host_zptrs).map_err(failure)?;
        let zptrs_dptr = zptrs.device_ptr(stream).0;
        Ok(Self {
            host: HostStore::Full(host),
            host_ptrs,
            slots: None,
            slots_dptr: 0,
            expert_bytes,
            kind: kind as i32,
            width: width as i32,
            rows: rows as i32,
            ptrs,
            ptrs_dptr,
            host_zptrs,
            zptrs,
            zptrs_dptr,
            zero_dptr: 0,
        })
    }

    fn new_tiered(
        tensor: Tensor,
        file_paths: &mut Vec<PathBuf>,
        slot_offset: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<(Self, TierTensorLayout)> {
        if tensor.dims.len() != 3 {
            return Err(invalid("offloaded expert tensor must be 3-D"));
        }
        let (width, rows, n_expert) = (tensor.dims[0], tensor.dims[1], tensor.dims[2]);
        let (file_path, kind, file_offset, bytes_len) = match tensor.storage {
            Storage::DeferredPacked {
                path,
                kind,
                offset,
                length,
                ..
            } => (path, kind, offset, length),
            Storage::Packed { .. } => {
                return Err(invalid(
                    "tiered SSD expert offload requires deferred GGUF storage",
                ));
            }
            Storage::F32(_) => return Err(invalid("offloaded experts must be packed")),
        };
        if bytes_len % n_expert != 0 {
            return Err(invalid("expert tensor bytes are not a whole number of experts"));
        }
        let file_idx = match file_paths.iter().position(|p| p == file_path.as_ref()) {
            Some(idx) => idx,
            None => {
                let idx = file_paths.len();
                file_paths.push((*file_path).clone());
                idx
            }
        };
        let expert_bytes = bytes_len / n_expert;
        // Cold experts are always `0` in `ptrs` in Tiered mode: never a stale RAM address.
        let host_ptrs = vec![0u64; n_expert];
        let ptrs = stream.clone_htod(&host_ptrs).map_err(failure)?;
        let ptrs_dptr = ptrs.device_ptr(stream).0;
        let zptrs = stream.alloc_zeros::<u64>(1).map_err(failure)?;
        let zptrs_dptr = zptrs.device_ptr(stream).0;
        let layout = TierTensorLayout {
            file_idx,
            file_offset,
            expert_bytes,
            slot_offset,
        };
        Ok((
            Self {
                host: HostStore::Tiered {
                    file_idx,
                    file_offset,
                    slot_offset,
                },
                host_ptrs,
                slots: None,
                slots_dptr: 0,
                expert_bytes,
                kind: kind as i32,
                width: width as i32,
                rows: rows as i32,
                ptrs,
                ptrs_dptr,
                host_zptrs: Vec::new(),
                zptrs,
                zptrs_dptr,
                zero_dptr: 0,
            },
            layout,
        ))
    }

    pub fn host_meta(&self) -> super::cpu_bell::TensorHostMeta {
        super::cpu_bell::TensorHostMeta {
            base: match &self.host {
                HostStore::Full(buf) => buf.as_slice().as_ptr() as usize,
                HostStore::Tiered { slot_offset, .. } => *slot_offset,
            },
            expert_bytes: self.expert_bytes,
            kind: self.kind,
            width: self.width,
            rows: self.rows,
        }
    }

    /// Device addresses of the VRAM slots: an entry of `ptrs` in this range is a resident expert.
    pub fn slot_range(&self) -> std::ops::Range<u64> {
        let bytes = self.slots.as_ref().map_or(0, |slots| slots.len() as u64);
        self.slots_dptr..self.slots_dptr + bytes
    }

    /// Whether the experts outside VRAM live on the SSD, without a fixed address in RAM.
    pub fn is_tiered(&self) -> bool {
        matches!(self.host, HostStore::Tiered { .. })
    }

    /// Pointer table for doorbell execution, where cold experts are marked for the CPU.
    pub fn bell_ptrs(&self) -> &CudaSlice<u64> {
        match self.host {
            HostStore::Full(_) => &self.zptrs,
            HostStore::Tiered { .. } => &self.ptrs,
        }
    }

    #[inline]
    pub fn slot_offset(&self) -> usize {
        match self.host {
            HostStore::Full(_) => 0,
            HostStore::Tiered { slot_offset, .. } => slot_offset,
        }
    }

    fn host_ptr(&self, expert: usize) -> u64 {
        match &self.host {
            HostStore::Full(buf) => buf.device_ptr() + (expert * self.expert_bytes) as u64,
            // Recognisably "not in VRAM" so `w4_tier_ring`/`w4_tier_wait` resolve it.
            HostStore::Tiered { .. } => 0,
        }
    }
}

/// Static per-`(layer, expert)` routing-count prior across all 41 Qwen4-35B-A3B
/// MoE layers (40 trunk + 1 MTP), calibrated with `PALITO_DUMP_EXPERT_PROFILE`.
pub(super) static QWEN4_ROUTER_PRIOR: [[u16; 256]; 41] = include!("qwen4_router_prior.inc");

/// How much each layer's counts in `QWEN4_ROUTER_PRIOR` weigh when layers compete for VRAM slots,
/// in percent. Counts alone ignore that some layers repeat their recent experts more than others.
/// Fitted to the fewest misses in simulations of this cache on recorded prose and code.
pub(super) static QWEN4_LAYER_WEIGHT: [u16; 41] = [
    189, 116, 130, 169, 112, 100, 86, 77, 86, 86, 69, 69, 100, 100, 130, 77, 100, 100, 130, 59, 77,
    77, 130, 100, 77, 77, 169, 77, 77, 100, 100, 100, 100, 100, 116, 100, 130, 130, 169, 169, 100,
];

/// The offloaded experts of one MoE layer and its VRAM slot cache.
pub(super) struct ExpertLayerCache {
    pub tensors: Vec<OffloadTensor>,
    n_expert: usize,
    n_slots: usize,
    /// slot -> expert, or -1 when empty.
    owner: Vec<i32>,
    /// expert -> slot, or -1 when the expert is read from host memory.
    slot_of: Vec<i32>,
    /// Static calibration routing count per expert.
    prior: Vec<u16>,
    /// Decayed routing frequency per expert.
    score: Vec<f32>,
    /// Expert reads served from VRAM, and all expert reads, since load.
    pub hits: u64,
    pub routed: u64,
    /// True when an async H2D upload into this layer's slots is in flight on `swap_stream`.
    swap_pending: std::cell::Cell<bool>,
    /// Recorded on `swap_stream` after this layer's uploads, so that a layer waits for its own
    /// experts and not for those of every later layer.
    swap_done: CudaEvent,
    /// True while this layer is counted in `PARTIAL_EXPERT_LAYERS`.
    counted_partial: bool,
}

impl Drop for ExpertLayerCache {
    fn drop(&mut self) {
        self.set_partial(false);
    }
}

impl ExpertLayerCache {
    /// Moves `tensors` (all `[width, rows, n_expert]` with the same `n_expert`)
    /// into mapped host memory; no VRAM slots yet.
    pub fn new(
        tensors: Vec<Tensor>,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let n_expert = tensors
            .first()
            .and_then(|t| t.dims.get(2).copied())
            .ok_or_else(|| invalid("expert layer without tensors"))?;
        if tensors.iter().any(|t| t.dims.get(2) != Some(&n_expert)) {
            return Err(invalid("expert tensors disagree on n_expert"));
        }
        let tensors = tensors
            .into_iter()
            .map(|t| OffloadTensor::load(t, ctx, stream))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            tensors,
            n_expert,
            n_slots: 0,
            owner: Vec::new(),
            slot_of: vec![-1; n_expert],
            prior: vec![0; n_expert],
            score: vec![0.0; n_expert],
            hits: 0,
            routed: 0,
            swap_pending: std::cell::Cell::new(false),
            swap_done: ctx.new_event(None).map_err(failure)?,
            counted_partial: false,
        })
    }

    /// Registers `tensors` as SSD-backed (`HostStore::Tiered`) without reading any
    /// expert weights into host RAM, returning the layer's slot layout for `PinnedSlots`.
    pub fn new_tiered(
        tensors: Vec<Tensor>,
        file_paths: &mut Vec<PathBuf>,
        stream: &Arc<CudaStream>,
    ) -> Result<(Self, TierLayerLayout)> {
        let n_expert = tensors
            .first()
            .and_then(|t| t.dims.get(2).copied())
            .ok_or_else(|| invalid("expert layer without tensors"))?;
        if tensors.iter().any(|t| t.dims.get(2) != Some(&n_expert)) {
            return Err(invalid("expert tensors disagree on n_expert"));
        }
        let mut built = Vec::with_capacity(tensors.len());
        let mut layouts = Vec::with_capacity(tensors.len());
        let mut slot_cursor = 0usize;
        let mut expert_bytes_total = 0u64;
        for t in tensors {
            let (off_t, layout) = OffloadTensor::new_tiered(t, file_paths, slot_cursor, stream)?;
            slot_cursor = align_up_256(slot_cursor + layout.expert_bytes);
            expert_bytes_total += layout.expert_bytes as u64;
            built.push(off_t);
            layouts.push(layout);
        }
        Ok((
            Self {
                tensors: built,
                n_expert,
                n_slots: 0,
                owner: Vec::new(),
                slot_of: vec![-1; n_expert],
                prior: vec![0; n_expert],
                score: vec![0.0; n_expert],
                hits: 0,
                routed: 0,
                swap_pending: std::cell::Cell::new(false),
                swap_done: stream.context().new_event(None).map_err(failure)?,
                counted_partial: false,
            },
            TierLayerLayout {
                tensors: layouts,
                expert_bytes_total,
            },
        ))
    }

    fn set_partial(&mut self, partial: bool) {
        if partial && !self.counted_partial {
            PARTIAL_EXPERT_LAYERS.fetch_add(1, Ordering::Relaxed);
            self.counted_partial = true;
        } else if !partial && self.counted_partial {
            PARTIAL_EXPERT_LAYERS.fetch_sub(1, Ordering::Relaxed);
            self.counted_partial = false;
        }
    }

    /// Makes `stream` wait for this layer's uploads in flight. Returns whether there were any.
    pub fn wait_swaps(&self, stream: &CudaStream) -> Result<bool> {
        let pending = self.swap_pending.replace(false);
        if pending {
            stream.wait(&self.swap_done).map_err(failure)?;
        }
        Ok(pending)
    }

    /// Call once the host has waited for the uploads.
    pub fn clear_swaps(&self) {
        self.swap_pending.set(false);
    }

    /// VRAM bytes one cached expert takes across this layer's tensors.
    pub fn bytes_per_slot(&self) -> u64 {
        self.tensors.iter().map(|t| t.expert_bytes as u64).sum()
    }

    pub fn host_bytes(&self) -> u64 {
        self.bytes_per_slot() * self.n_expert as u64
    }

    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// Sets the shared zeroed VRAM expert buffer pointer used by `zptrs` for cold
    /// experts during doorbell execution, and uploads the updated `zptrs` tables. In
    /// `Tiered` mode `ptrs` already marks cold experts, so there is nothing to do.
    pub fn set_zero_slot(&mut self, zero_dptr: u64, stream: &Arc<CudaStream>) -> Result<()> {
        for t in &mut self.tensors {
            if matches!(t.host, HostStore::Tiered { .. }) {
                continue;
            }
            t.zero_dptr = zero_dptr;
            let slot_base = t.slots_dptr;
            let eb = t.expert_bytes;
            for e in 0..self.n_expert {
                let s = self.slot_of[e];
                t.host_zptrs[e] = if s >= 0 && slot_base != 0 {
                    slot_base + (s as usize * eb) as u64
                } else {
                    zero_dptr
                };
            }
            stream.memcpy_htod(&t.host_zptrs, &mut t.zptrs).map_err(failure)?;
        }
        Ok(())
    }

    pub fn host_meta(&self, fused: bool) -> super::cpu_bell::LayerHostMeta {
        let mut tensors = [super::cpu_bell::TensorHostMeta::EMPTY; 3];
        let n_tensors = self.tensors.len().min(3);
        for (i, t) in self.tensors.iter().take(3).enumerate() {
            tensors[i] = t.host_meta();
        }
        let width = self.tensors[0].width as usize;
        let n_ff = self.tensors[0].rows as usize;
        super::cpu_bell::LayerHostMeta {
            tensors,
            n_tensors,
            fused,
            n_expert: self.n_expert,
            width,
            n_ff,
        }
    }

    /// Allocates VRAM slots for `initial` (at most `n_expert` expert IDs), seeds
    /// initial frequency scores from `prior`, and places `initial` into VRAM.
    pub fn allocate_slots(
        &mut self,
        initial: &[usize],
        prior: &[u16],
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let n_slots = initial.len().min(self.n_expert);
        self.n_slots = n_slots;
        self.set_partial(n_slots < self.n_expert);
        self.owner = vec![-1; n_slots];
        let copy_n = prior.len().min(self.n_expert);
        self.prior[..copy_n].copy_from_slice(&prior[..copy_n]);
        if n_slots == 0 {
            return Ok(());
        }
        for t in &mut self.tensors {
            let slots =
                unsafe { stream.alloc::<u8>(n_slots * t.expert_bytes) }.map_err(failure)?;
            t.slots_dptr = slots.device_ptr(stream).0;
            t.slots = Some(slots);
        }
        self.place(&initial[..n_slots], stream)
    }

    /// Allocates VRAM slots for `initial` in `Tiered` mode, filling them directly
    /// from SSD via `loader` into a bounded staging buffer (never reading all
    /// experts into RAM).
    pub fn allocate_slots_tiered(
        &mut self,
        initial: &[usize],
        prior: &[u16],
        loader: &Arc<dyn ExpertSpanLoader>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let n_slots = initial.len().min(self.n_expert);
        self.n_slots = n_slots;
        self.set_partial(n_slots < self.n_expert);
        self.owner = vec![-1; n_slots];
        let copy_n = prior.len().min(self.n_expert);
        self.prior[..copy_n].copy_from_slice(&prior[..copy_n]);
        if n_slots == 0 {
            return Ok(());
        }
        for t in &mut self.tensors {
            let slots =
                unsafe { stream.alloc::<u8>(n_slots * t.expert_bytes) }.map_err(failure)?;
            t.slots_dptr = slots.device_ptr(stream).0;
            t.slots = Some(slots);
        }
        self.place_tiered(&initial[..n_slots], loader, stream)
    }

    /// Returns the `keep` hottest currently resident expert indices for shrinking.
    pub fn top_resident_experts(&self, keep: usize) -> Vec<usize> {
        let mut res: Vec<usize> = (0..self.n_expert).filter(|&e| self.slot_of[e] >= 0).collect();
        res.sort_by(|&a, &b| {
            self.score[b]
                .total_cmp(&self.score[a])
                .then_with(|| self.prior[b].cmp(&self.prior[a]))
                .then_with(|| a.cmp(&b))
        });
        res.truncate(keep.min(self.n_expert));
        res
    }

    /// Copies the most used experts outside VRAM into `areas` (start, bytes), as many as fit
    /// in them and in `max_bytes`. `tables` receives `[n_expert]` pointers per tensor, then
    /// each expert's place: in VRAM (a slot or `areas`) or in host memory.
    pub fn copy_cold(
        &self,
        areas: &[(u64, u64)],
        max_bytes: u64,
        tables: &mut [u64],
        stream: &CudaStream,
    ) -> Result<usize> {
        let n = self.n_expert;
        let mut cold: Vec<usize> = (0..n).filter(|&e| self.slot_of[e] < 0).collect();
        cold.sort_by(|&a, &b| {
            self.score[b]
                .total_cmp(&self.score[a])
                .then_with(|| self.prior[b].cmp(&self.prior[a]))
                .then_with(|| a.cmp(&b))
        });
        let bytes = areas.iter().map(|a| a.1).sum::<u64>().min(max_bytes);
        let sizes: Vec<usize> = self.tensors.iter().map(|t| t.expert_bytes).collect();
        let most = cold.len().min((bytes / self.bytes_per_slot().max(1)) as usize);
        // The end of an area can be too small for an expert, so fewer may fit.
        let placed = (1..=most).rev().find_map(|k| place_experts(areas, &sizes, k));
        cold.truncate(placed.as_ref().map_or(0, |p| p[0].len()));
        cold.sort_unstable();
        let (ptrs, place) = tables.split_at_mut(self.tensors.len() * n);
        for (e, place) in place.iter_mut().enumerate() {
            *place = if self.slot_of[e] >= 0 { IN_VRAM } else { IN_HOST };
        }
        for &e in &cold {
            place[e] = IN_VRAM;
        }
        for (i, (t, ptrs)) in self.tensors.iter().zip(ptrs.chunks_exact_mut(n)).enumerate() {
            let HostStore::Full(host) = &t.host else {
                return Err(failure("copy_cold called on a tiered expert tensor"));
            };
            ptrs.copy_from_slice(&t.host_ptrs);
            let Some(placed) = &placed else { continue };
            let eb = t.expert_bytes;
            let pairs: Vec<(usize, u64)> = cold.iter().copied().zip(placed[i].iter().copied()).collect();
            // Neighbours in both memories are copied together, but one copy cannot cross from
            // an allocation (an area) to the next, even when their addresses meet.
            let joins = |a: &(usize, u64), b: &(usize, u64)| {
                a.0 + 1 == b.0
                    && a.1 + eb as u64 == b.1
                    && areas.iter().all(|&(start, _)| start != b.1)
            };
            for run in pairs.chunk_by(joins) {
                let src = &host.as_slice()[run[0].0 * eb..][..run.len() * eb];
                // SAFETY: the caller keeps `self` and `areas` until `stream` is done.
                unsafe { cudarc::driver::result::memcpy_htod_async(run[0].1, src, stream.cu_stream()) }
                    .map_err(failure)?;
                for &(e, at) in run {
                    ptrs[e] = at;
                }
            }
        }
        Ok(cold.len())
    }

    /// Copies every resident expert from host memory to its slot again.
    pub fn refill_slots(&self, stream: &CudaStream) -> Result<()> {
        for t in &self.tensors {
            let HostStore::Full(host) = &t.host else {
                return Err(failure("refill_slots called on a tiered expert tensor"));
            };
            for (slot, &e) in self.owner.iter().enumerate().filter(|(_, e)| **e >= 0) {
                let src = &host.as_slice()[e as usize * t.expert_bytes..][..t.expert_bytes];
                let dst = t.slots_dptr + (slot * t.expert_bytes) as u64;
                // SAFETY: as in `copy_cold`.
                unsafe { cudarc::driver::result::memcpy_htod_async(dst, src, stream.cu_stream()) }
                    .map_err(failure)?;
            }
        }
        Ok(())
    }

    /// Clears device pointer tables to cold fallbacks (`0` in `Tiered` mode, mapped
    /// host pointers in `Full` mode) and frees this layer's VRAM slot buffers so no
    /// table entry can ever point at freed VRAM even if a subsequent reallocation fails.
    pub fn drop_vram_slots(&mut self, stream: &Arc<CudaStream>) -> Result<u64> {
        let freed = self.bytes_per_slot() * self.n_slots as u64;
        for t in &mut self.tensors {
            for e in 0..self.n_expert {
                t.host_ptrs[e] = t.host_ptr(e);
                if t.zero_dptr != 0 {
                    t.host_zptrs[e] = t.zero_dptr;
                }
            }
            stream.memcpy_htod(&t.host_ptrs, &mut t.ptrs).map_err(failure)?;
            if t.zero_dptr != 0 {
                stream.memcpy_htod(&t.host_zptrs, &mut t.zptrs).map_err(failure)?;
            }
        }
        stream.synchronize().map_err(failure)?;
        for t in &mut self.tensors {
            t.slots = None;
            t.slots_dptr = 0;
        }
        self.owner.clear();
        self.slot_of.fill(-1);
        self.n_slots = 0;
        self.set_partial(self.n_expert > 0);
        self.swap_pending.set(false);
        Ok(freed)
    }

    /// Re-allocates VRAM slots for `keep` (after `drop_vram_slots`) and updates
    /// both resident and host-fallback pointer tables on `stream`. On any error,
    /// rolls back to 0 VRAM slots with cold pointer tables.
    pub fn realloc_vram_slots(&mut self, keep: &[usize], stream: &Arc<CudaStream>) -> Result<()> {
        let n_slots = keep.len().min(self.n_expert);
        self.n_slots = n_slots;
        self.set_partial(n_slots < self.n_expert);
        self.owner = vec![-1; n_slots];
        let res = (|| -> Result<()> {
            if n_slots > 0 {
                for t in &mut self.tensors {
                    let slots =
                        unsafe { stream.alloc::<u8>(n_slots * t.expert_bytes) }.map_err(failure)?;
                    t.slots_dptr = slots.device_ptr(stream).0;
                    t.slots = Some(slots);
                }
            }
            self.place(&keep[..n_slots], stream)
        })();
        if res.is_err() {
            let _ = self.drop_vram_slots(stream);
        }
        res
    }

    /// Re-allocates VRAM slots for `keep` (after `drop_vram_slots`) in `Tiered` mode,
    /// reading `keep` directly from disk via `loader` and updating `ptrs` (`0` for cold).
    /// On any error (alloc or read), rolls back to 0 VRAM slots with `ptrs == 0` so
    /// cold experts safely resolve through `RamTier`.
    pub fn realloc_vram_slots_tiered(
        &mut self,
        keep: &[usize],
        loader: &Arc<dyn ExpertSpanLoader>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let n_slots = keep.len().min(self.n_expert);
        self.n_slots = n_slots;
        self.set_partial(n_slots < self.n_expert);
        self.owner = vec![-1; n_slots];
        let res = (|| -> Result<()> {
            if n_slots > 0 {
                for t in &mut self.tensors {
                    let slots =
                        unsafe { stream.alloc::<u8>(n_slots * t.expert_bytes) }.map_err(failure)?;
                    t.slots_dptr = slots.device_ptr(stream).0;
                    t.slots = Some(slots);
                }
            }
            self.place_tiered(&keep[..n_slots], loader, stream)
        })();
        if res.is_err() {
            let _ = self.drop_vram_slots(stream);
        }
        res
    }

    /// Updates this layer's hit statistics and decayed routing scores from `counts`,
    /// then appends hysteresis-filtered swap proposals to `out`.
    pub fn update_and_propose(
        &mut self,
        layer: usize,
        counts: &[u32],
        out: &mut Vec<SwapProposal>,
    ) {
        for (e, &c) in counts.iter().enumerate() {
            if self.slot_of[e] >= 0 {
                self.hits += u64::from(c);
            }
            self.routed += u64::from(c);
        }
        for (s, &c) in self.score.iter_mut().zip(counts) {
            *s = *s * DECAY + c as f32;
        }
        if self.n_slots == 0 || self.n_slots >= self.n_expert {
            return;
        }
        propose_layer_swaps(layer, &self.slot_of, &self.score, &self.prior, out);
    }

    /// This layer as the kernels see it (`FewCache` in qwen4exp_few_moe.cu).
    pub fn gpu_words(&self, score: u64, stats: u64) -> [u64; GPU_CACHE_WORDS] {
        let t = &self.tensors;
        let each = |f: fn(&OffloadTensor) -> u64| [f(&t[0]), f(&t[1]), f(&t[2])];
        let [p0, p1, p2] = each(|t| t.ptrs_dptr);
        let [z0, z1, z2] = each(|t| if t.zero_dptr == 0 { 0 } else { t.zptrs_dptr });
        let [r0, r1, r2] = each(|t| t.host_ptr(0));
        let [b0, b1, b2] = each(|t| t.expert_bytes as u64);
        let n = self.n_expert as u64;
        [p0, p1, p2, z0, z1, z2, r0, r1, r2, b0, b1, b2, n, t[0].zero_dptr, score, stats]
    }

    /// The use of every expert on the scale of the kernels, whatever the prompt's length.
    pub fn gpu_score(&self) -> Vec<f32> {
        let sum: f32 = self.score.iter().sum();
        let scale = if sum > 0.0 { GPU_SCORE_SUM / sum } else { 0.0 };
        self.score.iter().map(|s| s * scale).collect()
    }

    /// Takes over what the kernels did to the cache: `ptrs` is the device's table of the first
    /// tensor, `hits` and `routed` the selections since it was handed over.
    pub fn adopt_gpu(&mut self, ptrs: &[u64], score: &[f32], hits: u32, routed: u32) -> Result<()> {
        let (base, bytes) = (self.tensors[0].slots_dptr, self.tensors[0].expert_bytes as u64);
        let slots = self.tensors[0].slot_range();
        self.owner.fill(-1);
        for (e, &ptr) in ptrs.iter().enumerate() {
            self.slot_of[e] = -1;
            if slots.contains(&ptr) {
                let slot = (ptr - base) / bytes;
                if self.owner[slot as usize] >= 0 {
                    return Err(failure("two experts in one VRAM slot"));
                }
                self.slot_of[e] = slot as i32;
                self.owner[slot as usize] = e as i32;
            }
        }
        for t in &mut self.tensors {
            for (e, &slot) in self.slot_of.iter().enumerate() {
                let at = (slot >= 0).then(|| t.slots_dptr + slot as u64 * t.expert_bytes as u64);
                t.host_ptrs[e] = at.unwrap_or_else(|| t.host_ptr(e));
                if t.zero_dptr != 0 {
                    t.host_zptrs[e] = at.unwrap_or(t.zero_dptr);
                }
            }
        }
        self.score.copy_from_slice(score);
        self.hits += u64::from(hits);
        self.routed += u64::from(routed);
        Ok(())
    }

    /// Executes `swaps` (`(incoming, victim)` pairs) asynchronously on `swap_stream`,
    /// staging the updated pointer tables into `pinned_ptrs` (`[t_idx * n_expert ..]`)
    /// so no pageable H2D copy or host synchronization occurs.
    pub fn apply_swaps(
        &mut self,
        swaps: &[(usize, usize)],
        pinned_ptrs: &mut [u64],
        pinned_zptrs: Option<&mut [u64]>,
        swap_stream: &Arc<CudaStream>,
    ) -> Result<usize> {
        if swaps.is_empty() {
            return Ok(0);
        }
        let cu_stream = swap_stream.cu_stream();
        for &(incoming, victim) in swaps {
            let slot = self.slot_of[victim];
            if slot < 0 || self.slot_of[incoming] >= 0 {
                return Err(failure("expert cache swap slot accounting"));
            }
            let slot = slot as usize;
            self.slot_of[victim] = -1;
            self.slot_of[incoming] = slot as i32;
            self.owner[slot] = incoming as i32;
            for t in &mut self.tensors {
                let eb = t.expert_bytes;
                let HostStore::Full(ref host_buf) = t.host else {
                    return Err(failure("apply_swaps called on tiered expert tensor"));
                };
                let src = &host_buf.as_slice()[incoming * eb..(incoming + 1) * eb];
                let dst = t.slots_dptr + (slot * eb) as u64;
                unsafe { cudarc::driver::result::memcpy_htod_async(dst, src, cu_stream) }
                    .map_err(failure)?;
                let victim_ptr = t.host_ptr(victim);
                let incoming_slot = t.slots_dptr + (slot * eb) as u64;
                t.host_ptrs[victim] = victim_ptr;
                t.host_ptrs[incoming] = incoming_slot;
                if t.zero_dptr != 0 {
                    t.host_zptrs[victim] = t.zero_dptr;
                    t.host_zptrs[incoming] = incoming_slot;
                }
            }
        }
        let n_exp = self.n_expert;
        let mut pz = pinned_zptrs;
        for (ti, t) in self.tensors.iter_mut().enumerate() {
            let staged = &mut pinned_ptrs[ti * n_exp..(ti + 1) * n_exp];
            staged.copy_from_slice(&t.host_ptrs);
            unsafe {
                cudarc::driver::result::memcpy_htod_async(t.ptrs_dptr, staged, cu_stream)
            }
            .map_err(failure)?;
            if t.zero_dptr != 0
                && let Some(ref mut zbuf) = pz
            {
                let zstaged = &mut zbuf[ti * n_exp..(ti + 1) * n_exp];
                zstaged.copy_from_slice(&t.host_zptrs);
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(t.zptrs_dptr, zstaged, cu_stream)
                }
                .map_err(failure)?;
            }
        }
        self.swap_done.record(swap_stream).map_err(failure)?;
        self.swap_pending.set(true);
        Ok(swaps.len())
    }

    /// Executes `swaps` (`(incoming, victim)` pairs) asynchronously on `swap_stream`
    /// in `Tiered` mode, reading each promoted expert from its pinned RAM slot covered
    /// by `lease`. Caller must keep `lease` alive until `swap_stream`'s event completes.
    pub fn apply_swaps_tiered(
        &mut self,
        layer: usize,
        swaps: &[(usize, usize)],
        lease: &Lease,
        pinned_ptrs: &mut [u64],
        swap_stream: &Arc<CudaStream>,
    ) -> Result<usize> {
        if swaps.is_empty() {
            return Ok(0);
        }
        let cu_stream = swap_stream.cu_stream();
        for &(incoming, victim) in swaps {
            let slot = self.slot_of[victim];
            if slot < 0 || self.slot_of[incoming] >= 0 {
                return Err(failure("expert cache swap slot accounting"));
            }
            let slot = slot as usize;
            self.slot_of[victim] = -1;
            self.slot_of[incoming] = slot as i32;
            self.owner[slot] = incoming as i32;
            let key = ExpertKey {
                layer: layer as u16,
                expert: incoming as u16,
            };
            let slot_base = lease.ptr(key);
            for t in &mut self.tensors {
                let eb = t.expert_bytes;
                let HostStore::Tiered { slot_offset, .. } = t.host else {
                    return Err(failure("apply_swaps_tiered called on full-RAM expert tensor"));
                };
                // SAFETY: `lease` pins `key`'s RAM slot in device-mapped pinned host
                // memory until after `swap_event` completes.
                let src = unsafe { std::slice::from_raw_parts(slot_base.add(slot_offset), eb) };
                let dst = t.slots_dptr + (slot * eb) as u64;
                unsafe { cudarc::driver::result::memcpy_htod_async(dst, src, cu_stream) }
                    .map_err(failure)?;
                // Cold victims must be `0` in `ptrs` (never a transient RAM address).
                t.host_ptrs[victim] = 0;
                t.host_ptrs[incoming] = dst;
            }
        }
        let n_exp = self.n_expert;
        for (ti, t) in self.tensors.iter_mut().enumerate() {
            let staged = &mut pinned_ptrs[ti * n_exp..(ti + 1) * n_exp];
            staged.copy_from_slice(&t.host_ptrs);
            unsafe {
                cudarc::driver::result::memcpy_htod_async(t.ptrs_dptr, staged, cu_stream)
            }
            .map_err(failure)?;
        }
        self.swap_done.record(swap_stream).map_err(failure)?;
        self.swap_pending.set(true);
        Ok(swaps.len())
    }

    /// Makes exactly the experts in `hot` resident, reusing slots of experts
    /// that stay hot, then rewrites the pointer tables.
    fn place(&mut self, hot: &[usize], stream: &Arc<CudaStream>) -> Result<()> {
        let mut keep = vec![false; self.n_expert];
        for &e in hot {
            keep[e] = true;
        }
        for slot in 0..self.n_slots {
            let e = self.owner[slot];
            if e >= 0 && !keep[e as usize] {
                self.slot_of[e as usize] = -1;
                self.owner[slot] = -1;
            }
        }
        let free_slots: Vec<usize> = (0..self.n_slots).filter(|&s| self.owner[s] < 0).collect();
        let mut free = free_slots.into_iter();
        let incoming: Vec<usize> = hot.iter().copied().filter(|&e| self.slot_of[e] < 0).collect();
        for e in incoming {
            let slot = free.next().ok_or_else(|| failure("expert cache slot accounting"))?;
            for t in &mut self.tensors {
                let eb = t.expert_bytes;
                let HostStore::Full(ref host_buf) = t.host else {
                    return Err(failure("place called on tiered expert tensor"));
                };
                let src = &host_buf.as_slice()[e * eb..(e + 1) * eb];
                let slots = t.slots.as_mut().expect("slots allocated");
                let mut dst = slots.slice_mut(slot * eb..(slot + 1) * eb);
                stream.memcpy_htod(src, &mut dst).map_err(failure)?;
            }
            self.owner[slot] = e as i32;
            self.slot_of[e] = slot as i32;
        }
        drop(free);
        for t in &mut self.tensors {
            let slot_base = t.slots_dptr;
            let eb = t.expert_bytes;
            for e in 0..self.n_expert {
                let s = self.slot_of[e];
                t.host_ptrs[e] = if s >= 0 && slot_base != 0 {
                    slot_base + (s as usize * eb) as u64
                } else {
                    t.host_ptr(e)
                };
                if t.zero_dptr != 0 {
                    t.host_zptrs[e] = if s >= 0 && slot_base != 0 {
                        slot_base + (s as usize * eb) as u64
                    } else {
                        t.zero_dptr
                    };
                }
            }
            stream.memcpy_htod(&t.host_ptrs, &mut t.ptrs).map_err(failure)?;
            if t.zero_dptr != 0 {
                stream.memcpy_htod(&t.host_zptrs, &mut t.zptrs).map_err(failure)?;
            }
        }
        stream.synchronize().map_err(failure)?;
        Ok(())
    }

    /// `Tiered`-mode counterpart of `place`: reads only the missing `hot` experts
    /// directly from SSD in bounded batches into a small staging buffer and uploads
    /// them into VRAM slots, setting cold entries in `ptrs` to `0`.
    fn place_tiered(
        &mut self,
        hot: &[usize],
        loader: &Arc<dyn ExpertSpanLoader>,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let mut keep = vec![false; self.n_expert];
        for &e in hot {
            keep[e] = true;
        }
        for slot in 0..self.n_slots {
            let e = self.owner[slot];
            if e >= 0 && !keep[e as usize] {
                self.slot_of[e as usize] = -1;
                self.owner[slot] = -1;
            }
        }
        let free_slots: Vec<usize> = (0..self.n_slots).filter(|&s| self.owner[s] < 0).collect();
        let incoming: Vec<usize> = hot.iter().copied().filter(|&e| self.slot_of[e] < 0).collect();
        if incoming.len() > free_slots.len() {
            return Err(failure("expert cache slot accounting"));
        }

        if !incoming.is_empty() {
            // Bounded staging buffer (~16 experts at a time) so initial VRAM fill and
            // shrink realloc never materialize whole expert tensors in host RAM.
            const STAGE_BATCH: usize = 16;
            let per_expert_bytes: usize = self.tensors.iter().map(|t| t.expert_bytes).sum();
            let batch_cap = incoming.len().min(STAGE_BATCH);
            let mut stage = vec![0u8; batch_cap * per_expert_bytes];
            let mut tensor_meta: Vec<(usize, u64, usize)> = Vec::with_capacity(self.tensors.len());
            for t in &self.tensors {
                let HostStore::Tiered {
                    file_idx,
                    file_offset,
                    ..
                } = t.host
                else {
                    return Err(failure("place_tiered called on full-RAM expert tensor"));
                };
                tensor_meta.push((file_idx, file_offset, t.expert_bytes));
            }

            let mut cursor = 0usize;
            while cursor < incoming.len() {
                let chunk_n = (incoming.len() - cursor).min(STAGE_BATCH);
                let mut jobs: Vec<(ReadSpan, &mut [u8])> =
                    Vec::with_capacity(chunk_n * tensor_meta.len());
                let mut rem = &mut stage[..chunk_n * per_expert_bytes];
                for &e in &incoming[cursor..cursor + chunk_n] {
                    for &(file_idx, file_offset, eb) in &tensor_meta {
                        let (dst, tail) = rem.split_at_mut(eb);
                        rem = tail;
                        jobs.push((
                            ReadSpan {
                                file: file_idx,
                                offset: file_offset + (e as u64) * (eb as u64),
                                len: eb,
                            },
                            dst,
                        ));
                    }
                }
                loader.read_many(&mut jobs)?;

                let mut off = 0usize;
                for i in 0..chunk_n {
                    let e = incoming[cursor + i];
                    let slot = free_slots[cursor + i];
                    for t in &mut self.tensors {
                        let eb = t.expert_bytes;
                        let src = &stage[off..off + eb];
                        let slots = t.slots.as_mut().expect("slots allocated");
                        let mut dst = slots.slice_mut(slot * eb..(slot + 1) * eb);
                        stream.memcpy_htod(src, &mut dst).map_err(failure)?;
                        off += eb;
                    }
                    self.owner[slot] = e as i32;
                    self.slot_of[e] = slot as i32;
                }
                cursor += chunk_n;
            }
        }

        for t in &mut self.tensors {
            let slot_base = t.slots_dptr;
            let eb = t.expert_bytes;
            for e in 0..self.n_expert {
                let s = self.slot_of[e];
                t.host_ptrs[e] = if s >= 0 && slot_base != 0 {
                    slot_base + (s as usize * eb) as u64
                } else {
                    0
                };
            }
            stream.memcpy_htod(&t.host_ptrs, &mut t.ptrs).map_err(failure)?;
        }
        stream.synchronize().map_err(failure)?;
        Ok(())
    }
}

/// Pairs the hottest non-resident experts with the coldest resident experts in
/// `layer` and appends pairs that clear the hysteresis threshold `(HYST_RATIO, HYST_MIN)`.
pub(super) fn propose_layer_swaps(
    layer: usize,
    slot_of: &[i32],
    score: &[f32],
    prior: &[u16],
    out: &mut Vec<SwapProposal>,
) {
    let n_expert = slot_of.len();
    let mut non_res: Vec<usize> = (0..n_expert)
        .filter(|&e| slot_of[e] < 0 && score[e] >= HYST_MIN)
        .collect();
    if non_res.is_empty() {
        return;
    }
    non_res.sort_by(|&a, &b| {
        score[b]
            .total_cmp(&score[a])
            .then_with(|| prior[b].cmp(&prior[a]))
            .then_with(|| a.cmp(&b))
    });
    let mut res: Vec<usize> = (0..n_expert).filter(|&e| slot_of[e] >= 0).collect();
    res.sort_by(|&a, &b| {
        score[a]
            .total_cmp(&score[b])
            .then_with(|| prior[a].cmp(&prior[b]))
            .then_with(|| b.cmp(&a))
    });
    for (rank, (&incoming, &victim)) in non_res.iter().zip(res.iter()).enumerate() {
        if score[incoming] < HYST_RATIO * score[victim] + HYST_MIN {
            break;
        }
        out.push(SwapProposal {
            layer,
            rank,
            incoming,
            victim,
            gain: score[incoming] - score[victim],
            victim_prior: prior[victim],
        });
    }
}

/// Sorts `proposals` by descending score gain (tie-broken by per-layer rank so
/// every layer gets its top swap before any layer gets a second, then by coldest
/// victim prior) and caps the total swaps for the window to `max_swaps`.
pub(super) fn cap_window_swaps(proposals: &mut Vec<SwapProposal>, max_swaps: usize) {
    proposals.sort_by(|a, b| {
        b.gain
            .total_cmp(&a.gain)
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.victim_prior.cmp(&b.victim_prior))
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.incoming.cmp(&b.incoming))
    });
    proposals.truncate(max_swaps);
}

/// Warps per row of `w4_matvec_fast_ptrs` (must match `w4_offload_warps_per_row`
/// in wave4.cu): experts in host memory want more PCIe reads in flight than the
/// VRAM-only rule gives i-quants.
pub(in crate::cuda) fn offload_warps_per_row(kind: i32, rows: u32, selections: u32, width: u32) -> u32 {
    // 1-2 bit i-quants carry few bytes per weight: decoding, not PCIe, limits them.
    if matches!(kind, 16 | 17 | 19 | 29) || (matches!(kind, 12 | 13) && width % 256 == 0) {
        return crate::cuda::matvec_warps_per_row(kind, rows, selections, width);
    }
    let blocks = (width / 256).max(1);
    let mut warps = 1;
    while warps < 8 && warps < blocks && rows * selections * warps < 16384 {
        warps *= 2;
    }
    warps
}

/// Computes how many resident expert slots each layer keeps when reclaiming at
/// least `need_bytes` of VRAM. Drops one slot at a time from the layer with the
/// most slots so hit rates stay balanced across layers.
pub(super) fn plan_shrink(
    current_slots: &[usize],
    per_slot_bytes: &[u64],
    need_bytes: u64,
) -> Vec<usize> {
    let mut keep = current_slots.to_vec();
    let mut freed = 0u64;
    while freed < need_bytes {
        let best = keep
            .iter()
            .enumerate()
            .filter(|&(il, &n)| n > 0 && per_slot_bytes.get(il).copied().unwrap_or(0) > 0)
            .max_by_key(|&(il, &n)| (n, per_slot_bytes[il], std::cmp::Reverse(il)))
            .map(|(il, _)| il);
        let Some(il) = best else {
            break;
        };
        keep[il] -= 1;
        freed += per_slot_bytes[il];
    }
    keep
}

/// Splits `slot_budget` bytes of VRAM over the layers, one expert at a time to
/// the layer with the fewest slots so far, so every layer gets an equal share.
#[cfg(test)]
pub(super) fn plan_slots(per_slot_bytes: &[u64], n_expert: usize, slot_budget: u64) -> Vec<usize> {
    plan_slots_seeded(per_slot_bytes, n_expert, slot_budget, &[], &[])
        .into_iter()
        .map(|v| v.len())
        .collect()
}

/// Ranks every `(layer, expert)` pair globally by `(count + 1) * weight / bytes` using
/// `prior` and `layer_weight` (percent, 100 where missing) and returns the initial expert indices to cache in each layer under
/// `slot_budget` bytes of VRAM.
pub(super) fn plan_slots_seeded(
    per_slot_bytes: &[u64],
    n_expert: usize,
    slot_budget: u64,
    prior: &[[u16; 256]],
    layer_weight: &[u16],
) -> Vec<Vec<usize>> {
    let mut chosen = vec![Vec::new(); per_slot_bytes.len()];
    let min_bytes = per_slot_bytes
        .iter()
        .copied()
        .filter(|&b| b > 0)
        .min()
        .unwrap_or(u64::MAX);
    if slot_budget < min_bytes || n_expert == 0 {
        return chosen;
    }
    let mut cands: Vec<(u32, u16, u16)> = Vec::with_capacity(per_slot_bytes.len() * n_expert);
    for (l, &bytes) in per_slot_bytes.iter().enumerate() {
        if bytes == 0 {
            continue;
        }
        let weight = u32::from(layer_weight.get(l).copied().unwrap_or(100));
        for e in 0..n_expert {
            let c = prior
                .get(l)
                .and_then(|row| row.get(e))
                .copied()
                .unwrap_or(0);
            cands.push(((u32::from(c) + 1) * weight, l as u16, e as u16));
        }
    }
    cands.sort_by(|&(ca, la, ea), &(cb, lb, eb)| {
        let ba = u128::from(per_slot_bytes[la as usize]);
        let bb = u128::from(per_slot_bytes[lb as usize]);
        (u128::from(ca) * bb)
            .cmp(&(u128::from(cb) * ba))
            .reverse()
            .then_with(|| ea.cmp(&eb))
            .then_with(|| la.cmp(&lb))
    });
    let mut left = slot_budget;
    for (_, l, e) in cands {
        let l = l as usize;
        let bytes = per_slot_bytes[l];
        if bytes <= left {
            chosen[l].push(e as usize);
            left -= bytes;
            if left < min_bytes {
                break;
            }
        }
    }
    chosen
}

/// Writes (or accumulates into an existing file at `path`) the per-`(layer, expert)`
/// routing counts recorded when `PALITO_DUMP_EXPERT_PROFILE=<path>` is set.
pub(super) fn write_router_profile(
    path: &std::path::Path,
    counts: &[u64],
    n_expert: usize,
) -> std::io::Result<()> {
    use std::fmt::Write as _;
    let mut merged = counts.to_vec();
    if let Ok(existing) = std::fs::read_to_string(path) {
        let mut idx = 0usize;
        for line in existing.lines() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            for tok in line.split(|c: char| !c.is_ascii_digit()) {
                if !tok.is_empty()
                    && let Ok(v) = tok.parse::<u64>()
                {
                    if idx < merged.len() {
                        merged[idx] = merged[idx].saturating_add(v);
                    }
                    idx += 1;
                }
            }
        }
    }
    let layers = if n_expert > 0 {
        merged.len() / n_expert
    } else {
        0
    };
    let mut out = String::from(
        "// Generated by `PALITO_DUMP_EXPERT_PROFILE` on Qwen4-35B-A3B (41 layers x 256 experts).\n[\n",
    );
    for l in 0..layers {
        let row = &merged[l * n_expert..(l + 1) * n_expert];
        out.push_str("    [\n");
        for chunk in row.chunks(32) {
            out.push_str("        ");
            for (i, &c) in chunk.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{}", c.min(u16::MAX as u64));
            }
            out.push_str(",\n");
        }
        out.push_str("    ],\n");
    }
    out.push_str("]\n");
    std::fs::write(path, out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn offloaded_wide_iquants_get_more_warps_than_in_vram() {
        // IQ3_S expert, 512 rows x 8 selected, width 2048.
        assert_eq!(super::offload_warps_per_row(21, 512, 8, 2048), 4);
        assert_eq!(crate::cuda::matvec_warps_per_row(21, 512, 8, 2048), 1);
        // IQ1_S keeps the VRAM rule.
        assert_eq!(super::offload_warps_per_row(19, 512, 8, 2048), 1);
    }

    use super::{
        MAX_SWAPS_PER_WINDOW, QWEN4_ROUTER_PRIOR, SwapProposal, cap_window_swaps, plan_shrink,
        plan_slots, plan_slots_seeded, propose_layer_swaps, window_swap_limit,
    };

    #[test]
    fn slots_are_shared_evenly_and_capped() {
        assert_eq!(plan_slots(&[10, 10, 10], 256, 75), vec![3, 2, 2]);
        assert_eq!(plan_slots(&[10, 20], 2, 1000), vec![2, 2]);
        assert_eq!(plan_slots(&[10, 10], 256, 0), vec![0, 0]);
    }

    #[test]
    fn seeded_slots_rank_globally_by_count_plus_one_over_bytes() {
        let mut prior = [[0u16; 256]; 2];
        // Layer 0: experts 5 and 2 are hot; Layer 1: expert 7 is hottest, and its slots are half the size.
        prior[0][5] = 29; // (29 + 1) / 20 = 1.5
        prior[0][2] = 19; // (19 + 1) / 20 = 1.0
        prior[1][7] = 19; // (19 + 1) / 10 = 2.0
        prior[1][3] = 4;  // (4 + 1) / 10 = 0.5
        // Budget 50 bytes: picks (1, 7) [10B, val 2.0], (0, 5) [20B, val 1.5], (0, 2) [20B, val 1.0].
        let seeded = plan_slots_seeded(&[20, 10], 16, 50, &prior, &[]);
        assert_eq!(seeded[0], vec![5, 2]);
        assert_eq!(seeded[1], vec![7]);
        // Weighing layer 1 four times puts (1, 3) at 2.0, ahead of (0, 2).
        let seeded = plan_slots_seeded(&[20, 10], 16, 40, &prior, &[100, 400]);
        assert_eq!(seeded[0], vec![5]);
        assert_eq!(seeded[1], vec![7, 3]);
    }

    #[test]
    fn builtin_qwen4_router_prior_covers_all_41_layers() {
        assert_eq!(QWEN4_ROUTER_PRIOR.len(), 41);
        for (l, row) in QWEN4_ROUTER_PRIOR.iter().enumerate() {
            let sum: u64 = row.iter().map(|&c| u64::from(c)).sum();
            assert!(sum > 0, "layer {l} prior must be non-empty");
        }
    }

    #[test]
    fn hysteresis_blocks_single_hit_against_recent_slot_and_small_gain_swaps() {
        // 4 experts: 0 and 1 are in VRAM slots; 2 and 3 are in host memory.
        let slot_of = [0, 1, -1, -1];
        let prior = [100u16, 10, 50, 5];
        // Case 1: resident experts have score 0.95; a single hit (1.0 < 1.15 * 0.95 + 0.15 = 1.2425) is blocked.
        let mut out = Vec::new();
        propose_layer_swaps(0, &slot_of, &[0.95, 0.95, 1.0, 0.0], &prior, &mut out);
        assert!(out.is_empty());

        // Case 2: unused resident slot (score 0.0) accepts a newly routed expert (score 1.0 >= 0.15), evicting lowest prior (1).
        propose_layer_swaps(0, &slot_of, &[0.0, 0.0, 1.0, 0.0], &prior, &mut out);
        assert_eq!(
            out,
            vec![SwapProposal {
                layer: 0,
                rank: 0,
                incoming: 2,
                victim: 1,
                gain: 1.0,
                victim_prior: 10,
            }]
        );

        // Case 3: resident experts have score 2.0; uncached expert with score 2.1 < 1.05 * 2.0 + 0.05 = 2.15 is blocked.
        out.clear();
        propose_layer_swaps(0, &slot_of, &[2.0, 2.0, 2.1, 0.0], &prior, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn larger_chunks_promote_as_many_experts_per_token() {
        // Decode windows and chunks up to 512 tokens keep the fixed cap.
        assert_eq!(window_swap_limit(16), MAX_SWAPS_PER_WINDOW);
        assert_eq!(window_swap_limit(512), MAX_SWAPS_PER_WINDOW);
        assert_eq!(window_swap_limit(2048), 4 * window_swap_limit(512));
    }

    #[test]
    fn window_swap_cap_keeps_highest_gain_promotions() {
        let mut props = vec![
            SwapProposal { layer: 0, rank: 0, incoming: 10, victim: 1, gain: 2.0, victim_prior: 10 },
            SwapProposal { layer: 1, rank: 0, incoming: 20, victim: 2, gain: 5.5, victim_prior: 5 },
            SwapProposal { layer: 2, rank: 1, incoming: 30, victim: 3, gain: 3.5, victim_prior: 20 },
            SwapProposal { layer: 3, rank: 0, incoming: 40, victim: 4, gain: 3.5, victim_prior: 40 },
        ];
        cap_window_swaps(&mut props, 2);
        assert_eq!(props.len(), 2);
        assert_eq!((props[0].layer, props[0].incoming), (1, 20));
        assert_eq!((props[1].layer, props[1].incoming), (3, 40));
    }

    #[test]
    fn plan_shrink_drops_from_fullest_layers_until_need_met() {
        let keep = plan_shrink(&[10, 12, 10], &[100, 100, 100], 350);
        assert_eq!(keep, vec![9, 9, 10]);
        let freed: u64 = [10, 12, 10]
            .iter()
            .zip(&keep)
            .map(|(old, new)| (old - new) as u64 * 100)
            .sum();
        assert!(freed >= 350);
        assert_eq!(plan_shrink(&[1, 1], &[100, 100], 500), vec![0, 0]);
        assert_eq!(plan_shrink(&[5, 5], &[100, 100], 0), vec![5, 5]);
    }
}
