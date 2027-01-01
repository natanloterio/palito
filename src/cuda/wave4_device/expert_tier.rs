//! SSD -> pinned-RAM expert tier for Qwen4 MoE layers (`HostStore::Tiered`).
//!
//! # Protocol & Memory Ordering
//! The GPU (`w4_tier_ring`, `w4_tier_wait` in `src/cuda/wave4.cu`) and the host
//! server thread (`palito-tier-srv`) communicate through three device-mapped
//! pinned host buffers (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`):
//!
//! - `header` (`TierHeader`): `ring`, `layer`, `n_miss` are written only by the GPU;
//!   `ack`, `status` are written only by the server thread; `abort` is written only
//!   by the host during shutdown.
//! - `miss_list` (`[n_expert]` of `i32`): written only by `w4_tier_ring` before
//!   publishing `header.ring`, read only by the server thread and `w4_tier_wait`
//!   after observing that ring.
//! - `miss_dptrs` (`[n_expert]` of `u64`): written only by the server thread before
//!   publishing `header.ack`, read only by `w4_tier_wait` after observing that ack.
//!
//! Ordering guarantees:
//! 1. **Ring (GPU -> Host)**: `w4_tier_ring` writes `miss_list[0..n_miss]`,
//!    `header.layer`, `header.n_miss`, issues `__threadfence_system()`, then
//!    publishes monotonic sequence `s` (`s != 0`) via `st.release.sys.global.u32`
//!    on `header.ring` followed by `__threadfence_system()`. The server polls
//!    `header.ring` with `read_volatile`; on `r != seen_ring` it executes
//!    `fence(Ordering::Acquire)` before volatile-reading `layer`, `n_miss`, and
//!    `miss_list[0..n_miss]`.
//! 2. **Ack (Host -> GPU)**: The server drops its previous layer's `Lease` (safe
//!    because `w4_tier_ring` executes in-order on the same CUDA stream after the
//!    previous layer's `*_ptrs` kernels completed), acquires the new experts from
//!    `RamTier`, writes each slot's mapped device pointer (or `fallback_dptr` on
//!    error) to `miss_dptrs[0..n_miss]` via `write_volatile`, stores the new `Lease`
//!    in `held_lease`, executes `fence(Ordering::Release)`, and publishes
//!    `header.ack = r` via `write_volatile`. `w4_tier_wait` polls `header.ack` via
//!    `ld.acquire.sys.global.u32` until `(int)(ack - s) >= 0` (or `header.abort`),
//!    executes `__threadfence_system()`, and builds the layer's device pointer
//!    tables `eff0..2`.
//!
//! # Deadlock Freedom (`slots >= 2 * n_expert`)
//! Only these threads ever call `RamTier::acquire`:
//! - The CPU doorbell thread (decode and MTP verify), which first drops the server
//!   thread's lease, asks for at most one layer's misses and drops its own lease before it
//!   acknowledges. It takes the place of the server thread below: never both at once.
//! - The server thread (`palito-tier-srv`), which always drops its previous layer's
//!   `Lease` before calling `acquire` and requests at most `n_expert` unique keys
//!   (one layer's misses, even for a 96-row prefill chunk).
//! - The host thread during `rebalance_experts`, which always synchronizes
//!   `swap_event` and drops its previous promotion `Lease` before acquiring, only
//!   acquires keys reported resident by `contains()`, and caps each promotion batch
//!   to at most `slots - n_expert` unique keys.
//!
//! Because no thread ever calls `acquire` while holding a `Lease` (satisfying
//! `RamTier`'s non-reentrancy contract) and `slots >= 2 * n_expert`:
//! - When the host holds a promotion lease (`<= slots - n_expert` slots), at least
//!   `n_expert` slots remain free or unpinned in the LRU, so
//!   the server's acquire (`<= n_expert` keys) always has `reclaimable >= needed`
//!   and can never block waiting for the host's promotion lease.
//! - Symmetrically, while the server holds a layer lease (`<= n_expert` slots),
//!   at least `slots - n_expert` slots remain reclaimable (and promotion only acquires
//!   already-resident keys via the zero-eviction all-hit fast path), so promotion
//!   can never block on the server's lease while waiting to launch the next step.

use crate::cuda::split_memory::MappedHostBuffer;
use crate::cuda::{CudaContext, ExpertLoaderFactory, ExpertSpanLoader, failure};
use crate::expert_io::{DEFAULT_THREADS, ExpertReader, IS_SUPPORTED, LINUX_ONLY_ERROR, ReadSpan};
use crate::expert_ram::{ExpertKey, Lease, RamTier, RamTierStats, SlotStore, TierTiming};
use crate::{Error, Result, transformer::invalid};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Byte alignment of each tensor inside a RAM expert slot so all vectorized CUDA
/// loads (`uint4`, `uint2`, 128-bit) remain naturally aligned.
pub(super) const SLOT_TENSOR_ALIGN: usize = 256;

/// Must match `W4_TIER_MAX_EXPERTS` in `src/cuda/wave4.cu`.
pub(super) const TIER_MAX_EXPERTS: usize = 4096;

/// Spin window after the last ring or `wake()` before the server backs off to short naps.
const SERVER_SPIN_WINDOW: Duration = Duration::from_millis(10);

/// How long after the last ring or `wake()` the server keeps polling for rings.
/// Must exceed any quiet gap inside one GPU step: nothing unparks the server mid-step.
const SERVER_POLL_WINDOW: Duration = Duration::from_secs(1);

/// Nap between polls once the spin window has passed; bounds mid-step ring latency.
const SERVER_POLL_NAP: Duration = Duration::from_micros(20);

/// Park interval while idle (woken immediately by `ExpertTier::wake()`).
const SERVER_IDLE_PARK: Duration = Duration::from_millis(50);

#[inline]
pub(super) fn align_up_256(n: usize) -> usize {
    n.next_multiple_of(SLOT_TENSOR_ALIGN)
}

/// Disk location and in-slot byte offset for one expert tensor of a layer.
#[derive(Clone, Copy, Debug)]
pub(super) struct TierTensorLayout {
    pub file_idx: usize,
    pub file_offset: u64,
    pub expert_bytes: usize,
    pub slot_offset: usize,
}

/// Disk and RAM-slot layout of all expert tensors in one MoE layer
/// (`[gate_up, down]` if fused, `[gate, up, down]` if split; empty for dense layers).
#[derive(Clone, Debug, Default)]
pub(super) struct TierLayerLayout {
    pub tensors: Vec<TierTensorLayout>,
    pub expert_bytes_total: u64,
}

/// Device-mapped pinned host slot pool filled on demand by an [`ExpertSpanLoader`]
/// (default [`ExpertReader`]). Cheaply cloneable handle over shared pinned storage.
#[derive(Clone)]
pub(super) struct PinnedSlots(Arc<PinnedSlotsInner>);

struct PinnedSlotsInner {
    buf: MappedHostBuffer<u8>,
    slot_bytes: usize,
    slots: usize,
    layers: Vec<TierLayerLayout>,
    loader: Arc<dyn ExpertSpanLoader>,
}

// SAFETY: `RamTier` guarantees that `load` writes only to exclusively reserved
// `Loading` slots, and no slot is read while loading or written while pinned by
// any `Lease`. `MappedHostBuffer<u8>` is `Send + Sync` (`CU_MEMHOSTALLOC_PORTABLE`)
// and `loader` is `Send + Sync`.
unsafe impl Send for PinnedSlotsInner {}
unsafe impl Sync for PinnedSlotsInner {}

impl PinnedSlots {
    pub fn new(
        ctx: &Arc<CudaContext>,
        slots: usize,
        slot_bytes: usize,
        layers: Vec<TierLayerLayout>,
        loader: Arc<dyn ExpertSpanLoader>,
    ) -> Result<Self> {
        if slots == 0 {
            return Err(invalid("PinnedSlots requires at least 1 slot"));
        }
        validate_slot_layouts(&layers, slot_bytes)?;
        let total_bytes = slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| invalid("tiered expert RAM slot buffer size overflow"))?;
        let buf = MappedHostBuffer::<u8>::alloc_uninit(ctx, total_bytes)?;
        Ok(Self(Arc::new(PinnedSlotsInner {
            buf,
            slot_bytes,
            slots,
            layers,
            loader,
        })))
    }

    #[inline]
    pub fn host_ptr_to_dptr(&self, ptr: *const u8) -> u64 {
        let base = self.0.buf.host_ptr() as usize;
        let off = (ptr as usize).checked_sub(base).expect("ptr within PinnedSlots");
        debug_assert!(off < self.0.buf.len());
        self.0.buf.device_ptr() + off as u64
    }

    #[inline]
    pub fn loader(&self) -> &Arc<dyn ExpertSpanLoader> {
        &self.0.loader
    }

    #[inline]
    pub fn slots(&self) -> usize {
        self.0.slots
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.0.slot_bytes
    }
}

impl SlotStore for PinnedSlots {
    fn slot_ptr(&self, slot: usize) -> *mut u8 {
        assert!(
            slot < self.0.slots,
            "PinnedSlots slot {slot} out of bounds ({})",
            self.0.slots
        );
        // SAFETY: `slot * self.0.slot_bytes` is strictly within `self.0.buf`.
        unsafe { self.0.buf.host_ptr().add(slot * self.0.slot_bytes) }
    }

    fn load(&self, jobs: &[(ExpertKey, usize)]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut read_jobs: Vec<(ReadSpan, &mut [u8])> = Vec::with_capacity(jobs.len() * 3);
        for &(key, slot) in jobs {
            let layout = self.0.layers.get(key.layer as usize).ok_or_else(|| {
                Error::Invalid(format!("tiered expert key layer {} out of range", key.layer))
            })?;
            if layout.tensors.is_empty() {
                return Err(Error::Invalid(format!(
                    "tiered expert key layer {} has no offloaded expert tensors",
                    key.layer
                )));
            }
            let base = self.slot_ptr(slot);
            for t in &layout.tensors {
                let offset = t
                    .file_offset
                    .checked_add((key.expert as u64).saturating_mul(t.expert_bytes as u64))
                    .ok_or_else(|| Error::Invalid("expert tensor file offset overflow".into()))?;
                let span = ReadSpan {
                    file: t.file_idx,
                    offset,
                    len: t.expert_bytes,
                };
                // SAFETY: `RamTier` guarantees every `slot` in `jobs` is distinct and
                // exclusively reserved (`Loading`), and each tensor `t` occupies a
                // non-overlapping `[t.slot_offset .. t.slot_offset + t.expert_bytes]`
                // region within `[0 .. self.0.slot_bytes]`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(base.add(t.slot_offset), t.expert_bytes)
                };
                read_jobs.push((span, dst));
            }
        }
        self.0.loader.read_many(&mut read_jobs)
    }

    fn expert_bytes(&self, key: ExpertKey) -> u64 {
        self.0
            .layers
            .get(key.layer as usize)
            .map_or(0, |l| l.expert_bytes_total)
    }
}

/// Validates that every tensor in every layer fits within `[0..slot_bytes]` without
/// overflow and that no two tensors in the same layer overlap. Enforces the safety
/// precondition for `unsafe { slice::from_raw_parts_mut }` in `PinnedSlots::load`.
pub(super) fn validate_slot_layouts(layers: &[TierLayerLayout], slot_bytes: usize) -> Result<()> {
    if slot_bytes == 0 {
        return Err(invalid("PinnedSlots slot_bytes must be non-zero"));
    }
    for (layer_idx, layer) in layers.iter().enumerate() {
        for (ti, t) in layer.tensors.iter().enumerate() {
            let end = t.slot_offset.checked_add(t.expert_bytes).ok_or_else(|| {
                invalid(format!(
                    "PinnedSlots layer {layer_idx} tensor {ti} offset ({}) + len ({}) overflows usize",
                    t.slot_offset, t.expert_bytes
                ))
            })?;
            if end > slot_bytes {
                return Err(invalid(format!(
                    "PinnedSlots layer {layer_idx} tensor {ti} range [{}..{end}) exceeds slot_bytes ({slot_bytes})",
                    t.slot_offset
                )));
            }
            for (tj, other) in layer.tensors.iter().enumerate().skip(ti + 1) {
                let other_end = other.slot_offset.checked_add(other.expert_bytes).ok_or_else(|| {
                    invalid(format!(
                        "PinnedSlots layer {layer_idx} tensor {tj} offset ({}) + len ({}) overflows usize",
                        other.slot_offset, other.expert_bytes
                    ))
                })?;
                if t.slot_offset < other_end && other.slot_offset < end {
                    return Err(invalid(format!(
                        "PinnedSlots layer {layer_idx} tensors {ti} [{}..{end}) and {tj} [{}..{other_end}) overlap",
                        t.slot_offset, other.slot_offset
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Shared device-mapped ring/ack header between `w4_tier_ring`/`w4_tier_wait` and
/// the host server thread. Layout must match `struct W4TierHeader` in `src/cuda/wave4.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TierHeader {
    pub ring: u32,
    pub ack: u32,
    pub abort: u32,
    pub layer: i32,
    pub n_miss: i32,
    pub status: u32,
}

struct TierServerShared {
    active: AtomicBool,
    shutdown: AtomicBool,
    dead: AtomicBool,
    has_error: AtomicBool,
    error: Mutex<Option<Error>>,
    held_lease: Mutex<Option<Lease>>,
    rings: AtomicU64,
    experts_served: AtomicU64,
    serve_ns: AtomicU64,
    /// Bumped by `wake()`, so the server restarts its polling window even when it is
    /// still active from the previous step.
    wakes: AtomicU64,
}

struct RawAddr(usize);
unsafe impl Send for RawAddr {}

/// Validates platform support, expert count, and RAM slot budget (`>= 2 * n_expert`).
/// Returns the number of RAM slots to allocate.
pub(super) fn validate_ram_limit(
    ram_limit_bytes: u64,
    slot_bytes: usize,
    n_expert: usize,
) -> Result<usize> {
    if !IS_SUPPORTED {
        return Err(invalid(LINUX_ONLY_ERROR));
    }
    if n_expert == 0 || n_expert > TIER_MAX_EXPERTS {
        return Err(invalid(format!(
            "tiered expert cache supports 1..={TIER_MAX_EXPERTS} experts per layer (got {n_expert})"
        )));
    }
    if slot_bytes == 0 {
        return Err(invalid("tiered expert slot_bytes must be non-zero"));
    }
    let min_slots = n_expert
        .checked_mul(2)
        .ok_or_else(|| invalid("tiered expert min_slots overflow"))?;
    let min_bytes = (min_slots as u64)
        .checked_mul(slot_bytes as u64)
        .ok_or_else(|| invalid("tiered expert minimum RAM bytes overflow"))?;
    let slots = (ram_limit_bytes / slot_bytes as u64) as usize;
    if slots < min_slots {
        return Err(invalid(format!(
            "RAM limit ({ram_limit_bytes} bytes, {slots} slots) is too small for tiered expert cache: \
             need at least {min_bytes} bytes ({min_slots} slots of {slot_bytes} bytes; 2 * n_expert)"
        )));
    }
    Ok(slots)
}

/// Owns the bounded pinned-RAM expert cache (`RamTier<PinnedSlots>`), the
/// mapped GPU/host ring buffers, the zeroed error-fallback slot, and the server thread.
///
/// Drop ordering: callers MUST call `abort_and_stop()`, synchronize all GPU streams
/// touching `header`/`miss_list`/`miss_dptrs`/`fallback_buf`/`PinnedSlots`, and
/// drop any promotion `Lease` BEFORE `ExpertTier` is dropped.
pub(super) struct ExpertTier {
    ram_tier: Arc<RamTier<PinnedSlots>>,
    pinned_slots: PinnedSlots,
    header: MappedHostBuffer<TierHeader>,
    miss_list: MappedHostBuffer<i32>,
    miss_dptrs: MappedHostBuffer<u64>,
    fallback_buf: MappedHostBuffer<u8>,
    shared: Arc<TierServerShared>,
    server_thread: Option<thread::Thread>,
    server: Option<JoinHandle<()>>,
    n_expert: usize,
    /// Reads done by `warm`, left out of `stats()` and `timing()`.
    warm_stats: RamTierStats,
    warm_load_ns: u64,
}

/// Picks the experts to load into the `slots` RAM slots before the first request:
/// the most routed ones first, among `(routing count, key)` candidates not in VRAM.
/// Ordered least routed first, so loading them in order leaves the most routed ones
/// most recently used.
fn warm_order(mut candidates: Vec<(u16, ExpertKey)>, slots: usize) -> Vec<ExpertKey> {
    candidates.sort_by_key(|&(count, k)| (std::cmp::Reverse(count), k.expert, k.layer));
    candidates.truncate(slots);
    candidates.into_iter().rev().map(|(_, k)| k).collect()
}

impl ExpertTier {
    pub fn new(
        ctx: &Arc<CudaContext>,
        file_paths: &[PathBuf],
        layers: Vec<TierLayerLayout>,
        n_expert: usize,
        slot_bytes: usize,
        ram_limit_bytes: u64,
        loader_factory: Option<ExpertLoaderFactory>,
    ) -> Result<Self> {
        let slots = validate_ram_limit(ram_limit_bytes, slot_bytes, n_expert)?;
        let min_slots = 2 * n_expert;

        let loader: Arc<dyn ExpertSpanLoader> = match loader_factory {
            Some(factory) => (factory.0)(file_paths)?,
            None => Arc::new(ExpertReader::open(file_paths, DEFAULT_THREADS)?),
        };

        let pinned_slots = PinnedSlots::new(
            ctx,
            slots,
            slot_bytes,
            layers,
            loader,
        )?;
        let ram_tier = Arc::new(RamTier::new(pinned_slots.clone(), slots, min_slots)?);

        let header = MappedHostBuffer::<TierHeader>::alloc_zeroed(ctx, 1)?;
        let miss_list = MappedHostBuffer::<i32>::alloc_zeroed(ctx, n_expert)?;
        let miss_dptrs = MappedHostBuffer::<u64>::alloc_zeroed(ctx, n_expert)?;
        let fallback_buf = MappedHostBuffer::<u8>::alloc_zeroed(ctx, slot_bytes)?;

        let shared = Arc::new(TierServerShared {
            active: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            error: Mutex::new(None),
            held_lease: Mutex::new(None),
            rings: AtomicU64::new(0),
            experts_served: AtomicU64::new(0),
            serve_ns: AtomicU64::new(0),
            wakes: AtomicU64::new(0),
        });

        let hdr_raw = RawAddr(header.host_ptr() as usize);
        let list_raw = RawAddr(miss_list.host_ptr() as usize);
        let dptrs_raw = RawAddr(miss_dptrs.host_ptr() as usize);
        let fallback_dptr = fallback_buf.device_ptr();
        let ram_srv = Arc::clone(&ram_tier);
        let slots_srv = pinned_slots.clone();
        let shared_srv = Arc::clone(&shared);

        let server = thread::Builder::new()
            .name("palito-tier-srv".into())
            .spawn(move || {
                server_loop(
                    hdr_raw,
                    list_raw,
                    dptrs_raw,
                    n_expert,
                    fallback_dptr,
                    ram_srv,
                    slots_srv,
                    shared_srv,
                );
            })
            .map_err(failure)?;
        let server_thread = Some(server.thread().clone());

        Ok(Self {
            ram_tier,
            pinned_slots,
            header,
            miss_list,
            miss_dptrs,
            fallback_buf,
            shared,
            server_thread,
            server: Some(server),
            n_expert,
            warm_stats: RamTierStats::default(),
            warm_load_ns: 0,
        })
    }

    #[inline]
    pub fn header_dptr(&self) -> u64 {
        self.header.device_ptr()
    }

    #[inline]
    pub fn miss_list_dptr(&self) -> u64 {
        self.miss_list.device_ptr()
    }

    #[inline]
    pub fn miss_dptrs_dptr(&self) -> u64 {
        self.miss_dptrs.device_ptr()
    }

    #[inline]
    pub fn fallback_dptr(&self) -> u64 {
        self.fallback_buf.device_ptr()
    }

    #[inline]
    pub fn loader(&self) -> &Arc<dyn ExpertSpanLoader> {
        self.pinned_slots.loader()
    }

    #[inline]
    pub fn slots(&self) -> usize {
        self.pinned_slots.slots()
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.pinned_slots.slot_bytes()
    }

    /// Lets the CPU doorbell compute experts from this tier's RAM slots.
    pub fn bell_source(&self) -> Arc<dyn super::cpu_bell::ExpertSource> {
        Arc::new(BellSource {
            ram_tier: Arc::clone(&self.ram_tier),
            shared: Arc::clone(&self.shared),
        })
    }

    /// Wakes the server thread so it is hot and spinning before MoE layers ring.
    #[inline]
    pub fn wake(&self) {
        self.shared.wakes.fetch_add(1, Ordering::Release);
        if !self.shared.active.swap(true, Ordering::AcqRel)
            && let Some(t) = &self.server_thread
        {
            t.unpark();
        }
    }

    /// Returns `true` if `key` is currently resident in `RamTier`.
    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.ram_tier.contains(key)
    }

    /// Acquires a `Lease` covering resident experts for VRAM promotion.
    /// Caller MUST NOT hold any existing `Lease` and MUST pass at most `n_expert` keys.
    pub fn acquire_resident(&self, keys: &[ExpertKey]) -> Result<Lease> {
        self.ram_tier.acquire(keys)
    }

    /// Drops the server thread's held lease from the last layer of the previous step.
    ///
    /// SAFETY CONTRACT: caller MUST synchronize the GPU compute stream first so no
    /// kernel is still reading from the leased RAM slots and no ring is in flight.
    pub fn release_lease(&self) {
        let mut guard = self
            .shared
            .held_lease
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    #[inline]
    pub fn is_dead(&self) -> bool {
        self.shared.dead.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_error(&self) -> bool {
        self.shared.has_error.load(Ordering::Acquire) || self.shared.dead.load(Ordering::Acquire)
    }

    /// Returns a clear error when the server thread has exited unexpectedly.
    pub fn dead_error(&self) -> Error {
        Error::Backend("tiered expert server thread exited unexpectedly".into())
    }

    /// Clears a transient per-request read error and returns the first recorded error,
    /// if any. If the server thread died unexpectedly (`is_dead()`), the fatal state
    /// remains latched so every later request on this engine also fails cleanly.
    ///
    /// Caller MUST synchronize the GPU compute stream first so no queued kernels from
    /// the failed step remain in flight.
    pub fn take_error(&self) -> Option<Error> {
        let mut guard = self.shared.error.lock().unwrap_or_else(|e| e.into_inner());
        let err = guard.take();
        if self.shared.dead.load(Ordering::Acquire) {
            Some(err.unwrap_or_else(|| self.dead_error()))
        } else {
            self.shared.has_error.store(false, Ordering::Release);
            err
        }
    }

    /// Fills the RAM slots from SSD before the first request, so its experts are not
    /// all first-time reads. `candidates` are `(routing count, key)` pairs outside VRAM.
    pub fn warm(&mut self, candidates: Vec<(u16, ExpertKey)>) -> Result<()> {
        for batch in warm_order(candidates, self.slots()).chunks(self.n_expert) {
            // The lease drops right away: the experts stay resident but evictable.
            drop(self.ram_tier.acquire(batch)?);
        }
        self.warm_stats = self.ram_tier.stats();
        self.warm_load_ns = self.ram_tier.load_ns();
        Ok(())
    }

    /// Cache statistics since `warm`.
    pub fn stats(&self) -> RamTierStats {
        let (now, warm) = (self.ram_tier.stats(), self.warm_stats);
        RamTierStats {
            hits: now.hits - warm.hits,
            misses: now.misses - warm.misses,
            bytes_read: now.bytes_read - warm.bytes_read,
            evictions: now.evictions - warm.evictions,
        }
    }

    pub fn timing(&self) -> TierTiming {
        TierTiming {
            rings: self.shared.rings.load(Ordering::Relaxed),
            serve_ns: self.shared.serve_ns.load(Ordering::Relaxed),
            load_ns: self.ram_tier.load_ns() - self.warm_load_ns,
        }
    }

    #[allow(dead_code)]
    pub fn server_counters(&self) -> (u64, u64) {
        (
            self.shared.rings.load(Ordering::Relaxed),
            self.shared.experts_served.load(Ordering::Relaxed),
        )
    }

    /// Sets `header.abort = 1` so any spinning `w4_tier_wait` kernel exits immediately
    /// (falling back to `fallback_buf`) and joins the server thread while keeping all
    /// mapped host buffers alive until `Drop` runs after stream synchronization.
    pub fn abort_and_stop(&mut self) {
        if self.shared.shutdown.swap(true, Ordering::AcqRel) {
            return;
        }
        let hdr = &mut self.header.as_mut_slice()[0];
        // SAFETY: `hdr.abort` is a device-mapped u32 polled with `ld.acquire.sys` on GPU.
        unsafe {
            (&mut hdr.abort as *mut u32).write_volatile(1);
        }
        fence(Ordering::Release);
        self.shared.active.store(true, Ordering::Release);
        if let Some(t) = &self.server_thread {
            t.unpark();
        }
        if let Some(h) = self.server.take() {
            let _ = h.join();
        }
    }
}

/// Serves the CPU doorbell from the tier. Its rings and the tier server's come from the same
/// CUDA stream, so only one of the two threads is ever serving.
struct BellSource {
    ram_tier: Arc<RamTier<PinnedSlots>>,
    shared: Arc<TierServerShared>,
}

impl super::cpu_bell::ExpertSource for BellSource {
    fn pin(&self, layer: usize, experts: &[u16]) -> Option<Lease> {
        let t0 = Instant::now();
        // The kernels that read the tier server's last lease ran before this ring. Dropping it
        // keeps `n_expert` slots reclaimable (see "Deadlock Freedom").
        *self.shared.held_lease.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if self.shared.has_error.load(Ordering::Acquire) {
            return None;
        }
        let keys: Vec<ExpertKey> = experts
            .iter()
            .map(|&expert| ExpertKey { layer: layer as u16, expert })
            .collect();
        let lease = match self.ram_tier.acquire(&keys) {
            Ok(lease) => Some(lease),
            Err(err) => {
                self.shared
                    .error
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert(err);
                self.shared.has_error.store(true, Ordering::Release);
                None
            }
        };
        self.shared
            .serve_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.shared.rings.fetch_add(1, Ordering::Relaxed);
        self.shared
            .experts_served
            .fetch_add(experts.len() as u64, Ordering::Relaxed);
        lease
    }
}

impl Drop for ExpertTier {
    fn drop(&mut self) {
        self.abort_and_stop();
        self.release_lease();
    }
}

/// Publishes unexpected server-exit failure state (`error`, `dead`, `has_error`)
/// strictly BEFORE releasing the GPU via `header.abort = 1`. That way any host
/// thread whose `stream.synchronize()` / `memcpy_dtoh()` returns because the GPU
/// observed `abort == 1` is guaranteed to see `dead == true`, `has_error == true`,
/// and the recorded `error` in `check_tier_error()`.
fn finish_server_exit(shared: &TierServerShared, mut write_abort: impl FnMut()) {
    if !shared.shutdown.load(Ordering::Acquire) {
        {
            let mut err_guard = shared.error.lock().unwrap_or_else(|e| e.into_inner());
            if err_guard.is_none() {
                *err_guard = Some(Error::Backend(
                    "tiered expert server thread exited unexpectedly".into(),
                ));
            }
        }
        shared.dead.store(true, Ordering::Release);
        shared.has_error.store(true, Ordering::Release);
        fence(Ordering::Release);
    }
    write_abort();
    fence(Ordering::Release);
}

/// RAII guard installed at the entry of `server_loop`. Covers every exit path
/// (panic, unwind, or unexpected return) except a normal `shutdown`:
/// latches `error`, `dead = true`, and `has_error = true` first, then publishes
/// `header.abort = 1` so no `w4_tier_wait` kernel can spin forever and no caller
/// can observe `abort` before the failure state is visible.
struct ServerExitGuard {
    hdr_ptr: *mut TierHeader,
    shared: Arc<TierServerShared>,
}

impl Drop for ServerExitGuard {
    fn drop(&mut self) {
        finish_server_exit(&self.shared, || {
            // SAFETY: `hdr_ptr` points to device-mapped pinned `TierHeader`, which
            // stays alive until after `server.join()` in `ExpertTier::abort_and_stop`.
            unsafe {
                (&mut (*self.hdr_ptr).abort as *mut u32).write_volatile(1);
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn server_loop(
    hdr_raw: RawAddr,
    list_raw: RawAddr,
    dptrs_raw: RawAddr,
    n_expert: usize,
    fallback_dptr: u64,
    ram_tier: Arc<RamTier<PinnedSlots>>,
    pinned_slots: PinnedSlots,
    shared: Arc<TierServerShared>,
) {
    let hdr_ptr = hdr_raw.0 as *mut TierHeader;
    let _exit_guard = ServerExitGuard {
        hdr_ptr,
        shared: Arc::clone(&shared),
    };
    let list_ptr = list_raw.0 as *const i32;
    let dptrs_ptr = dptrs_raw.0 as *mut u64;
    let mut seen_ring = 0u32;
    let mut last_ring = Instant::now();
    let mut seen_wakes = 0u64;
    let mut spins = 0u32;
    let mut keys_buf: Vec<ExpertKey> = Vec::with_capacity(n_expert);

    loop {
        // SAFETY: `hdr_ptr` points to device-mapped pinned `TierHeader`, valid until
        // after `server.join()` completes in `abort_and_stop`.
        let r = unsafe { (&(*hdr_ptr).ring as *const u32).read_volatile() };
        if r != seen_ring {
            // Pair with GPU's `__threadfence_system()` + `st.release.sys` on `hdr.ring`.
            fence(Ordering::Acquire);
            shared.active.store(true, Ordering::Release);
            seen_ring = r;
            last_ring = Instant::now();
            let serve_t0 = last_ring;
            spins = 0;

            let (layer, n_miss) = unsafe {
                let layer = (&(*hdr_ptr).layer as *const i32).read_volatile();
                let n_miss = (&(*hdr_ptr).n_miss as *const i32).read_volatile();
                (layer.max(0) as u16, (n_miss.max(0) as usize).min(n_expert))
            };

            // Drop the previous layer's lease BEFORE calling `RamTier::acquire` so this
            // thread never violates `RamTier`'s non-reentrancy rule. Safe because
            // `w4_tier_ring` runs in-order on the same CUDA stream after the previous
            // layer's `*_ptrs` kernels completed.
            {
                let mut guard = shared.held_lease.lock().unwrap_or_else(|e| e.into_inner());
                *guard = None;
            }

            let status: u32 = if shared.has_error.load(Ordering::Acquire) {
                // Request already failed on an earlier layer: acknowledge immediately
                // with valid fallback pointers so remaining queued kernels drain safely.
                for i in 0..n_miss {
                    unsafe { dptrs_ptr.add(i).write_volatile(fallback_dptr) };
                }
                1
            } else {
                keys_buf.clear();
                for i in 0..n_miss {
                    let e = unsafe { list_ptr.add(i).read_volatile() };
                    keys_buf.push(ExpertKey {
                        layer,
                        expert: e.clamp(0, (n_expert - 1) as i32) as u16,
                    });
                }

                match ram_tier.acquire(&keys_buf) {
                    Ok(lease) => {
                        for (i, &key) in keys_buf.iter().enumerate() {
                            let dptr = pinned_slots.host_ptr_to_dptr(lease.ptr(key));
                            unsafe { dptrs_ptr.add(i).write_volatile(dptr) };
                        }
                        // Store the lease BEFORE acknowledging so the GPU cannot
                        // complete and synchronize before `held_lease` is updated.
                        {
                            let mut guard =
                                shared.held_lease.lock().unwrap_or_else(|e| e.into_inner());
                            *guard = Some(lease);
                        }
                        0
                    }
                    Err(err) => {
                        {
                            let mut err_guard =
                                shared.error.lock().unwrap_or_else(|e| e.into_inner());
                            if err_guard.is_none() {
                                *err_guard = Some(err);
                            }
                        }
                        shared.has_error.store(true, Ordering::Release);
                        for i in 0..n_miss {
                            unsafe { dptrs_ptr.add(i).write_volatile(fallback_dptr) };
                        }
                        1
                    }
                }
            };

            unsafe { (&mut (*hdr_ptr).status as *mut u32).write_volatile(status) };
            // Pair with GPU's `ld.acquire.sys` on `hdr.ack` + `__threadfence_system()`.
            fence(Ordering::Release);
            unsafe { (&mut (*hdr_ptr).ack as *mut u32).write_volatile(r) };

            shared
                .serve_ns
                .fetch_add(serve_t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.rings.fetch_add(1, Ordering::Relaxed);
            shared
                .experts_served
                .fetch_add(n_miss as u64, Ordering::Relaxed);
            continue;
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        if !shared.active.load(Ordering::Acquire) {
            // Idle: stay parked without burning CPU; `wake()` unparks immediately.
            thread::park_timeout(SERVER_IDLE_PARK);
            if shared.active.load(Ordering::Acquire) {
                last_ring = Instant::now();
                spins = 0;
            }
            continue;
        }

        spins = spins.wrapping_add(1);
        if (spins & 4095) != 0 && last_ring.elapsed() <= SERVER_SPIN_WINDOW {
            std::hint::spin_loop();
            continue;
        }
        let wakes = shared.wakes.load(Ordering::Acquire);
        if wakes != seen_wakes {
            seen_wakes = wakes;
            last_ring = Instant::now();
            continue;
        }
        let quiet = last_ring.elapsed();
        if quiet > SERVER_POLL_WINDOW {
            shared.active.store(false, Ordering::Release);
            // Full barrier so a concurrent `wake()`'s `swap(true)` or GPU's ring write
            // cannot be missed before parking.
            fence(Ordering::SeqCst);
            let r2 = unsafe { (&(*hdr_ptr).ring as *const u32).read_volatile() };
            if r2 != seen_ring {
                shared.active.store(true, Ordering::Release);
                continue;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if !shared.active.load(Ordering::Acquire) {
                thread::park_timeout(SERVER_IDLE_PARK);
                if shared.active.load(Ordering::Acquire) {
                    last_ring = Instant::now();
                    spins = 0;
                }
            }
        } else if quiet > SERVER_SPIN_WINDOW {
            // The step may still be running: nothing unparks this thread when the GPU
            // rings, so keep polling instead of parking.
            thread::park_timeout(SERVER_POLL_NAP);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Held by tests that start a server: one of them finds the thread by name.
    static SERVER_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn validate_ram_limit_refuses_under_two_n_expert_and_names_minimum_bytes() {
        let slot_bytes = align_up_256(1024 * 1024);
        let n_expert = 256;
        let min_bytes = (2 * n_expert) as u64 * slot_bytes as u64;

        let err = validate_ram_limit(min_bytes - 1, slot_bytes, n_expert).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&min_bytes.to_string()),
            "expected error to name minimum bytes ({min_bytes}), got: {msg}"
        );
        assert!(
            msg.contains("512"),
            "expected error to name min_slots (512), got: {msg}"
        );

        let exact = validate_ram_limit(min_bytes, slot_bytes, n_expert).unwrap();
        assert_eq!(exact, 512);
    }

    #[test]
    fn server_exit_publishes_error_before_abort() {
        let make_shared = |shutdown: bool| TierServerShared {
            active: AtomicBool::new(false),
            shutdown: AtomicBool::new(shutdown),
            dead: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            error: Mutex::new(None),
            held_lease: Mutex::new(None),
            rings: AtomicU64::new(0),
            experts_served: AtomicU64::new(0),
            serve_ns: AtomicU64::new(0),
            wakes: AtomicU64::new(0),
        };

        // Unexpected exit: error, dead, and has_error MUST already be visible at the
        // moment `header.abort = 1` is written.
        let unexpected = make_shared(false);
        let mut abort_written = false;
        finish_server_exit(&unexpected, || {
            assert!(
                unexpected.dead.load(Ordering::Acquire),
                "dead must be published before header.abort = 1"
            );
            assert!(
                unexpected.has_error.load(Ordering::Acquire),
                "has_error must be published before header.abort = 1"
            );
            assert!(
                unexpected.error.lock().unwrap().is_some(),
                "error must be recorded before header.abort = 1"
            );
            abort_written = true;
        });
        assert!(abort_written);

        // Normal shutdown: abort is written without latching dead/has_error.
        let normal = make_shared(true);
        let mut shutdown_abort_written = false;
        finish_server_exit(&normal, || {
            assert!(!normal.dead.load(Ordering::Acquire));
            assert!(!normal.has_error.load(Ordering::Acquire));
            assert!(normal.error.lock().unwrap().is_none());
            shutdown_abort_written = true;
        });
        assert!(shutdown_abort_written);
    }

    #[test]
    fn pinned_slots_refuses_overlapping_and_out_of_range_layouts() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        struct DummyLoader;
        impl ExpertSpanLoader for DummyLoader {
            fn read_many(&self, _jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()> {
                Ok(())
            }
        }
        let loader: Arc<dyn ExpertSpanLoader> = Arc::new(DummyLoader);

        // Out-of-range: offset + len > slot_bytes.
        let oob = vec![TierLayerLayout {
            tensors: vec![TierTensorLayout {
                file_idx: 0,
                file_offset: 0,
                expert_bytes: 300,
                slot_offset: 256,
            }],
            expert_bytes_total: 300,
        }];
        let err = PinnedSlots::new(&ctx, 2, 512, oob, Arc::clone(&loader))
            .err()
            .expect("out-of-range tensor layout must be refused");
        assert!(
            err.to_string().contains("exceeds slot_bytes"),
            "unexpected error: {err}"
        );

        // Overflow: offset + len overflows usize.
        let overflow = vec![TierLayerLayout {
            tensors: vec![TierTensorLayout {
                file_idx: 0,
                file_offset: 0,
                expert_bytes: 64,
                slot_offset: usize::MAX - 16,
            }],
            expert_bytes_total: 64,
        }];
        assert!(
            PinnedSlots::new(&ctx, 2, 512, overflow, Arc::clone(&loader)).is_err(),
            "overflowing tensor offset must be refused"
        );

        // Overlapping: tensor 0 [0..300) and tensor 1 [256..512) overlap on [256..300).
        let overlap = vec![TierLayerLayout {
            tensors: vec![
                TierTensorLayout {
                    file_idx: 0,
                    file_offset: 0,
                    expert_bytes: 300,
                    slot_offset: 0,
                },
                TierTensorLayout {
                    file_idx: 0,
                    file_offset: 300,
                    expert_bytes: 256,
                    slot_offset: 256,
                },
            ],
            expert_bytes_total: 556,
        }];
        let err = PinnedSlots::new(&ctx, 2, 512, overlap, Arc::clone(&loader))
            .err()
            .expect("overlapping tensor layouts must be refused");
        assert!(
            err.to_string().contains("overlap"),
            "unexpected error: {err}"
        );

        // Valid disjoint layout within slot_bytes succeeds.
        let valid = vec![TierLayerLayout {
            tensors: vec![
                TierTensorLayout {
                    file_idx: 0,
                    file_offset: 0,
                    expert_bytes: 256,
                    slot_offset: 0,
                },
                TierTensorLayout {
                    file_idx: 0,
                    file_offset: 256,
                    expert_bytes: 256,
                    slot_offset: 256,
                },
            ],
            expert_bytes_total: 512,
        }];
        assert!(PinnedSlots::new(&ctx, 2, 512, valid, loader).is_ok());
    }

    /// Serves Q8_0 blocks that differ by file offset; `fail` makes every read an error.
    struct BlockLoader {
        fail: Arc<AtomicBool>,
    }

    fn q8_0_blocks(offset: u64, out: &mut [u8]) {
        for (b, block) in out.chunks_mut(34).enumerate() {
            block[..2].copy_from_slice(&0x2c00u16.to_le_bytes()); // scale 0.25
            for (i, v) in block[2..].iter_mut().enumerate() {
                *v = (offset as usize / 34 * 7 + b * 31 + i * 13) as u8;
            }
        }
    }

    impl ExpertSpanLoader for BlockLoader {
        fn read_many(&self, jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()> {
            if self.fail.load(Ordering::Acquire) {
                return Err(Error::Backend("injected read failure".into()));
            }
            for (span, out) in jobs.iter_mut() {
                q8_0_blocks(span.offset, out);
            }
            Ok(())
        }
    }

    /// The CPU must compute the same outputs from the tier's slots as from experts at fixed
    /// addresses, while slots are evicted and reused, and a failed read must reach the caller.
    #[test]
    fn bell_computes_experts_from_tier_slots() {
        use super::super::cpu_bell::{BellHeader, CpuBell, LayerHostMeta, TensorHostMeta};
        let _serial = SERVER_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        const W: usize = 64;
        const FF: usize = 32;
        const N_EXPERT: usize = 8;
        // gate and up are [W, FF], down is [FF, W]: all take the same bytes in Q8_0.
        let expert_bytes = W * FF / 32 * 34;
        let slot_tensor = align_up_256(expert_bytes);
        let layers = 4;
        let file_offset = |layer: usize, t: usize| ((layer * 3 + t) * N_EXPERT * expert_bytes) as u64;
        let mut ram = vec![0u8; layers * 3 * N_EXPERT * expert_bytes];
        q8_0_blocks(0, &mut ram);
        for (e, chunk) in ram.chunks_mut(expert_bytes).enumerate() {
            q8_0_blocks((e * expert_bytes) as u64, chunk);
        }

        let layouts = (0..layers)
            .map(|l| TierLayerLayout {
                tensors: (0..3)
                    .map(|t| TierTensorLayout {
                        file_idx: 0,
                        file_offset: file_offset(l, t),
                        expert_bytes,
                        slot_offset: t * slot_tensor,
                    })
                    .collect(),
                expert_bytes_total: 3 * expert_bytes as u64,
            })
            .collect();
        let metas = |base: &dyn Fn(usize, usize) -> usize| -> Vec<LayerHostMeta> {
            (0..layers)
                .map(|l| LayerHostMeta {
                    tensors: std::array::from_fn(|t| TensorHostMeta {
                        base: base(l, t),
                        expert_bytes,
                        kind: 8,
                        width: if t == 2 { FF } else { W } as i32,
                        rows: if t == 2 { W } else { FF } as i32,
                    }),
                    n_tensors: 3,
                    fused: false,
                    n_expert: N_EXPERT,
                    width: W,
                    n_ff: FF,
                })
                .collect()
        };
        let fail = Arc::new(AtomicBool::new(false));
        let factory = {
            let fail = Arc::clone(&fail);
            ExpertLoaderFactory(Arc::new(move |_| {
                Ok(Arc::new(BlockLoader { fail: Arc::clone(&fail) }) as Arc<dyn ExpertSpanLoader>)
            }))
        };
        let slot_bytes = 3 * slot_tensor;
        // Half of the experts fit, so later rings evict earlier ones.
        let ram_limit = (2 * N_EXPERT * slot_bytes) as u64;
        let tier =
            ExpertTier::new(&ctx, &[], layouts, N_EXPERT, slot_bytes, ram_limit, Some(factory)).unwrap();
        let ram_base = ram.as_ptr() as usize;
        let fixed_metas = metas(&|l, t| ram_base + file_offset(l, t) as usize);
        let mut fixed = CpuBell::new(&ctx, fixed_metas, W, 1, true, false, None).unwrap();
        let slot_metas = metas(&|_, t| t * slot_tensor);
        let mut tiered = CpuBell::new(&ctx, slot_metas, W, 1, true, false, Some(tier.bell_source())).unwrap();

        // Plays the GPU's part of the handshake.
        let ring = |bell: &mut CpuBell, seq: u32, layer: usize, jobs: &[(i32, i32)]| -> Vec<u32> {
            for (i, x) in bell.h_x.as_mut_slice().iter_mut().enumerate() {
                *x = ((i * 37 + seq as usize * 11) % 97) as f32 / 48.0 - 1.0;
            }
            let hdr: *mut BellHeader = bell.header.as_mut_slice().as_mut_ptr();
            bell.wake();
            // SAFETY: `hdr` is valid until `bell` drops; no kernel runs in this test.
            unsafe {
                for (j, &(expert, row)) in jobs.iter().enumerate() {
                    (&raw mut (*hdr).e[j]).write_volatile(expert);
                    (&raw mut (*hdr).row[j]).write_volatile(row);
                    (&raw mut (*hdr).w[j]).write_volatile(0.5 + j as f32);
                }
                (&raw mut (*hdr).layer).write_volatile(layer as i32);
                (&raw mut (*hdr).n_jobs).write_volatile(jobs.len() as i32);
                (&raw mut (*hdr).rows).write_volatile(2);
                fence(Ordering::Release);
                (&raw mut (*hdr).ring).write_volatile(seq);
                let t0 = Instant::now();
                while (&raw const (*hdr).ack).read_volatile() != seq {
                    assert!(t0.elapsed() < Duration::from_secs(5), "ring never acknowledged");
                    std::hint::spin_loop();
                }
            }
            fence(Ordering::Acquire);
            bell.h_y.as_slice()[..2 * W].iter().map(|v| v.to_bits()).collect()
        };

        let mut seq = 0u32;
        for round in 0..3i32 {
            for layer in 0..layers {
                seq += 1;
                let e = |i: i32| (i * 3 + round) % N_EXPERT as i32;
                // Expert `e(0)` serves both rows.
                let jobs = [(e(0), 0), (e(1), 0), (e(2), 0), (e(0), 1), (e(3), 1), (e(4), 1)];
                let want = ring(&mut fixed, seq, layer, &jobs);
                assert!(want.iter().any(|&b| f32::from_bits(b) != 0.0));
                assert_eq!(ring(&mut tiered, seq, layer, &jobs), want, "round {round} layer {layer}");
            }
        }
        assert!(tier.stats().evictions > 0, "the test must reuse slots: {:?}", tier.stats());
        assert!(!tier.has_error());

        // Experts not used above, so they are read again; the ring is still acknowledged.
        fail.store(true, Ordering::Release);
        for layer in 0..layers {
            seq += 1;
            let jobs: Vec<(i32, i32)> = (0..N_EXPERT as i32).map(|e| (e, 0)).collect();
            ring(&mut tiered, seq, layer, &jobs);
        }
        let err = tier.take_error().expect("the read error must be reported");
        assert!(err.to_string().contains("injected read failure"), "unexpected error: {err}");
        assert!(!tier.has_error());

        // The next request works again.
        fail.store(false, Ordering::Release);
        seq += 1;
        let jobs = [(1, 0), (6, 1)];
        let want = ring(&mut fixed, seq, 0, &jobs);
        assert_eq!(ring(&mut tiered, seq, 0, &jobs), want);
    }

    #[test]
    fn warm_order_keeps_most_routed_and_loads_them_last() {
        let key = |layer, expert| ExpertKey { layer, expert };
        let cands = vec![(5, key(0, 0)), (0, key(0, 1)), (9, key(1, 0)), (7, key(1, 1))];
        assert_eq!(
            warm_order(cands.clone(), 3),
            vec![key(0, 0), key(1, 1), key(1, 0)]
        );
        assert_eq!(warm_order(cands, 99).len(), 4);
        assert!(warm_order(Vec::new(), 3).is_empty());
    }

    /// A GPU step can go longer than `SERVER_SPIN_WINDOW` between two rings (layers whose
    /// experts are all in VRAM never ring). The GPU spins until the ack, so a server that
    /// slept through such a gap would stall the whole step.
    #[test]
    fn ring_after_quiet_gap_is_served_promptly() {
        let _serial = SERVER_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        struct DummyLoader;
        impl ExpertSpanLoader for DummyLoader {
            fn read_many(&self, _jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()> {
                Ok(())
            }
        }
        let factory = ExpertLoaderFactory(Arc::new(|_| {
            Ok(Arc::new(DummyLoader) as Arc<dyn ExpertSpanLoader>)
        }));
        let layout = vec![TierLayerLayout {
            tensors: vec![TierTensorLayout {
                file_idx: 0,
                file_offset: 0,
                expert_bytes: 256,
                slot_offset: 0,
            }],
            expert_bytes_total: 256,
        }];
        let mut tier = ExpertTier::new(&ctx, &[], layout, 4, 256, 8 * 256, Some(factory)).unwrap();
        let hdr = tier.header.host_ptr();

        // Plays the GPU's part of the handshake and returns the ring-to-ack latency.
        let mut seq = 0u32;
        let mut ring = || {
            seq += 1;
            // SAFETY: `hdr` is valid until `tier` drops; no kernel runs in this test.
            unsafe {
                (&raw mut (*hdr).layer).write_volatile(0);
                (&raw mut (*hdr).n_miss).write_volatile(1);
                fence(Ordering::Release);
                (&raw mut (*hdr).ring).write_volatile(seq);
            }
            let t0 = Instant::now();
            while unsafe { (&raw const (*hdr).ack).read_volatile() } != seq {
                assert!(t0.elapsed() < Duration::from_secs(2), "ring never acknowledged");
                std::hint::spin_loop();
            }
            t0.elapsed()
        };

        // Median, so one preemption on a busy machine does not fail the test.
        tier.wake();
        let mut gaps: Vec<Duration> = (0..9)
            .map(|_| {
                thread::sleep(Duration::from_millis(25));
                ring()
            })
            .collect();
        gaps.sort();
        assert!(gaps[4] < Duration::from_millis(2), "mid-step ring latency {gaps:?}");

        // A wake while the server is still polling restarts its polling window.
        let mut rewoken: Vec<Duration> = (0..3)
            .map(|_| {
                thread::sleep(SERVER_POLL_WINDOW * 3 / 4);
                tier.wake();
                thread::sleep(SERVER_POLL_WINDOW / 2);
                ring()
            })
            .collect();
        rewoken.sort();
        assert!(rewoken[1] < Duration::from_millis(2), "latency after re-wake {rewoken:?}");

        tier.abort_and_stop();
    }

    #[test]
    fn idle_server_thread_uses_negligible_cpu() {
        let _serial = SERVER_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        struct DummyLoader;
        impl ExpertSpanLoader for DummyLoader {
            fn read_many(&self, _jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()> {
                Ok(())
            }
        }
        let factory = ExpertLoaderFactory(Arc::new(|_| {
            Ok(Arc::new(DummyLoader) as Arc<dyn ExpertSpanLoader>)
        }));
        let layout = vec![TierLayerLayout {
            tensors: vec![TierTensorLayout {
                file_idx: 0,
                file_offset: 0,
                expert_bytes: 256,
                slot_offset: 0,
            }],
            expert_bytes_total: 256,
        }];
        let mut tier = ExpertTier::new(&ctx, &[], layout, 4, 256, 8 * 256, Some(factory)).unwrap();
        // Let the server settle into idle park.
        thread::sleep(Duration::from_millis(50));

        // Sample the server thread's CPU ticks from /proc/self/task/<tid>/stat over 500 ms.
        #[cfg(target_os = "linux")]
        {
            fn server_cpu_ticks() -> Option<u64> {
                for entry in std::fs::read_dir("/proc/self/task").ok()?.flatten() {
                    let comm = std::fs::read_to_string(entry.path().join("comm")).ok()?;
                    if comm.trim() == "palito-tier-srv" {
                        let stat = std::fs::read_to_string(entry.path().join("stat")).ok()?;
                        let rparen = stat.rfind(')')?;
                        let fields: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
                        // utime is field 14 overall => index 11 after ')'; stime is index 12.
                        let utime: u64 = fields.get(11)?.parse().ok()?;
                        let stime: u64 = fields.get(12)?.parse().ok()?;
                        return Some(utime + stime);
                    }
                }
                None
            }
            let t0 = server_cpu_ticks().expect("find palito-tier-srv in /proc/self/task");
            thread::sleep(Duration::from_millis(500));
            let t1 = server_cpu_ticks().expect("find palito-tier-srv in /proc/self/task");
            let delta = t1.saturating_sub(t0);
            eprintln!("idle palito-tier-srv CPU ticks over 500 ms: {delta} (<= 2 expected, 0 = 0.0%)");
            assert!(
                delta <= 2,
                "idle server thread burned {delta} ticks over 500 ms (expected ~0)"
            );
        }

        tier.abort_and_stop();
    }
}
