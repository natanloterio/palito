//! Indirect device-resident `ExpertSlotDesc` table for dynamic VRAM / UVA MoE caching
//! without `CudaGraph` re-capture.
//!
//! Each expert `e in 0..n_experts` owns a 56-byte `ExpertSlotDesc` entry in device memory
//! holding raw 64-bit GPU/UVA pointers for `(gate, up, down)` packed E2M1 weights and UE8M0
//! block-32 scales, plus `codec_id` and `tier_flag`.
//!
//! Dynamic expert promotions copy weights on `dma_stream` and then invoke
//! [`IndirectExpertTable::update_slot_after_event`], which enqueues a 56-byte
//! `cuMemcpyHtoDAsync_v2` strictly *after* the weight transfer on `dma_stream` and records
//! `dma_ready_event`. Waiting on `dma_ready_event` from `compute_stream` guarantees that
//! captured `CudaGraph` nodes never observe a half-written expert or stale pointer.

use crate::{
    Error, Result,
    cuda::split_memory::MappedHostBuffer,
    nvfp4::{decode_e2m1, encode_e2m1},
};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, sys};
use std::{
    ffi::c_void,
    mem::size_of,
    ptr,
    sync::Arc,
};

/// Contiguous K-dimension scale block size for OCP `MXFP4` (`E2M1 + UE8M0`).
pub const MXFP4_BLK_SIZE: usize = 32;

/// Expert resident in pinned hot VRAM (GDDR7).
pub const TIER_VRAM_HOT: u8 = 0;
/// Expert resident in dynamic LRU VRAM slot (GDDR7).
pub const TIER_VRAM_LRU: u8 = 1;
/// Expert resident in page-locked device-mapped host DDR5 accessed over PCIe 5.0 UVA.
pub const TIER_UVA_PINNED: u8 = 2;
/// Expert offloaded to CPU-only tier (skipped by GPU indirect MoE kernels).
pub const TIER_CPU_COLD: u8 = 3;

/// `Codec::NvFp4Blk16` discriminant (`src/plt1.rs`).
pub const CODEC_NVFP4_BLK16: u8 = 20;
/// `Codec::MxFp4Blk32` discriminant (`src/plt1.rs`).
pub const CODEC_MXFP4_BLK32: u8 = 21;

/// Sliding-window length (`W = 16` decode steps) for TinyLFU expert admission.
pub const TINYLFU_WINDOW_STEPS: usize = 16;
/// Minimum distinct-step appearances within `TINYLFU_WINDOW_STEPS` to promote a cold expert.
pub const TINYLFU_MIN_WINDOW_FREQ: u16 = 2;
/// Minimum token hits in a single batch to immediately promote a cold expert.
pub const TINYLFU_MIN_BATCH_COUNT: u16 = 3;
/// Bit-width of the 384-bit GPU resident expert bitmask (`[u64; 6]`).
pub const MAX_EXPERTS_384: usize = 384;

fn moe_cache_err(e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA MoeCache: {e}"))
}

fn drv_err(op: &str, code: sys::CUresult) -> Error {
    Error::Backend(format!("CUDA MoeCache {op} failed: {code:?}"))
}

/// 56-byte device-resident descriptor pointing to one expert's `(gate, up, down)` weight and
/// scale buffers in either GDDR7 VRAM or device-mapped pinned DDR5 (UVA).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertSlotDesc {
    pub gate_q: u64,
    pub up_q: u64,
    pub down_q: u64,
    pub gate_sf: u64,
    pub up_sf: u64,
    pub down_sf: u64,
    pub codec_id: u8,
    pub tier_flag: u8,
    pub _pad: [u8; 6],
}

const _: () = assert!(size_of::<ExpertSlotDesc>() == 56);

impl ExpertSlotDesc {
    /// Creates an empty `TIER_CPU_COLD` descriptor with null pointers.
    #[inline]
    pub const fn cpu_cold() -> Self {
        Self {
            gate_q: 0,
            up_q: 0,
            down_q: 0,
            gate_sf: 0,
            up_sf: 0,
            down_sf: 0,
            codec_id: CODEC_MXFP4_BLK32,
            tier_flag: TIER_CPU_COLD,
            _pad: [0; 6],
        }
    }

    /// Creates an `MXFP4` (`Codec::MxFp4Blk32`) descriptor for the given device/UVA pointers.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub const fn new_mxfp4(
        gate_q: u64,
        up_q: u64,
        down_q: u64,
        gate_sf: u64,
        up_sf: u64,
        down_sf: u64,
        tier_flag: u8,
    ) -> Self {
        Self {
            gate_q,
            up_q,
            down_q,
            gate_sf,
            up_sf,
            down_sf,
            codec_id: CODEC_MXFP4_BLK32,
            tier_flag,
            _pad: [0; 6],
        }
    }
}

/// Decodes a single `UE8M0` exponent byte (`0..=254`) to `f32` via a single bit shift,
/// matching `__uint_as_float((uint32_t)e << 23)` in `src/cuda/mxfp4.cu`.
#[inline]
pub fn decode_ue8m0(e: u8) -> f32 {
    f32::from_bits(u32::from(e) << 23)
}

/// Encodes a non-negative block maximum `amax` into the smallest `UE8M0` power-of-two scale
/// `2^(e - 127) >= amax / 6.0` (or `0` when `amax <= 0.0`).
#[inline]
pub fn encode_ue8m0_ceil(amax: f32) -> u8 {
    if !(amax > 0.0) {
        return 0;
    }
    let min_norm = f32::from_bits(1u32 << 23);
    let target = (amax / 6.0).max(min_norm);
    let bits = target.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x7F_FFFF;
    let ceil_exp = if mant != 0 { exp + 1 } else { exp };
    ceil_exp.clamp(1, 254) as u8
}

/// Quantizes a row-major `[rows, cols]` FP32 matrix (`cols % 32 == 0`) into OCP `MXFP4`
/// (`packed_e2m1: [rows, cols / 2]`, `scales_ue8m0: [rows, cols / 32]`).
pub fn quantize_mxfp4_matrix(w: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(MXFP4_BLK_SIZE) {
        return Err(Error::Invalid(format!(
            "MXFP4 requires cols ({cols}) multiple of {MXFP4_BLK_SIZE}"
        )));
    }
    if w.len() != rows * cols {
        return Err(Error::Invalid(format!(
            "MXFP4 matrix len {} != rows ({rows}) * cols ({cols})",
            w.len()
        )));
    }
    let blocks_per_row = cols / MXFP4_BLK_SIZE;
    let packed_per_row = cols / 2;
    let mut packed = vec![0u8; rows * packed_per_row];
    let mut scales = vec![0u8; rows * blocks_per_row];

    for r in 0..rows {
        let row_in = &w[r * cols..(r + 1) * cols];
        let row_q = &mut packed[r * packed_per_row..(r + 1) * packed_per_row];
        let row_sf = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let blk = &row_in[b * MXFP4_BLK_SIZE..(b + 1) * MXFP4_BLK_SIZE];
            let amax = blk.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            let sf_u8 = encode_ue8m0_ceil(amax);
            row_sf[b] = sf_u8;
            let sf = decode_ue8m0(sf_u8);
            let inv_sf = if sf > 0.0 { 1.0 / sf } else { 0.0 };
            for pair in 0..(MXFP4_BLK_SIZE / 2) {
                let lo = encode_e2m1(blk[pair * 2] * inv_sf);
                let hi = encode_e2m1(blk[pair * 2 + 1] * inv_sf);
                row_q[b * 16 + pair] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
        }
    }
    Ok((packed, scales))
}

/// Scalar host reference matvec `y = W_mxfp4 * x` for `[rows, cols]` MXFP4 weights.
pub fn mxfp4_reference_matvec(
    packed: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let blocks_per_row = cols / MXFP4_BLK_SIZE;
    let packed_per_row = cols / 2;
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row_q = &packed[r * packed_per_row..(r + 1) * packed_per_row];
        let row_sf = &scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let sf = decode_ue8m0(row_sf[b]);
            let mut blk_sum = 0.0f32;
            for pair in 0..(MXFP4_BLK_SIZE / 2) {
                let byte = row_q[b * 16 + pair];
                let w0 = decode_e2m1(byte & 0x0F);
                let w1 = decode_e2m1(byte >> 4);
                let k = b * MXFP4_BLK_SIZE + pair * 2;
                blk_sum += w0 * x[k] + w1 * x[k + 1];
            }
            acc += blk_sum * sf;
        }
        y[r] = acc;
    }
    y
}

/// Device-resident indirection table of [`ExpertSlotDesc`] entries (`[n_experts]`).
///
/// Kernels read expert pointers through this fixed device address so dynamic VRAM LRU
/// promotions/evictions and UVA fallbacks update only a 56-byte descriptor via
/// [`IndirectExpertTable::update_slot_after_event`] without invalidating captured `CudaGraph`s.
pub struct IndirectExpertTable {
    ctx: Arc<CudaContext>,
    n_experts: usize,
    d_slots: CudaSlice<u8>,
    d_slots_ptr: sys::CUdeviceptr,
    host_slots: Vec<ExpertSlotDesc>,
    /// Pinned ring buffer backing async 56-byte `cuMemcpyHtoDAsync_v2` descriptor updates.
    staging: MappedHostBuffer<ExpertSlotDesc>,
    staging_cursor: usize,
    /// Non-timing `CUevent` recorded on `dma_stream` immediately after each slot descriptor copy.
    dma_ready_event: sys::CUevent,
}

// SAFETY: `IndirectExpertTable` owns a CUDA context handle, device slice, portable pinned host
// buffer, and `CUevent`; all mutations take `&mut self`.
unsafe impl Send for IndirectExpertTable {}
unsafe impl Sync for IndirectExpertTable {}

impl IndirectExpertTable {
    /// Allocates an `IndirectExpertTable` for `n_experts` initialized to `ExpertSlotDesc::cpu_cold()`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        n_experts: usize,
    ) -> Result<Self> {
        let slots = vec![ExpertSlotDesc::cpu_cold(); n_experts];
        Self::from_slots(ctx, stream, &slots)
    }

    /// Allocates an `IndirectExpertTable` and uploads `slots` to device memory on `stream`.
    pub fn from_slots(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        slots: &[ExpertSlotDesc],
    ) -> Result<Self> {
        if slots.is_empty() {
            return Err(Error::Invalid(
                "IndirectExpertTable requires n_experts >= 1".into(),
            ));
        }
        ctx.bind_to_thread().map_err(moe_cache_err)?;

        let n_experts = slots.len();
        let byte_len = n_experts
            .checked_mul(size_of::<ExpertSlotDesc>())
            .ok_or_else(|| Error::Invalid("IndirectExpertTable byte size overflow".into()))?;

        // SAFETY: `ExpertSlotDesc` is `#[repr(C)]` with no padding holes (`_pad: [u8; 6]` is explicit).
        let raw_bytes =
            unsafe { std::slice::from_raw_parts(slots.as_ptr() as *const u8, byte_len) };
        let d_slots = stream.clone_htod(raw_bytes).map_err(moe_cache_err)?;
        let d_slots_ptr = {
            let (p, _g) = d_slots.device_ptr(stream);
            p
        };

        let staging_len = n_experts.max(64);
        let staging = MappedHostBuffer::<ExpertSlotDesc>::alloc_zeroed(ctx, staging_len)?;

        let mut dma_ready_event: sys::CUevent = ptr::null_mut();
        let res = unsafe {
            sys::cuEventCreate(
                &mut dma_ready_event,
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
            )
        };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuEventCreate", res));
        }

        Ok(Self {
            ctx: Arc::clone(ctx),
            n_experts,
            d_slots,
            d_slots_ptr,
            host_slots: slots.to_vec(),
            staging,
            staging_cursor: 0,
            dma_ready_event,
        })
    }

    /// Enqueues an asynchronous 56-byte `cuMemcpyHtoDAsync_v2` of `desc` into device slot
    /// `expert_id` on `dma_stream` strictly *after* any prior weight H2D copies queued on
    /// `dma_stream`, then records `dma_ready_event` on `dma_stream`.
    ///
    /// Call [`IndirectExpertTable::wait_dma_on_stream`] on `compute_stream` before launching
    /// compute kernels or replaying a captured `CudaGraph` so `compute_stream` never observes
    /// a half-written weight buffer or stale slot pointer.
    pub fn update_slot_after_event(
        &mut self,
        expert_id: usize,
        desc: ExpertSlotDesc,
        dma_stream: sys::CUstream,
    ) -> Result<()> {
        if expert_id >= self.n_experts {
            return Err(Error::Invalid(format!(
                "IndirectExpertTable::update_slot_after_event: expert_id {expert_id} >= n_experts {}",
                self.n_experts
            )));
        }
        self.ctx.bind_to_thread().map_err(moe_cache_err)?;

        let idx = self.staging_cursor % self.staging.len();
        self.staging_cursor = self.staging_cursor.wrapping_add(1);
        self.staging.as_mut_slice()[idx] = desc;
        self.host_slots[expert_id] = desc;

        let dst_ptr = self.d_slots_ptr + (expert_id * size_of::<ExpertSlotDesc>()) as u64;
        // SAFETY: `idx < self.staging.len()` and `staging` is pinned host memory that outlives
        // the queued DMA transfer (ring capacity >= max(n_experts, 64)).
        let src_ptr = unsafe { self.staging.host_ptr().add(idx) as *const c_void };

        let copy_res = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst_ptr,
                src_ptr,
                size_of::<ExpertSlotDesc>(),
                dma_stream,
            )
        };
        if copy_res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuMemcpyHtoDAsync_v2", copy_res));
        }

        let rec_res = unsafe { sys::cuEventRecord(self.dma_ready_event, dma_stream) };
        if rec_res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuEventRecord", rec_res));
        }
        Ok(())
    }

    /// Orders `compute_stream` to wait on `dma_ready_event` purely on the GPU (zero host stall)
    /// so all prior `update_slot_after_event` weight + descriptor copies are visible before
    /// subsequent kernels or `CudaGraph` launches execute.
    pub fn wait_dma_on_stream(&self, compute_stream: sys::CUstream) -> Result<()> {
        self.ctx.bind_to_thread().map_err(moe_cache_err)?;
        let res = unsafe { sys::cuStreamWaitEvent(compute_stream, self.dma_ready_event, 0) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuStreamWaitEvent", res));
        }
        Ok(())
    }

    #[inline]
    pub fn dma_ready_event(&self) -> sys::CUevent {
        self.dma_ready_event
    }

    #[inline]
    pub fn device_slice(&self) -> &CudaSlice<u8> {
        &self.d_slots
    }

    #[inline]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.d_slots_ptr
    }

    #[inline]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    #[inline]
    pub fn host_slot(&self, expert_id: usize) -> Option<ExpertSlotDesc> {
        self.host_slots.get(expert_id).copied()
    }

    #[inline]
    pub fn host_slots(&self) -> &[ExpertSlotDesc] {
        &self.host_slots
    }
}

impl Drop for IndirectExpertTable {
    fn drop(&mut self) {
        if !self.dma_ready_event.is_null() {
            let _ = self.ctx.bind_to_thread();
            // SAFETY: `self.dma_ready_event` was created by `cuEventCreate` on `self.ctx`.
            let _ = unsafe { sys::cuEventDestroy_v2(self.dma_ready_event) };
            self.dma_ready_event = ptr::null_mut();
        }
    }
}

/// Planned VRAM promotion emitted by [`MoeExpertCache::record_and_plan_promotions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromotionOp {
    /// Expert ID admitted for promotion into dynamic VRAM.
    pub expert_id: u16,
    /// Dynamic VRAM slot index (`0..dynamic_slots`) assigned to `expert_id`.
    pub dynamic_slot: usize,
    /// Previously resident dynamic expert evicted from `dynamic_slot`, if any.
    pub evicted_expert_id: Option<u16>,
    /// Sliding-window frequency (`W = 16` steps) of `expert_id` after this step.
    pub window_freq: u16,
    /// Token hit count for `expert_id` in the triggering batch.
    pub batch_count: u16,
}

/// Zipfian static-pinned + TinyLFU-gated dynamic LRU VRAM cache manager for MoE experts.
///
/// Partitions VRAM expert capacity into:
/// - **Static pinned slots** (`static_hot_ids`): immutable hot experts never evicted.
/// - **Dynamic LRU slots** (`dynamic_slots`): managed by a sliding-window (`W = 16` steps)
///   TinyLFU frequency gate that promotes a cold expert only when
///   `window_freq >= 2 || batch_count >= 3`, preventing single-hit cold tokens from thrashing
///   warm VRAM experts.
///
/// Maintains a 384-bit `[u64; 6]` `gpu_resident_mask` updated in $O(1)$ on every promotion
/// and eviction for direct consumption by cache-aware `EB-MTP` speculative admission.
#[derive(Clone, Debug)]
pub struct MoeExpertCache {
    n_experts: usize,
    static_hot_ids: Vec<u16>,
    is_static: Vec<bool>,
    dynamic_slots: usize,
    dynamic_slot_owners: Vec<Option<u16>>,
    dynamic_slot_last_used: Vec<u64>,
    expert_dynamic_slot: Vec<Option<usize>>,
    window_ring: [Vec<u16>; TINYLFU_WINDOW_STEPS],
    window_freq: Vec<u16>,
    step: u64,
    gpu_resident_mask: [u64; 6],
}

impl MoeExpertCache {
    /// Creates a new `MoeExpertCache` for `n_experts` with immutable `static_hot_ids` pinned in
    /// VRAM and `dynamic_slots` TinyLFU-gated LRU slots.
    pub fn new(n_experts: usize, static_hot_ids: &[u16], dynamic_slots: usize) -> Self {
        let mut is_static = vec![false; n_experts];
        let mut dedup_static = Vec::with_capacity(static_hot_ids.len());
        let mut gpu_resident_mask = [0u64; 6];

        for &id in static_hot_ids {
            let idx = id as usize;
            if idx < n_experts && !is_static[idx] {
                is_static[idx] = true;
                dedup_static.push(id);
                if idx < MAX_EXPERTS_384 {
                    gpu_resident_mask[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }

        Self {
            n_experts,
            static_hot_ids: dedup_static,
            is_static,
            dynamic_slots,
            dynamic_slot_owners: vec![None; dynamic_slots],
            dynamic_slot_last_used: vec![0u64; dynamic_slots],
            expert_dynamic_slot: vec![None; n_experts],
            window_ring: std::array::from_fn(|_| Vec::new()),
            window_freq: vec![0u16; n_experts],
            step: 0,
            gpu_resident_mask,
        }
    }

    #[inline]
    fn set_resident_bit(&mut self, expert_id: u16) {
        let idx = expert_id as usize;
        if idx < MAX_EXPERTS_384 {
            self.gpu_resident_mask[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    fn clear_resident_bit(&mut self, expert_id: u16) {
        let idx = expert_id as usize;
        if idx < MAX_EXPERTS_384 {
            self.gpu_resident_mask[idx / 64] &= !(1u64 << (idx % 64));
        }
    }

    /// Records routed `(expert_id, batch_token_count)` observations for the current step,
    /// advances the `W = 16` sliding TinyLFU window, refreshes LRU timestamps for resident
    /// dynamic experts, and emits [`PromotionOp`]s for cold experts passing
    /// `window_freq >= 2 || batch_count >= 3`.
    ///
    /// Updates `gpu_resident_mask` in $O(1)$ per promotion/eviction.
    pub fn record_and_plan_promotions(
        &mut self,
        batch_expert_counts: &[(u16, u16)],
    ) -> Vec<PromotionOp> {
        self.step = self.step.wrapping_add(1);
        let ring_idx = ((self.step.wrapping_sub(1)) as usize) % TINYLFU_WINDOW_STEPS;

        // Expire observations that fell outside the W=16 sliding window.
        for expired_id in self.window_ring[ring_idx].drain(..) {
            let idx = expired_id as usize;
            if idx < self.n_experts {
                self.window_freq[idx] = self.window_freq[idx].saturating_sub(1);
            }
        }

        // Coalesce duplicate expert IDs in the input slice and drop zero-count / OOB entries.
        let mut coalesced: Vec<(u16, u16)> = Vec::with_capacity(batch_expert_counts.len());
        for &(eid, count) in batch_expert_counts {
            if count == 0 || (eid as usize) >= self.n_experts {
                continue;
            }
            coalesced.push((eid, count));
        }
        if coalesced.is_empty() {
            return Vec::new();
        }
        coalesced.sort_unstable_by_key(|&(eid, _)| eid);
        let mut unique: Vec<(u16, u16)> = Vec::with_capacity(coalesced.len());
        for (eid, count) in coalesced {
            if let Some(last) = unique.last_mut()
                && last.0 == eid
            {
                last.1 = last.1.saturating_add(count);
            } else {
                unique.push((eid, count));
            }
        }

        // Record step appearances into the sliding window and gather gated cold candidates.
        let mut candidates: Vec<(u16, u16, u16)> = Vec::new();
        for &(eid, batch_count) in &unique {
            let idx = eid as usize;
            self.window_ring[ring_idx].push(eid);
            self.window_freq[idx] = self.window_freq[idx].saturating_add(1);

            if self.is_static[idx] {
                continue;
            }
            if let Some(slot) = self.expert_dynamic_slot[idx] {
                self.dynamic_slot_last_used[slot] = self.step;
                continue;
            }

            let wfreq = self.window_freq[idx];
            if wfreq >= TINYLFU_MIN_WINDOW_FREQ || batch_count >= TINYLFU_MIN_BATCH_COUNT {
                candidates.push((eid, batch_count, wfreq));
            }
        }

        if self.dynamic_slots == 0 || candidates.is_empty() {
            return Vec::new();
        }

        // Prioritize highest batch_count, then highest window_freq, then lowest expert_id.
        candidates.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut ops = Vec::with_capacity(candidates.len().min(self.dynamic_slots));
        for (eid, batch_count, wfreq) in candidates.into_iter().take(self.dynamic_slots) {
            let target_slot = if let Some(free_slot) =
                self.dynamic_slot_owners.iter().position(Option::is_none)
            {
                free_slot
            } else {
                // Pick the LRU dynamic slot not already active/promoted in this step.
                let victim = (0..self.dynamic_slots)
                    .filter(|&s| self.dynamic_slot_last_used[s] < self.step)
                    .min_by_key(|&s| {
                        let owner_freq = self.dynamic_slot_owners[s]
                            .map(|o| self.window_freq[o as usize])
                            .unwrap_or(0);
                        (self.dynamic_slot_last_used[s], owner_freq, s)
                    });
                match victim {
                    Some(s) => s,
                    None => break,
                }
            };

            let evicted_expert_id = self.dynamic_slot_owners[target_slot];
            if let Some(evicted) = evicted_expert_id {
                self.expert_dynamic_slot[evicted as usize] = None;
                self.clear_resident_bit(evicted);
            }

            self.dynamic_slot_owners[target_slot] = Some(eid);
            self.dynamic_slot_last_used[target_slot] = self.step;
            self.expert_dynamic_slot[eid as usize] = Some(target_slot);
            self.set_resident_bit(eid);

            ops.push(PromotionOp {
                expert_id: eid,
                dynamic_slot: target_slot,
                evicted_expert_id,
                window_freq: wfreq,
                batch_count,
            });
        }

        ops
    }

    /// Returns the 384-bit `[u64; 6]` GPU resident expert bitmask in $O(1)$.
    ///
    /// Bit `e` (`0 <= e < 384`) is `(mask[e / 64] >> (e % 64)) & 1`.
    #[inline]
    pub fn resident_bitmask_384(&self) -> [u64; 6] {
        self.gpu_resident_mask
    }

    #[inline]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    #[inline]
    pub fn dynamic_slots(&self) -> usize {
        self.dynamic_slots
    }

    #[inline]
    pub fn static_hot_ids(&self) -> &[u16] {
        &self.static_hot_ids
    }

    #[inline]
    pub fn dynamic_slot_owners(&self) -> &[Option<u16>] {
        &self.dynamic_slot_owners
    }

    #[inline]
    pub fn is_static_pinned(&self, expert_id: u16) -> bool {
        self.is_static
            .get(expert_id as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn dynamic_slot_of(&self, expert_id: u16) -> Option<usize> {
        self.expert_dynamic_slot
            .get(expert_id as usize)
            .copied()
            .flatten()
    }

    #[inline]
    pub fn is_resident(&self, expert_id: u16) -> bool {
        self.is_static_pinned(expert_id) || self.dynamic_slot_of(expert_id).is_some()
    }

    #[inline]
    pub fn window_freq(&self, expert_id: u16) -> u16 {
        self.window_freq
            .get(expert_id as usize)
            .copied()
            .unwrap_or(0)
    }
}

/// Pinned host weight/scale source pointers for one MXFP4 expert, used by
/// [`execute_promotions_async`] to copy weights onto `dma_stream` and restore fallback
/// descriptors upon eviction.
#[derive(Clone, Copy, Debug)]
pub struct PinnedExpertSource {
    pub gate_q: *const c_void,
    pub gate_q_bytes: usize,
    pub gate_sf: *const c_void,
    pub gate_sf_bytes: usize,
    pub up_q: *const c_void,
    pub up_q_bytes: usize,
    pub up_sf: *const c_void,
    pub up_sf_bytes: usize,
    pub down_q: *const c_void,
    pub down_q_bytes: usize,
    pub down_sf: *const c_void,
    pub down_sf_bytes: usize,
    /// Fallback descriptor (`TIER_UVA_PINNED` or `TIER_CPU_COLD`) written back when this expert
    /// is evicted from its dynamic VRAM slot.
    pub fallback_desc: ExpertSlotDesc,
}

// SAFETY: `PinnedExpertSource` carries immutable pointers to pinned host memory managed by the
// caller for the duration of async DMA transfers.
unsafe impl Send for PinnedExpertSource {}
unsafe impl Sync for PinnedExpertSource {}

/// Extracts exact Top-`top_k` expert IDs per token from flat row-major `[m, n_experts]` router
/// logits and aggregates `(expert_id, batch_token_count)` counts.
pub fn topk_expert_counts_from_logits(
    logits: &[f32],
    m: usize,
    n_experts: usize,
    top_k: usize,
) -> Vec<(u16, u16)> {
    let k = top_k.min(n_experts);
    if m == 0 || n_experts == 0 || k == 0 || logits.len() < m * n_experts {
        return Vec::new();
    }

    let mut counts = vec![0u16; n_experts];
    let mut top: Vec<(f32, usize)> = Vec::with_capacity(k);

    for tok in 0..m {
        let row = &logits[tok * n_experts..(tok + 1) * n_experts];
        top.clear();
        for (eid, &val) in row.iter().enumerate() {
            if top.len() < k {
                top.push((val, eid));
                if top.len() == k {
                    // Keep minimum element at index 0 for O(k) replacement.
                    top.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
                }
            } else {
                let min_entry = top[0];
                let better = match val.total_cmp(&min_entry.0) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => eid < min_entry.1,
                    std::cmp::Ordering::Less => false,
                };
                if better {
                    top[0] = (val, eid);
                    top.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
                }
            }
        }
        for &(_, eid) in &top {
            counts[eid] = counts[eid].saturating_add(1);
        }
    }

    counts
        .into_iter()
        .enumerate()
        .filter_map(|(eid, c)| (c > 0).then_some((eid as u16, c)))
        .collect()
}

/// $L \to L+1$ router-probe prefetch planner: copies layer $L+1$ router logits
/// (`next_router_logits_d: [m, cache.n_experts()]`) D2H on `dma_stream` without stalling
/// `gpu_stream`, selects Top-`top_k` experts per token, and runs
/// [`MoeExpertCache::record_and_plan_promotions`] to produce the async promotion plan.
pub fn prefetch_next_layer_experts(
    next_router_logits_d: &CudaSlice<f32>,
    cache: &mut MoeExpertCache,
    dma_stream: &Arc<CudaStream>,
    top_k: usize,
) -> Result<Vec<PromotionOp>> {
    let n_experts = cache.n_experts();
    if n_experts == 0 || top_k == 0 || next_router_logits_d.is_empty() {
        return Ok(Vec::new());
    }
    let total_elems = next_router_logits_d.len();
    if !total_elems.is_multiple_of(n_experts) {
        return Err(Error::Invalid(format!(
            "prefetch_next_layer_experts: logits len {total_elems} not divisible by n_experts {n_experts}"
        )));
    }
    let m = total_elems / n_experts;
    let host_logits = dma_stream
        .clone_dtoh(next_router_logits_d)
        .map_err(moe_cache_err)?;
    let batch_counts = topk_expert_counts_from_logits(&host_logits, m, n_experts, top_k);
    Ok(cache.record_and_plan_promotions(&batch_counts))
}

/// Issues asynchronous H2D weight copies and [`IndirectExpertTable::update_slot_after_event`]
/// descriptor swaps on `dma_stream` for every planned [`PromotionOp`].
///
/// Evicted experts have their fallback descriptor (e.g. `TIER_UVA_PINNED` or `TIER_CPU_COLD`)
/// restored before the destination dynamic VRAM slot is overwritten, and promoted experts'
/// descriptors are updated strictly *after* all 6 weight/scale `cuMemcpyHtoDAsync_v2` transfers
/// on `dma_stream`.
pub fn execute_promotions_async(
    ops: &[PromotionOp],
    slot_table: &mut IndirectExpertTable,
    dynamic_slot_descs: &[ExpertSlotDesc],
    host_sources: &[PinnedExpertSource],
    dma_stream: sys::CUstream,
) -> Result<()> {
    if ops.is_empty() {
        return Ok(());
    }
    slot_table.ctx.bind_to_thread().map_err(moe_cache_err)?;
    for op in ops {
        let eid = op.expert_id as usize;
        if eid >= host_sources.len() || eid >= slot_table.n_experts() {
            return Err(Error::Invalid(format!(
                "execute_promotions_async: expert_id {eid} out of bounds"
            )));
        }
        if op.dynamic_slot >= dynamic_slot_descs.len() {
            return Err(Error::Invalid(format!(
                "execute_promotions_async: dynamic_slot {} >= {}",
                op.dynamic_slot,
                dynamic_slot_descs.len()
            )));
        }
        if let Some(evicted_id) = op.evicted_expert_id {
            let ev_idx = evicted_id as usize;
            if ev_idx >= host_sources.len() || ev_idx >= slot_table.n_experts() {
                return Err(Error::Invalid(format!(
                    "execute_promotions_async: evicted_expert_id {ev_idx} out of bounds"
                )));
            }
            slot_table.update_slot_after_event(
                ev_idx,
                host_sources[ev_idx].fallback_desc,
                dma_stream,
            )?;
        }

        let src = &host_sources[eid];
        let mut dst_desc = dynamic_slot_descs[op.dynamic_slot];
        dst_desc.tier_flag = TIER_VRAM_LRU;

        let copy_one = |dst: u64, src_ptr: *const c_void, bytes: usize| -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            if dst == 0 || src_ptr.is_null() {
                return Err(Error::Invalid(
                    "execute_promotions_async: null DMA pointer for non-zero transfer".into(),
                ));
            }
            // SAFETY: Caller guarantees `src_ptr` points to `bytes` bytes of valid pinned host
            // memory and `dst` points to `bytes` bytes of valid device memory on `dma_stream`.
            let res = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src_ptr, bytes, dma_stream) };
            if res != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(drv_err("cuMemcpyHtoDAsync_v2", res));
            }
            Ok(())
        };

        copy_one(dst_desc.gate_q, src.gate_q, src.gate_q_bytes)?;
        copy_one(dst_desc.gate_sf, src.gate_sf, src.gate_sf_bytes)?;
        copy_one(dst_desc.up_q, src.up_q, src.up_q_bytes)?;
        copy_one(dst_desc.up_sf, src.up_sf, src.up_sf_bytes)?;
        copy_one(dst_desc.down_q, src.down_q, src.down_q_bytes)?;
        copy_one(dst_desc.down_sf, src.down_sf, src.down_sf_bytes)?;

        slot_table.update_slot_after_event(eid, dst_desc, dma_stream)?;
    }
    Ok(())
}

/// Combined $L \to L+1$ prefetch helper: probes `next_router_logits_d` on `dma_stream`, plans
/// TinyLFU-gated promotions in `cache`, and immediately enqueues async H2D weight transfers +
/// `IndirectExpertTable` descriptor updates on `dma_stream` while layer $L$ runs on `gpu_stream`.
#[allow(clippy::too_many_arguments)]
pub fn prefetch_next_layer_experts_into_table(
    next_router_logits_d: &CudaSlice<f32>,
    cache: &mut MoeExpertCache,
    slot_table: &mut IndirectExpertTable,
    dynamic_slot_descs: &[ExpertSlotDesc],
    host_sources: &[PinnedExpertSource],
    dma_stream: &Arc<CudaStream>,
    top_k: usize,
) -> Result<Vec<PromotionOp>> {
    let ops = prefetch_next_layer_experts(next_router_logits_d, cache, dma_stream, top_k)?;
    if !ops.is_empty() {
        execute_promotions_async(
            &ops,
            slot_table,
            dynamic_slot_descs,
            host_sources,
            dma_stream.cu_stream(),
        )?;
    }
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::nvfp4::CudaNvFp4Runtime;
    use std::mem::{align_of, offset_of};

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_signed(state: &mut u64, scale: f32) -> f32 {
        let u = ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    struct HostMxFp4Expert {
        gate_q: Vec<u8>,
        gate_sf: Vec<u8>,
        up_q: Vec<u8>,
        up_sf: Vec<u8>,
        down_q: Vec<u8>,
        down_sf: Vec<u8>,
    }

    impl HostMxFp4Expert {
        fn random(rng: &mut u64, d_model: usize, inter_dim: usize, amp: f32) -> Self {
            let gate_f32: Vec<f32> = (0..inter_dim * d_model)
                .map(|_| rand_signed(rng, amp))
                .collect();
            let up_f32: Vec<f32> = (0..inter_dim * d_model)
                .map(|_| rand_signed(rng, amp))
                .collect();
            let down_f32: Vec<f32> = (0..d_model * inter_dim)
                .map(|_| rand_signed(rng, amp))
                .collect();
            let (gate_q, gate_sf) = quantize_mxfp4_matrix(&gate_f32, inter_dim, d_model).unwrap();
            let (up_q, up_sf) = quantize_mxfp4_matrix(&up_f32, inter_dim, d_model).unwrap();
            let (down_q, down_sf) = quantize_mxfp4_matrix(&down_f32, d_model, inter_dim).unwrap();
            Self {
                gate_q,
                gate_sf,
                up_q,
                up_sf,
                down_q,
                down_sf,
            }
        }
    }

    struct VramExpertBuffers {
        gate_q: CudaSlice<u8>,
        gate_sf: CudaSlice<u8>,
        up_q: CudaSlice<u8>,
        up_sf: CudaSlice<u8>,
        down_q: CudaSlice<u8>,
        down_sf: CudaSlice<u8>,
    }

    impl VramExpertBuffers {
        fn upload(stream: &Arc<CudaStream>, host: &HostMxFp4Expert) -> Result<Self> {
            Ok(Self {
                gate_q: stream.clone_htod(&host.gate_q).map_err(moe_cache_err)?,
                gate_sf: stream.clone_htod(&host.gate_sf).map_err(moe_cache_err)?,
                up_q: stream.clone_htod(&host.up_q).map_err(moe_cache_err)?,
                up_sf: stream.clone_htod(&host.up_sf).map_err(moe_cache_err)?,
                down_q: stream.clone_htod(&host.down_q).map_err(moe_cache_err)?,
                down_sf: stream.clone_htod(&host.down_sf).map_err(moe_cache_err)?,
            })
        }

        fn alloc_zeroed(
            stream: &Arc<CudaStream>,
            d_model: usize,
            inter_dim: usize,
        ) -> Result<Self> {
            let gu_q = inter_dim * (d_model / 2);
            let gu_sf = inter_dim * (d_model / MXFP4_BLK_SIZE);
            let dn_q = d_model * (inter_dim / 2);
            let dn_sf = d_model * (inter_dim / MXFP4_BLK_SIZE);
            Ok(Self {
                gate_q: stream.alloc_zeros::<u8>(gu_q).map_err(moe_cache_err)?,
                gate_sf: stream.alloc_zeros::<u8>(gu_sf).map_err(moe_cache_err)?,
                up_q: stream.alloc_zeros::<u8>(gu_q).map_err(moe_cache_err)?,
                up_sf: stream.alloc_zeros::<u8>(gu_sf).map_err(moe_cache_err)?,
                down_q: stream.alloc_zeros::<u8>(dn_q).map_err(moe_cache_err)?,
                down_sf: stream.alloc_zeros::<u8>(dn_sf).map_err(moe_cache_err)?,
            })
        }

        fn descriptor(&self, stream: &Arc<CudaStream>, tier_flag: u8) -> ExpertSlotDesc {
            let ptr_of = |s: &CudaSlice<u8>| {
                let (p, _g) = s.device_ptr(stream);
                p
            };
            ExpertSlotDesc::new_mxfp4(
                ptr_of(&self.gate_q),
                ptr_of(&self.up_q),
                ptr_of(&self.down_q),
                ptr_of(&self.gate_sf),
                ptr_of(&self.up_sf),
                ptr_of(&self.down_sf),
                tier_flag,
            )
        }
    }

    struct UvaExpertBuffers {
        gate_q: MappedHostBuffer<u8>,
        gate_sf: MappedHostBuffer<u8>,
        up_q: MappedHostBuffer<u8>,
        up_sf: MappedHostBuffer<u8>,
        down_q: MappedHostBuffer<u8>,
        down_sf: MappedHostBuffer<u8>,
    }

    impl UvaExpertBuffers {
        fn from_host(ctx: &Arc<CudaContext>, host: &HostMxFp4Expert) -> Result<Self> {
            let make = |src: &[u8]| -> Result<MappedHostBuffer<u8>> {
                let mut buf = MappedHostBuffer::alloc_zeroed(ctx, src.len())?;
                buf.as_mut_slice().copy_from_slice(src);
                Ok(buf)
            };
            Ok(Self {
                gate_q: make(&host.gate_q)?,
                gate_sf: make(&host.gate_sf)?,
                up_q: make(&host.up_q)?,
                up_sf: make(&host.up_sf)?,
                down_q: make(&host.down_q)?,
                down_sf: make(&host.down_sf)?,
            })
        }

        fn descriptor(&self) -> ExpertSlotDesc {
            ExpertSlotDesc::new_mxfp4(
                self.gate_q.device_ptr(),
                self.up_q.device_ptr(),
                self.down_q.device_ptr(),
                self.gate_sf.device_ptr(),
                self.up_sf.device_ptr(),
                self.down_sf.device_ptr(),
                TIER_UVA_PINNED,
            )
        }

        fn as_pinned_source(&self) -> PinnedExpertSource {
            PinnedExpertSource {
                gate_q: self.gate_q.host_ptr() as *const c_void,
                gate_q_bytes: self.gate_q.len(),
                gate_sf: self.gate_sf.host_ptr() as *const c_void,
                gate_sf_bytes: self.gate_sf.len(),
                up_q: self.up_q.host_ptr() as *const c_void,
                up_q_bytes: self.up_q.len(),
                up_sf: self.up_sf.host_ptr() as *const c_void,
                up_sf_bytes: self.up_sf.len(),
                down_q: self.down_q.host_ptr() as *const c_void,
                down_q_bytes: self.down_q.len(),
                down_sf: self.down_sf.host_ptr() as *const c_void,
                down_sf_bytes: self.down_sf.len(),
                fallback_desc: self.descriptor(),
            }
        }
    }

    fn reference_moe_mxfp4(
        experts: &[Option<&HostMxFp4Expert>],
        x: &[f32],
        expert_ids: &[i32],
        expert_weights: &[f32],
        m: usize,
        top_k: usize,
        d_model: usize,
        inter_dim: usize,
    ) -> Vec<f32> {
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let mut y = vec![0.0f32; m * d_model];
        for tok in 0..m {
            let x_tok = &x[tok * d_model..(tok + 1) * d_model];
            for k in 0..top_k {
                let assign = tok * top_k + k;
                let eid = expert_ids[assign];
                if eid < 0 {
                    continue;
                }
                let Some(exp) = experts[eid as usize] else {
                    continue;
                };
                let prob = expert_weights[assign];
                let g = mxfp4_reference_matvec(&exp.gate_q, &exp.gate_sf, x_tok, inter_dim, d_model);
                let u = mxfp4_reference_matvec(&exp.up_q, &exp.up_sf, x_tok, inter_dim, d_model);
                let inter: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&gv, &uv)| silu(gv) * uv)
                    .collect();
                let d = mxfp4_reference_matvec(&exp.down_q, &exp.down_sf, &inter, d_model, inter_dim);
                for r in 0..d_model {
                    y[tok * d_model + r] += d[r] * prob;
                }
            }
        }
        y
    }

    #[test]
    fn expert_slot_desc_layout_and_mxfp4_indirect_parity() {
        // 1. Exact C ABI layout checks (56 bytes, 8-byte aligned).
        assert_eq!(size_of::<ExpertSlotDesc>(), 56);
        assert_eq!(align_of::<ExpertSlotDesc>(), 8);
        assert_eq!(offset_of!(ExpertSlotDesc, gate_q), 0);
        assert_eq!(offset_of!(ExpertSlotDesc, up_q), 8);
        assert_eq!(offset_of!(ExpertSlotDesc, down_q), 16);
        assert_eq!(offset_of!(ExpertSlotDesc, gate_sf), 24);
        assert_eq!(offset_of!(ExpertSlotDesc, up_sf), 32);
        assert_eq!(offset_of!(ExpertSlotDesc, down_sf), 40);
        assert_eq!(offset_of!(ExpertSlotDesc, codec_id), 48);
        assert_eq!(offset_of!(ExpertSlotDesc, tier_flag), 49);
        assert_eq!(offset_of!(ExpertSlotDesc, _pad), 50);

        // 2. CUDA context with dedicated non-default compute + DMA streams (required for CudaGraph).
        let ctx = CudaContext::new(0).expect("CUDA context");
        unsafe {
            ctx.disable_event_tracking();
        }
        let compute_stream = ctx.new_stream().expect("compute_stream");
        let dma_stream = ctx.new_stream().expect("dma_stream");
        let rt = CudaNvFp4Runtime::for_context_on_stream(&ctx, compute_stream.clone(), None)
            .expect("compile sm_120a nvfp4 + mxfp4 kernels");

        let d_model = 128usize;
        let inter_dim = 256usize;
        let m = 2usize;
        let top_k = 3usize;
        let mut rng = 0xD541_0003_2026_1215u64;

        // 3. Build 2 VRAM experts + 1 MappedHostBuffer UVA expert + 1 replacement expert for swap.
        let exp0_host = HostMxFp4Expert::random(&mut rng, d_model, inter_dim, 0.25);
        let exp1_host = HostMxFp4Expert::random(&mut rng, d_model, inter_dim, 0.25);
        let exp2_uva_host = HostMxFp4Expert::random(&mut rng, d_model, inter_dim, 0.25);
        let exp_promoted_host = HostMxFp4Expert::random(&mut rng, d_model, inter_dim, 0.35);

        let exp0_vram = VramExpertBuffers::upload(&compute_stream, &exp0_host).unwrap();
        let exp1_vram = VramExpertBuffers::upload(&compute_stream, &exp1_host).unwrap();
        let exp2_uva = UvaExpertBuffers::from_host(&ctx, &exp2_uva_host).unwrap();
        // Pre-allocate destination VRAM slot + pinned host source for async DMA promotion.
        let promo_vram =
            VramExpertBuffers::alloc_zeroed(&compute_stream, d_model, inter_dim).unwrap();
        let promo_src_pinned = UvaExpertBuffers::from_host(&ctx, &exp_promoted_host).unwrap();

        // Populate IndirectExpertTable: [0: VRAM_HOT, 1: VRAM_LRU, 2: UVA_PINNED, 3: CPU_COLD].
        let initial_slots = [
            exp0_vram.descriptor(&compute_stream, TIER_VRAM_HOT),
            exp1_vram.descriptor(&compute_stream, TIER_VRAM_LRU),
            exp2_uva.descriptor(),
            ExpertSlotDesc::cpu_cold(),
        ];
        let mut slot_table =
            IndirectExpertTable::from_slots(&ctx, &compute_stream, &initial_slots).unwrap();

        let x_host: Vec<f32> = (0..m * d_model)
            .map(|_| rand_signed(&mut rng, 1.0))
            .collect();
        // Token 0 routes to [0 (VRAM), 1 (VRAM), 2 (UVA)]; Token 1 routes to [2 (UVA), 1 (VRAM), 0 (VRAM)].
        let expert_ids_host: Vec<i32> = vec![0, 1, 2, 2, 1, 0];
        let expert_weights_host: Vec<f32> = vec![0.5, 0.3, 0.2, 0.4, 0.35, 0.25];

        let d_x = compute_stream.clone_htod(&x_host).unwrap();
        let d_ids = compute_stream.clone_htod(&expert_ids_host).unwrap();
        let d_weights = compute_stream.clone_htod(&expert_weights_host).unwrap();
        let mut d_y = compute_stream.alloc_zeros::<f32>(m * d_model).unwrap();

        // 4. Eager execution vs scalar MXFP4 reference (max abs diff < 1e-2).
        rt.ensure_mxfp4_moe_scratch(m * top_k, inter_dim).unwrap();
        rt.mxfp4_moe_grouped_indirect(
            &slot_table,
            &d_x,
            &d_ids,
            &d_weights,
            &mut d_y,
            inter_dim,
            d_model,
            m,
            top_k,
        )
        .unwrap();
        compute_stream.synchronize().unwrap();
        let y_eager = compute_stream.clone_dtoh(&d_y).unwrap();

        let y_ref_before = reference_moe_mxfp4(
            &[
                Some(&exp0_host),
                Some(&exp1_host),
                Some(&exp2_uva_host),
                None,
            ],
            &x_host,
            &expert_ids_host,
            &expert_weights_host,
            m,
            top_k,
            d_model,
            inter_dim,
        );
        let max_diff_before = y_eager
            .iter()
            .zip(&y_ref_before)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_before < 1e-2,
            "MXFP4 indirect eager max abs diff {max_diff_before} >= 1e-2"
        );

        // 5. Capture CudaGraph on `compute_stream` (zero re-capture after slot swap!).
        compute_stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .expect("begin_capture");
        let cap_res = rt.mxfp4_moe_grouped_indirect(
            &slot_table,
            &d_x,
            &d_ids,
            &d_weights,
            &mut d_y,
            inter_dim,
            d_model,
            m,
            top_k,
        );
        let graph = compute_stream
            .end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .expect("end_capture")
            .expect("non-empty CudaGraph");
        cap_res.expect("mxfp4_moe_grouped_indirect capture");

        // Replay before swap: must match eager output.
        graph.launch().expect("launch captured CudaGraph before swap");
        compute_stream.synchronize().unwrap();
        let y_graph_before = compute_stream.clone_dtoh(&d_y).unwrap();
        let graph_vs_eager = y_graph_before
            .iter()
            .zip(&y_eager)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            graph_vs_eager < 1e-4,
            "CudaGraph replay before swap diverged from eager: {graph_vs_eager}"
        );

        // 6. Async DMA promotion on `dma_stream`: copy replacement weights -> update_slot_after_event
        //    for expert 1 -> wait_dma_on_stream(compute_stream) -> replay SAME CudaGraph!
        let promo_desc = promo_vram.descriptor(&compute_stream, TIER_VRAM_LRU);
        unsafe {
            let copy_async = |dst: u64, src: &MappedHostBuffer<u8>| {
                let res = sys::cuMemcpyHtoDAsync_v2(
                    dst,
                    src.host_ptr() as *const c_void,
                    src.len(),
                    dma_stream.cu_stream(),
                );
                assert_eq!(res, sys::cudaError_enum::CUDA_SUCCESS);
            };
            copy_async(promo_desc.gate_q, &promo_src_pinned.gate_q);
            copy_async(promo_desc.gate_sf, &promo_src_pinned.gate_sf);
            copy_async(promo_desc.up_q, &promo_src_pinned.up_q);
            copy_async(promo_desc.up_sf, &promo_src_pinned.up_sf);
            copy_async(promo_desc.down_q, &promo_src_pinned.down_q);
            copy_async(promo_desc.down_sf, &promo_src_pinned.down_sf);
        }
        slot_table
            .update_slot_after_event(1, promo_desc, dma_stream.cu_stream())
            .expect("update_slot_after_event");
        slot_table
            .wait_dma_on_stream(compute_stream.cu_stream())
            .expect("wait_dma_on_stream");

        // Replay the EXACT SAME captured CudaGraph without re-capturing!
        graph.launch().expect("launch captured CudaGraph after swap");
        compute_stream.synchronize().unwrap();
        let y_graph_after = compute_stream.clone_dtoh(&d_y).unwrap();

        let y_ref_after = reference_moe_mxfp4(
            &[
                Some(&exp0_host),
                Some(&exp_promoted_host),
                Some(&exp2_uva_host),
                None,
            ],
            &x_host,
            &expert_ids_host,
            &expert_weights_host,
            m,
            top_k,
            d_model,
            inter_dim,
        );
        let max_diff_after = y_graph_after
            .iter()
            .zip(&y_ref_after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let delta_before_vs_after = y_graph_after
            .iter()
            .zip(&y_graph_before)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            delta_before_vs_after > 1e-2,
            "expected slot swap to change output significantly, delta={delta_before_vs_after}"
        );
        assert!(
            max_diff_after < 1e-2,
            "MXFP4 indirect CudaGraph after slot swap max abs diff {max_diff_after} >= 1e-2"
        );

        // 7. Verify TIER_CPU_COLD slot (expert 3, null pointers) is safely skipped without fault.
        let cold_ids_host: Vec<i32> = vec![0, 3, 2, 3, 2, 0];
        let d_cold_ids = compute_stream.clone_htod(&cold_ids_host).unwrap();
        rt.mxfp4_moe_grouped_indirect(
            &slot_table,
            &d_x,
            &d_cold_ids,
            &d_weights,
            &mut d_y,
            inter_dim,
            d_model,
            m,
            top_k,
        )
        .unwrap();
        compute_stream.synchronize().unwrap();
        let y_with_cold = compute_stream.clone_dtoh(&d_y).unwrap();
        let y_ref_cold = reference_moe_mxfp4(
            &[
                Some(&exp0_host),
                Some(&exp_promoted_host),
                Some(&exp2_uva_host),
                None,
            ],
            &x_host,
            &cold_ids_host,
            &expert_weights_host,
            m,
            top_k,
            d_model,
            inter_dim,
        );
        let max_diff_cold = y_with_cold
            .iter()
            .zip(&y_ref_cold)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_cold < 1e-2,
            "MXFP4 indirect with TIER_CPU_COLD skip max abs diff {max_diff_cold} >= 1e-2"
        );

        compute_stream.synchronize().unwrap();
        dma_stream.synchronize().unwrap();
        drop(graph);
    }

    #[test]
    fn ue8m0_encode_decode_roundtrip_and_bounds() {
        assert_eq!(decode_ue8m0(0), 0.0);
        assert_eq!(decode_ue8m0(127), 1.0);
        assert_eq!(decode_ue8m0(128), 2.0);
        assert_eq!(decode_ue8m0(126), 0.5);
        assert_eq!(encode_ue8m0_ceil(0.0), 0);
        assert_eq!(encode_ue8m0_ceil(6.0), 127); // 6.0 / 6.0 = 1.0 = 2^0
        assert_eq!(encode_ue8m0_ceil(6.1), 128); // ceil to 2.0 = 2^1
        assert_eq!(encode_ue8m0_ceil(3.0), 126); // 3.0 / 6.0 = 0.5 = 2^-1
    }

    #[test]
    fn mxfp4_cu_compiles_for_sm120a_and_fallback_sm89() {
        use cudarc::nvrtc::CompileOptions;
        crate::cuda::nvrtc::ensure_libraries().expect("nvrtc libraries");
        let src = include_str!("mxfp4.cu");
        for cap in [(12, 0), (8, 9)] {
            let flag = crate::cuda::cache::nvrtc_arch_flag(cap, true);
            let ptx = crate::cuda::cache::compile(
                None,
                src,
                CompileOptions {
                    options: vec![flag.clone()],
                    ..Default::default()
                },
            );
            assert!(
                ptx.is_ok(),
                "mxfp4.cu failed NVRTC compile for {flag}: {:?}",
                ptx.err()
            );
        }
    }

    fn bit_is_set(mask: &[u64; 6], expert_id: u16) -> bool {
        let idx = expert_id as usize;
        (mask[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    #[test]
    fn tinylfu_blocks_single_hit_thrashing_and_promotes_warm_experts() {
        // 384 experts, 4 static pinned (including boundary bit 383), 2 dynamic LRU slots.
        let static_hot = [0u16, 1, 2, 383];
        let mut cache = MoeExpertCache::new(384, &static_hot, 2);

        let initial_mask = cache.resident_bitmask_384();
        for &id in &static_hot {
            assert!(bit_is_set(&initial_mask, id), "static expert {id} not set");
        }
        let total_bits: u32 = initial_mask.iter().map(|w| w.count_ones()).sum();
        assert_eq!(total_bits, 4);

        // Populate both dynamic slots with warm experts 50 and 60 (via batch_count >= 3).
        let warm_ops = cache.record_and_plan_promotions(&[(50, 3), (60, 3)]);
        assert_eq!(warm_ops.len(), 2);
        assert!(bit_is_set(&cache.resident_bitmask_384(), 50));
        assert!(bit_is_set(&cache.resident_bitmask_384(), 60));

        // Refresh expert 60 so expert 50 is the older LRU warm slot.
        let refresh_ops = cache.record_and_plan_promotions(&[(60, 1), (0, 2)]);
        assert!(refresh_ops.is_empty());

        let mask_before_thrash = cache.resident_bitmask_384();

        // Feed 10 distinct single-use cold experts (count = 1 each) -> 0 promotions,
        // static & warm slots completely untouched.
        for cold_id in 100u16..110u16 {
            let ops = cache.record_and_plan_promotions(&[(cold_id, 1)]);
            assert!(
                ops.is_empty(),
                "single-hit cold expert {cold_id} must not be promoted: {ops:?}"
            );
        }
        // Also verify batch_count = 2 on a brand-new cold expert is blocked (< 2 window freq, < 3 batch).
        assert!(
            cache.record_and_plan_promotions(&[(111, 2)]).is_empty(),
            "single-step batch_count=2 must stay cold"
        );
        assert_eq!(
            cache.resident_bitmask_384(),
            mask_before_thrash,
            "single-hit cold experts must not alter static or warm VRAM residency"
        );

        // Feed expert 99 twice within W=16 steps -> first hit blocked, second hit promotes 99.
        let first_99 = cache.record_and_plan_promotions(&[(99, 1)]);
        assert!(first_99.is_empty());
        assert!(!bit_is_set(&cache.resident_bitmask_384(), 99));

        let second_99 = cache.record_and_plan_promotions(&[(99, 1)]);
        assert_eq!(second_99.len(), 1);
        assert_eq!(second_99[0].expert_id, 99);
        assert_eq!(second_99[0].evicted_expert_id, Some(50));
        assert!(second_99[0].window_freq >= 2);

        let mask_after_99 = cache.resident_bitmask_384();
        assert!(bit_is_set(&mask_after_99, 99));
        assert!(!bit_is_set(&mask_after_99, 50));
        assert!(bit_is_set(&mask_after_99, 60));
        for &id in &static_hot {
            assert!(bit_is_set(&mask_after_99, id));
        }

        // Feed expert 200 with batch_count >= 3 in a single batch -> immediate promotion.
        let batch_200 = cache.record_and_plan_promotions(&[(200, 3)]);
        assert_eq!(batch_200.len(), 1);
        assert_eq!(batch_200[0].expert_id, 200);
        assert_eq!(batch_200[0].evicted_expert_id, Some(60));
        let mask_after_200 = cache.resident_bitmask_384();
        assert!(bit_is_set(&mask_after_200, 200));
        assert!(!bit_is_set(&mask_after_200, 60));
        assert!(bit_is_set(&mask_after_200, 99));

        // Verify W=16 sliding window expiration: expert 250 seen once, then 16 steps pass,
        // then seen once more -> window_freq is 1 again, so 0 promotions.
        assert!(cache.record_and_plan_promotions(&[(250, 1)]).is_empty());
        for _ in 0..TINYLFU_WINDOW_STEPS {
            assert!(cache.record_and_plan_promotions(&[(0, 1)]).is_empty());
        }
        assert!(
            cache.record_and_plan_promotions(&[(250, 1)]).is_empty(),
            "expert 250 should have aged out of W=16 window"
        );
    }

    #[test]
    fn l_to_l1_prefetch_promotes_on_dma_stream_with_exact_parity() {
        let ctx = CudaContext::new(0).expect("CUDA context");
        unsafe {
            ctx.disable_event_tracking();
        }
        let compute_stream = ctx.new_stream().expect("compute_stream");
        let dma_stream = ctx.new_stream().expect("dma_stream");
        let rt = CudaNvFp4Runtime::for_context_on_stream(&ctx, compute_stream.clone(), None)
            .expect("compile sm_120a nvfp4 + mxfp4 kernels");

        let n_experts = 4usize;
        let d_model = 128usize;
        let inter_dim = 256usize;
        let mut rng = 0xD541_0004_2026_1215u64;

        let host_experts: Vec<HostMxFp4Expert> = (0..n_experts)
            .map(|i| HostMxFp4Expert::random(&mut rng, d_model, inter_dim, 0.2 + 0.05 * i as f32))
            .collect();

        // Expert 0 is statically pinned in VRAM; experts 1..4 start in UVA pinned host memory.
        let exp0_vram = VramExpertBuffers::upload(&compute_stream, &host_experts[0]).unwrap();
        let uva_experts: Vec<UvaExpertBuffers> = host_experts
            .iter()
            .map(|h| UvaExpertBuffers::from_host(&ctx, h).unwrap())
            .collect();
        let host_sources: Vec<PinnedExpertSource> =
            uva_experts.iter().map(UvaExpertBuffers::as_pinned_source).collect();

        // 1 dynamic VRAM slot pre-allocated for LRU promotion.
        let dyn_slot0 =
            VramExpertBuffers::alloc_zeroed(&compute_stream, d_model, inter_dim).unwrap();
        let dyn_slot_descs = [dyn_slot0.descriptor(&compute_stream, TIER_VRAM_LRU)];

        let initial_slots = [
            exp0_vram.descriptor(&compute_stream, TIER_VRAM_HOT),
            uva_experts[1].descriptor(),
            uva_experts[2].descriptor(),
            uva_experts[3].descriptor(),
        ];
        let mut slot_table =
            IndirectExpertTable::from_slots(&ctx, &compute_stream, &initial_slots).unwrap();
        let mut cache = MoeExpertCache::new(n_experts, &[0], 1);

        // Step 1: single-token router probe selects expert 2 (count = 1) -> TinyLFU blocks it.
        let logits_step1 = vec![0.1f32, 0.2, 5.0, 0.3];
        let d_logits1 = dma_stream.clone_htod(&logits_step1).unwrap();
        let ops1 = prefetch_next_layer_experts_into_table(
            &d_logits1,
            &mut cache,
            &mut slot_table,
            &dyn_slot_descs,
            &host_sources,
            &dma_stream,
            1,
        )
        .unwrap();
        assert!(ops1.is_empty());
        assert_eq!(slot_table.host_slot(2).unwrap().tier_flag, TIER_UVA_PINNED);

        // Step 2: second single-token router probe selects expert 2 again (window_freq == 2)
        // -> promoted asynchronously on dma_stream into dynamic slot 0.
        let ops2 = prefetch_next_layer_experts_into_table(
            &d_logits1,
            &mut cache,
            &mut slot_table,
            &dyn_slot_descs,
            &host_sources,
            &dma_stream,
            1,
        )
        .unwrap();
        assert_eq!(ops2.len(), 1);
        assert_eq!(ops2[0].expert_id, 2);
        assert_eq!(ops2[0].dynamic_slot, 0);
        assert_eq!(ops2[0].evicted_expert_id, None);
        assert_eq!(slot_table.host_slot(2).unwrap().tier_flag, TIER_VRAM_LRU);
        assert!(bit_is_set(&cache.resident_bitmask_384(), 2));

        // Step 3: batch of 3 tokens all routing to expert 3 (batch_count == 3 >= 3) -> promotes
        // expert 3, evicting expert 2 back to its UVA fallback descriptor.
        let logits_step3 = vec![
            0.1f32, 0.2, 0.3, 9.0, // tok 0 -> expert 3
            0.1f32, 0.2, 0.3, 8.0, // tok 1 -> expert 3
            0.1f32, 0.2, 0.3, 7.0, // tok 2 -> expert 3
        ];
        let d_logits3 = dma_stream.clone_htod(&logits_step3).unwrap();
        let ops3 = prefetch_next_layer_experts_into_table(
            &d_logits3,
            &mut cache,
            &mut slot_table,
            &dyn_slot_descs,
            &host_sources,
            &dma_stream,
            1,
        )
        .unwrap();
        assert_eq!(ops3.len(), 1);
        assert_eq!(ops3[0].expert_id, 3);
        assert_eq!(ops3[0].evicted_expert_id, Some(2));
        assert_eq!(slot_table.host_slot(3).unwrap().tier_flag, TIER_VRAM_LRU);
        assert_eq!(slot_table.host_slot(2).unwrap().tier_flag, TIER_UVA_PINNED);
        assert!(bit_is_set(&cache.resident_bitmask_384(), 3));
        assert!(!bit_is_set(&cache.resident_bitmask_384(), 2));

        // Order compute_stream behind dma_stream via GPU event and run grouped indirect MoE
        // routing across static VRAM (0), evicted UVA fallback (2), and promoted VRAM_LRU (3).
        slot_table
            .wait_dma_on_stream(compute_stream.cu_stream())
            .unwrap();

        let m = 2usize;
        let top_k = 3usize;
        let x_host: Vec<f32> = (0..m * d_model)
            .map(|_| rand_signed(&mut rng, 1.0))
            .collect();
        let expert_ids_host: Vec<i32> = vec![0, 2, 3, 3, 2, 0];
        let expert_weights_host: Vec<f32> = vec![0.4, 0.3, 0.3, 0.5, 0.25, 0.25];
        let d_x = compute_stream.clone_htod(&x_host).unwrap();
        let d_ids = compute_stream.clone_htod(&expert_ids_host).unwrap();
        let d_weights = compute_stream.clone_htod(&expert_weights_host).unwrap();
        let mut d_y = compute_stream.alloc_zeros::<f32>(m * d_model).unwrap();

        rt.ensure_mxfp4_moe_scratch(m * top_k, inter_dim).unwrap();
        rt.mxfp4_moe_grouped_indirect(
            &slot_table,
            &d_x,
            &d_ids,
            &d_weights,
            &mut d_y,
            inter_dim,
            d_model,
            m,
            top_k,
        )
        .unwrap();
        compute_stream.synchronize().unwrap();
        let y_gpu = compute_stream.clone_dtoh(&d_y).unwrap();

        let y_ref = reference_moe_mxfp4(
            &[
                Some(&host_experts[0]),
                Some(&host_experts[1]),
                Some(&host_experts[2]),
                Some(&host_experts[3]),
            ],
            &x_host,
            &expert_ids_host,
            &expert_weights_host,
            m,
            top_k,
            d_model,
            inter_dim,
        );
        let max_diff = y_gpu
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "L->L+1 prefetch + eviction indirect MoE max abs diff {max_diff} >= 1e-2"
        );
        dma_stream.synchronize().unwrap();
    }
}
