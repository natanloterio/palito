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
}
