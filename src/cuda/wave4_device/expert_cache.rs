//! Hot/cold MoE expert placement for memory-capped runs (`--memory-limit`).
//!
//! Every expert of an offloaded layer lives in page-locked, device-mapped host
//! memory, so a kernel can read any expert over PCIe without a host round trip.
//! A fixed number of VRAM slots per layer caches the experts the router picks
//! most often. The MoE kernels take a per-expert pointer table
//! (`w4_matvec_fast_ptrs`), which points either at a VRAM slot or at the mapped
//! host copy; promotions only rewrite that table, so the forward pass never
//! waits on the host to learn which experts were picked.

use crate::cuda::split_memory::MappedHostBuffer;
use crate::cuda::{CudaContext, CudaSlice, CudaStream, failure};
use crate::gguf::{Storage, Tensor};
use crate::{Result, transformer::invalid};
use cudarc::driver::DevicePtr;
use std::sync::Arc;

/// One `[width, rows, n_expert]` expert tensor (gate, up, fused gate_up or down).
pub(super) struct OffloadTensor {
    host: MappedHostBuffer<u8>,
    slots: Option<CudaSlice<u8>>,
    expert_bytes: usize,
    pub kind: i32,
    pub width: i32,
    pub rows: i32,
    /// `[n_expert]` device pointers handed to `w4_matvec_fast_ptrs`.
    pub ptrs: CudaSlice<u64>,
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
        let table: Vec<u64> = (0..n_expert).map(|e| base + (e * expert_bytes) as u64).collect();
        let ptrs = stream.clone_htod(&table).map_err(failure)?;
        Ok(Self {
            host,
            slots: None,
            expert_bytes,
            kind: kind as i32,
            width: width as i32,
            rows: rows as i32,
            ptrs,
        })
    }

    fn host_ptr(&self, expert: usize) -> u64 {
        self.host.device_ptr() + (expert * self.expert_bytes) as u64
    }
}

/// Static per-`(layer, expert)` routing-count prior across all 41 Qwen4-35B-A3B
/// MoE layers (40 trunk + 1 MTP), calibrated with `PALITO_DUMP_EXPERT_PROFILE`.
pub(super) static QWEN4_ROUTER_PRIOR: [[u16; 256]; 41] = include!("qwen4_router_prior.inc");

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
        })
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
        self.owner = vec![-1; n_slots];
        let copy_n = prior.len().min(self.n_expert);
        self.prior[..copy_n].copy_from_slice(&prior[..copy_n]);
        if n_slots == 0 {
            return Ok(());
        }
        for t in &mut self.tensors {
            t.slots = Some(
                unsafe { stream.alloc::<u8>(n_slots * t.expert_bytes) }.map_err(failure)?,
            );
        }
        self.place(&initial[..n_slots], stream)
    }

    /// Adds this layer's routing counts (`counts[e]`, since the last call) and,
    /// when the hottest experts changed, promotes them into the VRAM slots.
    /// Returns the number of experts copied.
    pub fn rebalance(&mut self, counts: &[u32], stream: &Arc<CudaStream>) -> Result<usize> {
        // Slow decay with frequent rebalances (see `REBALANCE_EVERY_TOKENS`): measured on
        // AD-IQ3_S at 8 GiB, 0.95 every 16 tokens beat 0.75 every 32 by 5% (86% vs 83% hits).
        const DECAY: f32 = 0.95;
        for (e, &c) in counts.iter().enumerate() {
            if self.slot_of[e] >= 0 {
                self.hits += u64::from(c);
            }
            self.routed += u64::from(c);
        }
        for (s, &c) in self.score.iter_mut().zip(counts) {
            *s = *s * DECAY + c as f32;
        }
        if self.n_slots == 0 {
            return Ok(0);
        }
        let mut order: Vec<usize> = (0..self.n_expert).collect();
        order.sort_by(|&a, &b| {
            self.score[b]
                .total_cmp(&self.score[a])
                .then_with(|| self.prior[b].cmp(&self.prior[a]))
                .then_with(|| a.cmp(&b))
        });
        let hot = &order[..self.n_slots];
        let missing = hot.iter().filter(|&&e| self.slot_of[e] < 0).count();
        if missing == 0 {
            return Ok(0);
        }
        let hot = hot.to_vec();
        self.place(&hot, stream)?;
        Ok(missing)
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
                let src = &t.host.as_slice()[e * eb..(e + 1) * eb];
                let slots = t.slots.as_mut().expect("slots allocated");
                let mut dst = slots.slice_mut(slot * eb..(slot + 1) * eb);
                stream.memcpy_htod(src, &mut dst).map_err(failure)?;
            }
            self.owner[slot] = e as i32;
            self.slot_of[e] = slot as i32;
        }
        drop(free);
        for t in &mut self.tensors {
            let slot_base = t.slots.as_ref().map(|s| s.device_ptr(stream).0);
            let table: Vec<u64> = (0..self.n_expert)
                .map(|e| match (self.slot_of[e], slot_base) {
                    (s, Some(base)) if s >= 0 => base + (s as usize * t.expert_bytes) as u64,
                    _ => t.host_ptr(e),
                })
                .collect();
            stream.memcpy_htod(&table, &mut t.ptrs).map_err(failure)?;
        }
        // The pointer tables are copied from pageable vectors: finish before they drop.
        stream.synchronize().map_err(failure)?;
        Ok(())
    }
}

/// Warps per row of `w4_matvec_fast_ptrs` (must match `w4_offload_warps_per_row`
/// in wave4.cu): experts in host memory want more PCIe reads in flight than the
/// VRAM-only rule gives i-quants.
pub(super) fn offload_warps_per_row(kind: i32, rows: u32, selections: u32, width: u32) -> u32 {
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

/// Splits `slot_budget` bytes of VRAM over the layers, one expert at a time to
/// the layer with the fewest slots so far, so every layer gets an equal share.
#[cfg(test)]
pub(super) fn plan_slots(per_slot_bytes: &[u64], n_expert: usize, slot_budget: u64) -> Vec<usize> {
    plan_slots_seeded(per_slot_bytes, n_expert, slot_budget, &[])
        .into_iter()
        .map(|v| v.len())
        .collect()
}

/// Ranks every `(layer, expert)` pair globally by `(count + 1) / bytes` using
/// `prior` and returns the initial expert indices to cache in each layer under
/// `slot_budget` bytes of VRAM.
pub(super) fn plan_slots_seeded(
    per_slot_bytes: &[u64],
    n_expert: usize,
    slot_budget: u64,
    prior: &[[u16; 256]],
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
        for e in 0..n_expert {
            let c = prior
                .get(l)
                .and_then(|row| row.get(e))
                .copied()
                .unwrap_or(0);
            cands.push((u32::from(c) + 1, l as u16, e as u16));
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

    use super::{QWEN4_ROUTER_PRIOR, plan_slots, plan_slots_seeded};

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
        let seeded = plan_slots_seeded(&[20, 10], 16, 50, &prior);
        assert_eq!(seeded[0], vec![5, 2]);
        assert_eq!(seeded[1], vec![7]);
    }

    #[test]
    fn builtin_qwen4_router_prior_covers_all_41_layers() {
        assert_eq!(QWEN4_ROUTER_PRIOR.len(), 41);
        for (l, row) in QWEN4_ROUTER_PRIOR.iter().enumerate() {
            let sum: u64 = row.iter().map(|&c| u64::from(c)).sum();
            assert!(sum > 0, "layer {l} prior must be non-empty");
        }
    }
}
