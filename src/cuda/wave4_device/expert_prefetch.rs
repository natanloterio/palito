//! Copies experts of the next layer into VRAM while the GPU is busy with the rest of a
//! prompt chunk.
//!
//! A large chunk routes tokens to nearly every expert of a layer, so the ones in host memory
//! can be chosen before the layer's router runs. Copied ahead, they cost no PCIe time in the
//! expert step and can use the int8 kernels, which read weights several times.
//!
//! The copies take no VRAM of their own. They borrow the expert cache slots of layers that are
//! not running: the last layers lend theirs while the first half of the model runs, then the
//! first layers lend theirs. Host memory holds every expert, so the slots are filled again
//! before their own layer, or the next batch, reads them.
//!
//! Everything here runs on one stream of its own, in order. A layer's copy starts when the
//! layer before has finished reading the borrowed slots (`released`), and its expert step
//! waits for the copy (`ready`).

use std::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DevicePtr, sys};

use super::expert_cache::ExpertLayerCache;
use crate::Result;
use crate::cuda::failure;
use crate::cuda::split_memory::MappedHostBuffer;

/// Where an expert is during the chunk, as stored in `LayerTables::place`.
pub(super) const IN_HOST: u64 = 0;
pub(super) const IN_VRAM: u64 = 1;

/// Tensors of a split expert layer (gate, up, down).
const TENSORS: usize = 3;
/// Tables per layer: one pointer table per tensor, then the places.
const TABLES: usize = TENSORS + 1;
/// Copied tensors start at multiples of this, as the kernels read up to 16 bytes at once.
const ALIGN: u64 = 16;

/// Device addresses of `[n_expert]` tables of one layer.
pub(super) struct LayerTables {
    /// Gate, up and down pointers; only valid for experts `IN_VRAM`.
    pub ptrs: [u64; TENSORS],
    pub place: u64,
}

/// An offloaded layer with separate gate, up and down experts.
pub(super) type Layer<'a> = (usize, &'a ExpertLayerCache);

pub(super) struct ExpertPrefetch {
    stream: Arc<CudaStream>,
    tables: CudaSlice<u64>,
    pinned: MappedHostBuffer<u64>,
    n_expert: usize,
    released: CudaEvent,
    ready: CudaEvent,
    /// The first layer that borrows from the first layers instead of the last ones.
    switch: usize,
    /// Most VRAM one layer borrows.
    max_bytes: u64,
    /// The layer whose experts are in the borrowed slots, or on their way.
    layer: Option<usize>,
    /// Layers whose slots hold other experts now.
    lent: Range<usize>,
}

impl ExpertPrefetch {
    pub fn new(
        ctx: &Arc<CudaContext>,
        main: &Arc<CudaStream>,
        max_bytes: u64,
        layers: usize,
        n_expert: usize,
    ) -> Result<Self> {
        let flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let len = layers * TABLES * n_expert;
        Ok(Self {
            stream: ctx.new_stream().map_err(failure)?,
            tables: main.alloc_zeros::<u64>(len).map_err(failure)?,
            pinned: MappedHostBuffer::alloc_zeroed(ctx, len)?,
            n_expert,
            released: ctx.new_event(flags).map_err(failure)?,
            ready: ctx.new_event(flags).map_err(failure)?,
            switch: layers / 2,
            max_bytes,
            layer: None,
            lent: 0..0,
        })
    }

    /// Prepares for a new chunk. `swaps` is set while the expert cache is being refilled: no
    /// slot can be lent before.
    pub fn begin(&mut self, swaps: Option<&CudaEvent>) -> Result<()> {
        // The copies of the chunk before read `pinned`, which `start` overwrites.
        self.stream.synchronize().map_err(failure)?;
        self.layer = None;
        if let Some(swaps) = swaps {
            self.stream.wait(swaps).map_err(failure)?;
        }
        Ok(())
    }

    /// Starts copying experts of layer `il`, once `main` has run everything queued so far.
    /// `layers` are all the layers that can lend, in order.
    pub fn start(&mut self, il: usize, layers: &[Layer], main: &CudaStream) -> Result<()> {
        self.layer = None;
        let Some(&(_, cache)) = layers.iter().find(|(i, _)| *i == il) else {
            return Ok(());
        };
        self.released.record(main).map_err(failure)?;
        self.stream.wait(&self.released).map_err(failure)?;
        let lenders = lenders(layers, self.switch, il < self.switch, self.max_bytes);
        if lenders != self.lent {
            self.give_back(layers)?;
        }
        self.lent = lenders.clone();
        let areas: Vec<(u64, u64)> = in_range(layers, &lenders)
            .flat_map(|cache| cache.tensors.iter().map(|t| t.slot_range()))
            .map(|r| (r.start, r.end - r.start))
            .collect();
        let n = self.n_expert;
        let range = il * TABLES * n..(il + 1) * TABLES * n;
        let tables = self.tables.device_ptr(main).0 + (range.start * size_of::<u64>()) as u64;
        let staged = &mut self.pinned.as_mut_slice()[range];
        cache.copy_cold(&areas, self.max_bytes, staged, &self.stream)?;
        // SAFETY: `pinned` outlives the copy: `begin` and `drop` wait for the stream.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(tables, staged, self.stream.cu_stream())
        }
        .map_err(failure)?;
        self.ready.record(&self.stream).map_err(failure)?;
        self.layer = Some(il);
        Ok(())
    }

    /// Must come before layer `il` reads an expert. Returns its tables if experts were copied
    /// for it; `main` then waits for them. Also makes sure that its slots are its own.
    pub fn take(
        &mut self,
        il: usize,
        layers: &[Layer],
        main: &CudaStream,
    ) -> Result<Option<LayerTables>> {
        if self.lent.contains(&il) {
            self.finish(layers, main)?;
        }
        if self.layer.take() != Some(il) {
            return Ok(None);
        }
        main.wait(&self.ready).map_err(failure)?;
        let at = |t: usize| {
            self.tables.device_ptr(main).0
                + ((il * TABLES + t) * self.n_expert * size_of::<u64>()) as u64
        };
        Ok(Some(LayerTables { ptrs: [at(0), at(1), at(2)], place: at(TENSORS) }))
    }

    /// Ends the chunk, also after an error: every slot gets its own expert back before
    /// `main` runs anything else.
    pub fn finish(&mut self, layers: &[Layer], main: &CudaStream) -> Result<()> {
        self.layer = None;
        if self.lent.is_empty() {
            return Ok(());
        }
        self.released.record(main).map_err(failure)?;
        self.stream.wait(&self.released).map_err(failure)?;
        self.give_back(layers)?;
        self.ready.record(&self.stream).map_err(failure)?;
        main.wait(&self.ready).map_err(failure)
    }

    fn give_back(&mut self, layers: &[Layer]) -> Result<()> {
        for cache in in_range(layers, &self.lent) {
            cache.refill_slots(&self.stream)?;
        }
        self.lent = 0..0;
        Ok(())
    }
}

impl Drop for ExpertPrefetch {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
    }
}

fn in_range<'a>(
    layers: &'a [Layer<'a>],
    range: &'a Range<usize>,
) -> impl Iterator<Item = &'a ExpertLayerCache> {
    layers.iter().filter(|(il, _)| range.contains(il)).map(|(_, cache)| *cache)
}

/// Layers that lend their slots: the last ones of the model for the layers before `switch`
/// (`first_half`), the first ones for the others. As few as hold `bytes`, never across `switch`.
fn lenders(layers: &[Layer], switch: usize, first_half: bool, bytes: u64) -> Range<usize> {
    let sizes: Vec<(usize, u64)> = layers
        .iter()
        .map(|(il, cache)| (*il, cache.bytes_per_slot() * cache.n_slots() as u64))
        .collect();
    lender_range(&sizes, switch, first_half, bytes)
}

fn lender_range(
    sizes: &[(usize, u64)],
    switch: usize,
    first_half: bool,
    bytes: u64,
) -> Range<usize> {
    let mut sum = 0;
    let mut enough = |size: u64| {
        let before = sum;
        sum += size;
        before < bytes
    };
    if first_half {
        let end = sizes.last().map_or(switch, |(il, _)| il + 1).max(switch);
        let lent = sizes.iter().rev().take_while(|(il, s)| *il >= switch && enough(*s));
        lent.last().map_or(end, |(il, _)| *il)..end
    } else {
        let lent = sizes.iter().take_while(|(il, s)| *il < switch && enough(*s));
        0..lent.last().map_or(0, |(il, _)| il + 1)
    }
}

/// Addresses for `n` experts in the free `areas` (start, bytes): one list per tensor, whose
/// experts take `sizes[tensor]` bytes each. `None` when they do not fit.
pub(super) fn place_experts(areas: &[(u64, u64)], sizes: &[usize], n: usize) -> Option<Vec<Vec<u64>>> {
    let mut areas = areas.iter().map(|&(start, bytes)| (start, start + bytes));
    let (mut at, mut end) = areas.next()?;
    sizes
        .iter()
        .map(|&size| {
            (0..n)
                .map(|_| {
                    at = at.next_multiple_of(ALIGN);
                    while at + size as u64 > end {
                        (at, end) = areas.next()?;
                        at = at.next_multiple_of(ALIGN);
                    }
                    let here = at;
                    at += size as u64;
                    Some(here)
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lenders_are_never_in_the_half_that_borrows() {
        let sizes: Vec<(usize, u64)> = (0..41).map(|il| (il, 100)).collect();
        assert_eq!(lender_range(&sizes, 20, true, 250), 38..41);
        assert_eq!(lender_range(&sizes, 20, false, 250), 0..3);
        assert_eq!(lender_range(&sizes, 20, true, 300), 38..41);
        // Small caches: at most the other half.
        assert_eq!(lender_range(&sizes, 20, true, 1 << 40), 20..41);
        assert_eq!(lender_range(&sizes, 20, false, 1 << 40), 0..20);
        // Nothing to lend.
        assert!(lender_range(&[], 20, true, 250).is_empty());
        assert!(lender_range(&[], 20, false, 250).is_empty());
    }

    #[test]
    fn experts_are_placed_inside_the_areas_without_overlap() {
        let areas = [(1000u64, 100u64), (2000, 64), (3001, 200)];
        let sizes = [48usize, 32];
        let placed = place_experts(&areas, &sizes, 3).unwrap();
        let mut taken: Vec<(u64, u64)> = placed
            .iter()
            .zip(sizes)
            .flat_map(|(list, size)| list.iter().map(move |&at| (at, at + size as u64)))
            .collect();
        assert_eq!(taken.len(), 6);
        taken.sort_unstable();
        assert!(taken.windows(2).all(|w| w[0].1 <= w[1].0), "{taken:?}");
        for (from, to) in taken {
            assert_eq!(from % ALIGN, 0);
            assert!(areas.iter().any(|&(start, len)| from >= start && to <= start + len));
        }
        assert!(place_experts(&areas, &sizes, 5).is_none());
        assert!(place_experts(&[], &sizes, 1).is_none());
    }

    const EXPERTS: usize = 16;

    /// Byte value that tells layer, tensor and expert apart.
    fn mark(il: usize, tensor: usize, expert: usize) -> u8 {
        (il * 3 * EXPERTS + tensor * EXPERTS + expert) as u8
    }

    fn layer(il: usize, slots: usize, ctx: &Arc<CudaContext>, main: &Arc<CudaStream>) -> ExpertLayerCache {
        // Q8_0, 34 bytes per 32 values; `down` is larger than gate and up.
        let tensors = [(256usize, 8usize), (256, 8), (256, 24)]
            .iter()
            .enumerate()
            .map(|(t, &(width, rows))| crate::gguf::Tensor {
                dims: vec![width, rows, EXPERTS],
                storage: crate::gguf::Storage::Packed {
                    kind: 8,
                    bytes: (0..EXPERTS)
                        .flat_map(|e| vec![mark(il, t, e); width * rows / 32 * 34])
                        .collect(),
                },
                accelerated: false,
                int8_kernels: false,
                block_elements: 32,
            })
            .collect();
        let mut cache = ExpertLayerCache::new(tensors, ctx, main).unwrap();
        let hot: Vec<usize> = (0..slots).map(|s| (s * 5 + il) % EXPERTS).collect();
        cache.allocate_slots(&hot, &[1; EXPERTS], main).unwrap();
        cache
    }

    fn read<T: Copy + Default>(at: u64, len: usize, main: &CudaStream) -> Vec<T> {
        let mut out = vec![T::default(); len];
        unsafe { cudarc::driver::result::memcpy_dtoh_async(&mut out, at, main.cu_stream()) }.unwrap();
        main.synchronize().unwrap();
        out
    }

    fn assert_slots_are_their_own(layers: &[Layer], which: Range<usize>, main: &Arc<CudaStream>) {
        for &(il, cache) in &layers[which] {
            for (t, tensor) in cache.tensors.iter().enumerate() {
                let slots = tensor.slot_range();
                let ptrs = main.clone_dtoh(&tensor.ptrs).unwrap();
                let resident: Vec<_> =
                    ptrs.iter().enumerate().filter(|(_, p)| slots.contains(p)).collect();
                assert_eq!(resident.len(), cache.n_slots());
                for (e, &at) in resident {
                    let bytes = read::<u8>(at, tensor.expert_bytes, main);
                    assert!(bytes.iter().all(|&b| b == mark(il, t, e)), "layer {il} tensor {t} expert {e}");
                }
            }
        }
    }

    /// Runs the layers of a chunk as the model does. Every pointer handed out must lead to the
    /// right expert, and every slot must hold its own expert when its layer runs and at the
    /// end, also when the chunk stops early.
    #[test]
    fn borrowed_slots_hold_the_next_experts_and_are_given_back() {
        let ctx = CudaContext::new(0).expect("cuda device");
        let main = ctx.default_stream();
        const LAYERS: usize = 5;
        let caches: Vec<_> = (0..LAYERS).map(|il| layer(il, 4, &ctx, &main)).collect();
        let layers: Vec<Layer> = caches.iter().enumerate().collect();
        // Less than one layer's slots, more than one's, and all there is to lend.
        for max_bytes in [20_000u64, 60_000, 1 << 30] {
            let mut experts = ExpertPrefetch::new(&ctx, &main, max_bytes, LAYERS, EXPERTS).unwrap();
            for stop in [LAYERS, 1, 3, LAYERS] {
                experts.begin(None).unwrap();
                experts.start(0, &layers, &main).unwrap();
                for il in 0..stop {
                    let tables = experts.take(il, &layers, &main).unwrap().expect("copied");
                    let place = read::<u64>(tables.place, EXPERTS, &main);
                    let in_vram = place.iter().filter(|&&p| p == IN_VRAM).count();
                    assert!(in_vram > caches[il].n_slots(), "layer {il}: nothing was copied");
                    for (t, tensor) in caches[il].tensors.iter().enumerate() {
                        let ptrs = read::<u64>(tables.ptrs[t], EXPERTS, &main);
                        for e in (0..EXPERTS).filter(|&e| place[e] == IN_VRAM) {
                            let bytes = read::<u8>(ptrs[e], tensor.expert_bytes, &main);
                            assert!(
                                bytes.iter().all(|&b| b == mark(il, t, e)),
                                "{max_bytes} bytes, layer {il} tensor {t} expert {e}"
                            );
                        }
                    }
                    if il + 1 < LAYERS {
                        experts.start(il + 1, &layers, &main).unwrap();
                    }
                }
                experts.finish(&layers, &main).unwrap();
                assert_slots_are_their_own(&layers, 0..LAYERS, &main);
            }
            // A layer that takes another path never starts the next copy: the slots of the
            // layers after it must still be their own.
            experts.begin(None).unwrap();
            experts.start(0, &layers, &main).unwrap();
            for il in 0..LAYERS {
                experts.take(il, &layers, &main).unwrap();
                assert_slots_are_their_own(&layers, il..il + 1, &main);
            }
            experts.finish(&layers, &main).unwrap();
        }
    }
}
