//! Several sequences on one device. Weights, kernels and the workspace are
//! shared; each slot owns its K/V, logits, position, prefix cache and decode
//! graph. The active slot's state lives in the backend's own fields, so the
//! numerical code does not know slots exist.

use super::{CudaBackend, State, decode, failure, invalid, kv, prefix};
use crate::{Result, slots::SlotBackend};
use cudarc::driver::{CudaSlice, CudaStream};
use std::{mem::swap, sync::Arc};

/// The state of a slot that is not active.
pub(super) struct ParkedSlot {
    // First: its graph holds raw addresses of the buffers below.
    pub(super) decode: Option<decode::DecodeState>,
    pub(super) keys: Vec<kv::KvBuffer>,
    pub(super) values: Vec<kv::KvBuffer>,
    k_bounds: Vec<CudaSlice<u16>>,
    quest_built_pages: usize,
    logits: Vec<f32>,
    pub(super) state: State,
    pub(super) prefix: Option<prefix::PrefixCache>,
    pub(super) prompt_open: bool,
}

/// What to allocate for each slot beyond the first.
pub(super) struct SlotShape {
    pub slots: usize,
    pub layers: usize,
    pub kv_elements: usize,
    pub k_bounds_elements: usize,
    pub vocabulary: usize,
    pub kv_format: kv::KvFormat,
    pub decode_graph: bool,
    pub prefix_cache: bool,
}

/// One entry per slot; slot 0 starts active, so its entry is empty.
pub(super) fn park_slots(
    stream: &Arc<CudaStream>,
    shape: &SlotShape,
) -> Result<Vec<Option<ParkedSlot>>> {
    let mut parked = vec![];
    parked.push(None);
    for _ in 1..shape.slots {
        parked.push(Some(new_slot(stream, shape)?));
    }
    Ok(parked)
}

fn new_slot(stream: &Arc<CudaStream>, shape: &SlotShape) -> Result<ParkedSlot> {
    let buffers = || {
        (0..shape.layers)
            .map(|_| kv::KvBuffer::zeros(stream, shape.kv_elements, shape.kv_format))
            .collect::<Result<Vec<_>>>()
    };
    let k_bounds = if shape.k_bounds_elements > 0 {
        (0..shape.layers)
            .map(|_| stream.alloc_zeros::<u16>(shape.k_bounds_elements).map_err(failure))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    Ok(ParkedSlot {
        decode: shape
            .decode_graph
            .then(|| decode::DecodeState::new(stream, shape.vocabulary))
            .transpose()?,
        keys: buffers()?,
        values: buffers()?,
        k_bounds,
        quest_built_pages: 0,
        logits: vec![0.0; shape.vocabulary],
        state: State::default(),
        prefix: shape.prefix_cache.then(prefix::PrefixCache::default),
        prompt_open: false,
    })
}

impl CudaBackend {
    /// Waits for the device and makes `slot` the active one.
    fn activate(&mut self, slot: usize) -> Result<()> {
        if slot >= self.parked.len() {
            return Err(invalid("slot out of range"));
        }
        self.stream.synchronize().map_err(failure)?;
        if slot == self.active_slot {
            return Ok(());
        }
        // An unread speculative replay may have set the shared status word after the
        // outgoing slot's last turn; latch it onto that slot and clear before switching.
        let mut status = [0i32];
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 {
            self.state.failed = true;
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
        }
        let mut next = self.parked[slot]
            .take()
            .ok_or_else(|| failure("slot state missing"))?;
        swap(&mut self.decode, &mut next.decode);
        swap(&mut self.keys, &mut next.keys);
        swap(&mut self.values, &mut next.values);
        swap(&mut self.k_bounds, &mut next.k_bounds);
        swap(&mut self.quest_built_pages, &mut next.quest_built_pages);
        swap(&mut self.logits, &mut next.logits);
        swap(&mut self.state, &mut next.state);
        swap(&mut self.prefix, &mut next.prefix);
        swap(&mut self.prompt_open, &mut next.prompt_open);
        self.parked[self.active_slot] = Some(next);
        self.active_slot = slot;
        Ok(())
    }

    /// Before the active slot restores `prompt`: when another slot's prefix cache
    /// restores more of it, copies that slot's K/V rows and cache over this slot's.
    /// The bytes are what this slot would have computed (same tokens, positions and
    /// prefill chunks, or any chunks when prompt evaluation is chunk-invariant), so
    /// the result is exactly the uncached one.
    pub(super) fn adopt_shared_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        let exact = self.prompt_chunk_invariant();
        let Some(own) = self.prefix.as_ref().map(|p| p.restorable(prompt, exact)) else {
            return Ok(0);
        };
        let best = self
            .parked
            .iter()
            .enumerate()
            .filter_map(|(slot, parked)| {
                let cache = parked.as_ref()?.prefix.as_ref()?;
                Some((cache.restorable(prompt, exact), slot))
            })
            .max();
        let Some((rows, slot)) = best.filter(|&(rows, _)| rows > own) else {
            return Ok(0);
        };
        let row_width = self.weights.spec.kv_heads * self.weights.spec.dim;
        let source = self.parked[slot].as_ref().expect("filtered above");
        for (layer, (keys, values)) in self.keys.iter_mut().zip(&mut self.values).enumerate() {
            keys.copy_prefix_from(&self.stream, &source.keys[layer], rows, row_width)?;
            values.copy_prefix_from(&self.stream, &source.values[layer], rows, row_width)?;
        }
        self.prefix.clone_from(&source.prefix);
        Ok(rows)
    }

    /// Marks the shared status word as a failed kernel would.
    #[doc(hidden)]
    pub fn poison_status_for_test(&mut self) -> Result<()> {
        self.stream
            .memcpy_htod(&[1], &mut self.work.status.slice_mut(..1))
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)
    }
}

impl SlotBackend for CudaBackend {
    fn slot_count(&self) -> usize {
        self.parked.len()
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.activate(slot)?;
        // Slot 0's graph is captured at open, the others on first use.
        if self.decode.as_ref().is_some_and(|d| !d.has_graph()) {
            self.capture_decode_graph()?;
        }
        Ok(())
    }

    fn restorable(&self, slot: usize, prompt: &[i32]) -> usize {
        let cache = if slot == self.active_slot {
            self.prefix.as_ref()
        } else {
            self.parked
                .get(slot)
                .and_then(Option::as_ref)
                .and_then(|parked| parked.prefix.as_ref())
        };
        let exact = self.prompt_chunk_invariant();
        cache.map_or(0, |cache| cache.restorable(prompt, exact))
    }

    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        self.activate(slot)?;
        crate::backend::Backend::reset(self)?;
        if let Some(prefix) = &mut self.prefix {
            *prefix = prefix::PrefixCache::default();
        }
        Ok(())
    }

    fn device_alive(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)
    }

    fn batch_capacity(&self) -> usize {
        self.slot_batch_capacity()
    }

    fn decode_batch(&mut self, rows: &[crate::slots::BatchRow]) -> Result<Vec<i32>> {
        self.decode_slots(rows)
    }

    fn prompt_batch_capacity(&self) -> usize {
        self.slot_prefill_capacity()
    }

    fn prefill_batch(&mut self, rows: &[crate::slots::PromptRow]) -> Result<Vec<i32>> {
        self.prefill_slots(rows)
    }
}
