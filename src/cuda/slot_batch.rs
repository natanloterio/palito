//! Batched greedy decode across server slots: one forward pass computes the next
//! token of up to `MAX_ROWS` slots. Projections, FFN and LM head run once over all
//! rows (the <= 16-token path of `batched_prefill_inner`); each row writes its K/V
//! into and attends over its own slot's cache through per-layer pointer tables.
//!
//! int8-fast only: the batched projections round differently from the one-token
//! decode kernels, so a slot's tokens may depend on which slots run beside it.

use super::{CudaBackend, CudaMatmul, failure, invalid, kv};
use crate::{Result, slots::BatchRow as SlotToken};
use cudarc::driver::CudaSlice;

/// Rows per pass: the batched LM head (`matvec_q6k_multi16`) and the small-batch
/// PLT1 projections take at most 16 tokens.
pub(super) const MAX_ROWS: usize = 16;

/// Keys per attention chunk (a multiple of the kernel's 32-key stage).
const CHUNK_KEYS: usize = 128;
const MAX_CHUNKS: usize = 32;

/// Shortest shared prefix attended once for all rows (cascade attention).
const MIN_SHARED_PREFIX: usize = 256;
/// Keys per shared-prefix chunk, and the most such chunks: one block per chunk
/// and KV head serves every row, so smaller chunks keep the SMs busy.
const PREFIX_CHUNK_KEYS: usize = 64;
const MAX_PREFIX_CHUNKS: usize = 24;

/// Device state of one multi-slot pass.
pub(super) struct SlotBatch {
    /// Position of each row's token.
    pub positions: CudaSlice<i32>,
    /// Per layer, per row: the base address of the row's slot cache.
    pub keys: CudaSlice<u64>,
    pub values: CudaSlice<u64>,
    /// attention_decode_mma partials: rows x heads x chunks x (dim + 2); with a
    /// shared prefix, rows x heads x (prefix_chunks + chunks) x (dim + 2).
    pub partials: CudaSlice<f32>,
    pub chunks: i32,
    /// Leading positions whose K/V every row's slot holds byte for byte (0: none).
    /// Row 0's cache serves them for all rows; `chunks` then covers the rest.
    pub prefix_len: i32,
    pub prefix_chunks: i32,
}

impl CudaBackend {
    /// Most rows `decode_slots` takes in one pass; 0 when this backend cannot batch.
    pub(super) fn slot_batch_capacity(&self) -> usize {
        let s = &self.weights.spec;
        let supported = self.parked.len() > 1
            && self.matmul == CudaMatmul::Int8Fast
            && self.kv_format == kv::KvFormat::F16
            && s.dim == 128
            && s.rotary_dim == s.dim
            && s.experts == 0
            && s.kv_heads > 0
            && s.heads % s.kv_heads == 0
            && (1..=8).contains(&(s.heads / s.kv_heads))
            && s.attention_scale.is_none()
            && self.weights.embedding_norm.is_none()
            && self.weights.position_embedding.is_none()
            && self.weights.gemma.is_none()
            && self.eagle3.is_none()
            && self.sparse_kv_tokens.is_none()
            && self.diagnostic.is_none()
            && ["cache_kv_slots", "attention_decode_mma_slots", "attention_combine_rows_slots"]
                .iter()
                .all(|name| self.functions.contains_key(name))
            && std::env::var_os("PALITO_NO_SLOT_BATCH").is_none();
        if supported { MAX_ROWS.min(self.parked.len()) } else { 0 }
    }

    /// Leading positions whose K/V every slot in `rows` holds byte for byte, when
    /// long enough to attend once for all rows; else 0.
    fn shared_slot_prefix(&self, rows: &[SlotToken]) -> usize {
        let cascade = [
            "attention_slots_prefix",
            "attention_slots_suffix",
            "attention_combine_rows_slots_cascade",
        ]
        .iter()
        .all(|name| self.functions.contains_key(name))
            && std::env::var_os("PALITO_NO_SLOT_CASCADE").is_none();
        if !cascade {
            return 0;
        }
        let cache = |slot: usize| {
            if slot == self.active_slot {
                self.prefix.as_ref()
            } else {
                self.parked
                    .get(slot)
                    .and_then(Option::as_ref)
                    .and_then(|parked| parked.prefix.as_ref())
            }
        };
        let exact = self.prompt_chunk_invariant();
        let Some(first) = cache(rows[0].slot) else {
            return 0;
        };
        let mut shared = rows.iter().map(|row| row.position as usize).min().unwrap_or(0);
        for row in &rows[1..] {
            let Some(other) = cache(row.slot) else {
                return 0;
            };
            shared = shared.min(first.shared_with(other, exact));
        }
        if shared >= MIN_SHARED_PREFIX { shared } else { 0 }
    }

    /// Evaluates each row's token on its slot and returns each slot's greedy next
    /// token. Every slot must be ready to evaluate at `position` (its live context).
    /// On success each slot advances by one token without host logits; on failure
    /// every slot in `rows` is left failed and must be reset.
    pub(super) fn decode_slots(&mut self, rows: &[SlotToken]) -> Result<Vec<i32>> {
        let n = rows.len();
        if n < 2 || n > self.slot_batch_capacity() {
            return Err(invalid("slot batch size out of range"));
        }
        let context = self.weights.spec.info.context_tokens as usize;
        let vocabulary = self.weights.spec.info.vocab_tokens;
        for (i, row) in rows.iter().enumerate() {
            if rows[..i].iter().any(|other| other.slot == row.slot) {
                return Err(invalid("slot batch repeats a slot"));
            }
            let state = self.slot_state(row.slot)?;
            if state.failed
                || state.position != row.position as usize
                || row.position as usize + 1 > context
                || row.token < 0
                || row.token as u32 >= vocabulary
            {
                return Err(invalid("slot batch row does not continue its slot"));
            }
        }
        self.stream.synchronize().map_err(failure)?;
        self.prepare_slot_batch(rows)?;
        for row in rows {
            self.mark_slot_evaluating(row.slot, row.position as usize)?;
        }
        let tokens: Vec<i32> = rows.iter().map(|row| row.token).collect();
        self.ensure_slot_batch_outputs()?;
        self.batched_prefill_inner(&tokens, 0, false, None, false, true)?;
        self.verify_chain_tail(n)?;
        let mut next = vec![0i32; n];
        let mut status = [0i32];
        let batch_tokens = self.work.batch_tokens.as_ref().unwrap();
        self.stream
            .memcpy_dtoh(&batch_tokens.slice(..n), &mut next[..])
            .map_err(failure)?;
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 || next.iter().any(|&t| t < 0 || t as u32 >= vocabulary) {
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            return Err(failure(
                "nonfinite router scores/logits or invalid device sample; request poisoned",
            ));
        }
        for row in rows {
            let state = self.slot_state_mut(row.slot)?;
            state.finish(1);
            // No host logits: the slot's next turn evaluates or batches again.
            state.valid = false;
        }
        Ok(next)
    }

    fn slot_state(&self, slot: usize) -> Result<&crate::reference::state::State> {
        if slot == self.active_slot {
            return Ok(&self.state);
        }
        self.parked
            .get(slot)
            .and_then(Option::as_ref)
            .map(|parked| &parked.state)
            .ok_or_else(|| invalid("slot out of range"))
    }

    fn slot_state_mut(&mut self, slot: usize) -> Result<&mut crate::reference::state::State> {
        if slot == self.active_slot {
            return Ok(&mut self.state);
        }
        self.parked
            .get_mut(slot)
            .and_then(Option::as_mut)
            .map(|parked| &mut parked.state)
            .ok_or_else(|| invalid("slot out of range"))
    }

    /// As `State::begin` and the prefix-cache bookkeeping of `evaluate_inner`.
    fn mark_slot_evaluating(&mut self, slot: usize, position: usize) -> Result<()> {
        let (state, prefix, decode) = if slot == self.active_slot {
            (&mut self.state, self.prefix.as_mut(), self.decode.as_mut())
        } else {
            let parked = self.parked[slot]
                .as_mut()
                .ok_or_else(|| invalid("slot out of range"))?;
            (&mut parked.state, parked.prefix.as_mut(), parked.decode.as_mut())
        };
        state.valid = false;
        state.failed = true;
        if let Some(prefix) = prefix {
            prefix.overwrite(position);
        }
        if let Some(decode) = decode {
            decode.sampled = None;
        }
        Ok(())
    }

    /// Uploads positions and the per-layer cache address tables of `rows`.
    fn prepare_slot_batch(&mut self, rows: &[SlotToken]) -> Result<()> {
        let n = rows.len();
        let layers = self.keys.len();
        let s = &self.weights.spec;
        let longest = rows.iter().map(|r| r.position as usize + 1).max().unwrap_or(1);
        let prefix_len = self.shared_slot_prefix(rows);
        let prefix_chunks = if prefix_len > 0 {
            prefix_len.div_ceil(PREFIX_CHUNK_KEYS).clamp(1, MAX_PREFIX_CHUNKS)
        } else {
            0
        };
        let chunks = (longest - prefix_len)
            .div_ceil(CHUNK_KEYS)
            .clamp(1, MAX_CHUNKS - prefix_chunks);
        if self.slot_batch.is_none() {
            let partials = MAX_ROWS * s.heads * MAX_CHUNKS * (s.dim + 2);
            self.slot_batch = Some(SlotBatch {
                positions: self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
                keys: self.stream.alloc_zeros(layers * MAX_ROWS).map_err(failure)?,
                values: self.stream.alloc_zeros(layers * MAX_ROWS).map_err(failure)?,
                partials: self.stream.alloc_zeros(partials).map_err(failure)?,
                chunks: 1,
                prefix_len: 0,
                prefix_chunks: 0,
            });
        }
        let mut keys = vec![0u64; layers * n];
        let mut values = vec![0u64; layers * n];
        for (r, row) in rows.iter().enumerate() {
            let (k, v) = if row.slot == self.active_slot {
                (&self.keys, &self.values)
            } else {
                let parked = self.parked[row.slot]
                    .as_ref()
                    .ok_or_else(|| invalid("slot out of range"))?;
                (&parked.keys, &parked.values)
            };
            for layer in 0..layers {
                keys[layer * n + r] = k[layer].device_address(&self.stream);
                values[layer * n + r] = v[layer].device_address(&self.stream);
            }
        }
        let positions: Vec<i32> = rows.iter().map(|r| r.position as i32).collect();
        let batch = self.slot_batch.as_mut().unwrap();
        batch.chunks = chunks as i32;
        batch.prefix_len = prefix_len as i32;
        batch.prefix_chunks = prefix_chunks as i32;
        self.stream
            .memcpy_htod(&positions, &mut batch.positions.slice_mut(..n))
            .map_err(failure)?;
        self.stream
            .memcpy_htod(&keys, &mut batch.keys.slice_mut(..layers * n))
            .map_err(failure)?;
        self.stream
            .memcpy_htod(&values, &mut batch.values.slice_mut(..layers * n))
            .map_err(failure)
    }

    /// The batched LM head and argmax buffers of `verify_chain_tail`.
    fn ensure_slot_batch_outputs(&mut self) -> Result<()> {
        let vocabulary = self.weights.spec.info.vocab_tokens as usize;
        if self
            .work
            .batch_logits
            .as_ref()
            .is_none_or(|l| l.len() < MAX_ROWS * vocabulary)
        {
            self.work.batch_logits =
                Some(self.stream.alloc_zeros(MAX_ROWS * vocabulary).map_err(failure)?);
        }
        if self.work.batch_tokens.as_ref().is_none_or(|t| t.len() < MAX_ROWS) {
            self.work.batch_tokens = Some(self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?);
        }
        Ok(())
    }
}
