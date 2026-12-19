# Batched GPU Sampling & `llguidance` Grammar Masking — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable multi-slot batched decode and batched prefill in `palito serve --parallel N` for non-greedy (`temperature > 0`, `top_k`, `top_p`, `min_p`) and `llguidance` grammar-constrained (`json_schema` / tool-call) requests, removing the `SlotRun::token_only()` serialization bottleneck.

**Architecture:** `CudaBackend::slot_batch_forward_device` + LM head already writes full `[n, vocab_tokens]` `f32` logits into `self.work.batch_logits` (`src/cuda/slot_batch.rs:3704, 3743`). We keep the all-greedy unconstrained `greedy_batch_argmax` graph path 100% untouched, and add a `decode_batch_sampled` path that (1) runs the same CUDA-graphed forward + LM head into `batch_logits`, (2) executes a batched CUDA mask + top-$k$/top-$p$/`min_p`/temperature sampling kernel (`slot_batch_mask_sample`) for rows without active penalties or `logit_bias`, and (3) copies logits to host only for rows with `penalizes() || !logit_bias.is_empty()`. During multi-slot batches, `llguidance` deterministic `forced_next()` tokens are consumed 1 per step so no slot stalls the batch.

**Tech Stack:** Rust 2024, `cudarc`, custom CUDA/NVRTC kernel (`slot_batch.rs`), `llguidance` (`SimpleVob`), `cargo test`.

**Spec:** `docs/superpowers/plans/2026-12-13-sglang-multiuser-performance.md` (Phase 1)

## Global Constraints

- Zero regression on `--parallel 1` and zero regression on all-greedy unconstrained `decode_batch` (`Suite 5` baseline: `3,166.6 tok/s` on `Qwen3-8B PLT1` at $c=16$).
- Keep `< 1 s` cold start: lazy per-shape CUDA Graph capture only; no boot-time graph pre-capture.
- Kill-switch environment variable `PALITO_NO_SLOT_SAMPLE` disables the new GPU sampling path and falls back to existing behavior.
- All GPU test commands must acquire `flock /tmp/palito-gpu.lock`.
- Commit format: `<type>: <description>`, no attribution, no push.

## Review Focus

1. **Mixed heterogeneous batch:** A single `decode_batch_sampled` call containing greedy (`temperature = 0`), sampled (`temperature = 0.7, top_p = 0.9, top_k = 20`), JSON-Schema-constrained, and `logit_bias`/penalty rows simultaneously produces valid, independent tokens for every row.
2. **Grammar forced-token handling in multi-slot batch:** A constrained row with queued deterministic tokens (`ff_queue` / single-bit `SimpleVob`) advances 1 forced token per batch step without stalling or corrupting the other slots' KV positions.
3. **All-masked / non-finite logits:** If a row's grammar mask forbids all tokens or produces non-finite logits, only that row fails cleanly (or sets device `status`), without poisoning surviving slots.
4. **Penalty / `logit_bias` host-logits fallback:** A row with `repeat_penalty = 1.1` or `logit_bias` banning the top token still joins the batched forward pass and produces the exact same token as single-slot `Sampler::sample`.
5. **Client disconnect mid-batch:** Dropping a constrained or sampled client mid-generation releases its slot on the next round without leaking grammar state or breaking the remaining active batch.

---

### Task 1: Expose Zero-Copy Grammar Bitmasks & Device Sampling Parameters

**Files:**
- Modify: `src/grammar.rs`
- Modify: `src/sampling.rs`
- Test: `src/sampling/tests.rs`, `src/grammar.rs` (unit tests)

**Interfaces:**
- Produces in `crate::grammar::LogitConstraint`:
  ```rust
  /// Packed `u32` bitmask over `0..vocab_tokens` (bit `i` = 1 means token `i` allowed),
  /// or `None` when the constraint cannot provide a bitmask (caller falls back to host `sample`).
  fn next_mask_words(&mut self, vocab_tokens: usize) -> Result<Option<&[u32]>> { Ok(None) }
  /// Advances the grammar state after `token` was selected on device.
  fn accept_token(&mut self, _token: i32) -> Result<()> {
      Err(Error::Backend("constraint does not support device token acceptance".into()))
  }
  ```
- Produces in `crate::sampling`:
  ```rust
  #[derive(Clone, Copy, Debug, PartialEq)]
  pub struct DeviceSampleParams {
      pub temperature: f32,
      pub top_k: u32,
      pub top_p: f32,
      pub min_p: f32,
      /// Uniform draw in `[0, 1)` pre-sampled from `Sampler::rng` on CPU for exact reproducibility.
      pub uniform: f32,
  }
  impl Sampler {
      /// Returns `Some(params)` when this sampler can run on device (no penalties, no `logit_bias`),
      /// advancing `self.rng` once for `uniform`. Returns `None` when host logits are required.
      pub fn next_device_params(&mut self) -> Option<DeviceSampleParams>;
  }
  ```

- [ ] **Step 1: Write failing unit tests**
  - In `src/grammar.rs` tests: `constraint_exposes_packed_mask_words_and_accepts_device_token` — compiles a simple JSON object schema, calls `next_mask_words(vocab)`, asserts bit for `{` is set and an invalid token bit is clear, calls `accept_token(brace_id)`, asserts grammar advances identically to `Constraint::sample`.
  - In `src/sampling/tests.rs`: `device_params_none_when_penalties_or_bias_active` — asserts `next_device_params()` returns `Some` for `(temp=0.7, top_p=0.9, top_k=20)`, `Some` for greedy, and `None` when `repeat_penalty = 1.1` or `logit_bias` is non-empty.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `cargo test --lib grammar::tests::constraint_exposes_packed_mask_words sampling::tests::device_params_none_when_penalties_or_bias_active`
  - Expected: FAIL (methods not defined).

- [ ] **Step 3: Implement `next_mask_words`, `accept_token` in `src/grammar.rs` and `DeviceSampleParams` / `next_device_params` in `src/sampling.rs`**
  - In `Constraint::next_mask_words`: populate `self.cached_mask` via `self.raw_mask()?` if empty, and return `Ok(Some(vob.as_slice()))`.
  - In `Constraint::accept_token`: clear `self.cached_mask` and call `self.accept_inner(token)`.
  - In `Sampler::next_device_params`: if `self.settings.penalizes() || !self.settings.logit_bias.is_empty()` return `None`; otherwise draw `uniform` from `self.rng` (or `0.0` when `is_greedy()`) and return `Some(DeviceSampleParams { ... })`.

- [ ] **Step 4: Run tests to verify they pass**
  - Run: `cargo test --lib grammar::tests sampling::tests`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/grammar.rs src/sampling.rs src/sampling/tests.rs`
  - `git commit -m "feat: expose grammar bitmask words and device sampling params"`

---

### Task 2: Extend `SlotBackend`, `SlotRun`, and `Scheduler::batch_turn` for Sampled & Constrained Rows

**Files:**
- Modify: `src/slots.rs`
- Modify: `src/slots/run.rs`
- Modify: `src/slots/scheduler.rs`
- Test: `src/slots/scheduler/tests.rs`, `src/slots/run/tests.rs`

**Interfaces:**
- Consumes: `DeviceSampleParams`, `LogitConstraint::{next_mask_words, accept_token, forced_next}`.
- Produces in `crate::slots`:
  ```rust
  pub enum RowSample<'a> {
      /// Greedy argmax on device, no grammar mask.
      Greedy,
      /// Device sampling with optional packed `u32` vocab bitmask.
      Device { params: DeviceSampleParams, mask: Option<&'a [u32]> },
      /// Backend returns host logits for this row (penalties / `logit_bias` fallback).
      HostLogits,
  }
  pub struct SampledBatchRow<'a> {
      pub slot: usize,
      pub token: i32,
      pub position: u32,
      pub sample: RowSample<'a>,
  }
  pub enum BatchOutput {
      Token(i32),
      Logits(Vec<f32>),
  }
  ```
- Produces on `SlotBackend`:
  ```rust
  fn supports_sampled_batch(&self) -> bool { false }
  fn decode_batch_sampled(&mut self, _rows: &[SampledBatchRow<'_>]) -> Result<Vec<BatchOutput>> {
      Err(Error::Invalid("this backend cannot batch sampled slots".into()))
  }
  ```

- [ ] **Step 1: Write failing unit tests in `src/slots/scheduler/tests.rs` and `src/slots/run/tests.rs`**
  - `scheduler_batches_mixed_greedy_sampled_and_constrained_slots` (Review Focus #1): fake `SlotBackend` implementing `decode_batch_sampled` verifies all 4 row kinds (`Greedy`, `Device` without mask, `Device` with mask, `HostLogits`) are batched into one `decode_batch_sampled` call.
  - `constrained_slot_advances_forced_token_one_per_batch_step` (Review Focus #2): fake constraint returning `forced_next() == Some(tok)` advances cleanly alongside a normal sampled slot in `batch_turn`.
  - `abandoned_sampled_slot_releases_without_affecting_peers` (Review Focus #5): dropping one slot's receiver mid-batch leaves peers unaffected.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `cargo test --lib slots::`
  - Expected: FAIL (types/methods not defined).

- [ ] **Step 3: Implement `SampledBatchRow`, `SlotRun` sampled batch hooks, and `Scheduler::batch_turn` dispatch**
  - Keep the fast path: when every ready row is `RowSample::Greedy`, `Scheduler::batch_turn` calls the existing `backend.decode_batch(&[BatchRow])` unchanged.
  - When `backend.supports_sampled_batch()` is true and at least one row is non-greedy or constrained, collect `SampledBatchRow`s and call `backend.decode_batch_sampled(&rows)`.
  - For `BatchOutput::Token(tok)`, call `SlotRun::accept_batched_sampled(tok)` (which updates `sampler.accept(tok)` and `constraint.accept_token(tok)`).
  - For `BatchOutput::Logits(logits)`, run `SlotRun`'s existing host `constraint.sample` + `sampler.sample` on `logits`.

- [ ] **Step 4: Run tests to verify they pass**
  - Run: `cargo test --lib slots::`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/slots.rs src/slots/run.rs src/slots/scheduler.rs src/slots/scheduler/tests.rs src/slots/run/tests.rs`
  - `git commit -m "feat: support sampled and constrained rows in slot scheduler batch_turn"`

---

### Task 3: CUDA Batched Logit-Mask + Top-$k$/Top-$p$/`min_p`/Temperature Sampling Kernel

**Files:**
- Modify: `src/cuda/slot_batch.rs`
- Modify: `src/cuda/slots.rs` (wire `SlotBackend::{supports_sampled_batch, decode_batch_sampled}`)

**Interfaces:**
- Consumes: `SampledBatchRow`, `RowSample`, `BatchOutput`, `self.work.batch_logits` (`[n, vocab_tokens]` `f32`).
- Produces:
  - NVRTC CUDA kernel `slot_batch_mask_sample` (1 CTA of 256 threads per row `r in 0..n`):
    1. If `mask_ptr != null`, sets `logits[r, v] = -FLT_MAX` where `((mask[v >> 5] >> (v & 31)) & 1) == 0`.
    2. Checks finiteness of unmasked logits (sets `status[0] = 1` on NaN/Inf, Review Focus #3).
    3. If `temperature == 0.0 || top_k == 1`: block-wide argmax $\rightarrow$ `out_tokens[r]`.
    4. Else: computes `max_logit`, applies `min_p` threshold (`max_logit + ln(min_p)` when `min_p > 0`), applies `top_k` / `top_p` nucleus filtering over warp-reduced softmax probabilities with `temperature`, and draws token via `uniform` $\rightarrow$ `out_tokens[r]`.
  - `CudaBackend::decode_slots_sampled(&mut self, rows: &[SampledBatchRow<'_>]) -> Result<Vec<BatchOutput>>`:
    - Runs `slot_batch_forward_device(n)` + LM head into `self.work.batch_logits` (reusing a logits-only CUDA Graph keyed by `SlotGraphKey`, separate from the greedy-argmax graph).
    - Uploads packed masks + `DeviceSampleParams` in one `htod` pass, launches `slot_batch_mask_sample`, and copies `batch_tokens` (plus host logits only for `RowSample::HostLogits` rows).
    - Respects `PALITO_NO_SLOT_SAMPLE=1` kill-switch.

- [ ] **Step 1: Write failing CUDA integration tests in `src/cuda/slot_batch.rs`**
  - `cuda_slot_batch_sampled_matches_single_slot_seeded_and_json_schema` (Review Focus #1, #4): runs 4 slots (greedy, `temp=0.7/top_p=0.9/top_k=20/seed=42`, JSON Schema `strict: true`, and `logit_bias` banning argmax) and verifies valid JSON output, exact `logit_bias` ban enforcement, and deterministic repeatability with fixed seed.
  - `cuda_slot_batch_all_masked_row_fails_cleanly` (Review Focus #3): passes an all-zero bitmask for 1 row and verifies error reporting without poisoning the device for subsequent calls.

- [ ] **Step 2: Run GPU test to verify it fails**
  - Run: `flock /tmp/palito-gpu.lock cargo test --features cuda slot_batch_sampled`
  - Expected: FAIL (kernel/method not defined).

- [ ] **Step 3: Implement `slot_batch_mask_sample` and `decode_slots_sampled` in `src/cuda/slot_batch.rs` and wire in `src/cuda/slots.rs`**

- [ ] **Step 4: Run GPU tests to verify they pass**
  - Run: `flock /tmp/palito-gpu.lock cargo test --features cuda slot_batch`
  - Expected: PASS (all existing greedy `slot_batch` tests + new sampled tests pass).

- [ ] **Step 5: Commit**
  - `git add src/cuda/slot_batch.rs src/cuda/slots.rs`
  - `git commit -m "feat(cuda): add batched logit-mask and sampling kernel for multi-slot decode"`

---

### Task 4: Enable Batched Multi-Slot Prefill for Sampled & Constrained Requests

**Files:**
- Modify: `src/slots/run.rs` (`wants_prompt_batch`, `accept_prompt_chunk`)
- Modify: `src/slots/scheduler.rs` (`prompt_batch_turn`)
- Modify: `src/cuda/slot_prefill.rs` (`prefill_slot_chunks_sampled`)

**Interfaces:**
- Consumes: `slot_batch_mask_sample` (Task 3), `RowSample` / `BatchOutput` (Task 2).
- Produces: `SlotBackend::prefill_chunks_sampled(&mut self, chunks: &[SampledPromptChunk<'_>]) -> Result<Vec<Option<BatchOutput>>>` so non-greedy and JSON-constrained prompts join `prompt_batch_turn` instead of falling back to serial `prompt_turn`.

- [ ] **Step 1: Write failing test in `src/slots/scheduler/tests.rs`**
  - `prompt_batch_turn_batches_non_greedy_and_constrained_prompts`: verifies 4 concurrent `temperature = 0.7` / JSON-constrained prompts are evaluated in a single `prefill_chunks_sampled` call.

- [ ] **Step 2: Run test to verify it fails**
  - Run: `cargo test --lib prompt_batch_turn_batches_non_greedy`
  - Expected: FAIL.

- [ ] **Step 3: Implement `wants_prompt_batch` relaxation and `prefill_slot_chunks_sampled`**
  - Final chunks (`sample == true`) reuse `slot_batch_mask_sample` on the last-token logits of each final segment; intermediate chunks (`sample == false`) remain unchanged (`None`).

- [ ] **Step 4: Run unit + CUDA tests**
  - Run: `cargo test --lib slots:: && flock /tmp/palito-gpu.lock cargo test --features cuda slot_prefill`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add src/slots/run.rs src/slots/scheduler.rs src/cuda/slot_prefill.rs src/slots/scheduler/tests.rs`
  - `git commit -m "feat: batch non-greedy and grammar-constrained multi-slot prefill"`

---

### Task 5: End-to-End Suite 5 Benchmark Verification (Non-Greedy & Concurrent JSON Schema)

**Files:**
- Modify: `benchmarks/big5/run_big5.py` (add optional `--sampling-sweep` mode to `suite5` testing `temperature=0.7, top_p=0.9` and concurrent `strict: true` JSON Schema at $c = 1, 4, 8, 16$)

- [ ] **Step 1: Run greedy Suite 5 regression check on `Qwen3-8B PLT1`**
  - Run: `flock /tmp/palito-gpu.lock python3 benchmarks/big5/run_big5.py suite5 --only palito_qwen3_8b_plt1_pc_on`
  - Expected: $c = 16$ aggregate throughput $\ge 3{,}100\text{ tok/s}$ (no regression vs. `3,166.6 tok/s` baseline).

- [ ] **Step 2: Run non-greedy (`temperature=0.7, top_p=0.9`) & concurrent JSON Schema sweep ($c = 1, 4, 8, 16$)**
  - Verify aggregate `tok/s` at $c = 16$ scales $\ge 9\times$ over $c = 1$ (vs. $\sim 1\times$ serialized baseline before this plan) and 100% of concurrent JSON responses parse and validate against `JSON_SCHEMA_SPEC`.

- [ ] **Step 3: Commit benchmark extension**
  - `git add benchmarks/big5/run_big5.py`
  - `git commit -m "bench(big5): add non-greedy and concurrent json schema checks to suite5"`
