# SGLang-Inspired Multi-User Performance Roadmap for `palito serve`

**Date:** 2026-12-13  
**Type:** Parent Roadmap (split into per-subsystem standalone plans)  
**Goal:** Bring SGLang's highest-leverage multi-user serving techniques (batched non-greedy/grammar decoding, RadixAttention paged KV pooling, overlapped CPU/GPU scheduling, LPM request scheduling, and high-batch compute scaling) into `palito serve --parallel N` without sacrificing Palito's `< 1 s` cold start, single-binary footprint, or `--parallel 1` speed.

**Standalone Implementation Plans:**
- **Phase 1 (Ready):** `docs/superpowers/plans/2026-12-13-batched-sampling-grammar.md`
- **Phases 2–5:** To be broken out into standalone TDD plans after Phase 1 ships and is benchmarked.

**Tech Stack:** Rust 2024, `cudarc`, custom CUDA/NVRTC kernels, `tokio`, `llguidance`.

---

## Context & Motivation

In the Big-5 benchmark (`benchmarks/big5/README.md`, Suite 5 on RTX 5090, `Qwen3-8B`, $c = 1 \dots 16$):

- **Palito `PLT1` (3.0 bpw)** leads at $c = 16$ (**$3{,}166.6\text{ tok/s}$**, $36.7\text{ ms}$ TTFT) thanks to $2.3\times$ smaller weights, cascade attention, and CUDA-graphed multi-slot decode.
- **SGLang `FP8`** scales more linearly from $c = 1 \to 16$ (**$13.8\times$**: $141.6 \to 1{,}951.0\text{ tok/s}$, per-request decode $146.4 \to 133.1\text{ tok/s}$), beating both `vLLM` ($1{,}651.1\text{ tok/s}$) and **Palito `Q6_K`** ($1{,}147.1\text{ tok/s}$, per-request decode $176.0 \to 74.7\text{ tok/s}$) despite larger FP8 weights.
- **Critical production gap in Palito today:** Multi-slot batched decode and prefill are gated on `SlotRun::token_only()` (`src/slots/run.rs:283-286`), which requires `self.sampler.is_greedy() && self.constraint.is_none()`. Real multi-user traffic (`temperature > 0`, `top_p`, tool-calling grammars, JSON Schema) silently falls back to serial single-slot `advance()` turns.

---

## Global Guardrails (What *Not* to Copy from SGLang)

1. **Preserve `< 1 s` cold start:** Keep lazy, on-demand per-shape CUDA Graph capture (`src/cuda/slot_batch.rs:43-49`); never pre-capture dozens of batch graphs at boot (SGLang pays ~110 s startup).
2. **No unconditional 72% VRAM lockup by default:** Make unified paged KV pool sizing bounded/configurable (e.g., `--kv-pool-fraction` or derived from `--context`) so desktop/workstation users aren't locked out of 22+ GiB of VRAM for an 8B model.
3. **Zero regression on `--parallel 1`:** Keep the single-slot fast path untouched and verify with Big-5 Suite 1/2.
4. **Numerical & logit parity:** Batched greedy/sampled/constrained paths must preserve existing logit accuracy gates and exact prefix-reuse semantics.

---

## Current Baseline Inventory

| Capability | Current Palito Implementation | Gap vs. SGLang |
| :--- | :--- | :--- |
| **Shared-prefix attention** | Cascade attention in `src/cuda/slot_batch.rs:36-41` (`MIN_SHARED_PREFIX = 256`) | Works only on contiguous per-slot buffers |
| **KV storage & prefix reuse** | Fixed per-slot contiguous `KvBuffer` in `src/cuda/slots.rs:12-77`; `adopt_shared_prefix` (`slots.rs:125-150`) D2D-copies rows (`copy_prefix_from`); linear per-slot `PrefixCache` (`src/cuda/prefix.rs`) | Existing `PagedKvArena` + `RadixPrefixTable` (`src/cuda/paged_kv.rs`) is only wired into `plt2_runtime.rs` / `eb_mtp.rs`, not `CudaBackend` slots |
| **Batched decode & prefill** | Gated on `token_only()` (`src/slots/run.rs:129-150, 283-286`) | Non-greedy (`temperature > 0`) and grammar-constrained requests serialize |
| **Worker & host loop** | `prepare()` runs synchronously on GPU thread (`src/server/slot_worker.rs:287-332, 421`); `batch_turn` blocks on GPU each step (`src/slots/scheduler.rs:255-297`) | Host tokenization/detokenization/SSE work creates inter-step GPU bubbles |
| **Queue admission** | FIFO drain from `inbox` (`src/server/slot_worker.rs:398-430`) | No Longest-Prefix-Match (LPM) reordering for mixed-agent bursts |
| **Batch ceiling & model coverage** | `MAX_ROWS = 16` (`src/cuda/slot_batch.rs:30`); narrow `slot_prefill_capacity()` guards (`src/cuda/slot_prefill.rs:39-69`) | Excludes $c > 16$, Llama-3.1, Gemma 4, MoE (`Qwen3-30B-A3B`), and quantized KV; `Q6_K` per-req decode drops $-58\%$ at $c=16$ |

---

## Phase 1: Batched GPU Sampling & Batched `llguidance` Grammar Masking

**Priority:** P0 (highest real-world ROI — unlocks batching for actual multi-user chat, agent, and JSON traffic).  
**Executable Plan:** [`docs/superpowers/plans/2026-12-13-batched-sampling-grammar.md`](./2026-12-13-batched-sampling-grammar.md)

**Key Architectural Decisions (post-review):**
- **Fast-path boundary:** Handle `temperature`, `top_k`, `top_p`, `min_p`, `seed` + packed `llguidance` `SimpleVob` bitmasks in a batched CUDA kernel over `self.work.batch_logits`; keep host-logits fallback (still sharing the batched GPU forward pass) for rows with active `penalizes()` or non-empty `logit_bias` so CUDA Graph capture stays simple and fixed-shape.
- **Grammar jump-forward (`MAX_FF_BATCH`):** During multi-slot `decode_batch`, consume deterministic `forced_next()` tokens **1 per step** (zero mask compute, no stalling other slots); keep multi-token `MAX_FF_BATCH` splicing for solo (`alone == true`) turns.

---

## Phase 2: Wire `PagedKvArena` + `RadixPrefixTable` into `CudaBackend` Server Slots

**Priority:** P0 (enables zero-copy prefix sharing, dynamic VRAM pooling, and $c > 16$ concurrency).

**Files:**
- Modify: `src/cuda/paged_kv.rs`, `src/cuda/paged_kv.cu` (add unrotated `KvPageFormat::Fp16` append + paged Flash-Decoding + paged prefill kernels alongside `K4V4Hadamard` and `Fp8E4M3Hadamard`)
- Modify: `src/cuda/slots.rs`, `src/cuda/prefix.rs`, `src/cuda/slot_batch.rs`, `src/cuda/slot_prefill.rs`
- Modify: `src/main.rs` (add optional `--kv-pool-fraction` / `--paged-kv` CLI flags)

**Design Notes (post-review):**
- [ ] Add unrotated `KvPageFormat::Fp16` kernels in `paged_kv.cu` + `paged_kv.rs` so standard `--kv-cache f16` models can use the unified 16-token paged arena alongside `K4V4Hadamard` and `Fp8E4M3Hadamard`.
- [ ] Replace per-slot contiguous `ParkedSlot::{keys, values}` allocations (`src/cuda/slots.rs:15-16, 51-55`) with a single shared `PagedKvArena` on `CudaBackend` when `--parallel > 1`, where each slot holds a `SequenceKvState`.
- [ ] Replace `PrefixCache` + `adopt_shared_prefix` D2D copy (`src/cuda/slots.rs:125-150`) with `RadixPrefixTable` lookups + `PagePoolAllocator` CoW refcount increments. **Boundary rule:** clamp `match_and_acquire_prefix` to `(prompt.len().saturating_sub(1) / PAGE_TOKENS) * PAGE_TOKENS` so exact multiples of 16 still evaluate at least 1 final token for logits.
- [ ] Remove `prefix_len` from `SlotGraphKey` (`src/cuda/slot_batch.rs:44-49`): pass fixed-shape device page-table + `seq_lens` buffers updated via `htod` before graph replay so 1 graph per `rows` bucket covers all sequence lengths without clearing the graph cache every 16 shapes.
- [ ] Size the arena from `--context` by default, with an opt-in `--kv-pool-fraction <0.1..0.9>` flag for dedicated server deployments.

---

## Phase 3: Decoupled Async Tokenization & 1-Step Overlap Scheduler

**Priority:** P1 (eliminates host-side GPU bubbles at fast step times).

**Files:**
- Modify: `src/engine/slots.rs` (extract `Send + Sync` `Arc<PromptPreparer>` from `SlotEngine`)
- Modify: `src/server/slot_worker.rs`
- Modify: `src/slots/scheduler.rs`, `src/slots.rs`
- Modify: `src/cuda/slot_batch.rs`, `src/cuda/slots.rs`

**Design Notes (post-review):**
- [ ] **Extract `Arc<PromptPreparer>` before offloading `prepare()`:** `SlotEngine::prepare_chat(&mut self, ...)` (`src/engine/slots.rs:45-50`) currently takes `&mut self` (for lazy `json_decoder()` init, `render_chat`, tokenizer). Extract an immutable `Send + Sync` preparer so Tokio worker tasks can run chat-template rendering, tokenization, and `JsonSchema` compilation before enqueuing into `inbox`.
- [ ] **1-step-ahead overlap scheduling (unconstrained batches only):** Keep sampled token IDs in a device ring buffer (`tokens_d[2]`) so GPU step $t + 1$ launches immediately while CPU reads step $t$'s tokens from pinned host memory (`dtoh` on a copy stream + CUDA event), detokenizes, checks stop strings, and emits SSE events. **Grammar rule:** fall back to synchronous stepping whenever any row in the batch has an active `LogitConstraint`, since step $t+1$'s grammar mask depends on step $t$'s sampled token.
- [ ] Eliminate unnecessary full-stream `self.stream.synchronize()` calls on slot switches (`src/cuda/slots.rs:85`) when slots run through the batched/paged path.

---

## Phase 4: Longest-Prefix-Match (LPM) Admission Queue

**Priority:** P1 (pairs directly with Phase 2's radix tree under bursty multi-agent workloads).

**Files:**
- Modify: `src/cuda/paged_kv.rs` (add read-only `RadixPrefixTable::peek_prefix_len(&self, prompt_tokens: &[i32]) -> usize`)
- Modify: `src/server/slot_worker.rs`
- Modify: `src/slots/scheduler.rs`

**Design Notes (post-review):**
- [ ] Add read-only `RadixPrefixTable::peek_prefix_len(&self, prompt_tokens: &[i32]) -> usize` so queue scoring never mutates `clock`, `last_access_tick`, or `allocator.retain()` refcounts on unadmitted requests.
- [ ] Replace direct FIFO draining of `inbox` (`src/server/slot_worker.rs:398-430`) with a bounded `pending: Vec<PendingTask>` buffer scored by `(peek_prefix_len, wait_age)` with an aging promotion cap (`MAX_LPM_WAIT_MS = 250`) to prevent starvation.
- [ ] Refine arrival coalescing (`FIRST_COALESCE` / `BURST_COALESCE` in `slot_worker.rs:388-390`) so bursts sharing an uncached prefix enter the same batched prefill round together.

---

## Phase 5: High-Concurrency Compute Scaling (`MAX_ROWS > 16`, General `slot_prefill`, Prefill-Decode Interleaving, Tensor Core GEMMs)

**Priority:** P2 (targets $c = 32\text{–}64+$ and closes the `Q6_K`/GGUF & MoE high-batch gap against SGLang FP8).

**Files:**
- Modify: `src/cuda/slot_batch.rs`, `src/cuda/slot_prefill.rs`, `src/slots/scheduler.rs`
- Modify: CUDA projection kernels for `Q6_K`, `Q4_K`, `PLT1`, and MoE grouped GEMMs

**Design Notes (post-review):**
- [ ] **Phase 5a (low-risk ceiling lift):** Tile `rows > 16` in 16-row chunks inside `decode_slots` (`src/cuda/slot_batch.rs:30`) to unlock $c = 32, 64$ immediately using existing `matvec_q6k_mma16` and `hyb_small_k_multi_prepacked` kernels, with coarse row buckets `{1, 2, 4, 8, 12, 16}` for CUDA Graphs.
- [ ] **Generalize `slot_prefill_capacity()` (`src/cuda/slot_prefill.rs:39-69`):** Remove hard-coded Qwen3-8B-only guards (`heads == 4 * kv_heads`, `q_norm && k_norm`, `experts == 0`, `KvFormat::F16`, `rope_factors.is_none()`) so Llama-3.1, Gemma 4, MoE (`Qwen3-30B-A3B`), and paged/quantized KV caches use batched multi-slot prefill.
- [ ] **Bounded chunked prefill-decode interleaving:** Cap total prefill tokens per `Scheduler::round` (e.g., `512–1024` tokens when decode slots are active) to protect streaming p95 ITL during 8k prompt arrivals.
- [ ] **Phase 5b (compute optimization):** Dedicated $N = 32/64$ Tensor Core MMA kernels for `Q6_K` / `Q4_K` / `PLT1` and MoE grouped GEMMs so per-request decode stays flat as concurrency scales.

---

## Recommended Execution Order & Benchmarks

1. **Phase 1** (Batched GPU sampling + batched `llguidance` masking) $\rightarrow$ immediately fixes real-world non-greedy & tool-call concurrency.
2. **Phase 2** (`PagedKvArena` + `RadixPrefixTable` in `CudaBackend` slots) $\rightarrow$ eliminates KV duplication and unlocks dynamic high concurrency.
3. **Phase 3** (Async `prepare()` + 1-step overlap scheduler) $\rightarrow$ removes host bubbles on RTX 5090.
4. **Phase 4** (LPM admission queue) $\rightarrow$ maximizes Phase 2 radix hit rate under mixed traffic.
5. **Phase 5** (`MAX_ROWS = 64`, generalized `slot_prefill`, chunked prefill-decode interleaving, high-batch Tensor Core GEMMs) $\rightarrow$ scales to datacenter batch sizes across all model families.

Each phase should be validated before moving to the next by extending `benchmarks/big5/run_big5.py` (`suite5`) with:
- Non-greedy concurrency (`temperature = 0.7`, `top_p = 0.9`),
- Concurrent `strict: true` JSON Schema (`c = 1..16`),
- Multi-tenant mixed-prefix bursts (4 distinct system prompts),
- High-concurrency sweep ($c = 32, 64$) with p50/p95 TTFT and ITL telemetry.
