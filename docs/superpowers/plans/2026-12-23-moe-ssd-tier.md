# MoE Models Larger Than RAM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a Qwen4 MoE whose experts do not fit in VRAM plus RAM, reading the rest from SSD, with output identical to the all-in-RAM run.

**Architecture:** Today every offloaded Qwen4 expert sits in pinned RAM, and the CPU doorbell computes experts missing from VRAM. This plan puts a fixed-size pinned RAM cache in place of the full copy and fills it from the GGUF with parallel `O_DIRECT` reads. In decode the doorbell thread loads missing experts before computing; in prefill the host loads them before the kernels launch. (Corrected in Task 4: cold experts are read by the GPU from the pinned cache; the CPU doorbell is not used in this mode.)

**Tech Stack:** Rust, CUDA, Linux `O_DIRECT` + `pread` threads. No new dependencies.

**Spec:** Owner decision of 2026-12-23 (larger-than-RAM before voice). Prior design: `docs/superpowers/specs/2026-12-14-dense-layer-offload-design.md`. Comparison target: llama.cpp `docs/moe-cache.md`, section "Models larger than the RAM".

## Global Constraints

- Greedy output with the SSD tier must equal the all-in-RAM run token for token, at every RAM limit.
- When all experts fit in RAM, use today's path unchanged: no more than 1% decode loss.
- Linux only. Elsewhere, a model that needs the tier fails at load with a clear message.
- A failed or short read is an error for that request. Never compute with stale or partial weights, and never leave the GPU waiting on the doorbell.
- Do not change `--auto-tune`. Do not add PLT2 work.

## Known facts

- SSD of the test machine (Fanxiang S880, `O_DIRECT`, random reads, measured 2026-12-23): 1 MiB × 8 threads = 6.2 GB/s, p99 2.0 ms; 1 thread = 2.3 GB/s; 16 threads add nothing.
- Speed ceiling: `tok/s ≤ 6.2 GB/s ÷ bytes read from SSD per token`. RAM hit rate decides the result.
- `deepseek41_device.rs` already reads experts from disk, one at a time, through the page cache. It is not the base for this work, but can adopt the new reader later.
- Test model: Qwen4-35B-A3B Q8_0 (60 GB, complete on disk) with artificial limits. The local DeepSeek V4.1 copy is only shard 5 of 5 (the Engram table); shards 1-4 are another 122 GB.

## Review Focus

1. RAM limit too small for one decode step's experts: refused at load with the minimum value, not a deadlock (Tasks 3, 6).
2. Expert evicted from RAM while the CPU or a VRAM upload still reads it: impossible, slots in use are pinned (Task 3).
3. Read error mid-generation (file truncated, disk unplugged): the request fails, the server keeps running (Task 4).
4. Two-shard GGUF and tensors not aligned to 4 KiB: correct bytes (Task 2).
5. Auto-fit shrinking the context to 256 before offload is considered (known Qwen4 bug): context stays as requested (Task 6).

---

### Task 1: Measure before building (go/no-go)

**Files:** Modify `src/cuda/wave4_device/qwen4exp.rs` (trace output). Create `benchmarks/moe-ssd/simulate.py`, `benchmarks/moe-ssd/README.md`.

**Interfaces — Produces:** env `PALITO_EXPERT_TRACE=<file>`: one JSON line per evaluated batch, `{"pos": u32, "layers": [[expert ids]]}`. `simulate.py --trace F --vram-gib V --ram-gib R` prints VRAM, RAM and SSD hit rates, MB read per token and the tok/s ceiling.

- [ ] **Step 1:** Add the trace. Test `trace_lists_routed_experts`: every line has one list per MoE layer, IDs < `n_expert`.
- [ ] **Step 2:** Record 5 traces of 1,000 tokens (code, Portuguese chat, long document, tool calls, mixed), Q8_0.
- [ ] **Step 3:** Write the simulator: LRU and a decayed-frequency policy (decay 0.95, as in `expert_cache.rs`) with the VRAM tier on top. Self-test: a 4-access trace with capacity 1 gives a hand-computed hit rate.
- [ ] **Step 4:** Report VRAM 16 GiB × RAM 8, 16, 24, 32 GiB, plus today's measured all-in-RAM speed.
- [ ] **Step 5: Decide.** Go if the ceiling is at least 10 tok/s with half of the experts in RAM. Otherwise stop and report to the owner. Pick the better policy for Task 3. Commit `bench(moe-ssd): routing traces and tier simulation`.

### Task 2: Parallel direct reader

**Files:** Create `src/expert_io.rs`; modify `src/lib.rs`. Tests inline.

**Interfaces — Produces:**
- `pub struct ReadSpan { pub file: usize, pub offset: u64, pub len: usize }`
- `pub struct ExpertReader`; `pub fn open(paths: &[PathBuf], threads: usize) -> Result<Self>` (default 8 threads)
- `pub fn read_many(&self, jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()>`: returns when all reads finish; the first error wins.

- [ ] **Step 1: Failing tests:** `reads_unaligned_spans` (offsets 1, 4095, 4097 and a span touching end of file equal `std::fs::read`); `reads_across_two_files`; `short_file_is_an_error`; `falls_back_without_o_direct` (tmpfs may refuse the flag: buffered read, same bytes).
- [ ] **Step 2:** Run `cargo test --lib expert_io`. Expected: compile failure.
- [ ] **Step 3: Implement.** Persistent threads, each with a 4 KiB-aligned bounce buffer; read the enclosing aligned range in 1 MiB pieces, then copy. Retry `EINTR` and continue after partial reads.
- [ ] **Step 4:** Run the tests. Expected: PASS. Add an ignored bench test; on the test machine it must reach at least 5 GB/s on 1 MiB spans. Commit `feat(offload): add parallel direct expert reader`.

### Task 3: RAM expert cache

**Files:** Create `src/expert_ram.rs`; modify `src/lib.rs`. Tests inline, with a fake loader (no GPU, no disk).

**Interfaces**
- Produces: `pub struct ExpertKey { pub layer: u16, pub expert: u16 }`; `pub struct RamTier<S: SlotStore>`; `pub fn new(store: S, slots: usize, min_slots: usize) -> Result<Self>`; `pub fn acquire(&self, keys: &[ExpertKey]) -> Result<Lease>`; `pub fn contains(&self, key: ExpertKey) -> bool`; `Lease::ptr(&self, key: ExpertKey) -> *const u8` (dropping the lease unpins); `pub fn stats(&self) -> RamTierStats { hits, misses, bytes_read, evictions }`.
- `trait SlotStore { fn slot_ptr(&self, slot: usize) -> *mut u8; fn load(&self, jobs: &[(ExpertKey, usize)]) -> Result<()>; }`

One slot holds all tensors of one expert (gate, up, down) back to back, sized for the largest layer.

- [ ] **Step 1: Failing tests:** `miss_then_hit`; `duplicate_keys_load_once`; `leased_slots_are_never_evicted` (capacity 2, one leased: two more misses reuse only the other slot); `too_small_is_refused` (`slots < min_slots` gives `Err` naming `min_slots`); `failed_load_leaves_no_entry` (after an error the key is absent and the next acquire retries); `two_threads_same_key_load_once`.
- [ ] **Step 2:** Run `cargo test --lib expert_ram`. Expected: compile failure.
- [ ] **Step 3: Implement** with the policy chosen in Task 1. Hold the lock for bookkeeping only, not during reads; a key being loaded is marked so that others wait for it.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat(offload): add bounded RAM expert cache`.

### Task 4: Run the experts through the tier

**Correction (2026-12-23):** the first version of this task computed cold experts on the CPU through the doorbell. That path has no Q8_0 kernel (`dot_row_multi` returns zeros for kind 8) and only scalar code for IQ1_S, so neither the target file nor the test file could use it. Cold experts now stay on the GPU: a host thread makes them resident in pinned RAM, and the existing pointer kernels read them over PCIe, exactly as today's all-in-RAM offload does. This works for every quant and keeps the arithmetic identical.

**Files:** Create `src/cuda/wave4_device/expert_tier.rs`. Modify `src/cuda/wave4_device/expert_cache.rs`, `src/cuda/wave4_device/qwen4exp.rs`, `src/cuda/wave4.cu`. Test: `tests/cuda.rs`.

**Interfaces**
- Consumes: `RamTier`, `Lease`, `SlotStore`, `ExpertReader`.
- Produces: `PinnedSlots: SlotStore` (device-mapped pinned slots filled by `ExpertReader`); `enum HostStore { Full(MappedHostBuffer<u8>), Tiered { .. } }` inside `OffloadTensor`; `ExpertTier`, which owns the RAM tier and its server thread; an internal option for the RAM limit in bytes (Task 6 adds the flag); `ExpertTier::stats()`.

**How a layer runs in `Tiered` mode**
1. A ring kernel lists the unique selected experts that have no VRAM slot, writes the list to a mapped header and rings.
2. The server thread drops the previous layer's lease (its kernels have finished: same stream, in order), acquires the new experts, writes the mapped device address of each expert tensor to a mapped table, and acknowledges.
3. A wait kernel spins on the acknowledgement and builds the layer's pointer table in device memory: VRAM slot or RAM slot.
4. The existing `*_ptrs` kernels run unchanged on that table.

- [ ] **Step 1: Failing tests** (GPU, Qwen4 IQ1_S; RAM limit injected through the internal option)
  - `ssd_tier_is_exact`: 256 greedy tokens equal the all-in-RAM offload run at 25% and 50% of expert bytes, with and without MTP drafting.
  - `ssd_prefill_is_exact`: logits after a 2,000-token prompt equal the all-in-RAM offload run, bit for bit.
  - `read_error_fails_request_only`: a loader that fails on the 100th read makes that request return `Err`; the next one succeeds.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3: Implement**, with these rules:
  - at least `2 * n_expert` RAM slots, so any chunk of one layer plus a promotion always fits; fewer is refused at load with the minimum in bytes;
  - experts are never read whole into RAM at load; initial VRAM slots are filled from disk;
  - VRAM promotion takes only experts already in RAM and holds their lease until the upload event completes;
  - on a read error the server still acknowledges, with pointers to a valid buffer, records the error, and the step returns it; no kernel may spin forever or read an invalid address, including at shutdown;
  - with the tier off, code paths, kernels and memory are those of the base commit.
- [ ] **Step 4:** Run them, plus the existing Qwen4 tests. Expected: PASS. Commit `feat(qwen4): run with experts on SSD`.

### Task 5: Measure and speed up

**Files:** Modify the Task 4 files; `benchmarks/moe-ssd/README.md`.

- [ ] **Step 1:** Q8_0 file, VRAM 16 GiB, RAM for 100%, 50% and 25% of expert bytes: decode, prefill at 2,000 tokens, RAM hit rate, MB read per token, and time split into SSD wait, PCIe and compute.
- [ ] **Step 2:** Compare with the Task 1 ceiling and with the base commit all in RAM. With every expert in RAM, decode loses at most 1%.
- [ ] **Step 3:** Fix the largest cost found, one change at a time, each measured. Stop when the next change gains less than 5%.
- [ ] **Step 4:** Rerun the Task 4 tests. Expected: PASS. Commit `perf(qwen4): <what changed>` with the numbers in the README.

### Task 6: `--ram-limit`, planning and messages

**Files:** Modify `src/runtime_args.rs`, `src/server/mod.rs`, `src/engine/open.rs`, `src/cuda/wave4_device/qwen4exp.rs:1636-1700`, `README.md`. Test: `tests/cli.rs`, `tests/cuda.rs`.

**Interfaces — Produces:** `--ram-limit <SIZE>` on `run`, `chat` and `serve`. Default: `available_host_ram_bytes(4 GiB)`. The tier turns on only when expert bytes exceed the limit.

- [ ] **Step 1: Failing tests:** `ram_limit_parses` (`24GiB`); `ram_limit_too_small_names_minimum`; `ram_limit_unused_when_it_fits` (load report says no SSD tier); `context_is_not_shrunk_before_offload` (requesting 8,192 tokens under `--memory-limit 16GiB` keeps 8,192).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3: Implement.** Print one line at load: experts in VRAM, RAM and SSD, in GiB. Add RAM hit rate and MB read per token to the existing cache statistics line.
- [ ] **Step 4:** Run them. Expected: PASS. Commit `feat(cli): add --ram-limit`.

### Task 7: Compare and decide the next plan

**Files:** Modify `benchmarks/moe-ssd/README.md`; add raw data under `benchmarks/moe-ssd/data/`.

- [ ] **Step 1:** Same machine, same Q8_0 file, VRAM 16 GiB, RAM 16, 24 and 32 GiB: Palito, llama.cpp (`-cmoe`, MoE cache on, direct I/O on) and tandem.cpp. Limit the others with `systemd-run --user --scope -p MemoryMax=…`; confirm from `/proc` that each stayed within its limit, since pinned memory may not be charged to the group.
- [ ] **Step 2:** Five prompts, 512 tokens, three runs, page cache dropped between engines (needs the owner's `sudo`). Report first token, decode, peak RAM and GB read.
- [ ] **Step 3: Pass** if output is exact and decode is at least 90% of the faster competitor at two of the three RAM limits. Otherwise profile and report before going on.
- [ ] **Step 4:** Commit the data and table: `bench(moe-ssd): compare with llama.cpp and tandem.cpp`.

## After this plan

Planned separately once Task 7 has numbers, in this order: (1) offload for Qwen3 MoE and `qwen35moe` with the same tier; (2) batching in Qwen4 with offload, target 4 requests ≥ 1.5× one; (3) moving DeepSeek V4.1 to the new reader, which needs the 122 GB download.
