# Auto-Tune Memory Lifecycle Trace & Chart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add progressive in-place 1-bit tuning + live stats on `CpuBackend` and build `examples/autotune_memory_trace.rs` to measure and plot live model weight RAM and OS `VmRSS` across warmup, progressive `25% -> 50%` tuning, domain-shift auto-healing, and Vault reset.

**Architecture:** `AdaptiveDense` and `AdaptiveMoe` gain incremental cold-set expansion (`demote_additional_blocks` / `demote_additional_experts`) so an already-tuned `CpuBackend` can step from `25%` to `50%` cold in-place and release freed glibc arenas via `malloc_trim(0)` on `linux-gnu`, plus `reset_to_vault_in_place()` and `autotune_stats()`. `examples/autotune_memory_trace.rs` drives a 5-phase workload on a real or `--synthetic` GGUF model and renders both `results/autotune_memory_timeline.svg` and `results/autotune_memory_timeline.json` plus a terminal ASCII plot.

**Tech Stack:** Rust 2024, `palito::cpu::CpuBackend`, Linux `/proc/self/status` (`VmRSS`) + `malloc_trim(0)` FFI on `cfg(all(target_os = "linux", target_env = "gnu"))`, `serde_json`, self-contained SVG.

**Spec:** `docs/superpowers/specs/2026-12-15-autotune-memory-trace-design.md`

## Global Constraints

- Zero new dependencies in `Cargo.toml`; must compile under both default features and `--no-default-features`.
- Base `.gguf` Vault remains strictly read-only.
- Runs with `CpuOptions::auto_tune == None` remain completely unchanged.
- `results/` outputs are runtime artifacts (do not commit generated `.svg`/`.json` under `results/`).

## Review Focus

1. **Incremental `tune_now(50)` called when `25%` of blocks/experts are already `Cold`:** Existing cold `Bit1Matrix` blocks are preserved while newly cold blocks are extracted from `hot`, quantized to `Bit1Matrix`, concatenated in ascending block order, and dropped from `hot` without double-quantizing or losing columns (Task 1).
2. **`tune_now` called with a lower or equal percentile (e.g. `tune_now(25)` after `tune_now(50)`):** Does not corrupt state; any target blocks already cold stay cold and no blocks are lost (Task 1).
3. **Non-Linux platforms running `autotune-memory-trace`:** `read_vm_rss_bytes()` returns `None` cleanly on non-Linux targets (plotting Weight RAM MiB without panicking on missing `/proc/self/status`), and `trim_heap()` is a safe no-op outside `linux-gnu` (Task 1, Task 2).
4. **XML/SVG escaping and zero-span Y-axis in SVG chart renderer:** Model filenames or phase labels containing `&`/`<`/`>` are escaped in SVG text nodes, and flat memory series (`ymin == ymax`) do not divide by zero (Task 2).
5. **Cleanup of temporary sidecars during real-model trace:** Running `autotune-memory-trace` against a real `.gguf` model uses an isolated temporary `PALITO_AUTOTUNE_DIR` (unless `--keep-sidecars` is passed) so benchmarking never leaves stray `.autotune.*` files beside the user's `models/` files (Task 2).

---

### Task 1: Progressive In-Place Tuning, Live Stats & Heap Trim on `CpuBackend`

**Files:**
- Modify: `src/autotune/mod.rs`
- Modify: `src/autotune/bit1.rs`
- Modify: `src/autotune/adaptive.rs`
- Modify: `src/cpu.rs`
- Modify: `tests/autotune_cpu.rs`

**Interfaces:**
- Produces:
  - `#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)] pub struct AutoTuneLiveStats { pub total_tokens: u64, pub cold_dense_blocks: usize, pub total_dense_blocks: usize, pub cold_moe_experts: usize, pub total_moe_experts: usize }` in `src/autotune/mod.rs`
  - `Bit1Matrix::merge_sorted_blocks(existing_blocks: &[u16], existing: &Self, added_blocks: &[u16], added: &Self) -> Result<(Vec<u16>, Self)>` in `src/autotune/bit1.rs`
  - `CpuBackend::autotune_stats(&self) -> Option<AutoTuneLiveStats>`
  - `CpuBackend::tune_now(&mut self, bottom_percentile: u8) -> Result<usize>` (validates `1..=90`, expands cold dense 256-col blocks and cold MoE experts up to `select_cold_indices(..., bottom_percentile)`, saves `.autotune.overlay` best-effort, calls `trim_unused_heap()`, refreshes `weights_allocated_bytes`, and returns count of newly demoted blocks + experts)
  - `CpuBackend::reset_to_vault_in_place(&mut self) -> Result<usize>` (surgically heals every remaining cold dense block and cold MoE expert from `VaultReader`, removes `.autotune.overlay` best-effort, refreshes `weights_allocated_bytes`, and returns count of healed items)

- [ ] **Step 1: Write the failing test `progressive_tune_25_to_50_and_in_place_vault_reset_staircase` in `tests/autotune_cpu.rs`**

Create a 1-layer `width = 1024, hidden = 1024` (`4 x 256`-col blocks!) dense fixture in `tests/autotune_cpu.rs` where token `1` activates block `0` strongly, block `1` moderately, block `2` weakly, and block `3` near-zero. Verify:
- Untuned `b0 = backend.memory_usage().unwrap().weights_allocated_bytes` and `autotune_stats().unwrap().cold_dense_blocks == 0`.
- After `tune_now(25)`: `cold_dense_blocks > 0`, `b25 < b0`.
- After `tune_now(50)`: `cold_dense_blocks` doubles, `b50 < b25`.
- Calling `tune_now(25)` after `tune_now(50)` returns `Ok(0)` and keeps `b50` intact.
- After `reset_to_vault_in_place()`: `cold_dense_blocks == 0`, `weights_allocated_bytes == b0`, and logits match exact baseline `vault_logits`!

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test autotune_cpu progressive_tune_25_to_50`
Expected: FAIL (`tune_now`, `reset_to_vault_in_place`, and `autotune_stats` do not exist).

- [ ] **Step 3: Implement `Bit1Matrix::merge_sorted_blocks`, `AdaptiveDense`/`AdaptiveMoe` progressive demotion + `heal_all`, `trim_unused_heap()`, and `CpuBackend` methods**

On `#[cfg(all(target_os = "linux", target_env = "gnu"))]`, call `unsafe { malloc_trim(0); }` inside `trim_unused_heap()` after dropping/shrinking weight buffers in `apply_overlay`, `run_idle_tune`, and `tune_now`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib autotune && cargo test --test autotune_cpu && cargo check --no-default-features --lib --tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/autotune/mod.rs src/autotune/bit1.rs src/autotune/adaptive.rs src/cpu.rs tests/autotune_cpu.rs
git commit -m "feat(autotune): add progressive tune_now, in-place Vault reset, and live stats"
```

---

### Task 2: `autotune-memory-trace` 5-Phase Lifecycle Runner & SVG/JSON/ASCII Chart Generator

**Files:**
- Create: `examples/autotune_memory_trace.rs`
- Modify: `Cargo.toml` (add `[[example]] name = "autotune-memory-trace" path = "examples/autotune_memory_trace.rs"`)

**Interfaces:**
- Consumes: `CpuBackend`, `CpuOptions`, `AutoTuneConfig`, `TunePolicy`, `AutoTuneLiveStats`, `Executor`, `GenerationMode`, `reset_model`.
- Produces:
  - CLI flags on `autotune-memory-trace`: `--model <PATH>`, `--synthetic`, `--output-dir <DIR>` (default `"results"`), `--tokens <N>` (default `16`), `--threads <N>` (default `8`), `--keep-sidecars`.
  - `render_memory_timeline_svg(samples: &[TraceSample], title: &str) -> String` (pure function covered by unit tests inside `examples/autotune_memory_trace.rs`: `cargo test --example autotune-memory-trace`).
  - Outputs `<output-dir>/autotune_memory_timeline.svg`, `<output-dir>/autotune_memory_timeline.json`, and stdout ASCII timeline + phase table.

- [ ] **Step 1: Write unit tests in `examples/autotune_memory_trace.rs` for `render_memory_timeline_svg` (escaping `<`/`&`, flat series safety, dual-series paths) and `--synthetic` 5-phase end-to-end trace**

- [ ] **Step 2: Run `cargo test --example autotune-memory-trace` to verify RED/GREEN cycle**

- [ ] **Step 3: Implement `examples/autotune_memory_trace.rs` with isolated temp `SidecarPaths` / `PALITO_AUTOTUNE_DIR`, `/proc/self/status` `VmRSS` reader, 5-phase Domain-A -> 25% -> 50% -> Steady -> Domain-B Auto-Heal -> Reset driver, SVG renderer, JSON writer, and ASCII chart**

- [ ] **Step 4: Verify `cargo test --example autotune-memory-trace` and `cargo run --example autotune-memory-trace -- --synthetic --output-dir /tmp/opencode/trace-check`**

Expected: PASS, generating valid `.svg` and `.json` with `weights_mib` stepping down `100% -> 25% tuned -> 50% tuned`, stepping up on Domain-B auto-heal, and returning to `100%` on Reset.

- [ ] **Step 5: Commit**

```bash
git add -- Cargo.toml examples/autotune_memory_trace.rs
git commit -m "feat(examples): add autotune-memory-trace lifecycle benchmark and SVG chart generator"
```
