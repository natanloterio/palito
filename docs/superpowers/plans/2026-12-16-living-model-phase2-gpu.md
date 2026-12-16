# Living Model Phase 2 (CUDA GPU 1-Bit Overlays & Decoupled Policy) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable usage-driven 1-bit auto-tuning, zero-peak VRAM overlay loading, live GPU telemetry, and surgical Vault auto-healing natively on `--backend cuda`, alongside decoupled `--moe-percentile` / `--dense-percentile` policies.

**Architecture:** `TunePolicy` decouples dense and MoE target percentiles so sparse MoE models can aggressively quantize cold experts without degrading serial dense attention. A new self-contained `src/cuda/autotune.rs` + `src/cuda/autotune.cu` module compiles warp-parallel `Bit1` CUDA kernels (1 byte of 8 sign bits per lane across a 32-lane warp = 256 columns with zero shared memory or warp divergence) and device-side telemetry accumulators, integrating cleanly into `CudaBackend` (`slots == 1`, `decode_graph = false`) while keeping untuned CUDA paths 100% untouched.

**Tech Stack:** Rust 2024, `cudarc` 0.18 (NVRTC runtime PTX compilation + `CudaSlice`), `half` (`f16`), `PLTTEL01` & `PLTOVL01` sidecars.

**Spec:** `docs/superpowers/specs/2026-12-16-living-model-phase2-gpu-design.md`

## Global Constraints

- Runs with `CudaOptions::auto_tune == None` must execute the exact existing `CudaBackend` code paths, `CudaGraph` capture, `EAGLE-3`, and VRAM reservations without change.
- Base `.gguf` Vault remains strictly read-only; `PLTTEL01` and `PLTOVL01` sidecars remain 100% interoperable between `--backend cpu` and `--backend cuda`.
- Must compile cleanly under `--no-default-features`, default features, and `--features cuda` with zero new `Cargo.toml` dependencies.
- When `CudaOptions::auto_tune.is_some()`: require `slots == 1` and non-`.palito` GGUF input, and force `decode_graph = false` and `eagle3 = None` so dynamic VRAM buffer swaps never invalidate captured graphs.
- GPU tests in `tests/autotune_cuda.rs` must pass `memory_limit_bytes` / compact synthetic fixtures (`< 128 MiB` VRAM) so they run reliably even when another process holds most of the GPU's VRAM.

## Review Focus

1. **Decoupled policy with `dense_bottom_percentile = Some(0)` and `moe_bottom_percentile = Some(75)`:** `tune_model`, `CpuBackend`, and `CudaBackend` skip all dense projections (`0` `DenseBlocks` entries) while quantizing `75%` of cold MoE experts, and `Some(> 90)` is rejected with `Error::Invalid` (Task 1).
2. **Warp-lane bit ordering & batch `count > 1` in `bit1_matmul_add_f32`:** Lane `l` (`0..32`) unpacks bits `0..8` of `signs[r * (cols / 8) + b * 32 + l]` matching `Bit1Matrix::quantize` (`bit == 1 -> +1.0`, `bit == 0 -> -1.0`), matching CPU `Bit1Matrix::multiply_add` within `< 1e-4` across both `count = 1` (decode) and `count > 1` (prefill) (Task 2).
3. **VRAM actually drops when `.autotune.overlay` is loaded or idle-tuned on `CudaBackend`:** Old full-width `DeviceTensor` `CudaSlice<u8>` buffers are dropped (not kept alongside cold `CudaBit1Matrix`), so `backend.memory_usage().unwrap().weights_allocated_bytes` strictly decreases after tuning and returns to baseline on reset (Task 3).
4. **Cross-backend sidecar interoperability:** An `.autotune.overlay` produced by `palito tune` (or `--backend cpu --auto-tune`) loads directly on `--backend cuda --auto-tune` and vice versa (Task 3, Task 4).
5. **Missing/unreadable Vault during CUDA auto-heal or failed sidecar write on `on_request_complete`:** Neither crashes an active CUDA generation turn; cold `CudaBit1Matrix` weights continue serving finite logits (Task 3).

---

### Task 1: Decoupled `--moe-percentile` / `--dense-percentile` Policy

**Files:**
- Modify: `src/autotune/tuner.rs`
- Modify: `src/cpu.rs`
- Modify: `src/tune_cmd.rs`
- Modify: `tests/cli.rs`
- Test: `src/autotune/tuner.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Produces:
  - Fields on `TunePolicy`: `pub dense_bottom_percentile: Option<u8>`, `pub moe_bottom_percentile: Option<u8>` (`Default`: both `None`).
  - Methods on `TunePolicy`: `pub fn effective_dense_percentile(&self) -> u8`, `pub fn effective_moe_percentile(&self) -> u8`, `pub fn validate(&self) -> Result<()>` (allows `0..=90` on explicit overrides as long as at least one effective percentile is in `1..=90`; when both overrides are `None`, requires `1..=90` on `bottom_percentile`).
  - `CpuBackend::tune_now_split(&mut self, dense_percentile: u8, moe_percentile: u8) -> Result<usize>` (`tune_now(p)` delegates to `tune_now_split(p, p)`).
  - CLI flags on `palito tune`: `--dense-percentile <0..=90>` and `--moe-percentile <0..=90>`.

- [ ] **Step 1: Write failing unit & CLI tests for decoupled MoE/dense percentiles (`dense = 0, moe = 50` and invalid `> 90`)**
- [ ] **Step 2: Run tests to verify RED**
- [ ] **Step 3: Implement `TunePolicy` overrides in `tuner.rs`, `cpu.rs`, and `tune_cmd.rs`**
- [ ] **Step 4: Verify GREEN (`cargo test --lib autotune::tuner && cargo test --test autotune_cpu && cargo test --test cli`)**
- [ ] **Step 5: Commit**

---

### Task 2: CUDA `Bit1` Kernels & Device Telemetry Module (`src/cuda/autotune.cu`, `src/cuda/autotune.rs`)

**Files:**
- Create: `src/cuda/autotune.cu`
- Create: `src/cuda/autotune.rs`
- Modify: `src/cuda.rs` (declare `pub mod autotune;`)
- Test: `src/cuda/autotune.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `Bit1Matrix`, `BIT1_BLOCK_COLS` (`256`), `InputDomain`, `LayerTelemetrySpec`, `TelemetryStore`.
- Produces:
  - `pub struct CudaAutoTuneKernels` compiled via NVRTC (`autotune_accum_energy_f32`, `autotune_accum_moe_hits_u32`, `bit1_gather_blocks_f32`, `bit1_matmul_add_f32`).
  - `pub struct CudaBit1Matrix` (`upload(host: &Bit1Matrix, stream: &Arc<CudaStream>) -> Result<Self>`, `cols(&self) -> usize`, `rows(&self) -> usize`, `allocated_bytes(&self) -> u64`, `matmul(&self, kernels: &CudaAutoTuneKernels, stream: &Arc<CudaStream>, x: &CudaSlice<f32>, count: usize, y: &mut CudaSlice<f32>, accumulate: bool) -> Result<()>`).
  - `pub struct CudaTelemetryBuffers` (`new(specs: &[LayerTelemetrySpec], stream: &Arc<CudaStream>) -> Result<Self>`, `record_domain(&mut self, ...)`, `record_moe_hits(&mut self, ...)`, `sync_into_store(&mut self, stream: &Arc<CudaStream>, store: &mut TelemetryStore, tokens: usize) -> Result<bool>`).

- [ ] **Step 1: Write failing CUDA kernel parity tests in `src/cuda/autotune.rs` (`cuda_bit1_matmul_matches_cpu_single_and_batched`, `cuda_gather_and_telemetry_accum_exact`)**
- [ ] **Step 2: Run `cargo test --features cuda --lib cuda::autotune::tests` to verify RED**
- [ ] **Step 3: Implement `src/cuda/autotune.cu` and `src/cuda/autotune.rs`**
- [ ] **Step 4: Run `cargo test --features cuda --lib cuda::autotune::tests` to verify GREEN on the RTX 5090**
- [ ] **Step 5: Commit**

---

### Task 3: `CudaBackend` Living Model Integration (`Adaptive` GPU Projections, Idle Tune & Auto-Heal)

**Files:**
- Modify: `src/cuda/autotune.rs` (add `CudaAdaptiveDense`, `CudaAdaptiveMoe`, `CudaLayerAutoTune`)
- Modify: `src/cuda.rs` (add `pub auto_tune: Option<crate::autotune::AutoTuneConfig>` to `CudaOptions`, zero-peak VRAM overlay upload in `open`, hybrid dispatch + device telemetry in `step_from_x` and `batched_prefill` when `self.autotune.is_some()`, `on_request_complete`, `tune_now`, `tune_now_split`, `reset_to_vault_in_place`, `autotune_stats`, and `Drop` telemetry flush)
- Create: `tests/autotune_cuda.rs`

**Interfaces:**
- Produces:
  - `CudaOptions::auto_tune: Option<crate::autotune::AutoTuneConfig>`
  - `CudaBackend::autotune_stats(&self) -> Option<AutoTuneLiveStats>`
  - `CudaBackend::tune_now(&mut self, bottom_percentile: u8) -> Result<usize>`
  - `CudaBackend::tune_now_split(&mut self, dense_percentile: u8, moe_percentile: u8) -> Result<usize>`
  - `CudaBackend::reset_to_vault_in_place(&mut self) -> Result<usize>`

- [ ] **Step 1: Write failing GPU integration tests in `tests/autotune_cuda.rs` (dense 512 + MoE 256 idle tune VRAM drop, startup overlay load VRAM drop + CPU-overlay interop, domain-shift auto-heal, missing-Vault resilience, and exact Vault reset)**
- [ ] **Step 2: Run `cargo test --features cuda --test autotune_cuda` to verify RED**
- [ ] **Step 3: Wire `CudaAutoTuneState` into `CudaBackend` (`src/cuda.rs` & `src/cuda/autotune.rs`)**
- [ ] **Step 4: Run `cargo test --features cuda --test autotune_cuda` to verify GREEN on the RTX 5090**
- [ ] **Step 5: Commit**

---

### Task 4: CLI, `Engine` & `autotune-memory-trace --backend cuda` Wiring

**Files:**
- Modify: `src/runtime_args.rs`
- Modify: `src/chat_repl.rs`
- Modify: `src/server/mod.rs`
- Modify: `src/engine/open.rs`
- Modify: `examples/autotune_memory_trace.rs`
- Modify: `tests/cli.rs`

**Interfaces:**
- Produces:
  - `--auto-tune` enabled on `--backend cuda` across `run`, `chat`, `serve` (`--parallel 1`), `generate`, `bench`, and `logits` (still rejecting `--parallel > 1`, `.palito`, and `vulkan`/`metal`/`reference`).
  - `--backend <cpu|cuda>`, `--dense-percentile`, and `--moe-percentile` flags on `examples/autotune_memory_trace.rs`.

- [ ] **Step 1: Update/add CLI tests in `tests/cli.rs` (verifying `--backend cuda --auto-tune` works on synthetic GGUF while `--parallel 2 --auto-tune` and `vulkan`/`reference` reject cleanly)**
- [ ] **Step 2: Run `cargo test --features cuda --test cli` to verify RED**
- [ ] **Step 3: Wire `CudaOptions::auto_tune` through `runtime_args.rs`, `chat_repl.rs`, `server/mod.rs`, `engine/open.rs`, and add `--backend cuda` + `--moe-percentile`/`--dense-percentile` to `examples/autotune_memory_trace.rs`**
- [ ] **Step 4: Verify GREEN across `--features cuda`, default features, and `--no-default-features`**
- [ ] **Step 5: Commit**
