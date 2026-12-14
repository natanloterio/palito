# Dense Layer-by-Layer Offloading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable Palito's CUDA backend to run dense GGUF models larger than VRAM (and larger than VRAM + RAM) by keeping `0..gpu_layers` resident in VRAM and streaming `gpu_layers..total` from pinned host RAM or SSD through 2 ping-pong VRAM staging buffers on a dedicated `dma_stream`.

**Architecture:** A new focused module `src/cuda/layer_offload.rs` owns tier planning (`plan_layer_tiers`), contiguous per-layer weight slab packing (`OffloadedLayerSlab`), pinned/pageable/SSD backing (`OffloadedLayerStore`), and the double-buffered ping-pong staging runtime (`LayerStreamRuntime` with `dma_stream` + `CudaEvent`s). `src/cuda.rs` wires `LayerStreamRuntime` into `CudaBackend` with a zero-overhead fast path (`offload: None`) whenever all layers fit in VRAM, and `src/main.rs` / `src/engine.rs` expose optional `--gpu-layers` / `PALITO_GPU_LAYERS` overrides.

**Tech Stack:** Rust, `cudarc` (CUDA Driver API: `cuMemHostAlloc`, `cuMemcpyHtoDAsync_v2`, `CudaStream`, `CudaEvent`), `src/gguf.rs` (`Storage::DeferredPacked`).

**Spec:** `docs/superpowers/specs/2026-12-14-dense-layer-offload-design.md`

## Global Constraints

- Zero overhead when all layers fit in VRAM (`gpu_layers == total_layers` → `offload: None`).
- Preserve existing 2 GiB VRAM headroom in `admit()` and `--fit-context` behavior.
- Work directly on single-file and multi-shard split GGUFs (no format conversion).
- Do not duplicate CUDA kernels for offloaded vs. resident layers; offloaded layers bind device pointers into `staging[slot]` before launching existing kernels.
- Maintain logit parity (`max_abs_diff < 1e-4`) between full-VRAM and offloaded execution.

## Review Focus

- `gpu_layers == 0` (every layer offloaded) — prefetch for layer 0 must still fire before layer 0 runs, with no underflow on `gpu_layers - 1`.
- `gpu_layers == total_layers - 1` (exactly one offloaded layer) — no out-of-bounds prefetch for `l + 1 == total_layers`, and staging slot 1 is never waited on uninitialized.
- Pinned memory allocation failure (`cuMemHostAlloc` hitting `ulimit -l` / `mlock` cap) — must fall back cleanly to pageable host RAM (or SSD tier) instead of aborting model load.
- Multi-token prefill + multi-slot decode calling the same layer loop repeatedly — `compute_done[slot]` events must synchronize across consecutive forward passes so a new pass's prefetch of layer `gpu_layers` never overwrites `staging[0]` while the previous pass is still reading it.
- Explicit `--gpu-layers N` where `N > total_layers` or `N` exceeds VRAM — clamp `N` to `total_layers`, and return a clear budget error if forced `N` cannot fit in VRAM even with minimum context.

---

### Task 1: Tier Planning & Contiguous Layer Slab Layout (`src/cuda/layer_offload.rs`)

**Files:**
- Create: `src/cuda/layer_offload.rs`
- Modify: `src/cuda.rs` (declare `pub mod layer_offload;`)

**Interfaces:**
- Consumes: `crate::{Error, Result}`, `crate::gguf::Storage`
- Produces:
  - `pub struct LayerTierPlan { pub gpu_layers: usize, pub ram_layers: usize, pub ssd_layers: usize, pub staging_slot_bytes: u64 }`
  - `pub fn plan_layer_tiers(layer_bytes: &[u64], vram_available: u64, ram_available: u64, forced_gpu_layers: Option<usize>) -> Result<LayerTierPlan>`
  - `pub struct MatrixSpan { pub offset: usize, pub len: usize, pub kind: u32 }`
  - `pub struct LayerSlabLayout { pub spans: Vec<MatrixSpan>, pub total_bytes: usize }`
  - `pub fn build_layer_slab_layout(matrices: &[(usize, u32)], align: usize) -> LayerSlabLayout`
  - `pub fn available_host_ram_bytes(safety_margin_bytes: u64) -> u64`

- [ ] **Step 1: Write failing unit tests in `src/cuda/layer_offload.rs`**

Add unit tests covering:
- `all_layers_fit_in_vram_returns_zero_staging` (`gpu_layers == total`, `ram_layers == 0`, `ssd_layers == 0`, `staging_slot_bytes == 0`)
- `partial_vram_splits_across_vram_ram_and_ssd` (reserves `2 * max_layer_bytes` for staging before counting `gpu_layers`, spills excess past `ram_available` to `ssd_layers`)
- `forced_gpu_layers_clamps_above_total_and_errors_when_over_vram`
- `zero_gpu_layers_and_single_offloaded_layer_plans`
- `slab_layout_aligns_each_matrix_to_256_bytes`

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib cuda::layer_offload`
Expected: FAIL (module/functions not defined)

- [ ] **Step 3: Implement `plan_layer_tiers`, `build_layer_slab_layout`, and `available_host_ram_bytes` in `src/cuda/layer_offload.rs` and declare `pub mod layer_offload;` in `src/cuda.rs`**

`available_host_ram_bytes` reads `MemAvailable` from `/proc/meminfo` on Linux (falling back to 0 on other platforms / parse failure) and subtracts `safety_margin_bytes` with `saturating_sub`. `build_layer_slab_layout` aligns each matrix offset to `align` (256 bytes for CUDA coalescing).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib cuda::layer_offload`
Expected: PASS (all 5 unit tests green)

- [ ] **Step 5: Commit**

```bash
git add src/cuda/layer_offload.rs src/cuda.rs
git commit -m "feat(cuda): add 3-tier layer offload planner and slab layout"
```

---

### Task 2: Host Slab Store (Pinned RAM + Pageable Fallback + SSD Deferred)

**Files:**
- Modify: `src/cuda/layer_offload.rs`

**Interfaces:**
- Consumes: `LayerSlabLayout`, `MatrixSpan`, `crate::gguf::Storage`
- Produces:
  - `pub enum HostSlabBacking { Pinned { ptr: *mut u8, len: usize }, Pageable(Vec<u8>), Ssd { sources: Vec<SsdMatrixSource>, layout: LayerSlabLayout } }`
  - `pub struct OffloadedLayerSlab { pub layout: LayerSlabLayout, pub backing: HostSlabBacking }`
  - `impl OffloadedLayerSlab { pub fn from_ram_bytes(layout: LayerSlabLayout, bytes: Vec<u8>, try_pinned: bool) -> Self; pub fn from_ssd(layout: LayerSlabLayout, sources: Vec<SsdMatrixSource>) -> Self; pub fn copy_into_host_buf(&self, dst: &mut [u8]) -> Result<()>; }`

- [ ] **Step 1: Write failing unit tests in `src/cuda/layer_offload.rs`**

Test `pageable_slab_roundtrips_aligned_matrices` and `ssd_slab_reads_deferred_slices_into_bounce_buffer` (writing a temp file, constructing `SsdMatrixSource` entries, and asserting `copy_into_host_buf` matches the exact bytes at each aligned `MatrixSpan::offset`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib cuda::layer_offload`
Expected: FAIL (types not defined)

- [ ] **Step 3: Implement `HostSlabBacking` (with `Drop` calling `cuMemFreeHost` for `Pinned` and graceful fallback to `Pageable` if `cuMemHostAlloc` fails) and `OffloadedLayerSlab` in `src/cuda/layer_offload.rs`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib cuda::layer_offload`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cuda/layer_offload.rs
git commit -m "feat(cuda): add pinned/pageable/SSD backing for offloaded layer slabs"
```

---

### Task 3: Double-Buffered PCIe Streaming Runtime (`LayerStreamRuntime`)

**Files:**
- Modify: `src/cuda/layer_offload.rs`

**Interfaces:**
- Consumes: `OffloadedLayerSlab`, `cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream}`
- Produces:
  - `pub struct LayerStreamRuntime`
  - `impl LayerStreamRuntime { pub fn new(ctx: &Arc<CudaContext>, gpu_layers: usize, slabs: Vec<OffloadedLayerSlab>, slot_bytes: usize) -> Result<Self>; pub fn prefetch_layer(&mut self, layer_idx: usize) -> Result<()>; pub fn wait_and_bind_layer(&mut self, layer_idx: usize, compute_stream: &CudaStream) -> Result<(u64, &LayerSlabLayout)>; pub fn mark_layer_done(&mut self, layer_idx: usize, compute_stream: &CudaStream) -> Result<()>; }`

- [ ] **Step 1: Write failing test for slot-index & lifecycle state machine in `src/cuda/layer_offload.rs`**

Test `slot_index_for_zero_gpu_layers_and_single_offloaded_layer` verifying `slot = (layer_idx - gpu_layers) % 2` handles `gpu_layers == 0`, `slabs.len() == 1`, and repeated forward passes cleanly.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib cuda::layer_offload`
Expected: FAIL

- [ ] **Step 3: Implement `LayerStreamRuntime` in `src/cuda/layer_offload.rs`**

Allocates 2 VRAM staging slices (`staging: [CudaSlice<u8>; 2]`), 1 non-blocking `dma_stream`, `dma_done: [CudaEvent; 2]`, `compute_done: [CudaEvent; 2]`, and 2 reusable host bounce buffers (for SSD tier). `prefetch_layer` waits on `compute_done[slot]` (if previously used), copies the slab via `cuMemcpyHtoDAsync_v2` on `dma_stream`, and records `dma_done[slot]`. `wait_and_bind_layer` makes `compute_stream` wait on `dma_done[slot]` and returns `(staging[slot].device_ptr(), &slab.layout)`. `mark_layer_done` records `compute_done[slot]` on `compute_stream`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib cuda::layer_offload`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cuda/layer_offload.rs
git commit -m "feat(cuda): implement double-buffered PCIe LayerStreamRuntime"
```

---

### Task 4: Wire `--gpu-layers` / `PALITO_GPU_LAYERS` and Integrate into `CudaBackend`

**Files:**
- Modify: `src/cuda.rs` (`CudaOptions`, `CudaBackend` load + dense prefill/decode layer loops)
- Modify: `src/engine.rs` / `src/engine/open.rs` (propagate `gpu_layers: Option<usize>`)
- Modify: `src/main.rs` (add `--gpu-layers <N>` CLI flag and `PALITO_GPU_LAYERS` env var)

**Interfaces:**
- Consumes: `LayerTierPlan`, `plan_layer_tiers`, `OffloadedLayerSlab`, `LayerStreamRuntime`
- Produces:
  - `CudaOptions::gpu_layers: Option<usize>`
  - CLI flag `--gpu-layers <N>` on `run`, `chat`, `serve`

- [ ] **Step 1: Write failing CUDA logit-parity test**

Add an integration/unit test (gated by `#[cfg(feature = "cuda")]`) that loads a small dense GGUF with `gpu_layers: None` (full VRAM), `gpu_layers: Some(0)` (all layers offloaded), and `gpu_layers: Some(1)` (partial offload), runs prefill + 2 decode steps, and asserts `max_abs_diff < 1e-4` on logits across all three.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --features cuda dense_layer_offload_logit_parity`
Expected: FAIL (`gpu_layers` field / offload path not wired)

- [ ] **Step 3: Wire `CudaOptions::gpu_layers`, auto-sizing in `CudaBackend` load, and double-buffered layer loop in `src/cuda.rs`, plus `--gpu-layers` in `src/main.rs`**

When `plan.ram_layers + plan.ssd_layers == 0`, set `self.layer_offload = None` (fast path, zero overhead). Otherwise, upload `0..plan.gpu_layers` to VRAM, pack `plan.gpu_layers..total` into `OffloadedLayerSlab`s, construct `LayerStreamRuntime`, and in the dense layer loop prefetch `gpu_layers` while `gpu_layers - 1` executes (or before layer 0 when `gpu_layers == 0`), prefetch `l + 1` before computing `l`, and call `mark_layer_done(l)` after each offloaded layer.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --features cuda --lib`
Expected: PASS (all unit tests + `dense_layer_offload_logit_parity` green)

- [ ] **Step 5: Commit**

```bash
git add src/cuda.rs src/engine.rs src/engine/open.rs src/main.rs
git commit -m "feat(cuda): integrate double-buffered dense layer offloading and --gpu-layers"
```

---

### Task 5: End-to-End Verification & RTX 5090 Benchmark

**Files:**
- Test only (no product code changes unless a bug is found)

- [ ] **Step 1: Build release binary with CUDA**

Run: `cargo build --release --features cuda --bin palito`
Expected: clean release build

- [ ] **Step 2: Verify real-world partial offload on `Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf`**

Run:
```sh
./target/release/palito run --gpu-layers 32 /media/loterio/workspace/models/llm/Huihui-Qwen3.8-27B-abliterated-GGUF/Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf "Explain Rust ownership in two sentences."
./target/release/palito run --gpu-layers 0 /media/loterio/workspace/models/llm/Huihui-Qwen3.8-27B-abliterated-GGUF/Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf "Explain Rust ownership in two sentences."
```
Expected: Both complete on CUDA (no CPU fallback) with coherent output; record VRAM usage and tok/s for comparison.
