# Metal PLT1 Support + FP16 KV & Working-Set Auto-Context Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `PLT1` (`HYB_Q5` + R1 Hadamard) support to the Apple Metal backend, switch Metal KV cache to FP16, and auto-cap default context using `recommended_max_working_set_size()` so a ~3.7 GiB `PLT1` Qwen 8B model runs smoothly out of the box on an 8 GB MacBook.

**Architecture:** Mirror `src/vulkan.rs`'s `Weights::open_deferred` + streaming `PLT1` loader (`open_plt1_streaming`) in `src/metal.rs` using `StorageModeShared` buffers, add matching MSL `HYB_Q5` and R1 Hadamard compute kernels in `src/metal/shaders.metal`, convert Metal KV cache buffers from `float` to `half`, and add a pure working-set context-sizing helper wired into `src/engine/open.rs`.

**Tech Stack:** Rust, `metal` crate, Apple Metal Shading Language (MSL 2.x+, `half`, `simd_sum()`), existing `crate::plt1` & `crate::cpu::plt1::fold_router_rmsnorm_r1`.

**Spec:** `docs/superpowers/specs/2026-12-15-metal-plt1-and-memory-design.md`

## Global Constraints
- Local dev environment is Linux; Metal compilation and runtime tests execute on macOS CI (`macos-latest` in `.github/workflows/cli-bundles.yml` and `release.yml`).
- MSL kernels must compile cleanly with `xcrun -sdk macosx metal -c src/metal/shaders.metal`.
- `width % 256 == 0` required when `r1_signs` is present (same as Vulkan).
- Do not regress existing GGUF Metal tests or greedy-token parity with CPU.

## Review Focus
- `PLT1` model with `r1_signs` whose `width % 256 != 0` must return a clear `Invalid` error (not silently miscompute).
- `PLT1` model with `folded_rmsnorm` must fold `ffn_norm` + `r1` into MoE router weights and set `norm` / `ffn_norm` to `1.0` before upload.
- Explicit `--context N` must override working-set auto-capping (and fail cleanly if `reservation > memory_limit_bytes`).
- When `recommended_max_working_set_size()` is smaller than `weights + workspace + logits + headroom`, auto-context must clamp to a safe minimum (or return a clear budget error) without underflowing `u64`.
- FP16 KV cache must accumulate attention scores and value weighted sums in `float` (never `half`) to preserve greedy-token parity with CPU.

---

### Task 1: Deferred GGUF Streaming Upload on Metal

**Files:**
- Modify: `src/metal.rs`

**Interfaces:**
- Consumes: `Weights::open_deferred(path, config)` and `Storage::DeferredPacked` from `src/gguf.rs` / `src/transformer.rs`.
- Produces: `upload_tensor(device: &MtlDevice, tensor: Tensor) -> Result<DeviceTensor>` supporting `Storage::DeferredPacked` via chunked `pread` directly into `StorageModeShared` Metal buffer memory.

- [ ] **Step 1: Update `upload_tensor` in `src/metal.rs` to handle `Storage::DeferredPacked`**
  Replace the `unreachable!` arm in `upload_tensor` with direct chunked reading (`FileExt::read_exact_at` / `std::io::Read`) into `buf.contents()` of a newly allocated `StorageModeShared` buffer (aligned to 4 bytes, zero-padded tail).
- [ ] **Step 2: Switch `MetalBackend::open` in `src/metal.rs` from `Weights::open` to `Weights::open_deferred`**
  Keep all existing architecture/head_dim checks intact.
- [ ] **Step 3: Verify Linux host build & tests still pass**
  Run: `cargo test --lib`
  Expected: PASS.

---

### Task 2: MSL `PLT1` Compute Kernels (`HYB_Q5` + R1 Hadamard)

**Files:**
- Modify: `src/metal/shaders.metal`
- Modify: `src/metal.rs` (`ENTRY_POINTS`)
- Modify: `tests/metal_shader_source.rs`

**Interfaces:**
- Produces: MSL entry points `"plt1_r1_hadamard"`, `"plt1_r1_hadamard_batch"`, `"plt1_hyb_matmul"`, `"plt1_hyb_matmul_batch"` in `src/metal/shaders.metal` and registered in `ENTRY_POINTS` in `src/metal.rs`.

- [ ] **Step 1: Add failing shader-source tests in `tests/metal_shader_source.rs`**
  Assert that `src/metal/shaders.metal` defines `kernel void plt1_r1_hadamard`, `kernel void plt1_r1_hadamard_batch`, `kernel void plt1_hyb_matmul`, and `kernel void plt1_hyb_matmul_batch`, and that `src/metal.rs` registers all four in `ENTRY_POINTS`.
- [ ] **Step 2: Run `cargo test --test metal_shader_source` to verify it fails**
  Expected: FAIL (entry points not found).
- [ ] **Step 3: Implement the four MSL kernels in `src/metal/shaders.metal` and add them to `ENTRY_POINTS` in `src/metal.rs`**
  Port the exact `HYB_Q5` tile decoding and 256-point R1 Hadamard sign-flip + Walsh-Hadamard butterfly math from `src/vulkan/shaders/` using MSL `simd_sum()` / threadgroup memory.
- [ ] **Step 4: Run `cargo test --test metal_shader_source` to verify it passes**
  Expected: PASS.

---

### Task 3: `PLT1` Streaming Loader & Runtime Dispatch in `src/metal.rs`

**Files:**
- Modify: `src/metal.rs`
- Modify: `tests/metal.rs`

**Interfaces:**
- Consumes: `crate::plt1::{Codec, Plt1Index, SectionKind, flags, tensor_flags, is_plt1_file}`, `crate::cpu::plt1::fold_router_rmsnorm_r1`, and Task 2's MSL entry points.
- Produces: `Plt1MtlTensor`, `Plt1MtlLayer`, `Plt1MtlRuntime`, `open_plt1_streaming(...)`, and `plt1: Option<Plt1MtlRuntime>` on `MetalBackend`.

- [ ] **Step 1: Add `Plt1MtlTensor`, `Plt1MtlLayer`, `Plt1MtlRuntime`, and `open_plt1_streaming` in `src/metal.rs`**
  Mirror `src/vulkan.rs:55-130` and `open_plt1_streaming` (`src/vulkan.rs:359+`), streaming `PLT1` payloads directly into `StorageModeShared` Metal buffers.
- [ ] **Step 2: Wire `is_plt1` into `MetalBackend::open` and remove `crate::plt1::reject_on_backend(path, "Metal")?`**
  Validate `rt.layers.len() == raw.layers.len()` and `width % 256 == 0` when `r1_signs.is_some()`. Apply `folded_rmsnorm` (including `fold_router_rmsnorm_r1` for MoE routers and filling `norm`/`ffn_norm` with `1.0`). Add `"HYB_Q5"` to `tensor_types` and include `rt.allocated_bytes()` in `weights_bytes`.
- [ ] **Step 3: Dispatch `PLT1` projections in `forward_one` and `forward_batch` in `src/metal.rs`**
  Apply `plt1_r1_hadamard` / `plt1_r1_hadamard_batch` when `r1_signs` is present and dispatch `plt1_hyb_matmul` / `plt1_hyb_matmul_batch` for Q/K/V/O, dense gate/up/down, and MoE expert gate/up/down when the layer has `PLT1` tensors.
- [ ] **Step 4: Add a `PLT1` parity test to `tests/metal.rs`**
  Test `PLT1` open + greedy-token parity against CPU (gated with `#[ignore]` / `#[cfg(all(feature = "metal", target_os = "macos"))]` matching existing tests in `tests/metal.rs`).

---

### Task 4: FP16 KV Cache on Metal

**Files:**
- Modify: `src/metal/shaders.metal`
- Modify: `src/metal.rs`
- Modify: `tests/metal_shader_source.rs`

**Interfaces:**
- Produces: `half` KV cache buffers (`kv_bytes_per_layer = kv_elements * 2`) and `device half *` KV parameters in `cache_kv`, `cache_kv_batch`, `attention`, and `attention_batch`.

- [ ] **Step 1: Add failing test in `tests/metal_shader_source.rs`**
  Assert that `cache_kv`, `cache_kv_batch`, `attention`, and `attention_batch` in `src/metal/shaders.metal` take `device half *` for K/V cache buffers.
- [ ] **Step 2: Run `cargo test --test metal_shader_source` to verify it fails**
  Expected: FAIL.
- [ ] **Step 3: Update `cache_kv`, `cache_kv_batch`, `attention`, and `attention_batch` in `src/metal/shaders.metal`**
  Convert `float` → `half` on KV write and `half` → `float` on KV read, keeping all dot products, softmax, and value accumulation in `float`.
- [ ] **Step 4: Update `kv_bytes_per_layer` in `src/metal.rs` from `kv_elements * 4` to `kv_elements * 2`**
- [ ] **Step 5: Run `cargo test --test metal_shader_source` to verify it passes**
  Expected: PASS.

---

### Task 5: Working-Set Memory Budget & Auto-Context Capping

**Files:**
- Modify: `src/engine/open.rs`
- Modify: `src/metal.rs`

**Interfaces:**
- Produces: `pub(crate) fn metal_auto_context_tokens(trained: u32, working_set_bytes: u64, weights_bytes: u64, kv_bytes_per_token: u64, workspace_and_logits_bytes: u64) -> u32` (pure, testable on Linux and macOS).

- [ ] **Step 1: Write unit tests for `metal_auto_context_tokens` in `src/engine/open.rs`**
  - 8 GB Mac (`working_set_bytes = 5_700_000_000`, 3.7 GiB `PLT1` Qwen 8B, FP16 KV `kv_bytes_per_token = 36 * 2 * 8 * 128 * 2 = 147_456`, trained 32768): caps context to fit inside `working_set_bytes` with OS headroom (e.g. ~4k–8k tokens, never 32k).
  - Large Mac (32 GB, `working_set_bytes = 24_000_000_000`): preserves full trained context (capped at `65535`).
  - Tight budget (`weights_bytes + headroom >= working_set_bytes`): returns safe minimum (`256`, clamped to `trained`) without `u64` underflow.
- [ ] **Step 2: Run `cargo test --lib metal_auto_context_tokens` to verify it fails**
  Expected: FAIL (function not defined).
- [ ] **Step 3: Implement `metal_auto_context_tokens` and wire it into `open_metal` (`src/engine/open.rs`)**
  When `options.context_tokens.is_none()`, query `device.recommended_max_working_set_size()` (reserving 15% or ≥512 MiB OS headroom) and cap default `context` so `weights + kv + workspace + logits` fits cleanly. When `options.context_tokens.is_some()`, honor the user's explicit `--context`.
- [ ] **Step 4: Run `cargo test --lib` and `cargo test --test metal_shader_source`**
  Expected: PASS.
