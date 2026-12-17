# Phase 2: Native CUDA Vision, Multimodal Prefix Caching, and High-Speed GUI Grounding Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the CPU vision bottleneck by implementing native CUDA ViT kernels and multimodal KV prefix caching in `palito`, wiring zero-copy frame tensors through `LlmClient`, and enabling two-pass adaptive crop-to-click + transparent `wlr-layer-shell` overlays in `palito-dive`.

**Architecture:** `palito` gains a native CUDA vision encoder (`src/vision/cuda_vit.rs`) executing on `GpuRuntime`'s shared `CudaContext` + non-blocking stream, plus leading-text KV prefix caching in `src/slots/run.rs` so only fresh frame embeddings are prefilled per step. `palito-dive` (separate repo at `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`) consumes `LlmClient::generate_stream` with zero-copy `ImageInput::RawRgb` frames from PipeWire, runs two-pass coarse-to-fine cropping for pixel-accurate clicks, and renders click-through target highlights via `wlr-layer-shell`.

**Tech Stack:** Rust (edition 2024, MSRV 1.87), `cudarc` / NVRTC CUDA C kernels, `palito::manager`, `palito-dive` (`ashpd`, `pipewire`, `reis`, `smithay-client-toolkit` behind `wayland` feature).

**Spec:** `docs/superpowers/specs/2026-12-16-palito-skydive-design.md`

## Global Constraints

- 100% local execution; native CUDA kernels implemented inside `palito` (no external Python/ONNX/C++ vision sidecars).
- Target vision encode latency: `<35 ms` per 720p frame on RTX 5090 and `<100 ms` on 8–12 GB GPUs.
- Keep `mmproj`/ViT weights in FP16/BF16 or FP8 (do not quantize ViT to 2 bpw) while LLM decoder uses Q4/PLT1/PLT2.
- All multimodal prefill chunks must honor `CancelFlag` (`<10 ms` Kill Switch abort).
- `palito` remains pure inference engine + `ModelManager`; all desktop/Wayland/agent code lives in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`.
- GNOME Mutter lacks `wlr-layer-shell`: `OverlayRenderer` must degrade gracefully to floating-island-only without crashing.

## Review Focus

1. **Numerical parity between CPU Rayon ViT and CUDA ViT:** Cosine similarity between CUDA ViT output embeddings and existing CPU `src/vision/qwen_vl.rs` output must be `>= 0.999` on synthetic and real test images (covered in Task 1).
2. **Multimodal KV prefix cache invalidation:** Switching system prompt or action grammar must invalidate the cached prefix cleanly without corrupting KV positions or leaking stale image embeddings (covered in Task 2).
3. **Kill Switch during CUDA ViT / multimodal prefill:** Flipping `CancelFlag` mid-frame-prefill must abort between ViT blocks / prefill chunks without leaving CUDA stream errors (covered in Task 2 & Task 3).
4. **Two-pass crop coordinate re-projection:** Mapping a fine-pass `[0, 1000]` click inside a cropped sub-window back to global `[0, 1000]` `ei_region` coordinates must handle screen edges (clamped crop boxes) without off-by-one drift (covered in Task 5).
5. **Non-`wlr-layer-shell` compositors (GNOME Mutter):** Starting `OverlayRenderer` when `zwlr_layer_shell_v1` is absent must log a single info message and return a no-op overlay handle instead of failing session startup (covered in Task 6).

---

### Task 1 (`palito`): Native CUDA ViT Kernels (`src/vision/cuda_vit.rs`)

**Files:**
- Create: `src/vision/cuda_vit.rs`
- Modify: `src/vision/mod.rs`
- Modify: `src/vision/qwen_vl.rs`
- Test: `tests/cuda_vit_tests.rs`

**Interfaces:**
- Produces: `CudaVitEncoder::new(runtime: Arc<GpuRuntime>, weights: &VisionWeights) -> Result<Self>`, `CudaVitEncoder::encode_rgb(&self, rgb: &[u8], width: u32, height: u32, cancel: &CancelFlag) -> Result<Vec<f32>>`.

- [ ] **Step 1:** Write failing parity & cancellation tests in `tests/cuda_vit_tests.rs` comparing `CudaVitEncoder` against CPU `qwen_vl` reference on a synthetic RGB frame (`cosine_similarity >= 0.999`).
- [ ] **Step 2:** Implement NVRTC CUDA kernels for RGB resize/normalize, `conv2d_patch_embed`, `layer_norm_rows`, QKV/MLP/projector GEMMs, and 2D-RoPE `bidirectional_attention` on `GpuRuntime`'s non-blocking stream, checking `CancelFlag` between transformer blocks.
- [ ] **Step 3:** Run `cargo test --features cuda --test cuda_vit_tests` and verify parity + `<35 ms` 720p encode benchmark on RTX 5090.
- [ ] **Step 4:** Commit (`feat(vision): add native CUDA ViT encoder kernels for Qwen-VL`).

---

### Task 2 (`palito`): Multimodal Leading-Text KV Prefix Caching (`src/slots/run.rs`, `src/lib.rs`)

**Files:**
- Modify: `src/slots/run.rs`
- Modify: `src/lib.rs`
- Test: `tests/multimodal_prefix_cache_tests.rs`

**Interfaces:**
- Consumes: `CancelFlag` (Phase 1 Task 4).
- Produces: Prefix-cached `prompt_turn_multimodal` that restores the leading `PromptChunk::Tokens` prefix (system prompt + action grammar) without calling `backend.reset()` when the prefix matches, while checking `CancelFlag` between every chunk.

- [ ] **Step 1:** Write failing tests in `tests/multimodal_prefix_cache_tests.rs` verifying leading-text prefix reuse across 2 consecutive multimodal turns, clean invalidation on system-prompt change, and mid-prefill `CancelFlag` abort.
- [ ] **Step 2:** Refactor `SlotRun::prompt_turn_multimodal` and `Executor::prefill_chunks` to call `restore_prefix` on leading `PromptChunk::Tokens` before evaluating `PromptChunk::Embeddings`.
- [ ] **Step 3:** Run `cargo test --test multimodal_prefix_cache_tests` and `cargo test --test slot_cancel_tests`.
- [ ] **Step 4:** Commit (`feat(slots): enable leading-text KV prefix caching for multimodal turns`).

---

### Task 3 (`palito`): Zero-Copy Vision Input on `LlmClient` (`src/manager/client.rs`)

**Files:**
- Modify: `src/manager/client.rs`
- Modify: `src/manager/mod.rs`
- Test: `tests/model_manager_tests.rs`

**Interfaces:**
- Consumes: `CudaVitEncoder` (Task 1), prefix-cached `prompt_turn_multimodal` (Task 2).
- Produces: `ImageInput::{RawRgb { width, height, data: Arc<[u8]> }, Encoded(Arc<[u8]>)}` wired into `LlmRequest::multimodal` and `RealLlmEngine`.

- [ ] **Step 1:** Write failing test in `tests/model_manager_tests.rs` submitting `LlmRequest` with `ImageInput::RawRgb` through `LlmClient::generate_stream` and verifying vision capability enforcement + cancellation.
- [ ] **Step 2:** Wire `LlmRequest::multimodal` into `RealLlmEngine` using `CudaVitEncoder` (with CPU fallback when `cuda` feature is off).
- [ ] **Step 3:** Run `cargo test --test model_manager_tests`.
- [ ] **Step 4:** Commit (`feat(manager): wire zero-copy RawRgb multimodal inputs into LlmClient`).

---

### Task 4 (`palito`): Warm-Reload (`palito reload`) & `gcs://`/`az://` Artifact Resolvers

**Files:**
- Modify: `src/manager/manifest.rs`
- Modify: `src/manager/mod.rs`
- Test: `tests/manifest_tests.rs`

**Interfaces:**
- Produces: `ModelManager::reload_roles(&self, manifest: ResolvedManifest) -> Result<ReloadReport>` (drain → atomic `RoleTable` swap) and `SourceUri::{Gcs, Azure}` parsing with `sha256` verification for custom GCP/Azure AI Foundry 2B–4B PLT1/PLT2 Grounders.

- [ ] **Step 1:** Write failing tests in `tests/manifest_tests.rs` for `gcs://` and `az://` URI parsing (rejecting plaintext secrets) and `ModelManager::reload_roles` atomic role swap.
- [ ] **Step 2:** Implement URI resolvers (ambient ADC / Azure Default credential hooks) and `ModelManager::reload_roles` drain-and-swap.
- [ ] **Step 3:** Run `cargo test --test manifest_tests --test model_manager_tests`.
- [ ] **Step 4:** Commit (`feat(manager): add warm role reload and gcs/azure model source resolvers`).

---

### Task 5 (`palito-dive`): Two-Pass Adaptive Crop-to-Click & Live Frame Wiring

**Files (in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`):**
- Modify: `Cargo.toml` (update `palito` path to `../palito`)
- Modify: `src/agent.rs`
- Test: `tests/dive_loop_tests.rs`

**Interfaces:**
- Consumes: `ImageInput::RawRgb` on `LlmClient` (Task 3).
- Produces: `compute_crop_window(coarse: NormalizedCoord, frame_w: u32, frame_h: u32, crop_size: u32) -> CropRect`, `reproject_crop_coord(fine: NormalizedCoord, crop: CropRect, frame_w: u32, frame_h: u32) -> NormalizedCoord`, and two-pass coarse-to-fine click execution in `DiveSession`.

- [ ] **Step 1:** Write failing tests in `tests/dive_loop_tests.rs` covering center crop, edge-clamped crop `(0, 0)` / `(1000, 1000)`, and round-trip reprojection accuracy.
- [ ] **Step 2:** Implement `compute_crop_window`, `reproject_crop_coord`, and wire PipeWire `RawRgb` frames into `UnifiedSingleModelAgent`.
- [ ] **Step 3:** Run `cargo test` in `palito-dive`.
- [ ] **Step 4:** Commit (`feat(agent): add two-pass adaptive crop-to-click and RawRgb frame wiring`).

---

### Task 6 (`palito-dive`): Transparent Click-Through `wlr-layer-shell` Overlay

**Files (in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`):**
- Modify: `src/os/mod.rs`
- Modify: `src/os/wayland.rs`
- Test: `tests/os_adapter_tests.rs`

**Interfaces:**
- Produces: `OverlayRenderer` trait (`draw_target_circle(NormalizedCoord, label: Option<&str>)`, `clear()`), `LayerShellOverlay` (behind `wayland` feature), and `NoopOverlay` fallback for GNOME Mutter.

- [ ] **Step 1:** Write failing tests in `tests/os_adapter_tests.rs` verifying `OverlayRenderer` graceful fallback to `NoopOverlay` when `wlr-layer-shell` is unavailable.
- [ ] **Step 2:** Implement `OverlayRenderer` and `LayerShellOverlay` (`smithay-client-toolkit` click-through surface) with automatic fallback on GNOME Mutter.
- [ ] **Step 3:** Run `cargo test` in `palito-dive`.
- [ ] **Step 4:** Commit (`feat(os): add click-through wlr-layer-shell overlay with GNOME fallback`).
