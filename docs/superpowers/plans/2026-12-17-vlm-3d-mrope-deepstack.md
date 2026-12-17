# VLM 3D Spatial M-RoPE & DeepStack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement 3D spatial M-RoPE (contiguous `[16, 24, 24]` for `qwen2vl` and interleaved `[24, 20, 20]` IMROPE for `qwen3vl`), `rope_delta` KV/RoPE position decoupling across prefill and CUDA Graph decode, and `DeepStack` visual residual injection in `palito` (CPU + CUDA), then validate deterministic 4K desktop grounding in `palito-dive`.

**Architecture:** Propagate `(grid_w, grid_h, deepstack)` from `EncodedImage` through `PromptChunk::Embeddings` and `VisionChunkSlice` into `CpuBackend` and `CudaBackend`. Decouple physical KV cache slot `kv_pos` from logical rotary position `rope_pos = kv_pos + rope_delta`, storing `rope_delta` in `control[3]` of CUDA Graph decode state while gating all M-RoPE paths behind `spec.mrope_sections.is_some()` so pure-text LLMs execute zero changed instructions.

**Tech Stack:** Rust 2024, CUDA C (`kernels.cu` via NVRTC/NVCC), GGUF metadata, `palito` & `palito-dive`.

**Spec:** `docs/superpowers/specs/2026-12-17-vlm-3d-mrope-deepstack-design.md`

## Global Constraints

- Zero new Cargo dependencies in `palito` and `palito-dive`.
- Zero compiler warnings (`cargo check --all-targets` and `cargo check --features cuda --all-targets`).
- 0.0% throughput regression on pure-text LLMs (`Qwen3-8B`, `Qwen3-30B-A3B`, `Qwen3-0.6B`): all M-RoPE / `rope_delta` / `DeepStack` branches must be gated on `spec.mrope_sections.is_some()` or non-empty `deepstack` so pure-text models execute the exact existing kernels and CUDA Graphs.
- `qwen2vl` uses contiguous M-RoPE sections (`mrope_interleaved = false`, e.g. `[16, 24, 24]`); `qwen3vl` uses interleaved IMROPE (`mrope_interleaved = true`, e.g. `[24, 20, 20]`).
- `DecodeState::control` and `verify_control` have length `4`: `[token, kv_pos, slot, rope_delta]`; `capture_decode_graph()` runs at model open when `rope_delta == 0`, so M-RoPE decode kernel selection MUST gate on `spec.mrope_sections.is_some()`, NEVER on `rope_delta != 0` at graph capture time.

## Review Focus

- Multi-chunk vision prefill (`total_tokens = 1296` sliced by `chunk_size = 512`): sub-chunks `1` and `2` must compute `(row, col)` from `token_offset + i` with `img_kv_start = kv_pos - token_offset`, and `rope_delta` must update once on the final sub-chunk (`token_offset + sub_count == total_tokens`) before `prepare_decode`.
- Text-only turn on an M-RoPE VLM (`qwen2vl` / `qwen3vl` with no image in the prompt): `rope_delta == 0` must produce identical logits to 1D RoPE at `kv_pos`.
- Non-spatial `PromptChunk::Embeddings` (`grid_w == 0 && grid_h == 0`, e.g. synthetic prefix-cache tests): must evaluate cleanly with 1D positions and leave `rope_delta` unchanged; mismatched nonzero `grid_w * grid_h != count` or `deepstack[l].len() != count * emb_dim` must return `Error::Invalid`.
- `DeepStack` residual order in CUDA: layer `index < deepstack.len()` must NOT fuse `next_norm` (`combine_rmsnorm`) before `deepstack[index]` is added into `work.x`.
- `reset()` between sequential requests on the same slot/backend: must zero `rope_delta` so a previous image's negative offset never leaks into the next request.

---

### Task 1: Transformer M-RoPE Spec, Pair Math, and Vision Metadata Propagation

**Files:**
- Modify: `src/transformer.rs`
- Modify: `src/vision/mod.rs`
- Modify: `src/vision/cuda_vit.rs`
- Modify: `src/engine.rs`
- Modify: `src/manager/client.rs`
- Modify: `src/lib.rs`
- Modify: `src/slots/run.rs`
- Modify: `tests/multimodal_prefix_cache_tests.rs`

**Interfaces:**
- Produces in `src/transformer.rs`:
  - `Spec.mrope_sections: Option<[usize; 3]>`
  - `Spec.mrope_interleaved: bool`
  - `Spec.n_deepstack_layers: usize`
  - `pub(crate) fn mrope_pair_position(pair: usize, pos: [i32; 3], sections: [usize; 3], interleaved: bool) -> i32`
- Produces in `src/vision/mod.rs`:
  - `PromptChunk::Embeddings { data: Vec<f32>, count: usize, grid_w: usize, grid_h: usize, deepstack: Vec<Vec<f32>> }`
  - `PromptChunk::from_encoded_image(enc: EncodedImage) -> Self`
  - `PromptChunk::embeddings_1d(data: Vec<f32>, count: usize) -> Self`
- Produces in `src/vision/cuda_vit.rs`:
  - `pub fn encode_rgb_image(&self, rgb: &[u8], width: u32, height: u32, cancel: &CancelFlag) -> Result<EncodedImage>`

- [ ] **Step 1: Write failing unit tests for `mrope_pair_position`, GGUF `dimension_sections` parsing, and `PromptChunk::from_encoded_image` validation**

Add unit tests in `src/transformer.rs` (`#[cfg(test)] mod mrope_tests`) and `src/vision/mod.rs` (`#[cfg(test)]`) asserting:
1. `mrope_pair_position` with `sections = [16, 24, 24]`, `interleaved = false`, `pos = [10, 25, 42]`:
   - `pair = 0` and `pair = 15` -> `10`; `pair = 16` and `pair = 39` -> `25`; `pair = 40` and `pair = 63` -> `42`.
2. `mrope_pair_position` with `sections = [24, 20, 20]`, `interleaved = true`, `pos = [10, 25, 42]`:
   - `pair = 0 -> 10`, `pair = 1 -> 25`, `pair = 2 -> 42`, `pair = 57 -> 10`, `pair = 58 -> 25`, `pair = 59 -> 42`, `pair = 60..=63 -> 10`; total counts across `0..64` equal `(24, 20, 20)`.
3. Text-token identity: for `pos = [77, 77, 77]`, every `pair in 0..64` returns `77` for both `interleaved = false` and `interleaved = true`.
4. `PromptChunk::from_encoded_image` preserves `grid_w`, `grid_h`, and `deepstack`, and `PromptChunk::embeddings_1d` sets `grid_w = 0, grid_h = 0, deepstack = []`.

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test --lib mrope_tests`
Expected: FAIL to compile (`mrope_pair_position` and new fields not defined).

- [ ] **Step 3: Implement `Spec` M-RoPE metadata, `mrope_pair_position`, `PromptChunk` fields, and `CudaVitEncoder::encode_rgb_image`**

1. In `src/transformer.rs`:
   - Add `pub mrope_sections: Option<[usize; 3]>`, `pub mrope_interleaved: bool`, `pub n_deepstack_layers: usize` to `Spec`.
   - Parse optional `{arch}.rope.dimension_sections` (`Value::Integers`, length `3` or `4` with trailing `0`): if sum of first 3 entries is `> 0`, validate `2 * (s0 + s1 + s2) == rotary_dim` (else `Err(invalid(...))`) and store `Some([s0, s1, s2])`; set `mrope_interleaved = arch == "qwen3vl" && mrope_sections.is_some()`.
   - Parse optional `{arch}.n_deepstack_layers` (`Value::Integer(n)` -> `n as usize`, default `0`).
   - Implement `pub(crate) fn mrope_pair_position(pair: usize, pos: [i32; 3], sections: [usize; 3], interleaved: bool) -> i32`:
     ```rust
     pub(crate) fn mrope_pair_position(
         pair: usize,
         pos: [i32; 3],
         sections: [usize; 3],
         interleaved: bool,
     ) -> i32 {
         if interleaved {
             if pair % 3 == 1 && pair < 3 * sections[1] {
                 pos[1]
             } else if pair % 3 == 2 && pair < 3 * sections[2] {
                 pos[2]
             } else {
                 pos[0]
             }
         } else if pair < sections[0] {
             pos[0]
         } else if pair < sections[0] + sections[1] {
             pos[1]
         } else {
             pos[2]
         }
     }
     ```
2. In `src/vision/mod.rs`:
   - Update `PromptChunk::Embeddings { data: Vec<f32>, count: usize, grid_w: usize, grid_h: usize, deepstack: Vec<Vec<f32>> }`, adding `PromptChunk::from_encoded_image(enc: EncodedImage) -> Self` and `PromptChunk::embeddings_1d(data: Vec<f32>, count: usize) -> Self`.
3. In `src/vision/cuda_vit.rs`:
   - Extract `pub fn encode_rgb_image(&self, rgb: &[u8], width: u32, height: u32, cancel: &CancelFlag) -> Result<EncodedImage>` from `encode_image`; delegate `encode_image` and `encode_rgb` to `encode_rgb_image`.
4. In `src/manager/client.rs` (`encode_image_input`, `encode_legacy_input`, `build_multimodal_chunks_from_images`) and `src/engine.rs`:
   - Return `EncodedImage` from `encode_image_input` / `encode_legacy_input` and build chunks via `PromptChunk::from_encoded_image(encoded)`.
5. In `src/lib.rs` (`validate_multimodal_chunks` around line 586, `prefill_chunks` line 681), `src/slots/run.rs` (line 918), and `tests/multimodal_prefix_cache_tests.rs` (line 240):
   - Validate `(grid_w == 0 && grid_h == 0) || grid_w.checked_mul(grid_h) == Some(*count)` and `deepstack.iter().all(|ds| ds.len() == (*count) * dim)` in `src/lib.rs` (and add matching check in `SlotRun` multimodal constructor in `src/slots/run.rs`), returning `Error::Invalid` on mismatch. Use `PromptChunk::embeddings_1d` in `tests/multimodal_prefix_cache_tests.rs`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `cargo test --lib mrope_tests && cargo test --test multimodal_prefix_cache_tests && cargo check --features cuda --all-targets`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/transformer.rs src/vision/mod.rs src/vision/cuda_vit.rs src/engine.rs src/manager/client.rs src/lib.rs src/slots/run.rs tests/multimodal_prefix_cache_tests.rs
git commit -m "feat(vision): parse M-RoPE sections and propagate grid/deepstack in PromptChunk"
```

---

### Task 2: `VisionChunkSlice` Backend API and CPU 3D M-RoPE + `rope_delta` + `DeepStack`

**Files:**
- Modify: `src/backend.rs`
- Modify: `src/lib.rs`
- Modify: `src/slots/run.rs`
- Modify: `src/cpu.rs`

**Interfaces:**
- Consumes from Task 1: `Spec.{mrope_sections, mrope_interleaved}`, `mrope_pair_position`, `PromptChunk::Embeddings { data, count, grid_w, grid_h, deepstack }`.
- Produces in `src/backend.rs`:
  - `#[derive(Clone, Copy, Debug)] pub struct VisionChunkSlice<'a> { pub embeddings: &'a [f32], pub grid_w: usize, pub grid_h: usize, pub token_offset: usize, pub total_tokens: usize, pub deepstack: &'a [Vec<f32>] }`
  - `Backend::evaluate_vision_embeddings(&mut self, slice: VisionChunkSlice<'_>, position: u32) -> Result<()>`
  - `Backend::evaluate_vision_embeddings_for_sampling(&mut self, slice: VisionChunkSlice<'_>, position: u32) -> Result<()>`

- [ ] **Step 1: Write failing CPU unit/integration tests for 3D M-RoPE (`qwen2vl` & `qwen3vl`), multi-chunk slicing, `rope_delta`, `DeepStack`, and `reset()`**

Add tests in `src/cpu.rs` (`#[cfg(test)] mod mrope_cpu_tests`) covering:
1. `rotary_pair_mrope_3d` matches `rotary_pair_with_factors` bit-for-bit when `pos_3d = [s, s, s]`, and differs along row vs column axes when `pos_3d = [p0, p0 + r, p0 + c]` for both contiguous `[2, 3, 3]` and interleaved `[4, 2, 2]` (`head_dim = 16`).
2. Minimal synthetic GGUF / `CpuBackend` fixture with `mrope_sections = Some([2, 1, 1])` (`head_dim = 8`, `2` layers) evaluating `[Tokens(2), Embeddings(grid 2x3 = 6 tokens + 1 deepstack layer), Tokens(2)]`:
   - Evaluating with `prefill_chunk = 2` (slicing the 6-token image into `3` sub-chunks of `2`) produces bit-identical final logits to `prefill_chunk = 64` (single-chunk)!
   - After the `2x3` image at `kv_pos = 2`, `self.position == 8` while `self.rope_delta == max(2, 3) - 6 == -3` (so suffix tokens use `rope_pos = 5, 6` while writing KV slots `8, 9`).
   - Calling `reset()` resets `self.rope_delta == 0` and `self.position == 0`.
   - Evaluating a non-spatial `PromptChunk::embeddings_1d` (`grid_w = 0, grid_h = 0`) leaves `self.rope_delta == 0`.

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test --lib mrope_cpu_tests`
Expected: FAIL (`VisionChunkSlice` and CPU M-RoPE methods missing).

- [ ] **Step 3: Implement `VisionChunkSlice`, `prefill_chunks` wiring, and `CpuBackend` 3D M-RoPE + `rope_delta` + `DeepStack`**

1. In `src/backend.rs`:
   - Define `VisionChunkSlice<'a>` and add default methods `evaluate_vision_embeddings` / `evaluate_vision_embeddings_for_sampling` on `Backend`, plus forwarding methods on `impl<B: Backend + ?Sized> Backend for Box<B>`.
2. In `src/lib.rs` (`prefill_chunks`) and `src/slots/run.rs` (`SlotRun` multimodal prefill):
   - Build `VisionChunkSlice { embeddings: sub, grid_w: *grid_w, grid_h: *grid_h, token_offset: tok_start, total_tokens: *count, deepstack }` and call `evaluate_vision_embeddings` / `evaluate_vision_embeddings_for_sampling`.
3. In `src/cpu.rs`:
   - Add `mrope_sections: Option<[usize; 3]>`, `mrope_interleaved: bool`, `rope_delta: i32` to `CpuBackend` (initialized from `spec`, `rope_delta: 0`; zeroed in `reset()`; saved/restored in `CpuPrefixCache` if present).
   - Add `rotary_pair_mrope_3d` using `crate::transformer::mrope_pair_position`.
   - Thread `vision_ctx: Option<VisionChunkSlice<'_>>` into `forward_embeddings_vision` -> `forward_from_state`:
     - Physical KV slot remains `kv_pos = base_pos + time`; attention span remains `total = base_pos + time + 1`.
     - If `let (Some(sections), Some(vs)) = (self.mrope_sections, vision_ctx)` with `vs.grid_w > 0 && vs.grid_h > 0 && vs.grid_w * vs.grid_h == vs.total_tokens`:
       `global_idx = vs.token_offset + time`, `p_0 = (base_pos - vs.token_offset) as i32 + self.rope_delta`, `pos_3d = [p_0, p_0 + (global_idx / vs.grid_w) as i32, p_0 + (global_idx % vs.grid_w) as i32]`, apply `rotary_pair_mrope_3d`.
     - Otherwise compute `rope_pos = (kv_pos as i32 + self.rope_delta) as usize` and call `rotary_pair_with_factors(..., rope_pos, ...)`.
     - After layer `layer_idx`'s FFN residual addition into `w.state[..count * width]`, if `let Some(vs) = vision_ctx && let Some(ds) = vs.deepstack.get(layer_idx)`, add `&ds[(vs.token_offset + t) * width .. (vs.token_offset + t + 1) * width]` into `&mut w.state[t * width .. (t + 1) * width]` for `t in 0..count`.
   - Implement `Backend::evaluate_vision_embeddings` on `CpuBackend`, handling `sequential_prefill` by slicing row-by-row with `token_offset + row_idx`, and updating `self.rope_delta += (slice.grid_h.max(slice.grid_w) as i32) - (slice.total_tokens as i32)` when `slice.token_offset + count == slice.total_tokens && slice.grid_w > 0 && slice.grid_h > 0 && slice.grid_w * slice.grid_h == slice.total_tokens`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `cargo test --lib mrope_cpu_tests && cargo test --test multimodal_prefix_cache_tests && cargo check --features cuda --all-targets`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/backend.rs src/lib.rs src/slots/run.rs src/cpu.rs
git commit -m "feat(cpu): implement 3D M-RoPE, rope_delta decoupling, and DeepStack injection"
```

---

### Task 3: CUDA 3D M-RoPE, CUDA-Graph `control[3]` `rope_delta`, `DeepStack`, and CPU/CUDA Parity

**Files:**
- Modify: `src/cuda/kernels.cu`
- Modify: `src/cuda.rs`
- Modify: `src/cuda/decode.rs`
- Modify: `src/cuda/batch.rs`
- Modify: `src/cuda/slots.rs`
- Modify: `src/cuda/eagle3.rs`

**Interfaces:**
- Consumes from Tasks 1 & 2: `Spec.{mrope_sections, mrope_interleaved}`, `VisionChunkSlice`, `Backend::evaluate_vision_embeddings`.
- Produces: Full GPU parity with `CpuBackend` on `qwen2vl` and `qwen3vl` across chunked prefill, `DeepStack` layers, post-image batched prefill, and CUDA Graph multi-token decode.

- [ ] **Step 1: Write failing CPU-vs-CUDA multimodal parity tests**

Add CUDA parity tests in `src/cuda.rs` (`#[cfg(test)] mod mrope_cuda_tests`) building minimal synthetic GGUF models for:
1. `qwen2vl` (`dimension_sections = [2, 3, 3]`, `head_dim = 16`, contiguous, QKV bias, 2 layers): evaluate `[Tokens(3), Embeddings(grid 2x4 = 8 tokens), Tokens(3)]` with `prefill_chunk = 3` + 4 greedy decode steps using CUDA Graph, asserting `max_abs_diff < 1e-4` on logits and identical greedy token IDs against `CpuBackend`, then `reset()` + pure-text prompt parity!
2. `qwen3vl` (`dimension_sections = [4, 2, 2]`, `head_dim = 16` or `[24, 20, 20]` `head_dim = 128` to exercise `dim == 128` QK-norm path!, interleaved IMROPE, QK-norm, `deepstack` with 2 layers): evaluate `[Tokens(2), Embeddings(grid 3x2 = 6 tokens + 2 deepstack layers), Tokens(4)]` + 4 CUDA Graph decode steps, asserting `max_abs_diff < 1e-4` on logits and identical greedy token IDs against `CpuBackend`!

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test --features cuda --lib mrope_cuda_tests`
Expected: FAIL (`CudaBackend` falls back to 1D `evaluate_embeddings`, diverging from `CpuBackend` on 3D M-RoPE, `rope_delta`, and `DeepStack`).

- [ ] **Step 3: Implement CUDA kernels, `State.rope_delta`, `control[3]`, `DeepStack`, and `CudaBackend::evaluate_vision_embeddings`**

1. In `src/cuda/kernels.cu`:
   - Add `extern "C" __global__ void rotary_mrope_3d(float *x, int n, int dim, int pos_t, int pos_y, int pos_x, float base, int s0, int s1, int s2, int interleaved)` implementing the exact NeoX pair mapping from `mrope_pair_position`.
   - Add `extern "C" __global__ void rotary_offset_decode(float *x, int n, int dim, const int *control, float base, int neox)` (`rotary_impl(x, n, dim, control[1] + control[3], base, neox, nullptr, 1.0f)`) and `rotary_factored_offset_decode`.
   - Keep all existing pure-text kernels (`rotary_decode`, `qkv_head_norm_rope_cache*`, `rotary_factored_cache_kv*`, `attention.cu`, `decode.cu`) untouched.
2. In `src/cuda.rs`, `src/cuda/decode.rs`, `src/cuda/eagle3.rs`, `src/cuda/slots.rs`:
   - Add `pub(super) rope_delta: i32` to `State` (`src/cuda.rs`), zeroed in `State::reset()`.
   - Expand `DecodeState::control` (`src/cuda/decode.rs:190,196`) and `verify_control` (`src/cuda.rs`, `src/cuda/eagle3.rs:2459`) from `3` to `4` `i32`s; in `prepare_decode` (`src/cuda/decode.rs:406`), copy `&[token, position as i32, slot, self.state.rope_delta]`.
   - Register `"rotary_mrope_3d"` in `CudaBackend` module functions, and `"rotary_offset_decode"` / `"rotary_factored_offset_decode"` under `if options.decode_graph`.
   - In `slot_batch_capacity` and `slot_prefill_capacity`, return `1` when `self.weights.spec.mrope_sections.is_some()`.
3. In `src/cuda.rs` (`step_from_x` / `step_embedding_vision` / `evaluate_vision_embeddings_inner`) and `src/cuda/batch.rs` (`batched_prefill_inner`):
   - Gate fused RoPE+KV (`qkv_head_norm_rope_cache*`, `fused_plain_rope_kv`, `olmoe_qk_norm_rope_cache_decode`, `head_norm_rotary`) off whenever `s.mrope_sections.is_some()`! (Crucial: gate on `s.mrope_sections.is_some()` rather than `self.state.rope_delta != 0` so `capture_decode_graph()` at model open captures `rotary_offset_decode`!)
   - In `step_from_x_inner`:
     - If `let Some(([pt, py, px], [s0, s1, s2], interleaved)) = mrope_3d`: launch `"rotary_mrope_3d"` on `work.q` and `work.k` after `head_norm`.
     - Else if `s.mrope_sections.is_some()`:
       - When `device_state`: launch `"rotary_offset_decode"` (or `"rotary_factored_offset_decode"`), reading `control[1] + control[3]`.
       - When `!device_state`: pass `rope_pos = pos + self.state.rope_delta` to `"rotary"` / `"rotary_factored"` / `"rotary_partial_neox"`.
     - `cache_kv` / `cache_kv_decode` continues receiving `&pos` / `control` (`control[1]`).
     - If `let Some(ds_vec) = deepstack_for_layer(index)`: set `next_norm = None` and skip `plt1_fused_norm` on layer `index`, copy `ds_vec` (`width` floats) into `self.work.projected.slice_mut(0..s.width)`, and launch `"residual"` adding `self.work.projected` into `self.work.x`.
   - In `src/cuda/batch.rs` (`batched_prefill_inner`):
     - When `s.mrope_sections.is_some()`: disable `fused_plain_rope_kv`, `fused_qwen_head_rope_kv`, and `head_norm_rotary`; compute `rope_pos = pos + self.state.rope_delta`; use `"rotary_offset_decode"` when `device_pos` else `"rotary"` with `&rope_pos`, while `cache_kv` keeps `&pos` / `control`.
   - In `evaluate_vision_embeddings_inner`:
     - After evaluating the sub-chunk rows, if `slice.token_offset + count == slice.total_tokens && slice.grid_w > 0 && slice.grid_h > 0 && slice.grid_w * slice.grid_h == slice.total_tokens`, update `self.state.rope_delta += (slice.grid_h.max(slice.grid_w) as i32) - (slice.total_tokens as i32)` **before** calling `self.prepare_decode(...)` in the `!host_logits` branch.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `cargo test --features cuda --lib mrope_cuda_tests && cargo test --features cuda --test multimodal_prefix_cache_tests && cargo check --features cuda --all-targets`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/cuda/kernels.cu src/cuda.rs src/cuda/decode.rs src/cuda/batch.rs src/cuda/slots.rs src/cuda/eagle3.rs
git commit -m "feat(cuda): add 3D M-RoPE, CUDA-Graph rope_delta control[3], and DeepStack"
```

---

### Task 4: Real-Model VLM Grounding Verification, Mandatory LLM Perf Benchmark Gate, and `palito-dive` Hygiene

**Files:**
- Modify (in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`): `src/agent.rs`, `src/main.rs`

**Interfaces:**
- Consumes from Tasks 1–3: Full CPU + CUDA 3D M-RoPE + `rope_delta` + `DeepStack` in `palito`.
- Produces:
  1. Verified real-model coordinate grounding accuracy on `UI-TARS-1.5-7B` and `Qwen3-VL-4B` on a synthetic/real `1344x756` desktop taskbar image (confirming `(x, y)` lands on the target icon rather than `x = 530`).
  2. Mandatory pre-PR real-model LLM throughput benchmark (`origin/master` vs `feat/vlm-3d-mrope-deepstack` on `Qwen3-8B-Q6_K`, `Qwen3-30B-A3B-Q4_K_M`, `Qwen3-0.6B-Q4_K_M`) confirming 0% regression.
  3. `palito-dive` grounder determinism (`temperature = 0.0` greedy sampling, native `Thought: ...\nAction: click(start_box='(x1,y1)')` UI-TARS prompt, `smart_resize`-aligned pixel scaling, and opt-in `--vjepa-refine` instead of auto-enabling the synthetic `patch_proj_only` color filter).

- [ ] **Step 1: Write failing unit tests in `palito-dive/src/agent.rs` for greedy grounder sampling, UI-TARS prompt format, and opt-in V-JEPA refiner**

In `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive/src/agent.rs`, add unit tests asserting:
1. Grounder `LlmRequest` sets deterministic greedy sampling (`temperature == 0.0`).
2. `UI-TARS` prompt includes `Action: click(start_box='(x1,y1)')`.
3. `smart_resize_qwen_vl` alignment helper scales coordinates by exact post-resize dimensions (`512x512 -> 504x504` when `factor = 28`).

- [ ] **Step 2: Run `palito-dive` tests to verify RED, implement hygiene fixes, and verify GREEN**

Run in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive` (updating `Cargo.toml` local/git patch or testing against local `palito` worktree first, then pointing cleanly to merged `palito` commit before PR):
1. Set `SamplingParams { temperature: 0.0, .. }` on grounder `LlmRequest` (and planner `temperature: 0.0`).
2. Use `Thought: ...\nAction: click(start_box='(x1,y1)')` in the `UI-TARS` grounder prompt and round downscaled VLM dimensions to multiples of `28` (when `>= 28`) so `attached_dims` always matches Qwen2.5-VL `smart_resize`.
3. Gate V-JEPA 2 local refiner behind explicit `--vjepa-refine <PATH>` CLI flag (removing automatic activation of the procedural `patch_proj_only` checkpoint so calibrated VLM clicks are not perturbed by `±10` color-filter drift).
4. Run `cargo test` in `palito-dive` and verify 100% pass with 0 warnings.

- [ ] **Step 3: Run Real-Model VLM Grounding Check & Mandatory Pre-PR LLM Benchmark Gate**

1. Pause live `palito-dive` (`pkill -x palito-dive || true`) so RTX 5090 clocks/VRAM are clean.
2. Run `palito` release binary with `UI-TARS-1.5-7B.Q4_K_M.gguf` + `UI-TARS-1.5-7B.mmproj-f16.gguf` on a `1344x756` taskbar test image with a target icon at a known `(x, y)` (e.g. `(980, 728)` bottom taskbar) and verify predicted `(x, y)` lands within `< 20 px` of the icon center! Also test `Qwen3-VL-4B` + `mmproj-qwen3-vl-4b-F16.gguf`.
3. Run `palito bench` comparing `origin/master` (`f8af7d90`) vs `feat/vlm-3d-mrope-deepstack` on real local models (`Qwen3-8B-Q6_K`, `Qwen3-30B-A3B-Q4_K_M`, `Qwen3-0.6B-Q4_K_M`) and record exact `tok/s` and `TTFT`.

- [ ] **Step 4: Open/Merge PRs & Relaunch Live 4K `palito-dive`**

1. Run full `palito` test suite (`cargo test --features cuda`), push `feat/vlm-3d-mrope-deepstack`, open & merge PR on `natanloterio/palito` (human-readable PR description with benchmark table).
2. Update `palito-dive` `Cargo.lock` to the new `palito` `master` commit, commit & merge `palito-dive` PR, rebuild `--release --features "live cuda"`, and relaunch `palito-dive` live on the 4K Wayland desktop.
