# VLM 3D Spatial M-RoPE (`qwen2vl` & `qwen3vl`), `rope_delta` KV/RoPE Decoupling, and `DeepStack` Injection Design

**Date:** 2026-12-17
**Repositories:** `palito` (engine) + `palito-dive` (desktop agent hygiene)

## 1. Problem & Root-Cause Evidence

Live 4K (`3840x2160`) desktop runs of `palito-dive` with `UI-TARS-1.5-7B` (`general.architecture = "qwen2vl"`) and `Qwen3-VL-4B` (`general.architecture = "qwen3vl"`) showed accurate global semantic understanding (`Planner` recognized the Chrome icon in the bottom taskbar) paired with broken spatial grounding (`UI-TARS-1.5-7B` locked horizontal coordinate at `x = 530..531` and jumped vertically across `y = 494 -> 146 -> 685`).

A 4-scientist root-cause audit verified:
1. **1D RoPE instead of 3D M-RoPE:** `src/transformer.rs` treats `qwen2vl` as `qwen2` and `qwen3vl` as `qwen3`, ignoring `{arch}.rope.dimension_sections`. Both CPU and CUDA backends rotate all rotary pairs by scalar `pos = pos_0 + i` (`0..1295` for a `48x27` merged grid), scrambling vertical phase by `48` per row.
2. **Incompatible M-RoPE layouts between `qwen2vl` and `qwen3vl`:**
   - `qwen2vl` (`UI-TARS-1.5-7B`): `qwen2vl.rope.dimension_sections = [16, 24, 24, 0]` — **contiguous** NeoX sections: pairs `[0..s0) -> t`, `[s0..s0+s1) -> y`, `[s0+s1..s0+s1+s2) -> x`.
   - `qwen3vl` (`Qwen3-VL-4B`): `qwen3vl.rope.dimension_sections = [24, 20, 20, 0]` — **interleaved (`IMROPE`)** NeoX sections: for `pair < 3 * min(s1, s2)` (`60`), `pair % 3 == 0 -> t`, `pair % 3 == 1 -> y`, `pair % 3 == 2 -> x`; remaining pairs `>= 60 -> t` (generalized for arbitrary `[s0, s1, s2]`: interleave active axes round-robin while each axis has remaining quota).
3. **`kv_pos` vs `rope_pos` permanent offset (`rope_delta`):**
   - An image with merged grid `(grid_h, grid_w)` occupies `N = grid_h * grid_w` KV cache slots (`kv_pos`), where token `k = r * grid_w + c` receives 3D coordinates `(p_0, p_0 + r, p_0 + c)`.
   - Every subsequent token (`<|vision_end|>`, user prompt suffix, and all autoregressive decode steps) starts at logical RoPE position `p_0 + max(grid_h, grid_w)`, establishing a constant per-sequence offset `rope_delta += max(grid_h, grid_w) - (grid_h * grid_w)` such that `rope_pos = kv_pos + rope_delta`.
   - Because `rope_delta` is invariant during autoregressive decode, expanding CUDA Graph `DecodeState::control` (and `verify_control`) from `3` to `4` `i32`s (`[token, kv_pos, slot, rope_delta]`) keeps `greedy_finish` and all 86 attention kernels in `src/cuda/attention.cu` 100% untouched (`control[1] = kv_pos`), while decode RoPE kernels on M-RoPE models use `control[1] + control[3]`.
4. **Multi-chunk prefill slicing:** `prefill_chunks` in `src/lib.rs` and `src/slots/run.rs` slices large images (`1296` tokens) into `chunk_size` (`512`) sub-batches. Each sub-batch must carry `token_offset`, `total_tokens`, `grid_w`, `grid_h`, and `deepstack`, updating `rope_delta` once at the end of the image (`token_offset + sub_count == total_tokens`).
5. **`qwen3vl` DeepStack residual injection:** `Qwen3-VL-4B` sets `qwen3vl.n_deepstack_layers = 3`; `qwen_vl.rs` and `cuda_vit.rs` already compute `EncodedImage.deepstack` (`3` tensors of `[n_tokens, width]`), which must be preserved in `PromptChunk::Embeddings` and added to visual token hidden states at the end of decoder layers `l = 0, 1, 2` before layer `l + 1`'s input normalization.

## 2. Global Constraints

- **Zero new Cargo dependencies** in `palito` and `palito-dive`.
- **Zero compiler warnings** (`cargo check --all-targets` and `--features cuda`).
- **0.0% throughput regression** on pure-text LLMs (`Qwen3-8B`, `Qwen3-30B-A3B`, `Qwen3-0.6B`): gate all M-RoPE / offset / DeepStack execution behind `spec.mrope_sections.is_some()` / `!deepstack.is_empty()` so pure-text kernels and CUDA Graphs remain bit-for-bit identical to `origin/master`.
- **100% in-process Rust/CUDA** at runtime (no Python sidecars).
- **Mandatory pre-PR real-model performance benchmark gate** before opening a `palito` PR.

## 3. Mathematical Specification

### 3.1 Pair-to-Axis Mapping `mrope_pair_position(pair, pos_3d, sections, interleaved)`
Given `pos_3d = [p_t, p_y, p_x]` and `sections = [s_t, s_y, s_x]` with `s_t + s_y + s_x == rotary_dim / 2`:
- **Contiguous (`interleaved == false`, `qwen2vl`):**
  - `pair < s_t` -> `p_t`
  - `pair < s_t + s_y` -> `p_y`
  - otherwise -> `p_x`
- **Interleaved (`interleaved == true`, `qwen3vl` IMROPE):**
  - Match `llama.cpp` / HuggingFace `Qwen3VLRotaryEmbedding`:
    - If `pair % 3 == 1 && pair < 3 * s_y` -> `p_y`
    - Else if `pair % 3 == 2 && pair < 3 * s_x` -> `p_x`
    - Else -> `p_t`
  - When `s_t == 24, s_y == 20, s_x == 20` (`64` pairs): pairs `{1, 4, ..., 58}` (`20` pairs) get `p_y`, `{2, 5, ..., 59}` (`20` pairs) get `p_x`, and `{0, 3, ..., 57} ∪ {60, 61, 62, 63}` (`24` pairs) get `p_t`.
- **Text-token identity:** When `p_t == p_y == p_x == s`, `mrope_pair_position` returns `s` for every `pair` under both layouts, reducing bit-for-bit to standard 1D NeoX RoPE at scalar position `s`.

### 3.2 Visual Token Coordinates & Post-Image `rope_delta`
For an image of `total_tokens = grid_h * grid_w` starting at physical KV slot `img_kv_start = kv_pos - token_offset`:
- Base logical position: `p_0 = img_kv_start as i32 + rope_delta`.
- Visual token `global_idx = token_offset + i` (`0 <= global_idx < total_tokens`):
  - `r = (global_idx / grid_w) as i32`, `c = (global_idx % grid_w) as i32`
  - `pos_3d = [p_0, p_0 + r, p_0 + c]`
  - KV cache slot: `kv_pos + i`
- Upon completing the final sub-chunk (`token_offset + sub_count == total_tokens` with `grid_w > 0 && grid_h > 0 && grid_w * grid_h == total_tokens`):
  - `rope_delta += (grid_h.max(grid_w) as i32) - (total_tokens as i32)`.
- If `grid_w == 0 || grid_h == 0` (1D synthetic/non-spatial embeddings): fallback to 1D scalar `p = (kv_pos + i) as i32 + rope_delta` with `rope_delta` unchanged.

### 3.3 DeepStack Residual Injection
For `layer_idx < deepstack.len()`:
- After layer `layer_idx`'s FFN output has been added into the residual stream `x` (and **before** layer `layer_idx + 1`'s input RMSNorm — suppressing fused `combine_rmsnorm` on that layer in CUDA):
  - For each visual token `i` (`global_idx = token_offset + i`):
    `x[i] += deepstack[layer_idx][global_idx * width .. (global_idx + 1) * width]`.
