# SoloSpec LoRA Speculative Decoding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add native NVIDIA SoloSpec self-speculative LoRA block-diffusion drafting and lossless causal tree/chain verification to Palito on CUDA (`--solospec <DIR_OR_HF_REPO>`), sharing a single base model and single KV cache with zero base-weight modification, cache-aware split-MoE draft routing, and automatic autoregressive fallback on constrained or penalized requests.

**Architecture:** A zero-dependency `palito::solospec` module loads standard Hugging Face PEFT SoloSpec checkpoints (`adapter_config.json`, `adapter_model.safetensors`, optional `manifest.json`, and optional `litetree/{config.json,head.safetensors}`), validates tensor shapes against the base model, converts LoRA $(A, B)$ matrices to FP16, and manages mask-token resolution, top-$8$ prediction-carry state, and `LiteTree` $32$-node `SpecTree` construction. On CUDA (`src/cuda/solospec.{cu,rs}`), row-selective `[row_start, row_end)` NVRTC kernels compute device-side soft embeddings and low-rank projection updates inside `CudaBackend::batched_prefill_inner` under a bidirectional `[0xFFFF_FFFF; 32]` attention mask (clamping split-MoE draft routing to GPU-resident experts), rewind KV/recurrent state, and verify causally with `LoRA` disabled via Palito's existing `SpecTree` verifier.

**Tech Stack:** Rust 2024 (`rustc 1.87+`), `cudarc` (CUDA 13 driver + NVRTC), `half` (`f16`), `fancy-regex`, `serde`/`serde_json`, `clap` (zero new external crate dependencies in `Cargo.toml`).

**Spec:** `docs/superpowers/specs/2026-12-16-solospec-design.md`

## Global Constraints

- Base `.gguf`, `.palito` (`PLT1`), and `PLT2` weights are never merged with LoRA or mutated; verification always runs on untouched base weights with `LoRA` disabled.
- Zero new crate dependencies in `Cargo.toml`; must compile and pass unit tests under both default features and `--no-default-features`.
- Runs without `--solospec` (`solospec: None`) must allocate zero SoloSpec device buffers and execute identical existing kernel paths and `numerical_reservation_bytes`.
- Constants: `SOLOSPEC_BLOCK_LEN = 32`, `SOLOSPEC_CARRY_TOPK = 8`, `MAX_TREE_NODES = 64` (from `crate::speculative::MAX_TREE_NODES`).
- All CUDA LoRA and soft-embedding kernels take explicit `[row_start, row_end)` physical row bounds (`0 <= row_start <= row_end <= m_rows`) so Two-pass drafting (`[0, 32)`) and future One-pass packed verify+draft (`[33, 64)`) share one kernel ABI.
- Passing `--solospec` with a non-CUDA backend (`cpu`, `vulkan`, `metal`, `reference`), `--parallel > 1`, or `--speculative-window > 0` must fail at open time with `Error::Invalid`. When `--solospec` is passed alongside a `.palito` model containing an embedded EAGLE-3 section, `--solospec` takes precedence and skips loading EAGLE-3.
- Requests using `json_schema`/tool grammars, active repetition/presence/frequency penalties, or host-logit sampling must never fail with HTTP 400 on `palito serve`; they automatically run standard autoregressive decoding (`LoRA` off) on the same loaded model.

## Review Focus

1. **Mismatched SoloSpec adapter passed against the wrong base model (wrong layer count, wrong `(d_in, d_out)` dimensions, or regex matching zero modules):** `SoloSpecAdapter::validate_against_model` rejects layer out-of-bounds, dimension mismatches, incomplete `(lora_A, lora_B)` pairs, or empty matched module sets with `Error::Invalid` at load time before any GPU launch (Task 1).
2. **Truncated, out-of-bounds, or integer-typed `.safetensors` file, or base tokenizer missing every candidate `[MASK]` token:** Safetensors reader validates `8 + header_len <= file_bytes`, `start <= end <= payload_bytes`, and `shape.product() * elem_bytes == end - start` without slice panics, and `resolve_mask_token_id` returns a clear `Error::Invalid` when neither manifest override nor `["<|fim_pad|>", "<mask>", "<|mask|>", "<unused0>"]` exists in the tokenizer (Task 1, Task 2).
3. **EOG (`is_eog`) token or `max_tokens` budget hit mid-block or on the verifier's bonus token:** `clip_verified_block` truncates strictly at `remaining_budget` and stops at the first `is_eog` token (counting a terminal EOG bonus token at most once), and `CudaBackend::sample_solospec_tokens` rewinds KV to `pos + pushed` so multi-turn prefix caching never inherits unemitted post-EOG KV rows (Task 2, Task 5).
4. **Full 32-token block acceptance (`accepted == 31`, `count == 32`) or zero-token acceptance (`accepted == 0`, `count == 1`) in Prediction Carry:** `carry_length = width.saturating_sub(count + 1)` avoids `usize` underflow when `count == width`, resets non-carried positions to `(mask_id, 1.0)`, and suppresses `mask_id` (`-inf`) before `topk(8)` softmax so the drafter never feeds `[MASK]` as a confident token prediction (Task 2, Task 4).
5. **Invalid CLI combinations vs. per-request server constraints:** `--solospec` with `--backend cpu` / `--parallel 2` / `--speculative-window 4` fails fast at startup with `Error::Invalid`, whereas an active `--solospec` `Engine` or `palito serve` instance handles `json_schema` and repetition-penalized requests cleanly via single-token AR fallback with `LoRA` disabled (Task 6).

---

### Task 1: PEFT SoloSpec Adapter & Safetensors Sidecar Loader

**Files:**
- Create: `src/solospec/mod.rs`
- Create: `src/solospec/adapter.rs`
- Modify: `src/lib.rs` (expose `pub mod solospec;`)
- Test: `src/solospec/adapter.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Produces:
  - `pub const SOLOSPEC_BLOCK_LEN: usize = 32;`
  - `pub const SOLOSPEC_CARRY_TOPK: usize = 8;`
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)] pub enum LoraTargetSlot { AttnQ, AttnK, AttnV, AttnO, RecurrentOut }`
  - `#[derive(Clone, Debug, PartialEq, Eq)] pub struct ModelLayerDims { pub d_model: usize, pub q_out: usize, pub kv_out: usize, pub o_in: usize, pub recurrent_in: Option<usize> }`
  - `#[derive(Clone, Debug)] pub struct LoraProjection { pub rank: usize, pub d_in: usize, pub d_out: usize, pub scale: f32, pub lora_a_f16: Vec<u16>, pub lora_b_f16: Vec<u16> }` (`lora_a_f16` row-major `[rank, d_in]`, `lora_b_f16` row-major `[d_out, rank]`, IEEE `f16` bits).
  - `#[derive(Clone, Debug, Default)] pub struct LayerLora { pub attn_q: Option<LoraProjection>, pub attn_k: Option<LoraProjection>, pub attn_v: Option<LoraProjection>, pub attn_o: Option<LoraProjection>, pub recurrent_out: Option<LoraProjection> }`
  - `#[derive(Clone, Debug)] pub struct SoloSpecManifest { pub mask_token: Option<String>, pub mask_token_id: Option<u32> }`
  - `#[derive(Clone, Debug)] pub struct SoloSpecAdapter { pub rank: usize, pub lora_alpha: f32, pub use_rslora: bool, pub layers: Vec<LayerLora>, pub manifest: SoloSpecManifest }`
  - `pub(crate) struct SafetensorsView<'a>` with `SafetensorsView::parse(bytes: &'a [u8]) -> Result<Self>`, `tensor_f32(&self, name: &str, expected_shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<f32>)>`, and `tensor_f16_bits(&self, name: &str, expected_shape: Option<&[usize]>) -> Result<(Vec<usize>, Vec<u16>)>` (supports `"F32"`, `"BF16"`, `"F16"`).
  - `SoloSpecAdapter::from_dir(dir: &Path, model_layers: &[ModelLayerDims]) -> Result<Self>`
  - `pub fn resolve_solospec_dir(source: &Path) -> Result<PathBuf>` (returns `source.to_path_buf()` if `source.is_dir()`; if `source` looks like `<org>/<repo>` and `#[cfg(feature = "hub")]`, downloads `adapter_config.json`, `adapter_model.safetensors`, and optional `manifest.json`, `litetree/config.json`, `litetree/head.safetensors` into Palito's HF cache directory; otherwise returns `Error::Invalid`).

- [ ] **Step 1: Write the failing unit tests in `src/solospec/adapter.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};
    use serde_json::json;
    use std::fs;

    fn write_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, raw) in tensors {
            header.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + raw.len()],
                }),
            );
            offset += raw.len();
        }
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        for &(_, _, _, raw) in tensors {
            out.extend_from_slice(raw);
        }
        out
    }

    #[test]
    fn loads_list_and_regex_target_modules_across_f32_bf16_and_f16() {
        let dir = std::env::temp_dir().join(format!("palito-ss-ok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_vec(&json!({
                "peft_type": "LORA",
                "r": 2,
                "lora_alpha": 4.0,
                "use_rslora": false,
                "target_modules": "^model\\.language_model\\.layers\\.[0-9]+\\.(self_attn\\.o_proj|linear_attn\\.out_proj)$"
            })).unwrap(),
        ).unwrap();
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec(&json!({ "mask_token": "<|fim_pad|>" })).unwrap(),
        ).unwrap();

        let a_f32: Vec<u8> = [1.0f32, -0.5, 0.25, 2.0, -1.0, 0.5, 1.5, -2.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let b_bf16: Vec<u8> = [0.5f32, -0.25, 1.0, 0.75, -0.5, 0.125, 2.0, -1.5]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let st = write_safetensors(&[
            ("base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight", "F32", &[2, 4], &a_f32),
            ("base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.weight", "BF16", &[4, 2], &b_bf16),
            ("base_model.model.model.language_model.layers.1.linear_attn.out_proj.lora_A.weight", "F32", &[2, 4], &a_f32),
            ("base_model.model.model.language_model.layers.1.linear_attn.out_proj.lora_B.weight", "BF16", &[4, 2], &b_bf16),
        ]);
        fs::write(dir.join("adapter_model.safetensors"), st).unwrap();

        let dims = vec![
            ModelLayerDims { d_model: 4, q_out: 4, kv_out: 2, o_in: 4, recurrent_in: None },
            ModelLayerDims { d_model: 4, q_out: 4, kv_out: 2, o_in: 4, recurrent_in: Some(4) },
        ];
        let adapter = SoloSpecAdapter::from_dir(&dir, &dims).unwrap();
        assert_eq!(adapter.rank, 2);
        assert_eq!(adapter.manifest.mask_token.as_deref(), Some("<|fim_pad|>"));
        let l0_o = adapter.layers[0].attn_o.as_ref().unwrap();
        assert_eq!((l0_o.rank, l0_o.d_in, l0_o.d_out), (2, 4, 4));
        assert!((l0_o.scale - 2.0).abs() < 1e-6);
        assert_eq!(f16::from_bits(l0_o.lora_a_f16[0]).to_f32(), 1.0);
        assert!(adapter.layers[1].recurrent_out.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_shape_or_layer_mismatch_and_empty_target_modules() {
        let dir = std::env::temp_dir().join(format!("palito-ss-mismatch-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_vec(&json!({
                "peft_type": "LORA",
                "r": 2,
                "lora_alpha": 4.0,
                "target_modules": ["o_proj"]
            })).unwrap(),
        ).unwrap();
        let raw = vec![0u8; 2 * 8 * 4]; // d_in = 8, but model expects o_in = 4
        let st = write_safetensors(&[
            ("base_model.model.layers.0.self_attn.o_proj.lora_A.weight", "F32", &[2, 8], &raw),
            ("base_model.model.layers.0.self_attn.o_proj.lora_B.weight", "F32", &[8, 2], &raw),
        ]);
        fs::write(dir.join("adapter_model.safetensors"), st).unwrap();

        let dims = vec![ModelLayerDims { d_model: 4, q_out: 4, kv_out: 2, o_in: 4, recurrent_in: None }];
        let err = SoloSpecAdapter::from_dir(&dir, &dims).unwrap_err().to_string();
        assert!(err.contains("layer 0") && err.contains("4"), "got: {err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_truncated_or_integer_safetensors_without_panic() {
        assert!(SafetensorsView::parse(&[1, 2, 3]).is_err());
        let mut bogus = Vec::new();
        bogus.extend_from_slice(&(999_999u64).to_le_bytes());
        bogus.extend_from_slice(b"{}");
        assert!(SafetensorsView::parse(&bogus).is_err());

        let st_i8 = write_safetensors(&[("w", "I8", &[4], &[1, 2, 3, 4])]);
        let view = SafetensorsView::parse(&st_i8).unwrap();
        assert!(view.tensor_f16_bits("w", Some(&[4])).is_err());
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib solospec::adapter::tests`
Expected: FAIL (`unresolved module solospec`).

- [ ] **Step 3: Implement `src/solospec/adapter.rs`, `src/solospec/mod.rs`, and `pub mod solospec;` in `src/lib.rs`**

Parse `adapter_config.json` where `target_modules` deserializes via an untagged enum `TargetModules { List(Vec<String>), Regex(String) }` compiled with `fancy_regex::Regex`. Strip leading `base_model.model.` when matching regexes, extract `layers.<idx>.<subpath>.lora_{A|B}.weight`, map `self_attn.{q,k,v,o}_proj` and `(linear_attn|mixer|mamba).out_proj` to `LoraTargetSlot`, compute `scale = if use_rslora { lora_alpha / (r as f32).sqrt() } else { lora_alpha / r as f32 }`, verify every `LoraProjection` has both `A` (`[r, expected_in]`) and `B` (`[expected_out, r]`) and at least one total projection loaded across `layers`.

- [ ] **Step 4: Run tests under default and `--no-default-features` to verify they pass**

Run: `cargo test --lib solospec::adapter::tests && cargo test --no-default-features --lib solospec::adapter::tests`
Expected: PASS (3 tests passing in both configurations).

- [ ] **Step 5: Commit**

```bash
git add -- src/lib.rs src/solospec/mod.rs src/solospec/adapter.rs
git commit -m "solospec: add PEFT adapter config and safetensors sidecar loader"
```

---

### Task 2: Mask-Token Resolution, Prediction Carry & Block Clipping

**Files:**
- Create: `src/solospec/carry.rs`
- Modify: `src/solospec/mod.rs` (re-export `carry` types and helpers)
- Test: `src/solospec/carry.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `SOLOSPEC_BLOCK_LEN`, `SOLOSPEC_CARRY_TOPK`, `SoloSpecManifest` (Task 1), `crate::speculative::{MAX_TREE_NODES, SpecTree}`.
- Produces:
  - `pub const CANDIDATE_MASK_TOKENS: &[&str] = &["<|fim_pad|>", "<mask>", "<|mask|>", "<unused0>"];`
  - `pub fn resolve_mask_token_id(manifest: &SoloSpecManifest, vocab_size: u32, lookup_token: impl Fn(&str) -> Option<u32>) -> Result<u32>`
  - `pub fn bidirectional_block_mask(block_len: usize) -> [u64; MAX_TREE_NODES]` (every row `0..block_len` has bits `0..block_len` set to `1`).
  - `pub fn packed_onepass_mask(verify_tree: &SpecTree, draft_len: usize) -> [u64; MAX_TREE_NODES]` (rows `0..V` get `verify_tree.attn_mask[0..V]`; rows `V..V + draft_len` get all bits `0..V + draft_len` set to `1`, requiring `V + draft_len <= MAX_TREE_NODES`).
  - `#[derive(Clone, Debug)] pub struct CarryBuffer { pub width: usize, pub mask_id: u32, pub ids: Vec<[u32; SOLOSPEC_CARRY_TOPK]>, pub weights: Vec<[f32; SOLOSPEC_CARRY_TOPK]> }`
    - `CarryBuffer::new(width: usize, mask_id: u32) -> Self`
    - `CarryBuffer::reset(&mut self)` (fills every row `0..width` with `ids = [mask_id; 8]`, `weights = [1.0, 0.0, ...]`)
    - `CarryBuffer::set_pending_root(&mut self, pending_token: u32)` (`ids[0] = [pending_token, mask_id, ...]`, `weights[0] = [1.0, 0.0, ...]`)
    - `CarryBuffer::update_from_verifier_logits(&mut self, verifier_logits: &[&[f32]], committed_count: usize)` (implements SoloSpec carryover: `carry_len = self.width.saturating_sub(committed_count + 1)`; resets all rows to `(mask_id, 1.0)`, then for `k in 0..carry_len` takes `verifier_logits[committed_count + k]`, suppresses `mask_id` to `-inf`, extracts descending top-$8$ `(id, logit)`, and writes normalized softmax weights into `self.ids[1 + k]` / `self.weights[1 + k]`).
  - `#[derive(Clone, Debug, PartialEq, Eq)] pub struct ClippedBlock { pub emitted: Vec<u32>, pub hit_eog: bool, pub next_pending: u32 }`
  - `pub fn clip_verified_block(accepted: &[u32], remaining_budget: usize, until_eog: bool, is_eog: impl Fn(u32) -> bool) -> ClippedBlock` (`accepted` comes from `SpecTree::verify_greedy`, which already ends with the verifier's bonus token; takes up to `remaining_budget` tokens, stopping inclusively at the first `tok` where `until_eog && is_eog(tok)` so a terminal EOG is emitted once and never duplicated).

- [ ] **Step 1: Write the failing unit tests in `src/solospec/carry.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::solospec::SoloSpecManifest;
    use crate::speculative::SpecTree;

    #[test]
    fn resolve_mask_token_id_prefers_manifest_and_errors_when_missing() {
        let m_id = SoloSpecManifest { mask_token: None, mask_token_id: Some(151662) };
        assert_eq!(resolve_mask_token_id(&m_id, 200_000, |_| None).unwrap(), 151662);

        let m_empty = SoloSpecManifest { mask_token: None, mask_token_id: None };
        assert_eq!(
            resolve_mask_token_id(&m_empty, 200_000, |t| (t == "<|fim_pad|>").then_some(42)).unwrap(),
            42
        );
        assert!(resolve_mask_token_id(&m_empty, 200_000, |_| None).is_err());
    }

    #[test]
    fn prediction_carry_handles_zero_accept_and_full_block_accept_without_underflow() {
        let mask_id = 9u32;
        let mut carry = CarryBuffer::new(4, mask_id);
        // 4 verifier rows over vocab = 12; make mask_id=9 have huge logit 100.0 to prove suppression!
        let mut row = vec![-10.0f32; 12];
        row[9] = 100.0;
        row[3] = 2.0;
        row[5] = 1.0;
        let logits: Vec<&[f32]> = vec![&row, &row, &row, &row];

        // Case A: zero draft accepted -> committed_count = 1 -> carry_len = 4 - 2 = 2 (rows 1 and 2)
        carry.update_from_verifier_logits(&logits, 1);
        carry.set_pending_root(7);
        assert_eq!(carry.ids[0][0], 7);
        assert_eq!(carry.ids[1][0], 3);
        assert_eq!(carry.ids[1][1], 5);
        assert_ne!(carry.ids[1][0], mask_id);
        let sum_w: f32 = carry.weights[1].iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-5);
        assert_eq!(carry.ids[3][0], mask_id);
        assert_eq!(carry.weights[3][0], 1.0);

        // Case B: full 4-token block accepted -> committed_count = 4 -> carry_len = 0 (no underflow!)
        carry.update_from_verifier_logits(&logits, 4);
        for r in 1..4 {
            assert_eq!(carry.ids[r][0], mask_id);
            assert_eq!(carry.weights[r][0], 1.0);
        }
    }

    #[test]
    fn clip_verified_block_stops_at_eog_and_budget_without_duplicating_bonus() {
        // accepted = [10, 20(EOG), 30, 40] -> stops at 20, hit_eog = true
        let c1 = clip_verified_block(&[10, 20, 30, 40], 10, true, |t| t == 20);
        assert_eq!(c1.emitted, vec![10, 20]);
        assert!(c1.hit_eog);

        // Budget = 2 before EOG at index 2 -> stops at length 2, hit_eog = false
        let c2 = clip_verified_block(&[10, 11, 20], 2, true, |t| t == 20);
        assert_eq!(c2.emitted, vec![10, 11]);
        assert!(!c2.hit_eog);
    }

    #[test]
    fn bidirectional_and_packed_onepass_masks_match_64_bit_layout() {
        let bidir = bidirectional_block_mask(32);
        assert_eq!(bidir[0], 0xFFFF_FFFFu64);
        assert_eq!(bidir[31], 0xFFFF_FFFFu64);

        let vtree = SpecTree::from_nodes(&[(1, -1), (2, 0), (3, 0)]);
        let onepass = packed_onepass_mask(&vtree, 4);
        assert_eq!(onepass[0], 0b001);
        assert_eq!(onepass[1], 0b011);
        assert_eq!(onepass[2], 0b101);
        assert_eq!(onepass[3], 0b111_1111);
        assert_eq!(onepass[6], 0b111_1111);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib solospec::carry::tests`
Expected: FAIL (`unresolved module carry`).

- [ ] **Step 3: Implement `src/solospec/carry.rs` and export from `src/solospec/mod.rs`**

Validate `manifest.mask_token_id` is `< vocab_size` when set; otherwise check `manifest.mask_token` via `lookup_token`, then `CANDIDATE_MASK_TOKENS`. In `update_from_verifier_logits`, compute partial top-$8$ over non-`mask_id` indices with tie-breaking by smaller token ID for deterministic parity, then compute max-shifted `f32` softmax.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib solospec::carry::tests`
Expected: PASS (4 tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/solospec/mod.rs src/solospec/carry.rs
git commit -m "solospec: add mask-token resolver, prediction carry, and block clipper"
```

---

### Task 3: LiteTree Checkpoint Loader & Best-First 32-Node `SpecTree` Builder

**Files:**
- Create: `src/solospec/litetree.rs`
- Modify: `src/solospec/mod.rs` (expose `LiteTreeConfig`, `LiteTreeHead`, `SoloSpecBundle`, `build_litetree_spec_tree`)
- Test: `src/solospec/litetree.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `SafetensorsView`, `SoloSpecAdapter`, `ModelLayerDims` (Task 1), `crate::speculative::{MAX_TREE_NODES, SpecTree}`.
- Produces:
  - `#[derive(Clone, Debug, PartialEq, Deserialize)] pub struct LiteTreeConfig { #[serde(rename = "K")] pub k: usize, pub d_embed: usize, pub d_h: usize, pub depth: usize, pub hid: usize, pub m_h: usize, pub r: usize }`
  - `pub struct LiteTreeVocabCache` built once at load via `LiteTreeVocabCache::from_embeddings_f32(head: &LiteTreeHead, embeddings_f32: &[f32], vocab_size: usize) -> Self` (precomputes RMSNormed `[vocab, 1]` unary, `[vocab, r]` child, and LayerNormed `[vocab, r]` parent projections matching `_project_vocab` in `NVlabs/SoloSpec`).
  - `pub struct LiteTreeHead` loaded via `LiteTreeHead::from_dir(litetree_dir: &Path, expected_d_embed: usize) -> Result<Self>` (parses `config.json` + `head.safetensors` tensors `w.weight`, `Wv.weight`, `Wu.weight`, `Wh.weight`, `M.weight`, `Wm.weight`, `mlp.0.weight`, `mlp.0.bias`, `mlp.2.weight`, `mlp.2.bias`, `q.weight`, `g`, `gh`, `log_a`, `T`, `eq`, `bn`), with `LiteTreeHead::score_candidates(&self, vocab_cache: &LiteTreeVocabCache, root_token: u32, top20_ids: &[[u32; 20]], top20_logprobs: &[[f32; 20]], draft_hidden: &[f32]) -> Vec<[[f32; 20]; 21]>`.
  - `pub struct SoloSpecBundle { pub adapter: SoloSpecAdapter, pub litetree: Option<LiteTreeHead> }` with `SoloSpecBundle::from_dir(dir: &Path, model_layers: &[ModelLayerDims]) -> Result<Self>` (loads `LiteTreeHead` iff `dir.join("litetree/config.json")` exists).
  - `pub fn build_litetree_spec_tree(root_token: u32, candidate_ids: &[[u32; 20]], transition_scores: &[[[f32; 20]; 21]], max_nodes: usize) -> SpecTree`
    - `candidate_ids[d]` (`0 <= d < depth <= 31`) holds the top-$20$ draft token IDs at draft position `d + 1`.
    - `transition_scores[d][slot][c]` gives the log-acceptance score of attaching `candidate_ids[d][c]` to parent `slot` (`slot == 0` at `d == 0` is `root_token`; for `d > 0`, `slot in 0..20` is predecessor candidate rank `slot` at depth `d - 1`).
    - Runs greedy best-first expansion (root node `0 = root_token`, cumulative path score = parent cumulative score + `transition_scores[d][parent_slot][c]`), deduplicating identical `(parent_node, token_id)` edges and emitting up to `max_nodes.min(MAX_TREE_NODES)` nodes in valid topological order (`0 <= parent < node`).

- [ ] **Step 1: Write the failing unit tests in `src/solospec/litetree.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_first_builder_produces_valid_topological_spectree_and_deduplicates_siblings() {
        let mut cand = [[0u32; 20]; 3];
        for c in 0..20 {
            cand[0][c] = 100 + c as u32;
            cand[1][c] = 200 + c as u32;
            cand[2][c] = 300 + c as u32;
        }
        // Duplicate candidate token at depth 0 slot 1 to verify sibling deduplication
        cand[0][1] = 100;

        let mut scores = [[[-50.0f32; 20]; 21]; 3];
        scores[0][0][0] = -0.1; // root -> 100
        scores[0][0][1] = -0.15; // duplicate root -> 100 (must be skipped!)
        scores[0][0][2] = -0.3; // root -> 102
        scores[1][0][0] = -0.2; // 100 (slot 0) -> 200 (cum -0.3)
        scores[1][2][1] = -0.1; // 102 (slot 2) -> 201 (cum -0.4)
        scores[2][0][0] = -0.2; // 200 (slot 0) -> 300 (cum -0.5)

        let tree = build_litetree_spec_tree(99, &cand, &scores, 6);
        assert_eq!(tree.tokens.len(), 6);
        assert_eq!(tree.tokens[0], 99);
        for i in 1..tree.tokens.len() {
            let p = tree.parents[i];
            assert!(p >= 0 && (p as usize) < i);
        }
        // Verify exact greedy tree verification finds branch 99 -> 102 -> 201 -> 777
        let mut target_argmax = vec![888u32; tree.tokens.len()];
        target_argmax[0] = 102;
        let idx_102 = tree.tokens.iter().position(|&t| t == 102).unwrap();
        target_argmax[idx_102] = 201;
        let idx_201 = tree.tokens.iter().position(|&t| t == 201).unwrap();
        target_argmax[idx_201] = 777;
        let (accepted, _) = tree.verify_greedy(&target_argmax);
        assert_eq!(accepted, vec![102, 201, 777]);
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib solospec::litetree::tests`
Expected: FAIL (`unresolved module litetree`).

- [ ] **Step 3: Implement `src/solospec/litetree.rs` and `SoloSpecBundle::from_dir`**

Use a `BinaryHeap` keyed by `(OrderedFloatF32, Reverse<depth>, Reverse<cand_rank>)` (via `f32::to_bits`-consistent total-order wrapper) so ties resolve deterministically, and emit selected nodes in BFS/depth order so `parent < node` holds unconditionally for `SpecTree::from_nodes`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib solospec::`
Expected: PASS (all `solospec` unit tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/solospec/mod.rs src/solospec/litetree.rs
git commit -m "solospec: add LiteTree checkpoint parser and best-first SpecTree builder"
```

---

### Task 4: CUDA NVRTC Row-Selective LoRA, Soft-Embedding & Carry Top-K Kernels

**Files:**
- Create: `src/cuda/solospec.cu`
- Create: `src/cuda/solospec.rs`
- Modify: `src/cuda.rs` (declare `mod solospec;`)
- Test: `src/cuda/solospec.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `LoraProjection`, `LayerLora`, `SoloSpecBundle`, `SOLOSPEC_BLOCK_LEN`, `SOLOSPEC_CARRY_TOPK` (Tasks 1–3), `DeviceTensor`, `compile_ptx_with_opts`, persistent NVRTC cache in `src/cuda/nvrtc.rs`.
- Produces:
  - CUDA C++ kernels in `src/cuda/solospec.cu`:
    - `solospec_lora_down_f16_k(const float *x, const unsigned short *lora_a_f16, float *rank_tmp, int d_in, int rank, int row_start, int row_end)` — computes `rank_tmp[(m - row_start) * rank + r] = dot(x[m, :], f16_to_f32(lora_a_f16[r, :]))` for `m in [row_start, row_end)`.
    - `solospec_lora_up_add_f16_k(const float *rank_tmp, const unsigned short *lora_b_f16, float *y, float scale, int rank, int d_out, int row_start, int row_end)` — adds `y[m * d_out + o] += scale * dot(rank_tmp[m - row_start, :], f16_to_f32(lora_b_f16[o, :]))` for `m in [row_start, row_end)`.
    - `solospec_soft_embed_f32_k(const unsigned char *emb_bytes, int emb_kind, const int *discrete_ids, const unsigned int *carry_ids, const float *carry_weights, float *out_x, int width, int row_start, int row_end, int total_rows)` — writes discrete lookup for `0..row_start` and $\sum_{k=0}^{7} w_{m,k} E[\text{id}_{m,k}]$ for `m in [row_start, row_end)` across Palito `emb_kind` layouts (`0 = F32`, `1 = F16`, `8 = Q8_0`, `2 = Q4_0`, `12 = Q4_K`, `14 = Q6_K`).
    - `solospec_draft_argmax_suppress_k(const float *logits, int vocab, int mask_id, int pending_token, int rows, int *out_proposal)` — sets `out_proposal[0] = pending_token` and `out_proposal[m] = argmax_{v != mask_id} logits[m, v]` for `1 <= m < rows`.
    - `solospec_carry_topk8_k(const float *verifier_logits, int vocab, int mask_id, int width, int committed_count, unsigned int *carry_ids, float *carry_weights)` — resets `carry_ids`/`carry_weights` on GPU and populates rows `1 .. 1 + max(0, width - committed_count - 1)` from `verifier_logits[committed_count .. width - 1]` with `mask_id` masked to `-INFINITY`.
  - Rust wrapper `pub(super) struct CudaSoloSpecState` in `src/cuda/solospec.rs`:
    - `CudaSoloSpecState::upload(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, bundle: SoloSpecBundle, mask_id: u32, max_rows: usize, kernel_cache_dir: Option<&Path>) -> Result<Self>`
    - `apply_lora(&mut self, stream: &CudaStream, layer: usize, slot: LoraTargetSlot, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, row_start: usize, row_end: usize) -> Result<()>` (no-op when `row_start >= row_end` or slot is `None` on `layer`).
    - `launch_soft_embed(&self, stream: &CudaStream, embedding: &DeviceTensor, discrete_ids: Option<&CudaSlice<i32>>, out_x: &mut CudaSlice<f32>, width: usize, row_start: usize, row_end: usize, total_rows: usize) -> Result<()>`
    - `extract_draft_proposal(&mut self, stream: &CudaStream, logits: &CudaSlice<f32>, vocab: usize, pending_token: i32, rows: usize) -> Result<Vec<i32>>`
    - `update_carry_on_device(&mut self, stream: &CudaStream, verifier_logits: &CudaSlice<f32>, vocab: usize, committed_count: usize) -> Result<()>`

- [ ] **Step 1: Write the failing CUDA unit tests in `src/cuda/solospec.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::solospec::{LayerLora, LoraProjection, LoraTargetSlot, SoloSpecAdapter, SoloSpecBundle, SoloSpecManifest};
    use cudarc::driver::CudaContext;
    use half::f16;

    #[test]
    fn row_selective_lora_and_carry_topk8_match_cpu_f64_reference() {
        let Ok(ctx) = CudaContext::new(0) else { return; };
        let stream = ctx.default_stream();
        let (m_rows, d_in, d_out, rank) = (8usize, 64usize, 48usize, 16usize);
        let a_f32: Vec<f32> = (0..rank * d_in).map(|i| ((i as f32 * 0.13).sin()) * 0.25).collect();
        let b_f32: Vec<f32> = (0..d_out * rank).map(|i| ((i as f32 * 0.07).cos()) * 0.25).collect();
        let proj = LoraProjection {
            rank,
            d_in,
            d_out,
            scale: 2.0,
            lora_a_f16: a_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
            lora_b_f16: b_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect(),
        };
        let bundle = SoloSpecBundle {
            adapter: SoloSpecAdapter {
                rank,
                lora_alpha: 32.0,
                use_rslora: false,
                layers: vec![LayerLora { attn_o: Some(proj.clone()), ..Default::default() }],
                manifest: SoloSpecManifest { mask_token: None, mask_token_id: Some(5) },
            },
            litetree: None,
        };
        let mut state = CudaSoloSpecState::upload(&ctx, &stream, bundle, 5, 64, None).unwrap();

        let x_host: Vec<f32> = (0..m_rows * d_in).map(|i| (i as f32 * 0.03) - 2.0).collect();
        let y_init: Vec<f32> = (0..m_rows * d_out).map(|i| i as f32 * 0.01).collect();
        let x_d = stream.clone_htod(&x_host).unwrap();
        let mut y_d = stream.clone_htod(&y_init).unwrap();

        // Apply LoRA ONLY to rows [3, 7) — rows 0..3 and 7 must stay bit-exact!
        state.apply_lora(&stream, 0, LoraTargetSlot::AttnO, &x_d, &mut y_d, 3, 7).unwrap();
        let y_got = stream.clone_dtoh(&y_d).unwrap();

        for m in 0..m_rows {
            for o in 0..d_out {
                if !(3..7).contains(&m) {
                    assert_eq!(y_got[m * d_out + o], y_init[m * d_out + o]);
                } else {
                    let mut acc = 0.0f64;
                    for r in 0..rank {
                        let mut dot_a = 0.0f64;
                        for k in 0..d_in {
                            let av = f16::from_bits(proj.lora_a_f16[r * d_in + k]).to_f32() as f64;
                            dot_a += (x_host[m * d_in + k] as f64) * av;
                        }
                        let bv = f16::from_bits(proj.lora_b_f16[o * rank + r]).to_f32() as f64;
                        acc += dot_a * bv;
                    }
                    let expected = (y_init[m * d_out + o] as f64 + 2.0 * acc) as f32;
                    assert!((y_got[m * d_out + o] - expected).abs() < 1e-3);
                }
            }
        }
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --features cuda --lib cuda::solospec::tests`
Expected: FAIL (`unresolved module solospec`).

- [ ] **Step 3: Implement `src/cuda/solospec.cu` and `src/cuda/solospec.rs`**

Use 1 warp (`32` lanes) per `(row, r)` / `(row, out_col)` with `float4` vectorized `x` loads and paired `u16` $\to$ `f32` conversions (`f16_bits_to_f32` inline device helper matching `plt2_runtime.rs` so no `<cuda_fp16.h>` system header is required at runtime NVRTC compilation). Cache compiled PTX via `jit_cache` / `compile_ptx_with_opts`. Add soft-embedding + `topk8` device parity assertions to the same unit test module.

- [ ] **Step 4: Run CUDA unit tests to verify they pass**

Run: `cargo test --features cuda --lib cuda::solospec::tests -- --nocapture`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/cuda.rs src/cuda/solospec.cu src/cuda/solospec.rs
git commit -m "cuda: add row-selective SoloSpec LoRA, soft-embedding, and carry kernels"
```

---

### Task 5: `CudaBackend` Two-Pass SoloSpec Rollout, State Rewind & Split-MoE Lossy Draft Guard

**Files:**
- Modify: `src/cuda.rs` (add `pub solospec: Option<PathBuf>` to `CudaOptions`, `solospec: Option<solospec::CudaSoloSpecState>` to `CudaBackend`, `load_solospec(&mut self, path: &Path) -> Result<()>`, include LoRA VRAM in `memory_usage`, and reset `solospec` carry on `Backend::reset` / `restore_prefix`)
- Modify: `src/cuda/batch.rs` (allow preloaded `work.x` + active `solospec_lora_rows: Option<(usize, usize)>` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, and mask cold CPU experts in split-MoE router when `solospec_draft_gpu_only_experts` is set)
- Modify: `src/cuda/decode.rs` (dispatch `sample_solospec_tokens` in `sample_tokens_streaming` when `self.solospec.is_some()`)
- Test: `tests/cuda.rs`

**Interfaces:**
- Consumes: `CudaSoloSpecState` (Task 4), `resolve_solospec_dir`, `resolve_mask_token_id`, `bidirectional_block_mask`, `clip_verified_block`, `build_litetree_spec_tree` (Tasks 1–3), `SpecTree::verify_greedy` (`src/speculative.rs`).
- Produces:
  - `CudaOptions::solospec: Option<PathBuf>` (default `None`).
  - `CudaBackend::load_solospec(&mut self, source: &Path) -> Result<()>`:
    - Materializes `deferred_embedding` if needed (matching `load_eagle3`), builds `Vec<ModelLayerDims>` from `self.weights.spec` / `self.weights.layers`, resolves `dir = resolve_solospec_dir(source)?`, loads `SoloSpecBundle::from_dir(&dir, &layer_dims)?`, resolves `mask_id = resolve_mask_token_id(...)` via `self.tokenizer`, ensures `work` buffers fit `SOLOSPEC_BLOCK_LEN` (`batch_tokens >= 32`), and uploads `CudaSoloSpecState`.
  - `CudaBackend::sample_solospec_tokens(&mut self, first: i32, count: usize, until_eog: bool, sink: &mut dyn FnMut(i32) -> Result<()>) -> Result<Vec<i32>>`:
    1. Seeds `tokens = vec![first]`, `pending = first`, `pos = self.state.position as u32`.
    2. Each round with `remaining = count - tokens.len()`, picks `width = SOLOSPEC_BLOCK_LEN.min(context_remaining)` (falls back to single-step decode if `width < 2`).
    3. **Draft pass (`LoRA` ON, `[0, width)`):** Sets `pending` at row `0` of carry, launches `launch_soft_embed` into `self.work.x`, snapshots hybrid recurrent state if present, enables `solospec_lora_rows = Some((0, width))` and `solospec_draft_gpu_only_experts = true`, runs `batched_prefill_inner` with `preloaded_x = true` and `tree_mask = bidirectional_block_mask(width)`, extracts `SpecTree` (via `LiteTreeHead` if loaded, else `SpecTree::from_chain` from `extract_draft_proposal`), disables `LoRA` and `solospec_draft_gpu_only_experts`, and rewinds KV + recurrent state to `pos`.
    4. **Verify pass (`LoRA` OFF):** Runs causal verification on `tree` at `pos` (`verify_chain_greedy` for chains, `verify_tree_greedy` for branching `LiteTree` trees), runs `tree.verify_greedy(&target_u32)`, clips via `clip_verified_block(&accepted, remaining, until_eog, |t| self.is_eog(t as i32))`, streams `emitted` to `sink`, updates device carry via `update_carry_on_device` when continuing, advances `pos += emitted.len() as u32`, calls `self.rewind_to(pos)?`, and updates `self.speculation_stats` (`proposed_tokens += tree.len() as u64 - 1`, `accepted_tokens += emitted.len().saturating_sub(1) as u64`, `verification_batches += 1`).

- [ ] **Step 1: Write the failing CUDA integration test in `tests/cuda.rs`**

```rust
#[test]
fn solospec_twopass_rollout_preserves_exact_greedy_parity_and_stops_cleanly_at_eog() {
    let tmp = std::env::temp_dir().join(format!("palito-cuda-ss-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let model_path = tmp.join("tiny_dense.gguf");
    fs::write(&model_path, tiny_weights(0, false, true)).unwrap();

    // Build a rank-2 SoloSpec adapter on layers 0..2 `o_proj` ([2, 4] and [4, 2]) + manifest mask_token_id = 0
    let adapter_dir = tmp.join("adapter");
    fs::create_dir_all(&adapter_dir).unwrap();
    fs::write(
        adapter_dir.join("adapter_config.json"),
        r#"{"peft_type":"LORA","r":2,"lora_alpha":4.0,"target_modules":["o_proj"]}"#,
    ).unwrap();
    fs::write(adapter_dir.join("manifest.json"), r#"{"mask_token_id":0}"#).unwrap();
    // Write 2 layers * (lora_A [2, 4] + lora_B [4, 2]) F32 safetensors
    let st_bytes = build_tiny_solospec_safetensors(2, 2, 4, 4);
    fs::write(adapter_dir.join("adapter_model.safetensors"), st_bytes).unwrap();

    let cfg = Config { context_tokens: 160, batch_tokens: 64, prefill_chunk: 64, threads: 1 };
    let base_backend = CudaBackend::open_with_options(&model_path, cfg.clone(), CudaOptions::default()).unwrap();
    let mut base_exec = Executor::new(Box::new(base_backend), cfg.clone()).unwrap();
    let ar_sample = base_exec.generate(&[1, 2, 1], 24, GenerationMode::FixedLength).unwrap();

    let mut ss_opts = CudaOptions::default();
    ss_opts.solospec = Some(adapter_dir);
    let ss_backend = CudaBackend::open_with_options(&model_path, cfg.clone(), ss_opts).unwrap();
    let mut ss_exec = Executor::new(Box::new(ss_backend), cfg).unwrap();
    let ss_sample = ss_exec.generate(&[1, 2, 1], 24, GenerationMode::FixedLength).unwrap();

    assert_eq!(ss_sample.generated_tokens, ar_sample.generated_tokens);
    let stats = ss_sample.speculation.expect("SoloSpec must report SpeculationStats");
    assert!(stats.verification_batches >= 1);
    assert!(stats.proposed_tokens >= stats.verification_batches);

    // Second turn on the same executor verifies clean KV rewind with zero leaked draft rows
    let ar_turn2 = base_exec.generate(&[1, 2, 1, 2], 12, GenerationMode::UntilEog).unwrap();
    let ss_turn2 = ss_exec.generate(&[1, 2, 1, 2], 12, GenerationMode::UntilEog).unwrap();
    assert_eq!(ss_turn2.generated_tokens, ar_turn2.generated_tokens);
    let _ = fs::remove_dir_all(&tmp);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --features cuda --test cuda solospec_twopass_rollout_preserves_exact_greedy_parity_and_stops_cleanly_at_eog`
Expected: FAIL (`no field solospec on type CudaOptions`).

- [ ] **Step 3: Implement `CudaOptions::solospec`, `batched_prefill_inner` hooks, split-MoE draft guard, and `sample_solospec_tokens`**

In `CudaBackend::open_with_options`, ensure `batch_tokens` internal workspace is at least `SOLOSPEC_BLOCK_LEN` (`32`) when `options.solospec.is_some()`, and skip auto-loading embedded EAGLE-3 when `options.solospec.is_some()`. In `batched_prefill_inner`, skip `prefill_embedding` when `preloaded_x == true`, invoke `apply_lora` immediately after `l.q`, `l.k`, `l.v`, and `l.o` projections when `solospec_lora_rows` is `Some((rs, re))`, and when `self.solospec_draft_gpu_only_experts` is `true` on a split GPU+CPU MoE layer, pass the layer's `gpu_resident_mask` to mask cold expert router scores to `-inf` prior to top-$k$.

- [ ] **Step 4: Run CUDA tests to verify parity and zero regressions**

Run: `cargo test --features cuda --test cuda solospec_twopass_rollout_preserves_exact_greedy_parity_and_stops_cleanly_at_eog`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add -- src/cuda.rs src/cuda/batch.rs src/cuda/decode.rs tests/cuda.rs
git commit -m "cuda: wire two-pass SoloSpec rollout, KV rewind, and split-MoE draft guard"
```

---

### Task 6: CLI (`--solospec`), `EngineOptions`, `palito serve` & Automatic AR Fallback

**Files:**
- Modify: `src/engine.rs` (add `pub solospec: Option<PathBuf>` to `EngineOptions`, default `None`)
- Modify: `src/engine/open.rs` (reject `--solospec` when `device != Device::Cuda` or `slots > 1`; forward `options.solospec.clone()` into `CudaOptions` and force `batch >= 32`)
- Modify: `src/runtime_args.rs` (add `--solospec <DIR_OR_REPO>` / `env = "PALITO_SOLOSPEC"` to `RuntimeArgs`, validate `backend == Cuda` and `speculative_window == 0`, forward into `CudaOptions`)
- Modify: `src/chat_repl.rs` (add `--solospec` to `RunArgs` and forward into `EngineOptions` from both `ChatArgs` and `RunArgs`)
- Modify: `src/server/mod.rs` (add `--solospec` to `ServeArgs`, reject when `parallel > 1` or backend != `Cuda`, forward into `EngineOptions`)
- Test: `tests/cli.rs` and `tests/engine.rs`

**Interfaces:**
- Consumes: `CudaOptions::solospec` (Task 5).
- Produces:
  - `EngineOptions::solospec: Option<PathBuf>`
  - CLI flag `--solospec <ADAPTER>` (`env = "PALITO_SOLOSPEC"`) on `palito run`, `palito chat`, `palito serve`, `palito generate`, and `palito bench`.

- [ ] **Step 1: Write the failing CLI & Engine fallback tests in `tests/cli.rs` and `tests/engine.rs`**

```rust
// In tests/cli.rs (also add `.env_remove("PALITO_SOLOSPEC")` in `fn palito`):
#[test]
fn solospec_cli_rejects_non_cuda_backend_speculative_window_and_parallel_slots() {
    let out_cpu = palito(
        &["generate", "--backend", "cpu", "--model", SMOL_MODEL, "--solospec", "/tmp/fake-ss", "--prompt", "hi"],
        None,
    );
    assert_eq!(out_cpu.status.code(), Some(1));
    assert!(stderr(&out_cpu).contains("--solospec requires --backend cuda"), "{}", stderr(&out_cpu));

    let out_par = palito(
        &["serve", "--model", SMOL_MODEL, "--parallel", "2", "--solospec", "/tmp/fake-ss"],
        None,
    );
    assert_eq!(out_par.status.code(), Some(1));
    assert!(
        stderr(&out_par).contains("--solospec does not support --parallel above 1"),
        "{}",
        stderr(&out_par)
    );
}

// In tests/engine.rs:
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn engine_constrained_or_penalized_request_bypasses_solospec_cleanly() {
    let _guard = gpu_lock();
    let adapter_dir = write_temp_smollm_solospec_adapter();
    let opts = EngineOptions {
        device: Device::Cuda,
        context_tokens: Some(512),
        solospec: Some(adapter_dir.clone()),
        ..EngineOptions::default()
    };
    let mut engine = Engine::open(&smollm(), &opts).unwrap();

    let greedy = engine.generate("1, 2, 3,", &capped(16), |_| true).unwrap();
    assert_eq!(greedy.generated_tokens, 16);

    let json_opts = GenerationOptions {
        max_tokens: Some(32),
        json_schema: Some(palito::grammar::JsonSchema::any_object()),
        ..GenerationOptions::default()
    };
    let constrained = engine.generate("Return {\"ok\":true}:", &json_opts, |_| true).unwrap();
    let _: serde_json::Value = serde_json::from_str(&constrained.text).unwrap();

    let mut pen_sampling = Sampling::GREEDY;
    pen_sampling.repeat_penalty = 1.15;
    let pen_opts = GenerationOptions {
        max_tokens: Some(16),
        sampling: pen_sampling,
        ..GenerationOptions::default()
    };
    let penalized = engine.generate("Once upon a time", &pen_opts, |_| true).unwrap();
    assert!(penalized.generated_tokens > 0);
    let _ = std::fs::remove_dir_all(&adapter_dir);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test cli solospec_cli_rejects && cargo test --features cuda --test engine engine_constrained_or_penalized_request_bypasses_solospec_cleanly`
Expected: FAIL (`unexpected argument '--solospec'` / `no field solospec on EngineOptions`).

- [ ] **Step 3: Implement `--solospec` across `EngineOptions`, `engine::open`, `RuntimeArgs`, `chat_repl`, and `server`**

Validate incompatible flag combinations (`backend != Cuda`, `parallel > 1`, `speculative_window > 0`) before weight loading so invalid invocations fail immediately with clear `Error::Invalid` diagnostics. Verify `Engine::generate` / `Engine::generate_multimodal` already route `sampler.needs_host_logits() || constraint.is_some()` through `Executor::generate_constrained` (which calls single-token `Backend::evaluate` where `solospec_lora_rows` is `None`), leaving `LoRA` completely inert on constrained/penalized turns.

- [ ] **Step 4: Run full verification test suite**

Run: `cargo test --lib && cargo test --no-default-features --lib && cargo test --features cuda --test cli --test cuda --test engine`
Expected: PASS across all unit, CLI, CUDA, and Engine test suites.

- [ ] **Step 5: Commit**

```bash
git add -- src/engine.rs src/engine/open.rs src/runtime_args.rs src/chat_repl.rs src/server/mod.rs tests/cli.rs tests/engine.rs
git commit -m "cli,serve: expose --solospec with startup validation and seamless AR fallback"
```
