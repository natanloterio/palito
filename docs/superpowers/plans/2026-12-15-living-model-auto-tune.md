# Living Model Runtime (Usage-Driven 1-Bit Auto-Tuning) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a usage-driven auto-tuning runtime in `palito` that monitors MoE expert hits and dense channel activation energy during execution, compresses cold MoE experts and cold 256-column dense blocks to 1-bit in an Active Overlay to free RAM and speed up matmuls, and preserves the read-only Vault `.gguf` on disk for instant reset or surgical on-the-fly auto-healing.

**Architecture:** A new `palito::autotune` subsystem pairs a read-only base `.gguf` Vault (verified by a 64-bit FNV-1a header/size `VaultFingerprint`) with two atomic binary sidecars: `.autotune.stats` (`TelemetryStore` tracking MoE router hits and 4 per-layer activation-energy domains) and `.autotune.overlay` (`OverlayFile` holding rank-1 scaled `Bit1Matrix` 1-bit slabs). `CpuBackend` wraps layer projections in `AdaptiveDense` / `AdaptiveMoe` (zero-overhead pass-through when untuned, contiguous hot-GGUF + cold-`Bit1Matrix` split when tuned), runs idle auto-tuning at request boundaries, and surgically reads individual spiked blocks/experts back from the Vault when domain shifts occur.

**Tech Stack:** Rust 2024 (`rustc 1.87+`), `half` (`f16`), `rayon`, `clap`, `serde`/`serde_json`, `x86_64` `AVX2 + FMA` intrinsics with portable scalar fallback (zero new external crate dependencies).

**Spec:** `docs/superpowers/specs/2026-12-15-living-model-auto-tune-design.md`

## Scope Note

Phase 1 (this plan) delivers the complete end-to-end Living Model architecture: Vault fingerprinting, telemetry sidecar, rank-1 scaled 1-bit codec (`Bit1Matrix`), binary overlay, surgical Vault reader, `CpuBackend` live telemetry + idle tuning + auto-healing, and CLI (`--auto-tune`, `palito tune`, `palito reset`). Native GPU shader overlays (`CUDA`, `Metal`, `Vulkan`) and `.palito` (`PLT1`/`PLT2`) container re-quantization are scoped to a separate Phase 2 plan built on the exact sidecar formats introduced here.

## Global Constraints

- Base `.gguf` files are strictly read-only Vaults; no code path may open the model file with write or truncate flags.
- Must compile and pass tests under both default features and `--no-default-features` with zero new dependencies in `Cargo.toml`.
- Dense block tuning operates strictly at `BIT1_BLOCK_COLS = 256` boundaries on 2D matrices with `width >= 512` and `width % 256 == 0`.
- Sensitive tensors (`token_embd.weight`, `output.weight`, `*.norm.weight`, `*bias*`, `*.ffn_gate_inp.weight`) are never quantized to 1-bit.
- Runs without `--auto-tune` (`CpuOptions::auto_tune == None`) must execute the exact existing `Tensor::multiply_*` fast paths with zero sidecar I/O and unchanged `MemoryUsage::numerical_reservation_bytes`.
- Sidecar files embed `VaultFingerprint { file_bytes, header_hash }` (64-bit FNV-1a over file byte length + first `65536` bytes) and write atomically via `<target>.tmp.<pid>` + `std::fs::rename`.
- Passing `--auto-tune` with a non-CPU backend (`cuda`, `vulkan`, `metal`, `reference`) or a `.palito` (`PLT1`/`PLT2`) file must fail explicitly with `Error::Invalid` rather than silently ignoring `--auto-tune`.
- Commits use explicit file paths (`git add -- <paths>`); never stage `models/`.

## Review Focus

1. **Base `.gguf` Vault file replaced or modified while stale `.autotune.stats` or `.autotune.overlay` files remain alongside it:** `VaultFingerprint` mismatch is rejected by `load_verified` and `palito tune`, while `CpuBackend::open_with_options` ignores stale overlays and starts cleanly from Vault weights (Task 1, Task 5).
2. **Model contains projections with `width < 512` or `width % 256 != 0`, alongside eligible $\ge 512$-column matrices and sensitive tensors:** `tune_model` skips narrow/unaligned matrices and sensitive tensors (`token_embd`, norms, routers, `output`) without error while still tuning eligible layers (Task 4).
3. **`palito tune` runs before `min_tokens` telemetry is recorded, or cold channels have zero recorded energy ($\sum x_j^2 = 0$):** `tune_model` returns a clear `Error::Invalid` naming observed vs required tokens when `total_tokens < min_tokens`, and `Bit1Matrix::quantize` falls back to uniform magnitude weighting with finite `f16` scales when `col_energy` is all zeros (Task 2, Task 4).
4. **Model resides in a read-only directory or a sidecar file is truncated:** `PALITO_AUTOTUNE_DIR` redirects sidecars to a writable directory keyed by `<stem>-<header_hash:016x>`, and truncated `.autotune.stats` / `.autotune.overlay` files fail cleanly with `Error::Invalid` without panicking (Task 1, Task 3).
5. **Vault `.gguf` is moved or unreadable mid-session when a domain-shift spike triggers Auto-Heal:** `CpuBackend` catches the Vault I/O error during auto-heal, keeps serving valid tokens from the in-memory `Bit1Matrix` cold weights without aborting `evaluate`, and preserves live state (Task 5).

---

### Task 1: Vault Fingerprinting, Sidecar Paths, and Telemetry Store

**Files:**
- Create: `src/autotune/mod.rs`
- Create: `src/autotune/telemetry.rs`
- Modify: `src/lib.rs` (expose `pub mod autotune;`)
- Test: `src/autotune/telemetry.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Produces:
  - `pub const BIT1_BLOCK_COLS: usize = 256;`
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct VaultFingerprint { pub file_bytes: u64, pub header_hash: u64 }`
  - `VaultFingerprint::from_file(path: &Path) -> Result<Self>` (FNV-1a 64-bit `0xcbf29ce484222325` / prime `0x100000001b3` over `file_bytes.to_le_bytes()` followed by up to the first `65536` bytes of `path`).
  - `#[derive(Clone, Debug, PartialEq, Eq)] pub struct SidecarPaths { pub stats: PathBuf, pub overlay: PathBuf }`
  - `pub fn sidecar_paths(model_path: &Path) -> Result<SidecarPaths>` (default: `<model_path>.autotune.stats` and `<model_path>.autotune.overlay`; when `PALITO_AUTOTUNE_DIR` is set and non-empty, computes `VaultFingerprint::from_file(model_path)` if `model_path` exists—or hashes canonical path string if missing—and places `<file_stem>-<header_hash:016x>.autotune.{stats,overlay}` inside `PALITO_AUTOTUNE_DIR`).
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum InputDomain { AttnNorm = 0, AttnOut = 1, FfnNorm = 2, FfnDown = 3 }`
  - `#[derive(Clone, Debug, PartialEq, Eq)] pub struct LayerTelemetrySpec { pub attn_norm_cols: usize, pub attn_out_cols: usize, pub ffn_norm_cols: usize, pub ffn_down_cols: usize, pub experts: usize }`
  - `pub struct TelemetryStore` with magic `b"PLTTEL01"` and version `1u32`:
    - `TelemetryStore::new(fingerprint: VaultFingerprint, specs: &[LayerTelemetrySpec], heal_window_tokens: u32) -> Self`
    - `TelemetryStore::load_verified(path: &Path, expected: &VaultFingerprint) -> Result<Self>`
    - `TelemetryStore::save_atomic(&self, path: &Path) -> Result<()>`
    - `TelemetryStore::record_domain_batch(&mut self, layer: usize, domain: InputDomain, activations: &[f32], cols: usize, tokens: usize)`
    - `TelemetryStore::record_moe_hits(&mut self, layer: usize, routed_experts: &[usize])`
    - `TelemetryStore::finish_tokens(&mut self, tokens: usize) -> bool` (increments `total_tokens` and `recent_tokens`; returns `true` iff `heal_window_tokens > 0 && recent_tokens >= heal_window_tokens as u64`)
    - `TelemetryStore::reset_recent_window(&mut self)`
    - `TelemetryStore::total_tokens(&self) -> u64`
    - `TelemetryStore::domain_energy(&self, layer: usize, domain: InputDomain) -> &[f64]`
    - `TelemetryStore::recent_domain_energy(&self, layer: usize, domain: InputDomain) -> &[f32]`
    - `TelemetryStore::expert_hits(&self, layer: usize) -> &[u64]`
    - `TelemetryStore::recent_expert_hits(&self, layer: usize) -> &[u32]`
  - `pub struct AsyncTelemetrySink` with `spawn(path: PathBuf) -> Self`, `submit_snapshot(&self, store: &TelemetryStore)` (non-blocking `try_send` over a capacity-1 `mpsc::sync_channel` so slow disks never stall inference), and `flush_sync(&self, store: &TelemetryStore) -> Result<()>`.

- [ ] **Step 1: Write the failing tests in `src/autotune/telemetry.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::{VaultFingerprint, sidecar_paths_in_dir};
    use std::fs;

    fn temp_file(name: &str, contents: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("palito-tel-{}-{name}", std::process::id()));
        fs::write(&p, contents).unwrap();
        p
    }

    #[test]
    fn accumulates_domain_energy_moe_hits_and_roundtrips_atomically() {
        let vault = temp_file("vault_ok.gguf", &[42u8; 1024]);
        let stats_path = vault.with_extension("gguf.autotune.stats");
        let fp = VaultFingerprint::from_file(&vault).unwrap();
        let specs = [LayerTelemetrySpec {
            attn_norm_cols: 4,
            attn_out_cols: 4,
            ffn_norm_cols: 4,
            ffn_down_cols: 8,
            experts: 4,
        }];
        let mut store = TelemetryStore::new(fp, &specs, 4);
        // 2 tokens, 4 cols: token 0 = [1, 2, 0, -1], token 1 = [3, 0, 1, 2]
        store.record_domain_batch(
            0,
            InputDomain::AttnNorm,
            &[1.0, 2.0, 0.0, -1.0, 3.0, 0.0, 1.0, 2.0],
            4,
            2,
        );
        store.record_moe_hits(0, &[1, 3, 1]);
        assert!(!store.finish_tokens(2));
        assert!(store.finish_tokens(2));
        assert_eq!(store.total_tokens(), 4);
        assert_eq!(store.domain_energy(0, InputDomain::AttnNorm), &[10.0, 4.0, 1.0, 5.0]);
        assert_eq!(store.recent_domain_energy(0, InputDomain::AttnNorm), &[10.0, 4.0, 1.0, 5.0]);
        assert_eq!(store.expert_hits(0), &[0, 2, 0, 1]);
        assert_eq!(store.recent_expert_hits(0), &[0, 2, 0, 1]);

        store.save_atomic(&stats_path).unwrap();
        let loaded = TelemetryStore::load_verified(&stats_path, &fp).unwrap();
        assert_eq!(loaded.total_tokens(), 4);
        assert_eq!(loaded.domain_energy(0, InputDomain::AttnNorm), &[10.0, 4.0, 1.0, 5.0]);
        assert_eq!(loaded.expert_hits(0), &[0, 2, 0, 1]);

        store.reset_recent_window();
        assert_eq!(store.recent_expert_hits(0), &[0, 0, 0, 0]);
        assert_eq!(store.expert_hits(0), &[0, 2, 0, 1]);

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_file(&stats_path);
    }

    #[test]
    fn rejects_mismatched_vault_fingerprint() {
        let vault = temp_file("vault_fp.gguf", b"GGUF-original-weights");
        let stats_path = vault.with_extension("gguf.autotune.stats");
        let fp1 = VaultFingerprint::from_file(&vault).unwrap();
        let store = TelemetryStore::new(
            fp1,
            &[LayerTelemetrySpec {
                attn_norm_cols: 4,
                attn_out_cols: 4,
                ffn_norm_cols: 4,
                ffn_down_cols: 4,
                experts: 0,
            }],
            128,
        );
        store.save_atomic(&stats_path).unwrap();

        fs::write(&vault, b"GGUF-replaced-weights-different").unwrap();
        let fp2 = VaultFingerprint::from_file(&vault).unwrap();
        assert_ne!(fp1, fp2);
        let err = TelemetryStore::load_verified(&stats_path, &fp2).unwrap_err();
        assert!(err.to_string().contains("Vault fingerprint mismatch"), "{err}");

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_file(&stats_path);
    }

    #[test]
    fn redirects_sidecars_via_env_and_rejects_truncated_stats() {
        let vault = temp_file("readonly_model.gguf", b"GGUF-readonly");
        let custom_dir = std::env::temp_dir().join(format!("palito-ro-dir-{}", std::process::id()));
        fs::create_dir_all(&custom_dir).unwrap();
        let fp = VaultFingerprint::from_file(&vault).unwrap();
        let paths = sidecar_paths_in_dir(&vault, Some(&custom_dir)).unwrap();
        assert!(paths.stats.starts_with(&custom_dir));
        assert!(paths.overlay.starts_with(&custom_dir));

        fs::write(&paths.stats, b"PLTTEL01\x01").unwrap();
        let err = TelemetryStore::load_verified(&paths.stats, &fp).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_dir_all(&custom_dir);
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib autotune::telemetry::tests`
Expected: FAIL (module `autotune` does not exist yet).

- [ ] **Step 3: Implement `src/autotune/mod.rs`, `src/autotune/telemetry.rs`, and wire `pub mod autotune;` in `src/lib.rs`**

Expose both `pub fn sidecar_paths(model_path: &Path) -> Result<SidecarPaths>` (reading `std::env::var_os("PALITO_AUTOTUNE_DIR")`) and helper `pub(crate) fn sidecar_paths_in_dir(model_path: &Path, override_dir: Option<&Path>) -> Result<SidecarPaths>` so unit tests never mutate process-global env vars. Binary format of `PLTTEL01`: `magic: [u8; 8]`, `version: u32`, `file_bytes: u64`, `header_hash: u64`, `total_tokens: u64`, `heal_window_tokens: u32`, `layer_count: u32`, followed per layer by `(attn_norm_cols, attn_out_cols, ffn_norm_cols, ffn_down_cols, experts): [u32; 5]`, the 4 `f64` energy slices in little-endian, and `experts` `u64` hit counts. Reject non-finite `f64` values or trailing/missing bytes with `Error::Invalid`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib autotune::telemetry::tests`
Expected: PASS (3 tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/lib.rs src/autotune/mod.rs src/autotune/telemetry.rs
git commit -m "add Vault fingerprinting and binary autotune telemetry store"
```

---

### Task 2: Calibration-Aware 1-Bit Block Codec & SIMD Kernels (`Bit1Matrix`)

**Files:**
- Create: `src/autotune/bit1.rs`
- Modify: `src/autotune/mod.rs` (expose `pub mod bit1;`)
- Test: `src/autotune/bit1.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `crate::autotune::BIT1_BLOCK_COLS` (`256`), `crate::{Error, Result}`, `half::f16`.
- Produces:
  - `#[derive(Clone, Debug, PartialEq, Eq)] pub struct Bit1Matrix` representing `[cols, rows]` (`cols % 256 == 0`) with rank-1 scaled binary approximation $\hat{W}_{r,c} = \alpha_{r, \lfloor c / 256 \rfloor} \cdot S_{r,c} \cdot \gamma_c$:
    - `Bit1Matrix::quantize(weights: &[f32], cols: usize, rows: usize, col_energy: &[f64]) -> Result<Self>`
    - `Bit1Matrix::multiply(&self, input: &[f32], count: usize, output: &mut [f32])`
    - `Bit1Matrix::multiply_add(&self, input: &[f32], count: usize, output: &mut [f32])`
    - `Bit1Matrix::extract_subblocks(&self, keep_positions: &[usize]) -> Self`
    - `Bit1Matrix::encode(&self, out: &mut Vec<u8>)`
    - `Bit1Matrix::decode(bytes: &[u8], cols: usize, rows: usize) -> Result<(Self, usize)>`
    - `Bit1Matrix::cols(&self) -> usize`, `Bit1Matrix::rows(&self) -> usize`, `Bit1Matrix::allocated_bytes(&self) -> u64`

- [ ] **Step 1: Write the failing tests in `src/autotune/bit1.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_on_rank1_signed_matrix_and_avx2_matches_scalar() {
        let cols = 512usize;
        let rows = 16usize;
        let row_factors: Vec<f32> = (0..rows * 2).map(|i| 0.25 + (i as f32) * 0.1).collect();
        let col_factors: Vec<f32> = (0..cols).map(|c| 0.5 + ((c % 17) as f32) * 0.05).collect();
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let sign = if (r * 7 + c * 13) % 3 == 0 { -1.0 } else { 1.0 };
                weights[r * cols + c] = row_factors[r * 2 + c / 256] * sign * col_factors[c];
            }
        }
        let energy: Vec<f64> = (0..cols).map(|c| 1.0 + (c % 5) as f64).collect();
        let bit1 = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        // ~1.07 bpw vs 32 bpw F32
        assert!(bit1.allocated_bytes() < (rows * cols / 6) as u64);

        let input: Vec<f32> = (0..2 * cols).map(|i| ((i as f32) * 0.03).sin()).collect();
        let mut ref_out = vec![0.0f32; 2 * rows];
        for t in 0..2 {
            for r in 0..rows {
                ref_out[t * rows + r] = (0..cols)
                    .map(|c| weights[r * cols + c] * input[t * cols + c])
                    .sum();
            }
        }
        let mut got = vec![0.0f32; 2 * rows];
        bit1.multiply(&input, 2, &mut got);
        for (a, b) in got.iter().zip(&ref_out) {
            assert!((a - b).abs() < 0.08, "got {a} vs ref {b}");
        }

        let mut scalar_out = vec![1.5f32; 2 * rows];
        let mut simd_out = vec![1.5f32; 2 * rows];
        bit1.multiply_add_scalar(&input, 2, &mut scalar_out);
        bit1.multiply_add(&input, 2, &mut simd_out);
        for (a, b) in simd_out.iter().zip(&scalar_out) {
            assert!((a - b).abs() < 1e-4, "simd {a} vs scalar {b}");
        }
    }

    #[test]
    fn quantize_handles_zero_channel_energy_without_nan() {
        let cols = 256usize;
        let rows = 4usize;
        let weights: Vec<f32> = (0..rows * cols).map(|i| (i as f32 - 500.0) * 0.001).collect();
        let zero_energy = vec![0.0f64; cols];
        let bit1 = Bit1Matrix::quantize(&weights, cols, rows, &zero_energy).unwrap();

        let mut buf = Vec::new();
        bit1.encode(&mut buf);
        let (decoded, used) = Bit1Matrix::decode(&buf, cols, rows).unwrap();
        assert_eq!(used, buf.len());
        assert_eq!(decoded, bit1);

        let mut out = vec![0.0f32; rows];
        decoded.multiply(&vec![1.0f32; cols], 1, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn extract_subblocks_keeps_selected_256_col_slabs() {
        let cols = 512usize;
        let rows = 4usize;
        let weights: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17).cos()).collect();
        let energy = vec![1.0f64; cols];
        let full = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        let second = full.extract_subblocks(&[1]);
        assert_eq!(second.cols(), 256);
        assert_eq!(second.rows(), 4);

        let mut x_full = vec![0.0f32; 512];
        for c in 256..512 {
            x_full[c] = (c as f32) * 0.01;
        }
        let mut out_full = vec![0.0f32; rows];
        let mut out_sub = vec![0.0f32; rows];
        full.multiply(&x_full, 1, &mut out_full);
        second.multiply(&x_full[256..512], 1, &mut out_sub);
        for (a, b) in out_full.iter().zip(&out_sub) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib autotune::bit1::tests`
Expected: FAIL (module `bit1` does not exist yet).

- [ ] **Step 3: Implement `Bit1Matrix` in `src/autotune/bit1.rs`**

Quantization algorithm for `[cols, rows]` (`weights` laid out row-major `[rows, cols]`, matching `Tensor::to_f32_vec()`):
1. Validate `cols > 0 && cols.is_multiple_of(BIT1_BLOCK_COLS) && rows > 0`, `weights.len() == rows * cols`, and `col_energy.len() == cols`.
2. Effective weights $e_c = \text{if } \max_j(\text{col\_energy}[j]) > 0 \{ \text{col\_energy}[c].\max(0.0) + 10^{-8} \} \text{ else } \{ 1.0 \}$.
3. Pack sign bit $k \in 0..8$ into byte `signs[r * (cols / 8) + c / 8] |= ((w >= 0.0) as u8) << k`.
4. Initialize $\gamma_c = \left(\frac{1}{\text{rows}}\sum_r |W_{r,c}|\right).\max(10^{-6})$, normalized per 256-column block so $\frac{1}{256}\sum_{c \in b} \gamma_c = 1.0$ (preventing `f16` underflow/overflow while keeping $\alpha_{r,b}$ in weight magnitude units).
5. Run 2 alternating updates:
   - $\alpha_{r,b} = \frac{\sum_{c \in b} e_c |W_{r,c}| \gamma_c}{\sum_{c \in b} e_c \gamma_c^2 + 10^{-12}}$
   - $\gamma_c = \frac{\sum_r |W_{r,c}| \alpha_{r, b(c)}}{\sum_r \alpha_{r, b(c)}^2 + 10^{-12}}$, then re-normalize each 256-col block's mean $\bar{\gamma}_b$ into $\alpha_{r,b} \leftarrow \alpha_{r,b} \bar{\gamma}_b$, $\gamma_c \leftarrow \gamma_c / \bar{\gamma}_b$, clamping `f16` conversions to `[-65504.0, 65504.0]`.
6. In `multiply_add`, precompute `x_scaled[t * cols + c] = input[t * cols + c] * col_scales[c].to_f32()` once per call, parallelize across rows via `rayon` when `count * rows * cols > 131_072`, and use `#[target_feature(enable = "avx2,fma")]` on `x86_64` (`_mm256_xor_ps` with `-0.0` sign bitmask expanded from each `u8` sign byte + horizontal FMA sum per 256-col block multiplied by `row_block_scales[r * n_blocks + b].to_f32()`), exposing `pub(crate) fn multiply_add_scalar` for differential testing.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib autotune::bit1::tests`
Expected: PASS (3 tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/autotune/mod.rs src/autotune/bit1.rs
git commit -m "add rank-1 scaled 1-bit block codec and AVX2 matmul kernel"
```

---

### Task 3: Binary Overlay Container & Surgical Vault Reader

**Files:**
- Modify: `src/gguf.rs`
- Create: `src/autotune/overlay.rs`
- Modify: `src/autotune/mod.rs` (expose `pub mod overlay;`)
- Test: `src/autotune/overlay.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `VaultFingerprint`, `BIT1_BLOCK_COLS`, `Bit1Matrix`.
- Produces:
  - In `src/gguf.rs`:
    - `#[derive(Clone, Debug)] pub(crate) struct VaultTensorLoc { pub file_offset: u64, pub byte_len: usize, pub kind: u32, pub dims: Vec<usize> }`
    - `Gguf::read_vault_locations(path: &Path) -> Result<HashMap<String, VaultTensorLoc>>` (parses directory only without loading weights; `file_offset` is absolute from start of file).
    - `Tensor::extract_col_blocks(&self, blocks: &[u16], block_cols: usize) -> Result<Tensor>` (extracts specified contiguous column blocks along `dims[0]` for a 2D `F32` or `Packed` tensor without unpacking/requantizing packed blocks; shrinks `Vec` to fit).
    - `Tensor::slice_expert(&self, expert: usize) -> Result<Tensor>` (extracts expert `expert` from a 3D `[width, rows, experts]` `F32` or `Packed` tensor as a 2D `[width, rows]` `Tensor`).
    - `Tensor::allocated_bytes(&self) -> u64`.
  - In `src/autotune/overlay.rs`:
    - `pub enum OverlayEntry { DenseBlocks { tensor_name: String, width: u32, rows: u32, cold_blocks: Vec<u16>, bit1: Bit1Matrix }, MoeExperts { tensor_name: String, width: u32, rows: u32, total_experts: u32, cold_experts: Vec<(u16, Bit1Matrix)> } }`
    - `pub struct OverlayFile { pub fingerprint: VaultFingerprint, pub tuned_after_tokens: u64, pub entries: Vec<OverlayEntry> }`
    - `OverlayFile::save_atomic(&self, path: &Path) -> Result<()>` (magic `b"PLTOVL01"`, version `1u32`, 128-byte aligned `Bit1Matrix` payloads)
    - `OverlayFile::load_verified(path: &Path, expected: &VaultFingerprint) -> Result<Self>`
    - `pub(crate) struct VaultReader`:
      - `VaultReader::open(path: &Path) -> Result<Self>`
      - `VaultReader::fingerprint(&self) -> VaultFingerprint`
      - `VaultReader::read_moe_expert(&self, tensor_name: &str, expert: usize) -> Result<Tensor>`
      - `VaultReader::read_dense_col_blocks(&self, tensor_name: &str, blocks: &[u16]) -> Result<Tensor>`

- [ ] **Step 1: Write the failing tests in `src/autotune/overlay.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use std::fs;

    fn write_synthetic_gguf(path: &Path) {
        // Build a valid GGUF v3 file with one 2D F32 tensor [512, 4] and one 3D F32 MoE tensor [256, 4, 3].
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        bytes.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        let k = b"general.architecture";
        bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
        bytes.extend_from_slice(k);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        let v = b"qwen3moe";
        bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
        bytes.extend_from_slice(v);

        let specs: [(&str, &[u64]); 2] = [
            ("blk.0.attn_q.weight", &[512, 4]),
            ("blk.0.ffn_up_exps.weight", &[256, 4, 3]),
        ];
        let mut data = Vec::<u8>::new();
        for (name, dims) in specs {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            let elems: u64 = dims.iter().product();
            for i in 0..elems {
                data.extend_from_slice(&((i as f32) * 0.25 - 3.0).to_le_bytes());
            }
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn overlay_roundtrips_and_vault_reader_surgically_reads_blocks_and_experts() {
        let vault_path = std::env::temp_dir().join(format!("palito-ovl-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);

        let full = Gguf::open(&vault_path, false).unwrap();
        let reader = VaultReader::open(&vault_path).unwrap();

        // Verify surgical MoE expert 2 read matches full tensor slice_expert(2)
        let exp2_from_mem = full.tensors["blk.0.ffn_up_exps.weight"].slice_expert(2).unwrap();
        let exp2_from_disk = reader.read_moe_expert("blk.0.ffn_up_exps.weight", 2).unwrap();
        assert_eq!(exp2_from_mem.to_f32_vec().unwrap(), exp2_from_disk.to_f32_vec().unwrap());

        // Verify surgical dense block [1] read matches extract_col_blocks(&[1], 256)
        let blk1_from_mem = full.tensors["blk.0.attn_q.weight"].extract_col_blocks(&[1], 256).unwrap();
        let blk1_from_disk = reader.read_dense_col_blocks("blk.0.attn_q.weight", &[1]).unwrap();
        assert_eq!(blk1_from_mem.to_f32_vec().unwrap(), blk1_from_disk.to_f32_vec().unwrap());

        // Verify OverlayFile atomic roundtrip
        let b1 = Bit1Matrix::quantize(&blk1_from_mem.to_f32_vec().unwrap(), 256, 4, &[1.0; 256]).unwrap();
        let e1 = Bit1Matrix::quantize(&exp2_from_mem.to_f32_vec().unwrap(), 256, 4, &[1.0; 256]).unwrap();
        let overlay = OverlayFile {
            fingerprint: reader.fingerprint(),
            tuned_after_tokens: 2048,
            entries: vec![
                OverlayEntry::DenseBlocks {
                    tensor_name: "blk.0.attn_q.weight".into(),
                    width: 512,
                    rows: 4,
                    cold_blocks: vec![1],
                    bit1: b1.clone(),
                },
                OverlayEntry::MoeExperts {
                    tensor_name: "blk.0.ffn_up_exps.weight".into(),
                    width: 256,
                    rows: 4,
                    total_experts: 3,
                    cold_experts: vec![(2, e1.clone())],
                },
            ],
        };
        overlay.save_atomic(&ovl_path).unwrap();
        let loaded = OverlayFile::load_verified(&ovl_path, &reader.fingerprint()).unwrap();
        assert_eq!(loaded.tuned_after_tokens, 2048);
        assert_eq!(loaded.entries.len(), 2);

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }

    #[test]
    fn rejects_truncated_overlay_header_and_scales() {
        let vault_path = std::env::temp_dir().join(format!("palito-ovl-bad-{}.gguf", std::process::id()));
        let ovl_path = vault_path.with_extension("gguf.autotune.overlay");
        write_synthetic_gguf(&vault_path);
        let fp = VaultFingerprint::from_file(&vault_path).unwrap();

        fs::write(&ovl_path, b"PLTOVL01\x01\x00").unwrap();
        let err = OverlayFile::load_verified(&ovl_path, &fp).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");

        let _ = fs::remove_file(&vault_path);
        let _ = fs::remove_file(&ovl_path);
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib autotune::overlay::tests`
Expected: FAIL (`overlay` module and `Gguf` surgical helpers do not exist yet).

- [ ] **Step 3: Implement `Gguf` helpers in `src/gguf.rs` and `OverlayFile` + `VaultReader` in `src/autotune/overlay.rs`**

In `src/gguf.rs`, compute `bytes_per_col_block = (block_cols / gguf_block) * gguf_size` using `layout(kind)?` (for `Storage::F32`, `gguf_block = 1, gguf_size = 4`). In `VaultReader::read_moe_expert`, seek once to `loc.file_offset + (expert * expert_bytes) as u64` and read `expert_bytes` directly into `Storage::F32` (when `kind == 0`) or `Storage::Packed { kind, bytes }` (with `finite_packed` verification). In `VaultReader::read_dense_col_blocks`, seek row-by-row when `blocks.len() < total_blocks` (or read contiguous row ranges) to assemble `[blocks.len() * 256, rows]` without allocating the whole matrix. Pad each `Bit1Matrix` payload in `PLTOVL01` to `128` bytes (`crate::plt1::PAYLOAD_ALIGN`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib autotune::overlay::tests`
Expected: PASS (2 tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/gguf.rs src/autotune/mod.rs src/autotune/overlay.rs
git commit -m "add PLTOVL01 binary overlay container and surgical GGUF VaultReader"
```

---

### Task 4: Offline & Idle Auto-Tuner Pass (`tune_model` and `reset_model`)

**Files:**
- Create: `src/autotune/tuner.rs`
- Modify: `src/autotune/mod.rs` (re-export `TunePolicy`, `TuneReport`, `ResetReport`, `select_cold_indices`, `tune_model`, `reset_model`)
- Test: `src/autotune/tuner.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: `TelemetryStore`, `InputDomain`, `OverlayFile`, `OverlayEntry`, `VaultReader`, `Bit1Matrix`, `sidecar_paths`, `BIT1_BLOCK_COLS`.
- Produces:
  - `#[derive(Clone, Debug, PartialEq, Serialize)] pub struct TunePolicy { pub bottom_percentile: u8, pub min_tokens: u64, pub heal_spike_ratio: f32, pub heal_window_tokens: u32 }` (`Default`: `bottom_percentile: 25`, `min_tokens: 1024`, `heal_spike_ratio: 2.0`, `heal_window_tokens: 128`).
  - `#[derive(Clone, Debug, Serialize)] pub struct TuneReport { pub model_path: PathBuf, pub overlay_path: PathBuf, pub tokens_observed: u64, pub cold_dense_blocks: usize, pub total_dense_blocks: usize, pub cold_moe_experts: usize, pub total_moe_experts: usize, pub estimated_bytes_saved: u64 }`
  - `#[derive(Clone, Debug, Serialize)] pub struct ResetReport { pub model_path: PathBuf, pub removed_overlay: bool, pub removed_stats: bool }`
  - `pub fn select_cold_indices(scores: &[f64], bottom_percentile: u8) -> Vec<usize>` (returns sorted ascending original indices of the lowest `k = (scores.len() * bottom_percentile as usize) / 100` items, breaking ties deterministically by higher index; returns empty `Vec` if `scores.len() < 2`, `k == 0`, or `k >= scores.len()`).
  - `pub fn tune_model(model_path: &Path, policy: &TunePolicy) -> Result<TuneReport>`
  - `pub fn reset_model(model_path: &Path, keep_stats: bool) -> Result<ResetReport>`

- [ ] **Step 1: Write the failing tests in `src/autotune/tuner.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::{
        VaultFingerprint, sidecar_paths,
        telemetry::{InputDomain, LayerTelemetrySpec, TelemetryStore},
    };
    use std::fs;

    fn build_tunable_gguf(path: &Path) {
        // Layer 0 with:
        // - token_embd.weight [512, 8] (sensitive -> MUST skip)
        // - output.weight [512, 8] (sensitive -> MUST skip)
        // - blk.0.attn_norm.weight [512] (1D norm -> MUST skip)
        // - blk.0.attn_q.weight [512, 4] (eligible: 2 blocks of 256)
        // - blk.0.attn_k.weight [256, 4] (width < 512 -> MUST skip)
        // - blk.0.attn_v.weight [384, 4] (384 % 256 != 0 -> MUST skip)
        // - blk.0.ffn_gate_inp.weight [512, 4] (router -> MUST skip)
        // - blk.0.ffn_gate_exps.weight [256, 4, 4] (MoE -> eligible)
        // - blk.0.ffn_up_exps.weight [256, 4, 4] (MoE -> eligible)
        // - blk.0.ffn_down_exps.weight [256, 4, 4] (MoE -> eligible)
        let tensors: &[(&str, &[u64])] = &[
            ("token_embd.weight", &[512, 8]),
            ("output.weight", &[512, 8]),
            ("blk.0.attn_norm.weight", &[512]),
            ("blk.0.attn_q.weight", &[512, 4]),
            ("blk.0.attn_k.weight", &[256, 4]),
            ("blk.0.attn_v.weight", &[384, 4]),
            ("blk.0.ffn_gate_inp.weight", &[512, 4]),
            ("blk.0.ffn_gate_exps.weight", &[256, 4, 4]),
            ("blk.0.ffn_up_exps.weight", &[256, 4, 4]),
            ("blk.0.ffn_down_exps.weight", &[256, 4, 4]),
        ];
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for (k, v_str) in [("general.architecture", "qwen3moe")] {
            bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
            bytes.extend_from_slice(k.as_bytes());
            bytes.extend_from_slice(&8u32.to_le_bytes());
            bytes.extend_from_slice(&(v_str.len() as u64).to_le_bytes());
            bytes.extend_from_slice(v_str.as_bytes());
        }
        let blk_key = b"qwen3moe.block_count";
        bytes.extend_from_slice(&(blk_key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(blk_key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());

        let mut data = Vec::new();
        for &(name, dims) in tensors {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for i in 0..dims.iter().product::<u64>() {
                data.extend_from_slice(&(((i % 19) as f32 - 9.0) * 0.1).to_le_bytes());
            }
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn skips_narrow_unaligned_and_sensitive_tensors_and_resets_cleanly() {
        let model = std::env::temp_dir().join(format!("palito-tune-{}.gguf", std::process::id()));
        build_tunable_gguf(&model);
        let paths = sidecar_paths(&model).unwrap();
        let fp = VaultFingerprint::from_file(&model).unwrap();

        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 512,
                attn_out_cols: 512,
                ffn_norm_cols: 512,
                ffn_down_cols: 256,
                experts: 4,
            }],
            128,
        );
        // Make block 0 of AttnNorm hot (energy 100.0) and block 1 cold (energy 0.01)
        let mut act = vec![10.0f32; 512];
        act[256..512].fill(0.1);
        store.record_domain_batch(0, InputDomain::AttnNorm, &act, 512, 1);
        // Make expert 2 the coldest (0 hits), experts 0, 1, 3 hot
        store.record_moe_hits(0, &[0, 0, 1, 1, 3, 3]);
        store.finish_tokens(1024);
        store.save_atomic(&paths.stats).unwrap();

        let policy = TunePolicy {
            bottom_percentile: 50,
            min_tokens: 1024,
            ..TunePolicy::default()
        };
        let report = tune_model(&model, &policy).unwrap();
        assert_eq!(report.cold_dense_blocks, 1); // block 1 of blk.0.attn_q.weight only
        assert_eq!(report.total_dense_blocks, 2);
        assert_eq!(report.cold_moe_experts, 2); // 50% of 4 experts -> 2 coldest (experts 2 and 3 tie-broken)
        assert!(report.estimated_bytes_saved > 0);
        assert!(paths.overlay.exists());

        // Reset with keep_stats = true removes overlay only
        let r1 = reset_model(&model, true).unwrap();
        assert!(r1.removed_overlay);
        assert!(!r1.removed_stats);
        assert!(!paths.overlay.exists());
        assert!(paths.stats.exists());

        // Full reset removes stats too
        let r2 = reset_model(&model, false).unwrap();
        assert!(!r2.removed_overlay);
        assert!(r2.removed_stats);
        assert!(!paths.stats.exists());

        let _ = fs::remove_file(&model);
    }

    #[test]
    fn tune_rejects_insufficient_observed_tokens() {
        let model = std::env::temp_dir().join(format!("palito-tune-low-{}.gguf", std::process::id()));
        build_tunable_gguf(&model);
        let paths = sidecar_paths(&model).unwrap();
        let fp = VaultFingerprint::from_file(&model).unwrap();
        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 512,
                attn_out_cols: 512,
                ffn_norm_cols: 512,
                ffn_down_cols: 256,
                experts: 4,
            }],
            128,
        );
        store.finish_tokens(64);
        store.save_atomic(&paths.stats).unwrap();

        let err = tune_model(&model, &TunePolicy::default()).unwrap_err();
        assert!(err.to_string().contains("64"), "{err}");
        assert!(err.to_string().contains("1024"), "{err}");

        let _ = reset_model(&model, false);
        let _ = fs::remove_file(&model);
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib autotune::tuner::tests`
Expected: FAIL (`tuner` module does not exist yet).

- [ ] **Step 3: Implement `src/autotune/tuner.rs`**

Map GGUF layer tensor names cleanly:
- Eligible 2D dense tensors (`blk.<L>.<suffix>` with `dims.len() == 2`, `dims[0] >= 512`, `dims[0] % 256 == 0`):
  - `attn_q.weight`, `attn_k.weight`, `attn_v.weight` $\to$ `InputDomain::AttnNorm`
  - `attn_output.weight` $\to$ `InputDomain::AttnOut`
  - `ffn_gate.weight`, `ffn_up.weight` $\to$ `InputDomain::FfnNorm`
  - `ffn_down.weight` $\to$ `InputDomain::FfnDown`
  - All other 2D names (including `token_embd.weight`, `output.weight`, `blk.<L>.ffn_gate_inp.weight`, norms, biases) are skipped.
- Eligible 3D MoE tensors (`blk.<L>.{ffn_gate_exps,ffn_up_exps,ffn_down_exps}.weight` with `dims.len() == 3` and `dims[0] % 256 == 0`):
  - Select cold expert indices once per layer from `store.expert_hits(L)` via `select_cold_indices`, then quantize those same cold experts across `ffn_gate_exps` / `ffn_up_exps` (using `InputDomain::FfnNorm` channel energy if matching `dims[0]`, else `&vec![1.0; dims[0]]`) and `ffn_down_exps` (using uniform `&vec![1.0; dims[0]]` when per-expert intermediate energy isn't tracked separately).
- Validate `1 <= policy.bottom_percentile && policy.bottom_percentile <= 90`, `VaultFingerprint::from_file(model_path)`, and `store.total_tokens() >= policy.min_tokens` before quantizing.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib autotune::tuner::tests`
Expected: PASS (2 tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/autotune/mod.rs src/autotune/tuner.rs
git commit -m "add offline and idle autotune pass and sidecar reset"
```

---

### Task 5: Live `CpuBackend` Adaptive Execution, Idle Tuning & Auto-Healing

**Files:**
- Create: `src/autotune/adaptive.rs`
- Modify: `src/autotune/mod.rs` (expose `pub(crate) mod adaptive;` and `pub struct AutoTuneConfig`)
- Modify: `src/backend.rs` (add `fn on_request_complete(&mut self) -> Result<()> { Ok(()) }`)
- Modify: `src/lib.rs` (call `self.backend.on_request_complete()?` at the end of `Executor::generate_streaming`)
- Modify: `src/engine.rs` (call `self.executor.on_request_complete()?` at completion boundaries that bypass `Executor::generate_streaming`)
- Modify: `src/cpu.rs` (replace layer weight fields with `AdaptiveDense` / `AdaptiveMoe`, wire `CpuOptions::auto_tune`, telemetry hooks, idle tuning, on-the-fly Vault auto-healing, `MemoryUsage` updates, and `Drop` flush)
- Test: `tests/autotune_cpu.rs`

**Interfaces:**
- Consumes: `TunePolicy`, `TelemetryStore`, `AsyncTelemetrySink`, `InputDomain`, `LayerTelemetrySpec`, `OverlayFile`, `OverlayEntry`, `VaultReader`, `Bit1Matrix`, `sidecar_paths`, `select_cold_indices`.
- Produces:
  - `#[derive(Clone, Debug, PartialEq, Serialize)] pub struct AutoTuneConfig { pub policy: TunePolicy, pub auto_tune_on_idle: bool }` (`Default`: `policy: TunePolicy::default()`, `auto_tune_on_idle: true`)
  - `CpuOptions::auto_tune: Option<AutoTuneConfig>` (defaults to `None`)
  - `Backend::on_request_complete(&mut self) -> Result<()> { Ok(()) }` and `Executor::on_request_complete(&mut self) -> Result<()>`
  - `pub(crate) enum AdaptiveDense` (`Untuned(Tensor)` | `Tuned { hot: Option<Tensor>, hot_blocks: Vec<u16>, cold: Bit1Matrix, cold_blocks: Vec<u16>, width: usize, rows: usize }`) with `as_untuned(&self) -> Option<&Tensor>`, `multiply(&self, input: &[f32], count: usize, output: &mut [f32], scratch: &mut Vec<f32>)`, `apply_cold_blocks(&mut self, cold_blocks: Vec<u16>, bit1: Bit1Matrix) -> Result<()>`, `demote_blocks(&mut self, cold_blocks: &[u16], col_energy: &[f64]) -> Result<(Vec<u16>, Bit1Matrix)>`, `heal_blocks(&mut self, heal: &[u16], vault: &VaultReader, tensor_name: &str) -> Result<usize>`, `allocated_bytes(&self) -> u64`.
  - `pub(crate) enum AdaptiveMoe` (`Untuned(Tensor)` | `Tuned { experts: Vec<ExpertSlot>, width: usize, rows: usize }`) with `as_untuned(&self) -> Option<&Tensor>`, `multiply_expert(&self, expert: usize, input: &[f32], output: &mut [f32])`, `demote_experts(&mut self, cold: &[usize], col_energy: &[f64]) -> Result<Vec<(u16, Bit1Matrix)>>`, `heal_experts(&mut self, heal: &[usize], vault: &VaultReader, tensor_name: &str) -> Result<usize>`, `allocated_bytes(&self) -> u64`.

- [ ] **Step 1: Write the failing integration tests in `tests/autotune_cpu.rs`**

```rust
use palito::{
    Config, Executor, GenerationMode,
    autotune::{AutoTuneConfig, TunePolicy, reset_model, sidecar_paths, tune_model},
    backend::Backend,
    cpu::{CpuBackend, CpuOptions},
};
use std::{fs, path::{Path, PathBuf}};

fn write_dense_512_fixture(path: &Path, seed_bias: f32) {
    // Valid 1-layer llama GGUF with width=512, heads=4, kv_heads=4, hidden=512, context=32, vocab=8
    // so Q/K/V/O/gate/up/down all have width=512 (2 x 256-col blocks) and F32 storage.
    let ints = [
        ("llama.embedding_length", 512u32),
        ("llama.attention.head_count", 4),
        ("llama.attention.head_count_kv", 4),
        ("llama.block_count", 1),
        ("llama.feed_forward_length", 512),
        ("llama.context_length", 32),
        ("llama.rope.dimension_count", 128),
        ("tokenizer.ggml.eos_token_id", 7),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&12u64.to_le_bytes()); // 12 tensors
    bytes.extend_from_slice(&14u64.to_le_bytes()); // 14 metadata entries
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    push_str(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "llama");
    push_str(&mut bytes, "tokenizer.ggml.model");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "gpt2");
    // 8-token vocab array
    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for tok in ["a", "b", "c", "d", "e", "f", "g", "<eos>"] {
        push_str(&mut bytes, tok);
    }
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for _ in 0..8 {
        bytes.extend_from_slice(&1u32.to_le_bytes());
    }
    for (k, v) in ints {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [
        ("llama.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("llama.rope.freq_base", 10000.0),
    ] {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    // Token 1 activates columns 0..256 strongly; token 2 activates columns 256..512 strongly!
    let tensors: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[512, 8]),
        ("output_norm.weight", &[512]),
        ("output.weight", &[512, 8]),
        ("blk.0.attn_norm.weight", &[512]),
        ("blk.0.attn_q.weight", &[512, 512]),
        ("blk.0.attn_k.weight", &[512, 512]),
        ("blk.0.attn_v.weight", &[512, 512]),
        ("blk.0.attn_output.weight", &[512, 512]),
        ("blk.0.ffn_norm.weight", &[512]),
        ("blk.0.ffn_gate.weight", &[512, 512]),
        ("blk.0.ffn_up.weight", &[512, 512]),
        ("blk.0.ffn_down.weight", &[512, 512]),
    ];
    let mut data = Vec::new();
    for &(name, dims) in tensors {
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        push_str(&mut bytes, name);
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        for idx in 0..elems {
            let v = if dims.len() == 1 {
                1.0
            } else if name == "token_embd.weight" {
                let tok = idx / 512;
                let col = idx % 512;
                if tok == 1 && col < 256 {
                    2.0
                } else if tok == 2 && col >= 256 {
                    2.0
                } else {
                    0.001
                }
            } else {
                (((idx * 7 + 3) % 29) as f32 - 14.0) * 0.01 + seed_bias
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
    }
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&data);
    fs::write(path, bytes).unwrap();
}

fn cfg() -> Config {
    Config {
        context_tokens: 32,
        batch_tokens: 16,
        prefill_chunk: 16,
        threads: 2,
    }
}

#[test]
fn idle_tune_shrinks_ram_auto_heal_restores_spiked_blocks_and_reset_matches_vault() {
    let model = std::env::temp_dir().join(format!("palito-live-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let _ = reset_model(&model, false);

    // 1. Baseline Vault logits & weight memory without auto-tune
    let mut base = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    let vault_weight_bytes = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let vault_logits = base.logits().unwrap().to_vec();
    drop(base);

    // 2. Open with auto-tune (min_tokens=8, heal_window_tokens=4) and feed domain-A tokens (token 1 -> cols 0..256 hot, cols 256..512 cold)
    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 8,
                heal_spike_ratio: 1.5,
                heal_window_tokens: 4,
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let backend = CpuBackend::open_with_options(&model, &cfg(), opts.clone()).unwrap();
    let mut exec = Executor::new(backend, cfg()).unwrap();
    exec.generate(&[1, 1, 1, 1, 1, 1, 1, 1], 2, GenerationMode::FixedLength).unwrap();

    // Idle auto-tune ran at end of generate: active RAM dropped and overlay sidecar exists
    let tuned_weight_bytes = exec.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        tuned_weight_bytes < vault_weight_bytes,
        "expected tuned_weight_bytes ({tuned_weight_bytes}) < vault_weight_bytes ({vault_weight_bytes})"
    );
    assert!(sidecar_paths(&model).unwrap().overlay.exists());

    // 3. Domain shift! Feed token 2 (spikes cold block 1: cols 256..512) -> auto-heal restores cold blocks from Vault!
    let mut live = CpuBackend::open_with_options(&model, &cfg(), opts.clone()).unwrap();
    assert_eq!(live.memory_usage().unwrap().weights_allocated_bytes, tuned_weight_bytes);
    live.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(
        live.memory_usage().unwrap().weights_allocated_bytes > tuned_weight_bytes,
        "expected auto-heal to restore spiked cold blocks from Vault"
    );
    drop(live);

    // 4. Full reset restores exact Vault bit-for-bit logits and baseline bytes
    reset_model(&model, false).unwrap();
    let mut restored = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    assert_eq!(restored.memory_usage().unwrap().weights_allocated_bytes, vault_weight_bytes);
    restored.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert_eq!(restored.logits().unwrap(), vault_logits.as_slice());

    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn ignores_stale_overlay_when_vault_changes() {
    let model = std::env::temp_dir().join(format!("palito-stale-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: false,
        }),
        ..CpuOptions::default()
    };
    {
        let mut b = CpuBackend::open_with_options(&model, &cfg(), opts.clone()).unwrap();
        b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    }
    tune_model(&model, &opts.auto_tune.as_ref().unwrap().policy).unwrap();

    // Replace Vault weights -> stale overlay must be ignored cleanly rather than failing open or mixing weights
    write_dense_512_fixture(&model, 0.05);
    let mut fresh = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    let mut exact = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    fresh.evaluate(&[1, 2], 0).unwrap();
    exact.evaluate(&[1, 2], 0).unwrap();
    assert_eq!(fresh.logits().unwrap(), exact.logits().unwrap());

    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn survives_missing_vault_during_auto_heal_spike() {
    let model: PathBuf = std::env::temp_dir().join(format!("palito-missing-vault-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                heal_spike_ratio: 1.5,
                heal_window_tokens: 4,
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    b.on_request_complete().unwrap(); // triggers idle tune

    // Unlink Vault on disk while session is open and verify spike does not fail evaluate!
    fs::remove_file(&model).unwrap();
    b.reset().unwrap();
    b.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(b.logits().unwrap().iter().all(|v| v.is_finite()));

    let _ = reset_model(&model, false);
}

#[test]
fn moe_idle_tune_and_expert_auto_heal_roundtrip() {
    // 1-layer synthetic qwen3moe GGUF (width=256, hidden=256, experts=4, expert_used_count=1)
    // where token 1 routes to expert 0 (router row 0 positive on cols 0..128) and token 2 routes to expert 3.
    let model: PathBuf = std::env::temp_dir().join(format!("palito-moe-live-{}.gguf", std::process::id()));
    write_moe_256_fixture(&model);
    let _ = reset_model(&model, false);

    let baseline = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default())
        .unwrap()
        .memory_usage()
        .unwrap()
        .weights_allocated_bytes;

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                heal_spike_ratio: 1.5,
                heal_window_tokens: 4,
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap(); // routes exclusively to expert 0; experts 2, 3 have 0 hits
    b.on_request_complete().unwrap(); // demotes 2 coldest experts to Bit1Matrix
    let tuned = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(tuned < baseline, "expected MoE tuned ({tuned}) < baseline ({baseline})");

    // Switch domain to token 2 -> routes 4 tokens to cold expert 3 -> auto-heals expert 3 from Vault!
    b.reset().unwrap();
    b.evaluate(&[2, 2, 2, 2], 0).unwrap();
    let healed = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(healed > tuned, "expected spiked cold expert 3 to auto-heal ({healed} > {tuned})");

    drop(b);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test autotune_cpu`
Expected: FAIL (`AutoTuneConfig`, `CpuOptions::auto_tune`, and `on_request_complete` do not exist yet).

- [ ] **Step 3: Implement `src/autotune/adaptive.rs` and wire `CpuBackend` + `Backend` + `Executor` + `Engine`**

Key implementation details:
- In `VaultReader::read_dense_col_blocks` / `read_moe_expert`, open `self.model_path` fresh per surgical heal (`fs::File::open(&self.model_path)` + `VaultFingerprint::from_file(&self.model_path)` check against `self.fingerprint`) rather than keeping a permanent file descriptor—both saving file descriptors and ensuring `survives_missing_vault_during_auto_heal_spike` tests true missing/modified Vault behavior on Linux.
- In `CpuBackend::evaluate`:
  - When `self.autotune.is_none()`, keep the exact existing fused `Tensor::multiply_qkv`, `Tensor::multiply_pair`, `Tensor::multiply_direct`, and `Tensor::multiply_experts_*` paths via `as_untuned()`.
  - When `Some(at) = &mut self.autotune`, record `AttnNorm`, `AttnOut`, `FfnNorm`, `FfnDown`, and MoE `routed` hits into `at.telemetry`; at the end of `evaluate`, if `at.telemetry.finish_tokens(count)` returns `true`, run `heal_spiked_regions()` (catching any `VaultReader` `Err` as a degraded fallback so `evaluate` still succeeds) and call `at.telemetry.reset_recent_window()`.
- Recompute `self.memory.weights_allocated_bytes` and `self.memory.numerical_reservation_bytes` whenever an overlay is applied at load, demoted in `on_request_complete()`, or healed during `evaluate()`.
- Flush `TelemetryStore` synchronously in `Drop for CpuBackend` (ignoring I/O errors in `Drop`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test autotune_cpu && cargo test --test cpu`
Expected: PASS (all `autotune_cpu` and existing `cpu` tests passing).

- [ ] **Step 5: Commit**

```bash
git add -- src/autotune/mod.rs src/autotune/adaptive.rs src/backend.rs src/lib.rs src/engine.rs src/cpu.rs tests/autotune_cpu.rs
git commit -m "wire live telemetry, idle 1-bit tuning, and Vault auto-healing into CpuBackend"
```

---

### Task 6: CLI Subcommands (`palito tune`, `palito reset`) and `--auto-tune` Wiring

**Files:**
- Create: `src/tune_cmd.rs`
- Modify: `src/main.rs` (add `mod tune_cmd;`, `Command::Tune`, `Command::Reset`)
- Modify: `src/runtime_args.rs` (add `--auto-tune` to `RuntimeArgs`, validate backend/model compatibility, pass `AutoTuneConfig` into `CpuOptions`)
- Modify: `src/chat_repl.rs` (add `--auto-tune` to `RunArgs` and forward into `EngineOptions`)
- Modify: `src/engine.rs` & `src/engine/open.rs` (add `pub auto_tune: Option<crate::autotune::AutoTuneConfig>` to `EngineOptions`, reject non-CPU `Device` when `auto_tune.is_some()`, pass into `CpuOptions`)
- Modify: `src/help_text.rs` (add `TUNE_EXAMPLES` and `RESET_EXAMPLES`)
- Test: `tests/cli.rs`

**Interfaces:**
- Consumes: `AutoTuneConfig`, `TunePolicy`, `tune_model`, `reset_model`, `hub::commands::resolve_model`.
- Produces:
  - `palito tune <MODEL> [--percentile <1..=90>] [--min-tokens <N>] [--json]`
  - `palito reset <MODEL> [--keep-stats] [--json]`
  - `--auto-tune` flag on `RuntimeArgs` (`generate`, `chat`, `serve`, `bench`, `logits`) and `RunArgs` (`run`).
  - `EngineOptions::auto_tune: Option<crate::autotune::AutoTuneConfig>` (default `None`).

- [ ] **Step 1: Write the failing CLI tests in `tests/cli.rs`**

```rust
#[test]
fn tune_and_reset_cli_roundtrip_on_synthetic_model() {
    // Reuse a compact 512-wide synthetic GGUF in temp_dir so the test runs without external downloads.
    let model = std::env::temp_dir().join(format!("palito-cli-tune-{}.gguf", std::process::id()));
    write_cli_tunable_gguf(&model);

    // 1. Running `palito tune` before telemetry exists fails with a clear hint
    let early = palito(&["tune", model.to_str().unwrap(), "--min-tokens", "4"], None);
    assert_eq!(early.status.code(), Some(1));
    assert!(stderr(&early).contains("error:"), "{}", stderr(&early));

    // 2. Run `palito generate --auto-tune` to collect telemetry
    let gen1 = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b a b",
            "--tokens",
            "4",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen1.status.success(), "{}", stderr(&gen1));
    let j1: serde_json::Value = serde_json::from_slice(&gen1.stdout).unwrap();
    let baseline_bytes = j1["memory"]["weights_allocated_bytes"].as_u64().unwrap();

    // 3. Explicit `palito tune <model> --min-tokens 2 --percentile 50 --json`
    let tuned = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--min-tokens",
            "2",
            "--percentile",
            "50",
            "--json",
        ],
        None,
    );
    assert!(tuned.status.success(), "{}", stderr(&tuned));
    let tj: serde_json::Value = serde_json::from_slice(&tuned.stdout).unwrap();
    assert!(tj["cold_dense_blocks"].as_u64().unwrap() > 0);

    // 4. Subsequent `palito generate --auto-tune` uses lower weight memory
    let gen2 = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b",
            "--tokens",
            "2",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen2.status.success(), "{}", stderr(&gen2));
    let j2: serde_json::Value = serde_json::from_slice(&gen2.stdout).unwrap();
    assert!(j2["memory"]["weights_allocated_bytes"].as_u64().unwrap() < baseline_bytes);

    // 5. `palito reset <model> --json` restores baseline
    let rst = palito(&["reset", model.to_str().unwrap(), "--json"], None);
    assert!(rst.status.success(), "{}", stderr(&rst));
    let rj: serde_json::Value = serde_json::from_slice(&rst.stdout).unwrap();
    assert_eq!(rj["removed_overlay"], true);

    let _ = std::fs::remove_file(&model);
}
```

(`write_cli_tunable_gguf` is a small helper in `tests/cli.rs` generating a 1-layer `width = 512` `llama` GGUF with `gpt2` tokenizer metadata matching `"a"` and `"b"`.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test cli tune_and_reset_cli_roundtrip_on_synthetic_model`
Expected: FAIL (`tune` and `reset` subcommands and `--auto-tune` flag are unrecognized).

- [ ] **Step 3: Implement `src/tune_cmd.rs` and wire `--auto-tune` across CLI & `Engine`**

- `TuneArgs`: positional `model: PathBuf`, `--percentile: u8` (`default_value_t = 25`, `value_parser = clap::value_parser!(u8).range(1..=90)`), `--min-tokens: u64` (`default_value_t = 1024`), `--json: bool`. Resolves `model` via `hub::commands::resolve_model(&mut args.model, false)?` + `cli_ui::check_model(&args.model)?`. When `.autotune.stats` does not exist yet, return `Error::Invalid("no auto-tune telemetry found for <path>\n  hint: run the model with --auto-tune first to record usage paths")` so CLI error formatting emits a clean `error:` + `hint:`.
- `ResetArgs`: positional `model: PathBuf`, `--keep-stats: bool`, `--json: bool`.
- In `RuntimeArgs::resolved_backend` and `RunArgs`: when `self.auto_tune` is `true` and `self.backend.is_none()` on a `.gguf` file, resolve to `LocalBackend::Cpu` (and `Device::Cpu` in `RunArgs`); if a non-CPU backend or `.palito` file is explicitly combined with `--auto-tune`, return `Error::Invalid("--auto-tune currently supports GGUF models on --backend cpu".into())`.

- [ ] **Step 4: Run full test & feature-matrix verification**

Run: `cargo test --lib autotune && cargo test --test autotune_cpu && cargo test --test cli tune_and_reset_cli_roundtrip_on_synthetic_model && cargo check --no-default-features`
Expected: PASS across all unit tests, integration tests, CLI tests, and `--no-default-features` check.

- [ ] **Step 5: Commit**

```bash
git add -- src/tune_cmd.rs src/main.rs src/runtime_args.rs src/chat_repl.rs src/engine.rs src/engine/open.rs src/help_text.rs tests/cli.rs
git commit -m "add palito tune, palito reset, and --auto-tune CLI integration"
```
