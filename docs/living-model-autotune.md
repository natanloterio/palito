# Living Model Auto-Tuning: Usage-Driven 1-Bit Compression & Vault Auto-Healing

Palito includes a **Living Model** runtime (`palito::autotune`) that monitors which internal model paths actually fire during your workload, progressively compresses rarely used MoE experts and $256$-column dense blocks down to **$\approx 1.07\text{ bits/weight}$** in live RAM, and preserves the untouched `.gguf` file on disk as a read-only **Vault** for instant reset or surgical on-the-fly auto-healing when you switch domains.

---

## 1. Architecture Overview

1. **Read-Only Vault + Verifiable Sidecars:**
   - The original `.gguf` file is never modified. Sidecars embed a 64-bit FNV-1a `VaultFingerprint` (`file_bytes` + first $64\text{ KiB}$) and are written atomically via temp-file rename:
     - `<model>.autotune.stats` (`PLTTEL01`): cumulative and sliding-window MoE router hit counts plus 4 per-layer activation-energy domains ($\sum x_j^2$).
     - `<model>.autotune.overlay` (`PLTOVL01`): $128\text{B}$-aligned rank-1 scaled $1\text{-bit}$ slabs (`Bit1Matrix`).
   - Set `PALITO_AUTOTUNE_DIR=/path/to/cache` when running against models stored in read-only directories.
2. **Rank-1 Scaled `Bit1Matrix` ($\approx 1.07\text{ bpw}$) & Uniform SIMD Kernels:**
   - Cold MoE experts and cold $256$-column dense slabs are parameterized as $\hat{W}_{r,c} = \alpha_{r, \lfloor c / 256 \rfloor} \cdot S_{r,c} \cdot \gamma_c$, fitted via 2-step activation-weighted alternating least squares (`OneBit` / `BiLLM` style).
   - At runtime, $\tilde{x}_c = \gamma_c x_c$ folds into the activation vector once before the row loop, keeping inner dot products uniform across `AVX2 + FMA` and portable scalar kernels with zero warp/lane divergence.
   - Freed high-precision buffers are dropped immediately and trimmed back to the OS (`malloc_trim(0)` on `linux-gnu`).
3. **Surgical Vault Auto-Healing & Instant Reset:**
   - A sliding window (`heal_window_tokens = 128`) monitors recent expert hits and dense block activation energy. When a domain shift causes traffic to spike onto a $1\text{-bit}$ expert or $256$-column block ($\ge 2.0\times$ the active hot-block median), `VaultReader` seeks directly to those exact tensor byte ranges in the `.gguf` Vault and restores original precision on the fly without reloading the model.
   - `palito reset <model>` removes the overlay and restores bit-exact Vault execution.

---

## 2. CLI Usage

```sh
# 1. Run, chat, or serve with live telemetry, idle 1-bit tuning, and auto-healing
palito run ./models/OLMoE-1B-7B-Q4_K_M.gguf --auto-tune
palito chat --model ./models/Qwen3-8B-Q4_K_M.gguf --auto-tune
palito serve --model ./models/Qwen3-8B-Q4_K_M.gguf --auto-tune

# 2. Explicitly quantize the coldest 25%–50% paths from collected telemetry
palito tune ./models/OLMoE-1B-7B-Q4_K_M.gguf --percentile 50

# 3. Instantly drop the active 1-bit overlay and restore exact Vault weights
palito reset ./models/OLMoE-1B-7B-Q4_K_M.gguf
```

---

## 3. In-Memory Lifecycle Benchmarks

Measured in a single continuous Linux `x86_64` process (`i9-14900K`, `16` threads, `--release`) across five lifecycle phases:
1. **Domain A Warmup:** Focused Rust systems coding prompts at $100\%$ Vault precision.
2. **Progressive Idle Auto-Tune ($25\% \to 50\%$):** In-place demotion of the coldest $25\%$ and then $50\%$ of experts / $256$-column blocks to `Bit1Matrix`.
3. **1-Bit Steady State:** Continued Rust coding turns at the compressed memory footprint.
4. **Domain Shift & Auto-Heal:** Abrupt switch to multilingual prose/poetry (Portuguese, French, Spanish, English), triggering on-the-fly surgical Vault restoration.
5. **Vault Reset ($100\%$):** Full in-place restoration verified against Phase 1 Turn 1 prefill logits.

Raw JSON traces are saved in [`benchmarks/autotune/`](../benchmarks/autotune/).

### 3.1 Sparse MoE: `OLMoE-1B-7B-0924-Instruct` (`Q4_K_M`, $64$ Experts)

<p align="center">
  <img src="charts/olmoe_1b_7b_q4km_timeline.svg" alt="OLMoE-1B-7B Q4_K_M Auto-Tune Memory Lifecycle Timeline" width="820">
</p>

- **Peak Weight Savings:** **$-1,506.0\text{ MiB}$ ($-37.5\%$)** (`4,016.62 MiB` $\to$ `2,510.62 MiB`)
- **OS Physical `VmRSS` Drop:** **$-1,094.3\text{ MiB}$** (`4,071.37 MiB` $\to$ `2,977.07 MiB`)
- **Live Domain-Shift Auto-Healing:** Switching from Rust code to PT/FR/ES/EN prose surgically restores newly active experts step-by-step (`50.0%` $\to$ `24.4%` cold) without restarting.
- **Post-Reset Verification:** Exact `4,016.62 MiB` restored (`max_abs_diff = 9.06e-6`).

| Step | Phase | Event | Weights (MiB) | OS `VmRSS` (MiB) | Cold 1-Bit | Decode (`tok/s`) |
|---:|---|---|---:|---:|---:|---:|
| 0 | Init | Initial Load | 4,016.62 | 4,061.77 | 0.0% | — |
| 1–4 | Domain A Warmup | Rust coding (4 turns) | 4,016.62 | 4,071.37 | 0.0% | 60.1–65.4 |
| 5 | Progressive Tune | Tune 25% Cold $\to$ 1-bit (`384` items) | **3,263.62** | **3,301.81** | 25.0% | — |
| 7 | Progressive Tune | Tune 50% Cold $\to$ 1-bit (`+388` items) | **2,510.62** | **2,977.07** | **50.0%** | — |
| 8–10 | 1-Bit Steady State | Rust coding (3 turns) | 2,598.40–2,779.80 | 3,106.15–3,339.19 | 47.9%–43.8% | 43.7–49.8 |
| 11 | Domain Shift & Heal | Portuguese prose | 3,024.38 | 3,655.17 | 38.0% | 51.5 |
| 12 | Domain Shift & Heal | French poetry | 3,225.21 | 3,916.17 | 33.3% | 46.5 |
| 13 | Domain Shift & Heal | Spanish prose | 3,341.04 | 4,067.28 | 30.5% | 51.7 |
| 14 | Domain Shift & Heal | English prose | 3,604.05 | 4,409.56 | 24.4% | 42.6 |
| 15–16 | Vault Reset | Full Vault Reset (`375` restored) | **4,016.62** | **4,055.30** | **0.0%** | 58.1 |

---

### 3.2 Dense `F16`: `Qwen3-0.6B` (`F16`, $28$ Layers)

<p align="center">
  <img src="charts/qwen3_0.6b_f16_timeline.svg" alt="Qwen3-0.6B F16 Auto-Tune Memory Lifecycle Timeline" width="820">
</p>

- **Peak Weight Savings:** **$-391.8\text{ MiB}$ ($-27.3\%$)** (`1,433.75 MiB` $\to$ `1,041.91 MiB`; embeddings, norms, and the `151,936`-vocab LM head remain untouched `F16`)
- **OS Physical `VmRSS` Drop:** **$-397.5\text{ MiB}$** (`1,526.45 MiB` $\to$ `1,128.96 MiB`)
- **Decode Throughput Gain:** CPU decode rises from **$42.5\text{–}43.2\text{ tok/s}$ $\to$ $44.0\text{–}47.2\text{ tok/s}$ ($+9.8\%$)** because cold $256$-column blocks stream at $\approx 1.07\text{ bpw}$ instead of $16\text{ bpw}$.
- **Post-Reset Verification:** Exact bit-for-bit Vault logits (`max_abs_diff = 0.00e0`).

| Step | Phase | Event | Weights (MiB) | OS `VmRSS` (MiB) | Cold 1-Bit | Decode (`tok/s`) |
|---:|---|---|---:|---:|---:|---:|
| 0 | Init | Initial Load | 1,433.75 | 1,522.83 | 0.0% | — |
| 1–4 | Domain A Warmup | Rust coding (4 turns) | 1,433.75 | 1,526.45 | 0.0% | 42.5–43.2 |
| 5 | Progressive Tune | Tune 25% Cold $\to$ 1-bit (`280` blocks) | **1,237.83** | **1,310.61** | 25.0% | — |
| 7 | Progressive Tune | Tune 50% Cold $\to$ 1-bit (`+281` blocks) | **1,041.91** | **1,128.96** | **50.0%** | — |
| 8–10 | 1-Bit Steady State | Rust coding (3 turns) | 1,046.58–1,048.91 | 1,212.29–1,226.75 | 49.1%–48.7% | **44.0–47.0** |
| 11–14 | Domain Shift & Heal | Multilingual prose (4 turns) | 1,050.31–1,059.17 | 1,226.82–1,264.71 | 48.4%–46.7% | **43.9–47.2** |
| 15–16 | Vault Reset | Full Vault Reset (`523` blocks restored) | **1,433.75** | **1,495.89** | **0.0%** | 43.0 |

---

## 4. Reproducing the Trace & SVG Charts

Run against any local GGUF model (or `--synthetic` to generate a self-contained 2-layer $1024 \times 2048$ fixture in $< 2\text{ s}$ without external model downloads):

```sh
# Real GGUF model
cargo run --release --example autotune-memory-trace -- \
  --model models/compat-olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --tokens 8 --threads 16 \
  --output-dir docs/charts \
  --output-prefix olmoe_1b_7b_q4km_timeline

# Fast hermetic synthetic model
cargo run --release --example autotune-memory-trace -- --synthetic --output-dir results
```
