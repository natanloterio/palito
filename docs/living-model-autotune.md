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
# 1. Run, chat, or serve with live telemetry, idle 1-bit tuning, and auto-healing (CPU or CUDA GPU)
palito run ./models/OLMoE-1B-7B-Q4_K_M.gguf --backend cuda --auto-tune
palito chat --model ./models/Qwen3-8B-Q4_K_M.gguf --backend cuda --auto-tune
palito serve --model ./models/Qwen3-8B-Q4_K_M.gguf --backend cuda --parallel 1 --auto-tune

# 2. Explicitly quantize cold paths — optionally decoupling MoE experts vs. dense attention
palito tune ./models/OLMoE-1B-7B-Q4_K_M.gguf --dense-percentile 0 --moe-percentile 75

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

### 3.3 5-Minute Continuous Optimization Frontier & Homeostatic Equilibrium (`--soak-secs 300`)

To measure how far a $7\text{B}$ MoE model can be compressed before affecting output token selection—and where live Auto-Healing naturally stabilizes—`OLMoE-1B-7B-0924-Instruct` (`Q4_K_M`, $64$ experts/layer) was driven continuously for **$301\text{ s}$ ($140$ samples)** across a $12$-prompt Rust systems corpus while stepping target compression from **$15\% \to 90\%$** (`benchmarks/autotune/olmoe_1b_7b_5min_soak.json`):

<p align="center">
  <img src="charts/olmoe_1b_7b_5min_soak.svg" alt="OLMoE-1B-7B 5-Minute Continuous Auto-Tune Optimization Frontier & Equilibrium" width="820">
</p>

1. **Lossless Top-1 Frontier ($55\%\text{–}65\%$ Cold):** Up to **$65\%$** target compression (**$2,270.8\text{ MiB}$** weights vs. $4,016.6\text{ MiB}$ baseline — **$-1.75\text{ GiB}$ / $-43.5\%$**, OS `VmRSS` **$2,917.7\text{ MiB}$**), the model preserves the exact greedy `top1` token on the canary Rust prompt ($\cos \ge 0.8444$).
2. **Physical Compression Peak ($85\%$ Target):** Live weight memory reaches **$2,001.2\text{ MiB}$** (**$-50.2\%$**, half the original `Q4_K_M` footprint), where aggressive compression begins touching active Rust experts/attention blocks ($\cos = 0.3065$, `top1` shifts).
3. **Homeostatic Auto-Heal Equilibrium ($t = 217\text{–}270\text{ s}$):** With forced tuning stopped, live Auto-Healing surgically restores the exact experts demanded by the $12$ Rust tasks and **locks onto a flat plateau at $3,490.29\text{ MiB}$ ($36.2\%$ cold in $1\text{-bit}$, zero oscillation across $t = 253\text{–}270\text{ s}$)**. Switching to PT/FR/ES/EN prose at $t = 270\text{ s}$ heals $+4.9\%$ multilingual paths and stabilizes at a second flat plateau of **$3,699.93\text{ MiB}$ ($31.3\%$ cold)**.
4. **Zero-Leak Vault Reset ($t = 301\text{ s}$):** After $140$ continuous demote/heal steps, `Vault Reset` restores **$4,016.62\text{ MiB}$** weights and **$4,060.59\text{ MiB}$** `VmRSS` (matching $t = 0\text{ s}$ `4,060.98 MiB`, `max_abs_diff = 8.58e-6`).

| Time (`s`) | Target | Weights (MiB) | Weight Savings | OS `VmRSS` (MiB) | Cold 1-Bit | Canary $\cos(\text{logits})$ | Canary `top1` |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0–30 | 0% | 4,016.62 | 0.0% | 4,076.73 | 0.0% | 1.0000 | exact |
| 35 | 15% | 3,594.90 | -10.5% | 3,637.64 | 13.5% | 0.9953 | **ok** |
| 55 | 25% | 3,266.19 | -18.7% | 3,526.51 | 24.9% | 0.9871 | **ok** |
| 76 | 35% | 3,003.10 | -25.2% | 3,340.84 | 31.0% | 0.9865 | **ok** |
| 98 | 45% | 2,736.04 | -31.9% | 3,161.88 | 41.0% | 0.9604 | **ok** |
| 121 | 55% | 2,468.48 | **-38.5%** | 3,007.57 | 51.0% | 0.9240 | **ok** |
| **144** | **65%** | **2,270.80** | **-43.5% (`-1.75 GiB`)** | **2,917.74** | **59.3%** | **0.8444** | **ok** |
| 166 | 75% | 2,107.04 | -47.5% | **2,895.46** | 67.0% | 0.6088 | shift |
| **190** | **85%** | **2,001.19** | **-50.2% (`-2.02 GiB`)** | 2,914.43 | 69.4% | 0.3065 | shift |
| 253–270 | *Equilibrium* | **3,490.29** | -13.1% (sustained) | 5,003.90 | **36.2%** | 0.6594 | shift |
| 279–294 | *Multilingual Shift* | **3,699.93** | -7.9% (sustained) | 5,274.43 | **31.3%** | — | — |
| 301 | *Vault Reset* | **4,016.62** | 0.0% (`diff=8.58e-6`) | **4,060.59** | **0.0%** | **1.0000** | **ok** |

> **Decoupled MoE Policy (`--dense-percentile 0 --moe-percentile 75`):** Keeping serial dense attention ($Q, K, V, O$) at $100\%$ precision while compressing up to **$75\%$** of cold MoE experts reduces `OLMoE-1B-7B` from `4,016.62 MiB` $\to$ **`2,189.86 MiB` ($-45.5\%$)** and OS `VmRSS` to **`2,233.75 MiB`** while preserving **$\cos(\text{logits}) = 0.9914$** and **`top1 = ok`**, with exact `max_abs_diff = 0.00e0` on `Vault Reset`. The same `PLTOVL01` overlays also run natively on **`--backend cuda --auto-tune`** via warp-parallel `Bit1` NVRTC kernels with zero-peak VRAM loading.

---

## 4. Reproducing the Trace & SVG Charts

Run against any local GGUF model (or `--synthetic` to generate a self-contained 2-layer $1024 \times 2048$ fixture in $< 2\text{ s}$ without external model downloads):

```sh
# Standard 5-phase lifecycle trace
cargo run --release --example autotune-memory-trace -- \
  --model models/compat-olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --tokens 8 --threads 16 \
  --output-dir docs/charts \
  --output-prefix olmoe_1b_7b_q4km_timeline

# 5-minute (300 s) continuous optimization frontier & equilibrium soak
cargo run --release --example autotune-memory-trace -- \
  --model models/compat-olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf \
  --soak-secs 300 --tokens 16 --threads 16 \
  --output-dir docs/charts \
  --output-prefix olmoe_1b_7b_5min_soak

# Fast hermetic synthetic model
cargo run --release --example autotune-memory-trace -- --synthetic --output-dir results
```
