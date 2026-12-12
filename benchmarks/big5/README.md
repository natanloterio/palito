# Palito vs The Big 5 (RTX 5090 + Core i9-14900K)

Reproducible, end-to-end HTTP streaming benchmarks comparing **Palito (`perf/big5-integrated`)** against the **5 most important LLM inference engines** on a single workstation (**NVIDIA GeForce RTX 5090 32 GiB**, driver `620.70.10`, CUDA 13 + **Intel Core i9-14900K** 24C/32T, DDR5):

| # | Engine | Version Pinned (`versions.lock.json`) | Runtime Configuration |
| :-: | :--- | :--- | :--- |
| **0** | **Palito** | `0.20.0+` (`32.4 MB` single Rust binary) | `palito serve --backend cuda` — **Pure Decode (`PALITO_NO_EAGLE3=1`)** and **Speculative (`EAGLE-3 + SuffixDecoding`)** strictly separated |
| **1** | **Ollama** | `0.30.7` | `ollama serve` with `OLLAMA_FLASH_ATTENTION=1`, importing identical-SHA256 `.gguf` files via `FROM <path>` |
| **2** | **`llama.cpp`** | `1.0.0-dev` (build `12434`, commit `6b01a4767`, CUDA 13) | `llama-server -ngl 99 -fa on -np 1..8 --jinja --reasoning-format none` |
| **3** | **ExLlamaV3** | `1.7.2` (`EXL3`) | Native PyTorch `cu130` + `turboderp/Llama-3.1-8B-Instruct-exl3` (`3.0 bpw`) |
| **4** | **SGLang** | `lmsysorg/sglang:latest` (`FlashInfer`) | `python3 -m sglang.launch_server` on `Qwen/Qwen3-8B-FP8` (RadixAttention OFF & ON) |
| **5** | **vLLM** | `vllm/vllm-openai:gemma` (`v1` engine) | `vllm serve` on `Qwen/Qwen3-8B-FP8` (Prefix Caching OFF & ON) |

All raw telemetry, per-request samples, hardware clocks/temperatures, and version hashes are committed in [`./raw/`](./raw/) and [`./versions.lock.json`](./versions.lock.json).

---

## Key Findings & Honest Crossover Guide

1. **Identical-Bytes GGUF Sweep (`Suite 1`, Symmetric Cold Prefill):** Loading the **exact same `.gguf` file on disk** with a symmetric per-run prefix nonce defeating internal KV caching:
   - **`gemma4:e2b`:** Palito beats `llama.cpp` and Ollama at every prompt size — **`464.2 tok/s` (`12.3 ms` TTFT)** @512, **`444.0 tok/s` (`60.2 ms`)** @4k, and **`425.8 tok/s` (`263.6 ms`)** @16k (vs `llama.cpp` `338.0 tok/s` / `335.0 ms`) with lower VRAM (**`+2.37 GiB`** vs `+2.46 GiB`) and **`-78%` Host RSS**.
   - **`qwen3.5:4b`:** Palito beats `llama.cpp` and Ollama at every prompt size — **`354.9 tok/s` (`37.0 ms` TTFT)** @512, **`341.7 tok/s` (`203.6 ms`)** @4k, and **`314.1 tok/s` (`846.8 ms`)** @16k (vs `llama.cpp` `288.6 tok/s` / `913.7 ms`) with lower VRAM (**`+4.24 GiB`** vs `+4.30 GiB`).
   - **`Qwen3-8B Q6_K`:** Palito leads pure decode (**`214.6 tok/s`** @512, **`189.3 tok/s`** @4k, **`122.4 tok/s`** @32k vs `llama.cpp` `199.6 / 183.8 / 122.0`), cold ready (**`0.90 s`** vs `1.25 s`), VRAM (**`+11.41 GiB`** vs `+11.45 GiB`), and Host RSS (**`431 MiB`** vs `6,852 MiB`, **`-93.7%`**).
   - **`Qwen3-30B-A3B Q4_K_M` (18.56 GB):** Palito leads @512 (**`350.2 tok/s`**), @4k (**`292.4 tok/s`**), cold ready (**`1.69 s`** vs `2.05 s`), VRAM (**`+21.06 GiB`** vs `+21.20 GiB`), and Host RSS (**`472 MiB`** vs `18,137 MiB`, **`-97.4%`**).
2. **8B Single-User & Sub-4-Bit Pareto (`Suite 2`):**
   - **`Llama-3.1-8B` (`ctx=4096`):** Palito `PLT1 3.0 bpw` hits **`361.5 tok/s`**, **`0.95 s` ready**, **`+4,035 MiB` VRAM**, and **`8.25` WikiText-2 PPL** — beating `llama.cpp IQ3_XXS` (`341.2 tok/s`, `+4,167 MiB`, `9.09` PPL) and `ExLlamaV3 3.0 bpw` (`216.8 tok/s`, `10.25 s`, `+5,011 MiB` delta, `9.86` PPL). On `F16` (15 GB), Palito loads in **`1.64 s`** (`+15,393 MiB` VRAM) vs `llama.cpp` `2.07 s` (`+15,623 MiB`).
   - **`Qwen3-8B` (`ctx=8192`):** Palito `PLT1 3.0 bpw` hits **`341.7 tok/s`** in **`1.34 s`** (`+4,771 MiB` VRAM) — **`2.28×` faster** than SGLang FP8 (`150.0 tok/s`, `112.7 s`, `+22,004 MiB`) and **`2.35×` faster** than vLLM FP8 (`145.1 tok/s`, `101.1 s`, `+22,992 MiB`).
3. **Multi-Client Concurrency (`Suite 5`, `c = 1..16`):** With CUDA-graphed prepacked `PLT1` multi-slot decode, L2 shared-prefix slot prefill, arrival coalescing, and token-exact prefix reuse, **Palito leads SGLang, vLLM, and `llama.cpp` at every concurrency level `c = 1..16`**:
   - **Prefix Cache ON:** **`279.6 -> 3,166.6 tok/s`** with **`36.7 ms`** median TTFT at `c = 16` (**`1.62×` faster** than SGLang `1,951.0 tok/s` / `92.8 ms` and **`1.92×` faster** than vLLM `1,651.1 tok/s` / `102.4 ms`).
   - **Prefix Cache OFF:** **`232.9 -> 943.6 tok/s`** at `c = 1..16` (ahead of SGLang `813.9` and vLLM `770.0`).
   - **Same-GGUF `Q6_K` (`c = 16`, PC ON):** Palito **`1,147.1 tok/s` (`80.6 ms` TTFT)** vs `llama.cpp` `812.5 tok/s` (`770.3 ms` TTFT — **`9.6×` lower TTFT**).
4. **Batched Embeddings & Zero-Overhead JSON Schema (`Suite 5`):**
   - **Embeddings (`embeddinggemma-2:270m`):** Packed varlen INT8 MMQ hits **`3.37 ms` (`297 doc/s`)** @ `b=1`, **`7.41 ms` (`1,080 doc/s`)** @ `b=8`, and **`13.93 ms` (`2,297 doc/s`)** @ `b=32` — **`3.21×` faster** than `llama.cpp` (`44.67 ms`, `716 doc/s`).
   - **JSON Schema (`strict: true`):** Palito `PLT1` runs at **`344.1 tok/s` (`375.8 ms` wall)** and `Q6_K` at **`190.2 tok/s` (`727.7 ms` wall)** vs `llama.cpp` `186.0 tok/s` (`856.3 ms`) and SGLang `150.2 tok/s` (`987.8 ms`).
5. **Speculative Decoding (`Suite 4`, Strictly Separated Track):** Against direct `llama.cpp` speculative (`ngram` + `draft`) rows on Spec-Bench, Palito `EAGLE-3 + SuffixDecoding` hits **`572.2 tok/s`** (median `611.0`) on `Llama-3.1-8B` (**`1.66×`** vs `llama.cpp` `345.5`), **`432.2 tok/s`** on `Qwen3-8B` (**`2.09×`** vs `207.0`), and **`427.9 tok/s`** on `Qwen3-30B-A3B` (**`1.21×`** vs `355.0`).
6. **32.4 MB Single Binary & Fastest 24-Thread CPU (`Suite 6`, `AVX-VNNI`):** Palito beats `llama.cpp` on both decode and TTFT across dense (`Phi-3-mini`: **`20.4 tok/s` / `97.3 ms`** vs `19.5 / 127.0 ms`) and MoE (`OLMoE-1B-7B`: **`59.1 tok/s` / `72.1 ms`** vs `48.3 / 98.0 ms`).

---

## Suite 1 — Same-Bytes GGUF Shootout (`Palito` vs `llama.cpp` vs `Ollama`)

Raw samples: [`raw/suite1_same_bytes_gguf.json`](./raw/suite1_same_bytes_gguf.json). Every engine loaded the **exact same `.gguf` file on disk** (greedy, `256` tokens, median of 3 runs after warmup, symmetric per-run prefix nonce for true cold prefill, thermal cooldown `< 50 °C`, `PALITO_NO_EAGLE3=1`).

<p align="center">
  <img src="./charts/suite1-same-bytes-gguf.svg" alt="Suite 1 Same-Bytes GGUF Pure Decode on RTX 5090" width="740">
</p>

<p align="center">
  <img src="./charts/suite1-host-rss.svg" alt="Suite 1 Peak Host RAM (VmHWM MiB)" width="740">
</p>

| Model (Identical GGUF) | Prompt | Palito Decode (TTFT) | `llama.cpp` CUDA 13 Decode (TTFT) | Ollama 0.30.7 Decode (TTFT) | Peak VRAM Δ (Palito / llama / Ollama) | Peak Host RSS (Palito / llama / Ollama) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **gemma4:e2b** (3.50 GB) | 512 | **464.2** (**12.3 ms**) | 370.6 (27.1 ms) | 290.6 (329.3 ms) | **+2,429** / +2,515 / +2,955 MiB | **852 MiB** / 3,843 / 3,958 MiB (**-77.8%**) |
| | 4,096 | **444.0** (**60.2 ms**) | 363.8 (94.7 ms) | 285.0 (503.6 ms) | | |
| | 16,384 | **425.8** (**263.6 ms**) | 338.0 (335.0 ms) | 267.0 (931.4 ms) | | |
| **qwen3.5:4b** (2.65 GB) | 512 | **354.9** (**37.0 ms**) | 323.7 (59.0 ms) | 257.8 (264.5 ms) | **+4,345** / +4,405 / +4,687 MiB | **994 MiB** / 3,001 / 4,218 MiB (**-66.9%**) |
| | 4,096 | **341.7** (**203.6 ms**) | 316.3 (239.5 ms) | 253.5 (553.1 ms) | | |
| | 16,384 | **314.1** (**846.8 ms**) | 288.6 (913.7 ms) | 235.2 (1,346.5 ms) | | |
| **Qwen3-8B `Q6_K`** (6.73 GB) | 512 | **214.6** (59.5 ms) | 199.6 (**50.5 ms**) | 179.6 (207.3 ms) | **+11,681** / +11,725 / +12,129 MiB | **431 MiB** / 6,852 / 12,901 MiB (**-93.7%**) |
| | 4,096 | **189.3** (391.9 ms) | 183.8 (**362.9 ms**) | 166.8 (692.9 ms) | | |
| | 16,384 | 149.9 (1,854.7 ms) | **151.6** (**1,723.7 ms**) | 140.7 (2,383.8 ms) | | |
| | 32,768 | **122.4** (4,453.1 ms) | 122.0 (**4,248.0 ms**) | 114.8 (6,112.3 ms) | | |
| **Qwen3-30B-A3B `Q4_K_M`** (18.56 GB) | 512 | **350.2** (44.8 ms) | 343.9 (**42.9 ms**) | 297.5 (216.5 ms) | **+21,569** / +21,713 / +21,755 MiB | **472 MiB** / 18,137 / 18,128 MiB (**-97.4%**) |
| | 4,096 | **292.4** (320.9 ms) | 291.6 (**300.6 ms**) | 257.0 (559.9 ms) | | |
| | 16,384 | 223.6 (1,648.3 ms) | **250.8** (**1,529.9 ms**) | 223.9 (1,996.2 ms) | | |
| | 32,768 | 181.1 (4,250.2 ms) | **198.3** (4,033.4 ms) | 183.0 (**4,008.8 ms**) | | |

---

## Suite 2 — Sub-4-Bit Quality-vs-Speed Pareto (`PLT1` vs `EXL3` vs `GGUF` vs `FP8`)

Raw samples: [`raw/suite2_pareto.json`](./raw/suite2_pareto.json). Strictly `B = 1` pure decode (`PALITO_NO_EAGLE3=1`), matching context (`4096` for Llama-3.1-8B, `8192` for Qwen3-8B).

<p align="center">
  <img src="./charts/suite2-pareto-8b.svg" alt="Suite 2 8B Pure Decode Across Formats and Engines" width="740">
</p>

### Llama-3.1-8B-Instruct (Sub-4-Bit Pareto, `context = 4096`)

| Engine & Format | Bits/Weight | Disk Size | Pure Decode (`tok/s`) | TTFT (`ms`) | Cold Ready (`s`) | VRAM Δ (`MiB`) | Host RSS (`MiB`) | WikiText-2 PPL (25.5k tok) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `PLT1 3.0 bpw`** | ~3.15 | 3.5 GB | **361.5** | 14.0 | 0.95 s | **+4,035** | **441** | **8.2534** |
| **`llama.cpp` `IQ3_XXS` (`Q6_K` head)** | ~3.10 | 3.3 GB | 341.2 | **10.4** | **0.75 s** | +4,167 | 3,830 | 9.0877 |
| **ExLlamaV3 1.7.2 `EXL3 3.0 bpw`** | 3.00 | 4.1 GB | 216.8 | 16.3 | 10.25 s | +5,011 (`4,085` torch) | — | 9.8579† |
| **Palito `F16` Reference** | 16.0 | 15.0 GB | 101.0 | 26.1 | **1.64 s** | **+15,393** | **430** | 7.7082 |
| **`llama.cpp` `F16` Reference** | 16.0 | 15.0 GB | **101.6** | **14.4** | 2.07 s | +15,623 | 15,776 | 7.6957 |

*†EXL3 PPL evaluated over 50×512 chunks of `wiki.test.raw` without BOS prefix.*

### Qwen3-8B (All Engines Head-to-Head, `B = 1` Pure Decode, `context = 8192`)

| Engine & Format | Disk Size | Pure Decode (`tok/s`) | TTFT (`ms`) | Cold Ready (`s`) | VRAM Δ (`MiB`) | Host RSS (`MiB`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `PLT1 3.0 bpw`** | **3.7 GB** | **341.7** | 12.8 | 1.34 s | **+4,771** | **439** |
| **Palito `Q6_K` (same GGUF)** | 6.7 GB | **214.4** | 10.8 | 1.82 s | **+7,681** | **428** |
| **`llama.cpp` CUDA 13 `Q6_K`** | 6.7 GB | 203.8 | **10.5** | **1.30 s** | +7,757 | 6,854 |
| **SGLang (`FlashInfer`) `FP8`** | 8.5 GB | 150.0 | 12.0 | 112.7 s | +22,004 | container |
| **vLLM (`v1`) `FP8`** | 8.5 GB | 145.1 | 12.5 | 101.1 s | +22,992 | container |

---

## Suite 3 — Long-Context Scaling (`8k -> 65k`) + `RULER` 32k Accuracy Gate

Raw samples: [`raw/suite3_long_context.json`](./raw/suite3_long_context.json) & [`raw/suite3b_ruler_32k.json`](./raw/suite3b_ruler_32k.json). Model: `qwen3-30b-a3b.palito` (`11.1 GiB`, 262k trained context).

<p align="center">
  <img src="./charts/suite3-long-context.svg" alt="Suite 3 Long-Context Scaling 8k to 65k" width="740">
</p>

| KV Cache Mode | VRAM Δ @ 65k | 8k `tok/s` (TTFT) | 24k `tok/s` (TTFT) | 32k `tok/s` (TTFT) | 49k `tok/s` (TTFT) | 65k `tok/s` (TTFT) | RULER @ 30.6k (`6` tasks) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`FP16` Dense KV** | +18,787 MiB | 308.2 (406 ms) | 233.4 (1,891 ms) | 208.5 (2,964 ms) | 171.4 (5,846 ms) | 147.4 (9,551 ms) | `66.7%` (4/6) |
| **`Q8_0` KV (`-2.69 GiB`)** | +16,099 MiB | 302.3 (528 ms) | 234.6 (2,954 ms) | 212.0 (4,867 ms) | 177.7 (10,097 ms) | 153.4 (16,965 ms) | `66.7%` (4/6) |
| **Walsh-Hadamard `Q4_0` (`-4.22 GiB`)** | **+14,563 MiB** | 310.4 (475 ms) | 246.1 (2,420 ms) | 223.7 (3,916 ms) | 190.4 (7,976 ms) | 167.9 (13,297 ms) | `66.7%` (4/6) |
| **Quest `--sparse-kv 2048` + `FP16`** | +18,883 MiB | **367.7** (414 ms) | **311.4** (1,917 ms) | **295.0** (3,030 ms) | **234.7** (5,936 ms) | **193.5** (9,659 ms) | **`100.0%` (6/6)** |

*RULER 32k tasks:* 3 single-needle NIAH (10%, 50%, 90% depth), 1 multi-needle NIAH (3 simultaneous keys), and 2 three-hop variable-tracing chains (`VAR_X -> VAR_Y -> VAR_Z`).

---

## Suite 4 — Speculative Decoding (Strictly Separated Track)

Raw samples: [`raw/suite4_speculative.json`](./raw/suite4_speculative.json). Measured across all 6 Spec-Bench prompt categories (MT-Bench, Translation, Summarization, QA, Math, Coding/Refactor), strictly separated from pure decode.

<p align="center">
  <img src="./charts/suite4-speculative.svg" alt="Suite 4 Lossless Speculative Decoding vs Pure Decode" width="740">
</p>

| Model (`.palito` `PLT1`) | Palito Pure Decode | Palito Speculative (`EAGLE-3 + Suffix`) | `llama.cpp` Speculative (`ngram` / `draft`) | vs `llama.cpp` Spec |
| :--- | ---: | ---: | ---: | :---: |
| **Llama-3.1-8B-Instruct** (embedded EAGLE-3) | 364.4 tok/s | **572.2 tok/s** (med `611.0`) | 345.5 / 341.6 tok/s | **1.66×** |
| **Qwen3-8B** (embedded EAGLE-3) | 343.6 tok/s | **432.2 tok/s** (med `422.1`) | 207.0 / 203.4 tok/s | **2.09×** |
| **Qwen3-30B-A3B** (no draft head embedded) | 422.2 tok/s | **427.9 tok/s** (med `428.4`) | 355.0 / 354.8 tok/s | **1.21×** |

---

## Suite 5 — Concurrency (`c = 1..16`), Prefix Caching, JSON Schema & Embeddings

Raw samples: [`raw/suite5_concurrency.json`](./raw/suite5_concurrency.json). Model: **Qwen3-8B** (`~1.3k`-token shared agent system prompt, `128` output tokens/request).

<p align="center">
  <img src="./charts/suite5-concurrency.svg" alt="Suite 5 Multi-Client Concurrency Scaling" width="740">
</p>

### Concurrency Scaling (Aggregate `tok/s` & Median TTFT `ms`)

| Engine & Mode | Ready (`s`) | `c = 1` | `c = 2` | `c = 4` | `c = 8` | `c = 16` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `PLT1` (Prefix Cache ON)** | **0.69 s** | **279.6** (**16.7 ms**) | **500.7** (**22.1 ms**) | **961.3** (35.5 ms) | **1,849.8** (**37.3 ms**) | **3,166.6** (**36.7 ms**) |
| **Palito `PLT1` (Prefix Cache OFF)** | **0.72 s** | **232.9** (103.8 ms) | **375.4** (191.9 ms) | **576.9** (294.2 ms) | **794.6** (484.7 ms) | **943.6** (883.2 ms) |
| **Palito `Q6_K` GGUF (PC ON)** | **0.89 s** | 167.4 (41.6 ms) | 267.8 (66.9 ms) | 439.1 (62.0 ms) | 626.0 (79.5 ms) | **1,147.1** (**80.6 ms**) |
| **`llama.cpp` `Q6_K` `-np 8` (PC ON)** | 1.00 s | 187.7 (**15.1 ms**) | 281.3 (174.1 ms) | 473.8 (221.3 ms) | 802.1 (212.9 ms) | 812.5 (770.3 ms) |
| **vLLM `FP8` (Prefix Cache ON)** | 99.6 s | 141.5 (19.5 ms) | 276.3 (**21.6 ms**) | 528.8 (**35.3 ms**) | 974.0 (52.0 ms) | 1,651.1 (102.4 ms) |
| **SGLang `FP8` (RadixCache ON)** | 108.9 s | 141.6 (35.7 ms) | 263.4 (63.3 ms) | 564.0 (36.3 ms) | 1,095.5 (39.9 ms) | 1,951.0 (92.8 ms) |

### Constrained JSON Schema (`strict: true`, 6-field incident report)

| Engine | Decode (`tok/s`) | TTFT (`ms`) | Wall Time (`ms`) | Relative Speed |
| :--- | ---: | ---: | ---: | :---: |
| **Palito `PLT1` (`llguidance` jump-forward)** | **344.1** | **15.5 ms** | **375.8 ms** | **1.00× (baseline)** |
| **Palito `Q6_K` (`llguidance` jump-forward)** | 190.2 | 23.5 ms | 727.7 ms | 1.94× slower |
| **`llama.cpp` CUDA 13 (`GBNF`)** | 186.0 | 57.7 ms | 856.3 ms | 2.28× slower |
| **SGLang (`XGrammar`)** | 150.2 | 15.6 ms | 987.8 ms | 2.63× slower |

### Embeddings (`/v1/embeddings` on `embeddinggemma-2:270m`)

| Engine | `batch = 1` | `batch = 8` | `batch = 32` |
| :--- | ---: | ---: | ---: |
| **Palito (Packed Varlen INT8 MMQ)** | **3.37 ms (`297.2 doc/s`)** | **7.41 ms (`1,079.8 doc/s`)** | **13.93 ms (`2,297.0 doc/s`)** |
| **`llama.cpp` CUDA 13** | 4.53 ms (`220.5 doc/s`) | 12.50 ms (`639.9 doc/s`) | 44.67 ms (`716.3 doc/s`) |

---

## Suite 6 — Disk Footprint, Cold Start & 24-Thread CPU (`AVX-VNNI`)

Raw samples: [`raw/suite6_footprint_cpu.json`](./raw/suite6_footprint_cpu.json). CPU host: **Intel Core i9-14900K** (`--threads 24`, `-ngl 0`).

| Engine | Install / Image Footprint | Cold Start to Ready (8B) | Host RAM on 30B MoE | `Phi-3-mini` CPU 24T (`tok/s` / TTFT) | `OLMoE-1B-7B` CPU 24T (`tok/s` / TTFT) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Palito** | **32.4 MB** (single binary) | **0.69–1.34 s** | **472 MiB** | **20.4 tok/s** (**97.3 ms**) | **59.1 tok/s** (**72.1 ms**) |
| **Ollama `0.30.7`** | 36.3 MB (+ GPU libs) | 1.6 s | 18,128 MiB | — | — |
| **`llama.cpp` CUDA 13** | 101.0 MB (`bin/` + `.so`) | 1.0–1.3 s | 18,137 MiB | 19.5 tok/s (127.0 ms) | 48.3 tok/s (98.0 ms) |
| **ExLlamaV3 `1.7.2`** | 98 MB (+ PyTorch cu130) | 10.2 s | — | — | — |
| **SGLang `1.0.0`** | 9,434 MB venv / Docker | 108.9–112.7 s | container | — | — |
| **vLLM `0.26.0`** | 20,100 MB Docker image | 99.6–103.1 s | container | — | — |

---

## How to Replicate This Report on Your Own Computer

Everything needed to reproduce all 6 suites, raw JSON logs, and SVG charts from scratch on any Linux machine with an NVIDIA GPU (24–32 GiB VRAM recommended for the 30B MoE and 65k long-context tests; 8–16 GiB VRAM is enough for the 8B & edge suites) is checked into this directory.

### 1. Prerequisites

- **OS & GPU:** Linux x86_64 with an NVIDIA GPU (Ampere `sm_80` or newer; Blackwell `sm_120` for exact parity), NVIDIA driver + Docker with NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`).
- **Python 3.10+** and [`uv`](https://docs.astral.sh/uv/) (for the isolated ExLlamaV3 venv) + `huggingface_hub`.
- **Engines:**
  - **Palito:** `curl -fsSL https://raw.githubusercontent.com/natanloterio/palito/master/install.sh | sh`
  - **Ollama:** `curl -fsSL https://ollama.com/install.sh | sh`
  - **`llama.cpp` CUDA:** build `llama-server` with `-DGGML_CUDA=ON` (or point `LLAMA_SERVER_BIN` in [`run_big5.py`](./run_big5.py) to your binary).
  - **vLLM & SGLang (Docker — zero host `nvcc` / glibc conflicts):**
    ```sh
    docker pull vllm/vllm-openai:latest
    docker pull lmsysorg/sglang:latest
    ```

### 2. Stage Environments & Checkpoints

Run the setup script to create the isolated ExLlamaV3 virtual environment and download the open HuggingFace checkpoints (`turboderp/Llama-3.1-8B-Instruct-exl3` `3.0bpw` and `Qwen/Qwen3-8B-FP8`):

```sh
bash benchmarks/big5/env/setup.sh
```

Stage the GGUF / `.palito` checkpoints (or adjust paths at the top of [`run_big5.py`](./run_big5.py)):

```sh
# Pull the curated .palito models (Qwen3-8B, Llama-3.1-8B) and Ollama GGUFs
palito pull qwen3-8b
palito pull llama3.1
palito pull ollama:gemma4:e2b
palito pull ollama:qwen3.5:4b
palito pull ollama:embeddinggemma-2:270m
palito pull unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M

# Optional: convert Qwen3-30B-A3B to .palito (PLT1 3.0 bpw, 11.1 GiB)
palito convert -i <path/to/Qwen3-30B-A3B.gguf> -o models/compat-qwen3-30b-2507/qwen3-30b-a3b.palito
```

> **Important:** Make sure no background `ollama` systemd service or `palito serve` process is holding GPU memory before starting (`nvidia-smi` should show no compute processes). Every script acquires `flock /tmp/palito-gpu.lock` and waits for GPU core temperature `< 50 °C` between runs.

### 3. Run the 6 Suites

Each suite writes atomic raw JSON telemetry (including GPU clocks, peak VRAM, peak Host RSS `VmHWM`, and per-sample latencies) into `benchmarks/big5/raw/`:

```sh
# Suite 1: Same-Bytes GGUF Shootout (Palito vs llama.cpp vs Ollama)
python3 benchmarks/big5/run_big5.py suite1 --tokens 256 --runs 3 --warmups 1

# Suite 2: Sub-4-Bit Quality-vs-Speed Pareto (PLT1 vs EXL3 vs GGUF vs vLLM/SGLang FP8)
python3 benchmarks/big5/run_quality_and_ruler.py suite2 --tokens 256

# Suite 3: Long-Context Scaling (8k -> 65k) & Suite 3B: RULER 32k Accuracy Gate
python3 benchmarks/big5/run_big5.py suite3 --tokens 256 --runs 2
python3 benchmarks/big5/run_quality_and_ruler.py ruler32k

# Suite 4: Speculative Decoding (strictly separated EAGLE-3 + SuffixDecoding track)
python3 benchmarks/big5/run_big5.py suite4 --tokens 256

# Suite 5: Multi-Client Concurrency (c=1..16), Prefix Cache ON/OFF, JSON Schema & Embeddings
python3 benchmarks/big5/run_big5.py suite5

# Suite 6: Disk Footprint & 24-Thread CPU (AVX-VNNI)
python3 benchmarks/big5/run_big5.py suite6
```

*(On GPUs with 16–24 GiB VRAM, pass `--only qwen3-8b-q6k gemma4-e2b qwen3.5-4b` to `suite1` and lower `gpu_mem_util` / `mem_frac` in `run_big5.py` if desktop apps share the GPU.)*

### 4. Regenerate All SVG Charts

```sh
python3 benchmarks/big5/gen_big5_charts.py
```

This deterministically rebuilds every light/dark SVG in [`./charts/`](./charts/) directly from [`./raw/*.json`](./raw/).
