# Palito vs The Big 5 (RTX 5090 + Core i9-14900K)

Reproducible, end-to-end HTTP streaming benchmarks comparing **Palito `v0.20.0`** against the **5 most important LLM inference engines** on a single workstation (**NVIDIA GeForce RTX 5090 32 GiB**, driver `615.71.09`, CUDA 13 + **Intel Core i9-14900K** 24C/32T, DDR5):

| # | Engine | Version Pinned (`versions.lock.json`) | Runtime Configuration |
| :-: | :--- | :--- | :--- |
| **0** | **Palito** | `0.20.0` (`29.5 MB` single Rust binary) | `palito serve --backend cuda` — **Pure Decode (`PALITO_NO_EAGLE3=1`)** and **Speculative (`EAGLE-3 + SuffixDecoding`)** strictly separated |
| **1** | **Ollama** | `0.30.7` | `ollama serve` with `OLLAMA_FLASH_ATTENTION=1`, importing identical-SHA256 `.gguf` files via `FROM <path>` |
| **2** | **`llama.cpp`** | `1.0.0-dev` (build `12434`, commit `6b01a4767`, CUDA 13) | `llama-server -ngl 99 -fa on -np 1..8 --jinja --reasoning-format none` |
| **3** | **ExLlamaV3** | `1.7.2` (`EXL3`) | Native PyTorch `cu130` + `turboderp/Llama-3.1-8B-Instruct-exl3` (`3.0 bpw`) |
| **4** | **SGLang** | `lmsysorg/sglang:latest` (`FlashInfer`) | `python3 -m sglang.launch_server` on `Qwen/Qwen3-8B-FP8` (RadixAttention OFF & ON) |
| **5** | **vLLM** | `vllm/vllm-openai:gemma` (`v1` engine) | `vllm serve` on `Qwen/Qwen3-8B-FP8` (Prefix Caching OFF & ON) |

All raw telemetry, per-request samples, hardware clocks/temperatures, and version hashes are committed in [`./raw/`](./raw/) and [`./versions.lock.json`](./versions.lock.json).

---

## Key Findings & Honest Crossover Guide

1. **Identical-Bytes GGUF Sweep (`Suite 1`):** Loading the **exact same `Qwen3-30B-A3B-Q4_K_M.gguf` (18.56 GB)** file, Palito hits **`365.1 tok/s`** pure decode at 512 tokens (`+62%` vs `llama.cpp` `225.2`, `+22%` vs Ollama `300.2`) and **`191.7 tok/s`** at 32k (`47 ms` -> `3,398 ms` TTFT) while using **`704 MiB` Host RAM** vs **`18,139 MiB`** for `llama.cpp` and Ollama (**`-96.1%` Host RSS**). On `gemma4:e2b`, Palito hits **`435.7 tok/s`** (`+2.33 GiB` VRAM) vs `llama.cpp` `373.2` and Ollama `276.9`.
2. **8B Single-User & Sub-4-Bit Pareto (`Suite 2`):** On `Qwen3-8B` (`B=1` pure decode), Palito `PLT1 3.0 bpw` hits **`347.7 tok/s`** in **`1.35 s` cold start** (`+6.1 GiB` VRAM) — **`2.32×` faster** than **SGLang FP8** (`150.0 tok/s`, `112.7 s` cold start, `+22.0 GiB` VRAM) and **`2.40×` faster** than **vLLM FP8** (`145.1 tok/s`, `101.1 s` cold start, `+23.0 GiB` VRAM). On `Llama-3.1-8B` at 3.0 bpw, Palito `PLT1` delivers **`367.1 tok/s` at `8.25` WikiText-2 PPL** vs `llama.cpp IQ3_XXS` (`344.8 tok/s`, `9.09` PPL) and `ExLlamaV3 3.0 bpw` (`218.5 tok/s`).
3. **Long-Context 65k Scaling & 100% RULER 32k Recall (`Suite 3`):** On `Qwen3-30B-A3B .palito` at 65k tokens, Walsh-Hadamard `Q4_0` KV cuts VRAM by **`-4.22 GiB`** (`14.56` vs `18.79 GiB`) while speeding up 65k decode **`+14%`** (`167.9` vs `147.4 tok/s`) with **zero recall loss** on RULER 32k (`66.7%` = identical to `FP16`). Enabling **Quest `--sparse-kv 2048`** reaches **`295.0 tok/s` @ 32k (`+41.5%`)**, **`193.5 tok/s` @ 65k (`+31.3%`)**, and **`100.0% (6/6)`** on RULER 32k by filtering out haystack distractor noise.
4. **Zero-Overhead JSON Schema (`Suite 5`):** With `strict: true` JSON Schema generation (`llguidance` jump-forward), Palito runs at **`347.2 tok/s`** (`13.7 ms` TTFT, `371 ms` wall — **0.1% overhead** vs unconstrained `347.7 tok/s`), beating `llama.cpp` (`188.4 tok/s`, `846 ms` wall, **`2.28×` faster**) and SGLang `XGrammar` (`150.2 tok/s`, `988 ms` wall, **`2.66×` faster**).
5. **Honest Multi-Client Concurrency Crossover (`Suite 5`):** At **`c = 1`** (single local developer / coding agent), Palito leads all engines (**`269 tok/s`**, `0.7 s` ready vs `190` `llama.cpp`, `142` SGLang, `141` vLLM). At **`c = 4..16`** concurrent clients, **SGLang** (`1,951 tok/s` @ `c=16`), **vLLM** (`1,651 tok/s`), and **`llama.cpp -np 8`** (`879 tok/s`) pull decisively ahead because their continuous batchers execute `B > 1` GEMMs in parallel, whereas Palito `0.20.0` `PLT1` currently serializes decode slots (`~244 tok/s` flat).
6. **Honest Gaps Surfaced for Future Palito Cycles:** (a) Batched `B > 1` continuous batching for `PLT1` (`c >= 4` serving); (b) TensorCore prefill for `Gemma4Cuda`/`Qwen35Cuda` (where `llama.cpp` cuBLAS prefill is faster at 4k–16k prompts); and (c) batched `/v1/embeddings` forward pass (`llama.cpp` hits `746 doc/s` @ `b=32` vs Palito's sequential `174 doc/s`).
7. **29.5 MB Footprint & Fastest CPU AVX-VNNI (`Suite 6`):** Palito ships as a **`29.5 MB`** single binary (vs `101 MB` `llama.cpp CUDA 13`, `9.4 GB` SGLang venv, `20.1 GB` vLLM Docker) and beats `llama.cpp` on 24-thread CPU (`i9-14900K`) on both dense (`Phi-3-mini`: `20.6` vs `19.8 tok/s`, **`2.05×` faster TTFT**) and MoE (`OLMoE-1B-7B`: **`61.0` vs `48.2 tok/s`**, `+26.6%`).

### When to Use Which Engine

| Workload | Best Choice | Why |
| :--- | :--- | :--- |
| **Local coding agent / single dev (`c = 1..2`), instant CLI, low RAM** | **Palito (`v0.20.0`)** | Fastest `B=1` pure & speculative decode, `0.7–1.4 s` startup, `<700 MiB` Host RAM, `29.5 MB` binary, zero-overhead JSON Schema, 22/22 recent Ollama models |
| **Long-context 32k–65k on 1× 24–32 GiB GPU** | **Palito (`Q4_0` / `Quest`)** | `-4.2 GiB` KV VRAM, `+31–42%` decode speedup, `100%` RULER 32k recall with Quest `--sparse-kv 2048` |
| **Multi-tenant API serving (`c = 4..64+` concurrent users)** | **SGLang** or **vLLM** | RadixAttention / PagedAttention continuous batching scales to `1,651–1,951 tok/s` at `c = 16` |
| **High-throughput batched embeddings (`b >= 8`)** | **`llama.cpp`** or **vLLM** | Native batched encoder forward (`746 doc/s` @ `b=32` on `embeddinggemma-2:270m`) |
| **Zero-setup model manager / GUI ecosystem** | **Ollama** or **Palito** | `palito run ollama:<model>` pulls directly from Ollama's registry with higher `tok/s` and `-95%` Host RAM |

---

## Suite 1 — Same-Bytes GGUF Shootout (`Palito` vs `llama.cpp` vs `Ollama`)

Raw samples: [`raw/suite1_same_bytes_gguf.json`](./raw/suite1_same_bytes_gguf.json). Every engine loaded the **exact same `.gguf` file on disk** (greedy, `256` tokens, median of 3 runs after warmup, thermal cooldown `< 50 °C` between engines, `PALITO_NO_EAGLE3=1`).

<p align="center">
  <img src="./charts/suite1-same-bytes-gguf.svg" alt="Suite 1 Same-Bytes GGUF Pure Decode on RTX 5090" width="740">
</p>

<p align="center">
  <img src="./charts/suite1-host-rss.svg" alt="Suite 1 Peak Host RAM (VmHWM MiB)" width="740">
</p>

| Model (Identical GGUF) | Prompt | Palito 0.20.0 Decode (TTFT) | `llama.cpp` CUDA 13 Decode (TTFT) | Ollama 0.30.7 Decode (TTFT\*) | Peak VRAM Δ (Palito / llama / Ollama) | Peak Host RSS (Palito / llama / Ollama) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Qwen3-30B-A3B `Q4_K_M`** (18.56 GB) | 512 | **365.1** (**47 ms**) | 225.2 (73 ms) | 300.2 (135 ms) | +22.4 / +21.7 / +21.8 GiB | **704 MiB** / 18,140 / 18,129 MiB (**-96.1%**) |
| | 4,096 | **300.6** (**259 ms**) | 215.3 (317 ms) | 260.8 (137 ms\*) | | |
| | 16,384 | **240.0** (**1,298 ms**) | 191.8 (1,590 ms) | 226.6 (154 ms\*) | | |
| | 32,768 | **191.7** (**3,398 ms**) | 156.5 (4,153 ms) | 185.3 (172 ms\*) | | |
| **Qwen3-8B `Q6_K`** (6.73 GB) | 512 | 200.1 (118 ms) | **202.0** (**50 ms**) | 182.1 (126 ms) | +13.0 / +11.7 / +12.1 GiB | **365 MiB** / 6,851 / 6,848 MiB (**-94.7%**) |
| | 32,768 | 122.0 (6,388 ms) | **122.8** (**4,219 ms**) | 116.4 (174 ms\*) | | |
| **gemma4:e2b** (3.50 GB) | 512 | **435.7** (354 ms) | 373.2 (**27 ms**) | 276.9 (285 ms) | **+2.33** / +2.52 / +2.96 GiB | **546 MiB** / 3,846 / 3,873 MiB (**-85.8%**) |
| | 16,384 | 315.2 (16,925 ms†) | **341.4** (**332 ms**) | 270.3 (377 ms\*) | | |
| **qwen3.5:4b** (2.65 GB) | 512 | **328.1** (197 ms) | 324.5 (**60 ms**) | 258.9 (200 ms) | +4.67 / +4.40 / +4.69 GiB | **551 MiB** / 3,003 / 3,008 MiB (**-81.6%**) |
| | 16,384 | 255.0 (7,226 ms†) | **287.2** (**924 ms**) | 236.5 (223 ms\*) | | |

*\*Note on Ollama TTFT:* Ollama's `/v1/chat/completions` endpoint does not expose `cache_prompt: false`, so repeated identical prompts at 4k–32k reuse Ollama's internal KV prefix cache (showing ~137–377 ms cache-hit TTFT rather than cold prefill).
*†Note on `gemma4:e2b` / `qwen3.5:4b` prefill:* Palito's dedicated `Gemma4Cuda` and `Qwen35Cuda` backends currently use scalar/non-TensorCore prefill rather than cuBLAS/IMMA, making long-prompt prefill slower than `llama.cpp` even when pure decode is faster.

---

## Suite 2 — Sub-4-Bit Quality-vs-Speed Pareto (`PLT1` vs `EXL3` vs `GGUF` vs `FP8`)

Raw samples: [`raw/suite2_pareto.json`](./raw/suite2_pareto.json). Strictly `B = 1` pure decode (`PALITO_NO_EAGLE3=1`).

<p align="center">
  <img src="./charts/suite2-pareto-8b.svg" alt="Suite 2 8B Pure Decode Across Formats and Engines" width="740">
</p>

### Llama-3.1-8B-Instruct (Sub-4-Bit Pareto)

| Engine & Format | Bits/Weight | Disk Size | Pure Decode (`tok/s`) | TTFT (`ms`) | Cold Ready (`s`) | VRAM Δ (`MiB`) | Host RSS (`MiB`) | WikiText-2 PPL (25.5k tok) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito 0.20.0 `PLT1 3.0 bpw`** | ~3.15 | 3.5 GB | **367.1** | 12.8 | 8.8 s | +5,475 | **495** | **8.2534** |
| **`llama.cpp` `IQ3_XXS` (`Q6_K` head)** | ~3.10 | 3.3 GB | 344.8 | 10.0 | **1.5 s** | +4,168 | 3,831 | 9.0877 |
| **ExLlamaV3 1.7.2 `EXL3 3.0 bpw`** | 3.00 | 4.1 GB | 218.5 | **5.3** | 9.9 s | **4,085**\* | — | 9.8579† |
| **Palito 0.20.0 `F16` Reference** | 16.0 | 15.0 GB | 102.5 | 39.1 | 21.1 s | +17,441 | **406** | 7.7082 |
| **`llama.cpp` `F16` Reference** | 16.0 | 15.0 GB | 102.5 | 14.4 | 5.0 s | +15,620 | 15,774 | 7.6957 |

*\*ExLlamaV3 reports `torch.cuda.max_memory_allocated()`. †EXL3 PPL evaluated over 50×512 chunks of `wiki.test.raw` without BOS prefix.*

### Qwen3-8B (All Engines Head-to-Head, `B = 1` Pure Decode)

| Engine & Format | Disk Size | Pure Decode (`tok/s`) | TTFT (`ms`) | Cold Ready (`s`) | VRAM Δ (`MiB`) | Host RSS (`MiB`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito 0.20.0 `PLT1 3.0 bpw`** | **3.7 GB** | **347.7** | 19.4 | 1.35 s | **+6,148** | **370** |
| **`llama.cpp` CUDA 13 `Q6_K`** | 6.7 GB | 206.6 | **10.5** | **1.00 s** | +7,758 | 6,855 |
| **Palito 0.20.0 `Q6_K` (same GGUF)** | 6.7 GB | 202.7 | 39.6 | 1.17 s | +9,090 | **364** |
| **SGLang (`FlashInfer`) `FP8`** | 8.5 GB | 150.0 | 26.8 | 112.7 s | +22,004 | container |
| **vLLM (`v1`) `FP8`** | 8.5 GB | 145.1 | 22.9 | 101.1 s | +22,992 | container |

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

| Model (`.palito` `PLT1`) | Pure Decode (`PALITO_NO_EAGLE3=1`) | Speculative (`EAGLE-3 + SuffixDecoding`, lossless) | Mean Speedup |
| :--- | ---: | ---: | :---: |
| **Llama-3.1-8B-Instruct** (embedded EAGLE-3) | 365.8 tok/s | **497.7 tok/s** | **1.36×** |
| **Qwen3-8B** (embedded EAGLE-3) | 346.0 tok/s | **392.3 tok/s** | **1.13×** |
| **Qwen3-30B-A3B** (no draft head embedded) | 433.0 tok/s | 432.3 tok/s | 1.00× |

---

## Suite 5 — Concurrency (`c = 1..16`), Prefix Caching, JSON Schema & Embeddings

Raw samples: [`raw/suite5_concurrency.json`](./raw/suite5_concurrency.json). Model: **Qwen3-8B** (`~1.3k`-token shared agent system prompt, `128` output tokens/request).

<p align="center">
  <img src="./charts/suite5-concurrency.svg" alt="Suite 5 Multi-Client Concurrency Scaling" width="740">
</p>

### Concurrency Scaling (Aggregate `tok/s` & Median TTFT `ms`)

| Engine & Mode | Ready (`s`) | `c = 1` | `c = 2` | `c = 4` | `c = 8` | `c = 16` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito 0.20.0 `PLT1` (Prefix Cache ON)** | **0.7 s** | **269 tok/s** (36 ms) | 244 tok/s (137 ms) | 243 tok/s (272 ms) | 244 tok/s (534 ms) | 244 tok/s (1,059 ms) |
| **Palito 0.20.0 `PLT1` (Prefix Cache OFF)** | 1.4 s | **219 tok/s** (127 ms) | 223 tok/s (251 ms) | 224 tok/s (492 ms) | 224 tok/s (987 ms) | 224 tok/s (1,948 ms) |
| **`llama.cpp` `Q6_K` `-np 8` (PC ON)** | 1.0 s | 190 tok/s (**14 ms**) | **283 tok/s** (173 ms) | 521 tok/s (136 ms) | 768 tok/s (288 ms) | 879 tok/s (671 ms) |
| **vLLM `FP8` (Prefix Cache ON)** | 99.6 s | 141 tok/s (19 ms) | 276 tok/s (**22 ms**) | 529 tok/s (**35 ms**) | 974 tok/s (52 ms) | 1,651 tok/s (102 ms) |
| **SGLang `FP8` (RadixCache ON)** | 108.9 s | 142 tok/s (36 ms) | 263 tok/s (63 ms) | **564 tok/s** (36 ms) | **1,095 tok/s** (**40 ms**) | **1,951 tok/s** (**93 ms**) |

### Constrained JSON Schema (`strict: true`, 6-field incident report)

| Engine | Decode (`tok/s`) | TTFT (`ms`) | Wall Time (`ms`) | Relative Speed |
| :--- | ---: | ---: | ---: | :---: |
| **Palito 0.20.0 (`llguidance` jump-forward)** | **347.2** | **13.7 ms** | **371 ms** | **1.00× (baseline)** |
| **`llama.cpp` CUDA 13 (`GBNF`)** | 188.4 | 53.0 ms | 846 ms | 2.28× slower |
| **SGLang (`XGrammar`)** | 150.2 | 15.6 ms | 988 ms | 2.66× slower |

### Embeddings (`/v1/embeddings` on `embeddinggemma-2:270m`)

| Engine | `batch = 1` | `batch = 8` | `batch = 32` |
| :--- | ---: | ---: | ---: |
| **Palito 0.20.0** | 6.4 ms (`157 doc/s`) | 46.8 ms (`171 doc/s`) | 183.9 ms (`174 doc/s`) |
| **`llama.cpp` CUDA 13** | **3.9 ms (`259 doc/s`)** | **12.6 ms (`634 doc/s`)** | **42.9 ms (`746 doc/s`)** |

---

## Suite 6 — Disk Footprint, Cold Start & 24-Thread CPU (`AVX-VNNI`)

Raw samples: [`raw/suite6_footprint_cpu.json`](./raw/suite6_footprint_cpu.json). CPU host: **Intel Core i9-14900K** (`--threads 24`, `-ngl 0`).

| Engine | Install / Image Footprint | Cold Start to Ready (8B) | Host RAM on 30B MoE | `Phi-3-mini` CPU 24T (`tok/s` / TTFT) | `OLMoE-1B-7B` CPU 24T (`tok/s` / TTFT) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Palito `0.20.0`** | **29.5 MB** (single binary) | **0.7–1.4 s** | **704 MiB** | **20.6 tok/s** (**94 ms**) | **61.0 tok/s** (180 ms) |
| **Ollama `0.30.7`** | 36.3 MB (+ GPU libs) | ~3–8 s | 18,129 MiB | — | — |
| **`llama.cpp` CUDA 13** | 101.0 MB (`bin/` + `.so`) | 1.0–1.3 s | 18,140 MiB | 19.8 tok/s (193 ms) | 48.2 tok/s (**118 ms**) |
| **ExLlamaV3 `1.7.2`** | 98 MB (+ PyTorch cu130) | 9.9 s | — | — | — |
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
