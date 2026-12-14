# Palito vs The Big 5 (RTX 5090 + Core i9-14900K)

Reproducible, end-to-end HTTP streaming benchmarks comparing **Palito (`0.26.0` Suites 1, 2 & 5 `ef4b56d` / `0.21.0` Suites 3, 4 & 6 `6146c64`)** against the **5 most important LLM inference engines** on a single workstation (**NVIDIA GeForce RTX 5090 32 GiB**, driver `620.70.10`, CUDA UMD `13.5` + **Intel Core i9-14900K** 24C/32T, DDR5):

| # | Engine | Version / Digest Pinned (`versions.lock.json`) | Non-Default Runtime Flags |
| :-: | :--- | :--- | :--- |
| **0** | **Palito** | `0.26.0` (`ef4b56d` Suites 1, 2, 5) · `0.21.0` (`6146c64` Suites 3, 4, 6) (`--features cuda,qtip-research`) | `PALITO_NO_EAGLE3=1` (Pure) · `--backend cuda --kv-cache f16 --threads 4` (`--context 8192 --parallel 1 --no-prefix-cache` in Suite 2; `--context 65536 --parallel 16` in Suite 5, `--no-prefix-cache` for PC OFF; `--paged-kv` for `c = 1..64`; native `FP8_B128` on identical `Qwen3-8B-FP8` safetensors) |
| **1** | **Ollama** | `0.30.7` | `ollama serve` with `OLLAMA_FLASH_ATTENTION=1`, importing identical-SHA256 `.gguf` files via `FROM <path>` |
| **2** | **`llama.cpp`** | `1.0.0-dev` (build `12434`, commit `6b01a4767`, CUDA 13) | `llama-server -ngl 99 -fa on --jinja --reasoning-format none` (`-c 8192 -np 1 --cache-ram 0` in Suite 2; `-c 65536 -np 16` in Suite 5, `--cache-ram 0` for PC OFF; request `top_k=1, seed=0`) |
| **3** | **ExLlamaV3** | `1.7.2` (`EXL3`) | Native PyTorch `cu130` + `turboderp/Llama-3.1-8B-Instruct-exl3` (`3.0 bpw`) |
| **4** | **SGLang** | `1.0.0` (`torch 2.14.1+cu130`), Docker `lmsysorg/sglang:latest` (`sha256:02dea624d027...`) | `python3 -m sglang.launch_server --context-length 8192 --mem-fraction-static 0.72` (`--disable-radix-cache` for PC OFF) on `Qwen/Qwen3-8B-FP8` |
| **5** | **vLLM** | `0.22.1rc1.dev357+g74b5964f0` (`torch 2.11.0+cu130`), Docker `vllm/vllm-openai:gemma` (`sha256:9c719fc0c869...`) | `--max-model-len 8192 --gpu-memory-utilization 0.72` (`--no-enable-prefix-caching` / `--enable-prefix-caching`) on `Qwen/Qwen3-8B-FP8` |

All raw telemetry, per-request samples, hardware clocks/temperatures, and pinned version hashes/digests are committed in [`./raw/`](./raw/) and [`./versions.lock.json`](./versions.lock.json).

---

## Key Findings & Honest Crossover Guide

1. **8-Bit Class Engine Comparison (`Qwen3-8B`: Identical `FP8` Safetensors & `Q8_0` GGUF — Primary Comparison with SGLang & vLLM):**
   - Starting in **`0.26.0`**, Palito runs the **exact same `Qwen/Qwen3-8B-FP8` safetensors checkpoint** (`9.44 GB`, `128×128` block `E4M3FN` + `BF16` embed/head) natively on Blackwell `sm_120` FP8 Tensor Cores (`589.2 TFLOPS` overflow-free `f16`-inner-accum QMMA, WikiText-2 PPL **`9.4754`** vs vLLM **`9.4870`** over 12,750 identical scored tokens), alongside the same-bytes `Q8_0` GGUF control (`8.71 GB`, PPL `9.4788`).
   - **Single-user (`B = 1`, `ctx = 8192`, Palito `0.26.0`):** **Palito Native `FP8`** leads all engines at **`174.2 tok/s`** (`10.2 ms` TTFT, `3.56 s` ready, `+9,602 MiB` VRAM, `466 MiB` Host RSS) — beating **`llama.cpp Q8_0`** (`168.5 tok/s`, `10.9 ms`), **`SGLang 1.0.0 FP8`** (`148.1 tok/s`, `11.6 ms`, `110.2 s` ready), and **`vLLM FP8`** (`143.4 tok/s`, `12.8 ms`, `100.9 s` ready). **Palito `Q8_0`** hits **`159.7 tok/s`**, **`9.9 ms` TTFT** (`#1` fastest 8-bit TTFT), **`0.86 s` ready**, and **`370 MiB` Host RSS** (`-95.8%` vs `llama.cpp 8,746 MiB`).
   - **Multi-client concurrency (`c = 1..16`, Palito `0.26.0`):** On the **exact same `Qwen3-8B-FP8` checkpoint**, **Palito Native `FP8`** sweeps **every concurrency `c = 1, 2, 4, 8, 16`** on **both Prefix Cache ON and Prefix Cache OFF**:
     - **Prefix Cache ON (`c = 16`):** **Palito `FP8` `2,264.2 tok/s`** (`28.3 ms` TTFT, `3.66 s` ready) and **Palito `Q8_0` `2,052.9 tok/s`** (`44.4 ms`, `0.90 s` ready) both beat **SGLang `1.0.0 FP8`** (`2,035.0 tok/s`, `45.8 ms`, `108.7 s` ready), **vLLM `FP8`** (`1,696.5 tok/s`, `67.1 ms`), and **`llama.cpp Q8_0`** (`840.8 tok/s`, `804.1 ms`).
     - **Prefix Cache OFF (`c = 16`, zero reuse):** **Palito `FP8` `830.1 tok/s`** (`719.5 ms` TTFT) leads **SGLang `1.0.0 FP8`** (`822.5 tok/s`, `745.9 ms`), **vLLM `FP8`** (`759.0 tok/s`, `795.8 ms`), **Palito `Q8_0`** (`627.7 tok/s`), and **`llama.cpp Q8_0`** (`522.2 tok/s`).
   - **JSON Schema (`strict: true`, 8-bit class, Palito `0.26.0`):** **Palito Native `FP8`** leads every metric (**`174.6 tok/s`**, **`12.7 ms` TTFT**, **`877.3 ms` wall** — `-11.5%` faster wall than `SGLang FP8` `991.2 ms` and `-19.1%` faster than `llama.cpp Q8_0` `1,084.4 ms`; `vLLM FP8` failed with HTTP 500).
2. **Smaller-Format Track (`Qwen3-8B`: `PLT1 3.78 bpw` & `Q6_K 6.57 bpw` — Separate from 8-Bit Class):**
   - Lower-bit weights require less memory bandwidth per token at a measurable quality cost (`PLT1`: **`11.0362`** WikiText-2 PPL vs **`9.4959`** `Q6_K`, **`9.4788`** `Q8_0`, **`9.4870`** `FP8`).
   - Trading `+1.55` WikiText-2 PPL for `2.4×` smaller weights, **Palito `PLT1` (`3.87 GB`, `3.78 bpw`)** reaches **`336.6 tok/s`** at `B = 1` (`0.51 s` ready, `+4,874 MiB` VRAM), **`3,201.6 tok/s`** (`30.0 ms` TTFT) at `c = 16` with Prefix Cache ON, and scales up to **`c = 64`** (`3,103.0 tok/s` greedy, `3,063.7 tok/s` sampled `top_k=40`, **`3,222.1 tok/s`** concurrent strict JSON Schema with `192/192` valid; `--paged-kv` reaches **`3,194.0 tok/s`** and **`35.1 ms`** p50 TTFT at `c = 64`).
   - On identical-bytes **`Qwen3-8B Q6_K`** (`6.73 GB`, `6.57 bpw`, PPL `9.4959`), Palito `0.24.0` beats `llama.cpp Q6_K` at **every concurrency `c = 1..16`** on both Prefix Cache ON (**`1,706.3 tok/s` / `45.5 ms` TTFT** vs `876.6 tok/s` / `813.9 ms` — **`1.95×` faster, `17.9×` lower TTFT**) and Prefix Cache OFF (**`517.6`** vs `467.1 tok/s`).
3. **Identical-Bytes GGUF Sweep (`Suite 1`, Symmetric Cold Prefill):** Loading the **exact same `.gguf` file on disk** with a symmetric per-run prefix nonce defeating internal KV caching:
   - **`gemma4:e2b`:** Palito beats `llama.cpp` and Ollama at every prompt size — **`464.2 tok/s` (`12.3 ms` TTFT)** @512, **`444.0 tok/s` (`60.2 ms`)** @4k, and **`425.8 tok/s` (`263.6 ms`)** @16k (vs `llama.cpp` `338.0 tok/s` / `335.0 ms`) with lower VRAM (**`+2,429 MiB`** vs `+2,515 MiB`) and **`-77.8%` Host RSS**.
   - **`qwen3.5:4b`:** Palito beats `llama.cpp` and Ollama at every prompt size — **`354.9 tok/s` (`37.0 ms` TTFT)** @512, **`341.7 tok/s` (`203.6 ms`)** @4k, and **`314.1 tok/s` (`846.8 ms`)** @16k (vs `llama.cpp` `288.6 tok/s` / `913.7 ms`) with lower VRAM (**`+4,345 MiB`** vs `+4,405 MiB`).
   - **`Qwen3-8B Q6_K`:** Palito leads pure decode @512 (**`214.6 tok/s`**), @4k (**`189.3 tok/s`**), and @32k (**`122.4 tok/s`**) vs `llama.cpp` (`199.6 / 183.8 / 122.0`), cold ready (**`0.90 s`** vs `1.25 s`), VRAM (**`+11,681 MiB`** vs `+11,725 MiB`), and Host RSS (**`431 MiB`** vs `6,852 MiB`, **`-93.7%`**).
   - **`Qwen3-30B-A3B Q4_K_M` (18.56 GB):** Palito leads @512 (**`350.2 tok/s`**), @4k (**`292.4 tok/s`**), cold ready (**`1.69 s`** vs `2.05 s`), VRAM (**`+21,569 MiB`** vs `+21,713 MiB`), and Host RSS (**`472 MiB`** vs `18,137 MiB`, **`-97.4%`**).
4. **Llama-3.1-8B Sub-4-Bit Pareto (`Suite 2`, `ctx = 4096`):** Palito `PLT1 3.0 bpw` hits **`361.5 tok/s`**, **`0.95 s` ready**, **`+4,035 MiB` VRAM**, and **`8.2534` WikiText-2 PPL** — beating `llama.cpp IQ3_XXS` (`341.2 tok/s`, `+4,167 MiB`, `9.0877` PPL) and `ExLlamaV3 3.0 bpw` (`216.8 tok/s`, `10.25 s`, `+5,011 MiB` delta, `9.8579` PPL).
5. **Batched Embeddings (`Suite 5`, `embeddinggemma-2:270m`):** Packed varlen INT8 MMQ hits **`3.37 ms` (`297.2 doc/s`)** @ `b=1`, **`7.41 ms` (`1,079.8 doc/s`)** @ `b=8`, and **`13.93 ms` (`2,297.0 doc/s`)** @ `b=32` — **`3.21×` faster** than `llama.cpp` (`44.67 ms`, `716.3 doc/s`).
6. **Speculative Decoding (`Suite 4`, Strictly Separated Track):** Against direct `llama.cpp` speculative (`ngram` + `draft`) rows on Spec-Bench, Palito `EAGLE-3 + SuffixDecoding` hits **`572.2 tok/s`** (median `611.0`) on `Llama-3.1-8B` (**`1.66×`** vs `llama.cpp` `345.5`), **`432.2 tok/s`** on `Qwen3-8B` (**`2.09×`** vs `207.0`), and **`427.9 tok/s`** on `Qwen3-30B-A3B` (**`1.21×`** vs `355.0`).
7. **Single Binary & 24-Thread CPU (`Suite 6`, `AVX-VNNI`):** Palito beats `llama.cpp` on both decode and TTFT across dense (`Phi-3-mini`: **`20.4 tok/s` / `97.3 ms`** vs `19.5 / 127.0 ms`) and MoE (`OLMoE-1B-7B`: **`59.1 tok/s` / `72.1 ms`** vs `48.3 / 98.0 ms`).

---

## 8-Bit Class: Palito Q8_0 vs llama.cpp Q8_0 vs SGLang FP8 vs vLLM FP8

Raw samples: [`raw/suite2_pareto.json`](./raw/suite2_pareto.json) and [`raw/suite5_concurrency.json`](./raw/suite5_concurrency.json), all measured in one continuous session on driver `620.70.10` (`>= 3` measured runs/repeats after warmup; median and `[min–max]` spread reported; differences within spread treated as ties).

> **Format disclosure:** `Qwen3-8B-Q8_0.gguf` (`8.71 GB`, `8.51` effective bpw; 254 `Q8_0` tensors including embeddings & LM head + 145 `F32` norms) uses block-scaled INT8, while `Qwen3-8B-FP8` (`9.44 GB` safetensors, `9.22` effective bpw; `e4m3` block `128×128` linear layers + `BF16` embeddings/LM head/norms) uses FP8. This is an **8-bit class** comparison (not identical weights or precision). Palito and `llama.cpp` run the exact same `Qwen3-8B-Q8_0.gguf` file on disk as a same-bytes control.

### 8-Bit Class — Single-User (`B = 1`, `context = 8192`, `256` tokens, greedy, `PALITO_NO_EAGLE3=1`)

| Engine & Format | File Size (Eff. bpw) | Pure Decode (`tok/s`, med `[min–max]`) | TTFT (`ms`, med `[min–max]`) | Cold Ready (`s`) | Weight / KV Pool Memory | Total VRAM Δ (`MiB`)* | Host RSS (`MiB`) | WikiText-2 PPL (12.75k tok)† |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Palito `0.26.0` Native `FP8`** (same safetensors) | 9.44 GB (`9.22`) | **174.2** `[173.2–176.4]` | 10.2 `[10.2–10.3]` | 3.56 s | dynamic (FP8 weights + 8k F16 KV) | +9,602 | 466 | **9.4754** |
| **Palito `0.26.0` `Q8_0`** (same GGUF) | 8.71 GB (`8.51`) | 159.7 `[157.7–160.4]` | **9.9** `[9.8–10.2]` | **0.86 s** | dynamic (weights + 8k F16 KV) | **+9,444** | **370** | 9.4788 |
| **`llama.cpp` `Q8_0`** (same GGUF) | 8.71 GB (`8.51`) | 168.5 `[168.3–168.6]` | 10.9 `[10.8–11.1]` | 1.14 s | dynamic (weights + 8k F16 KV) | +9,505 | 8,746 | *(same GGUF)* |
| **SGLang `1.0.0` `FP8`** (same safetensors) | 9.44 GB (`9.22`) | 148.1 `[147.8–149.1]` | 11.6 `[11.3–12.1]` | 110.17 s | `8.81 GB` weights + `12.06 GB` KV (`87,822` tok) | +24,232* | container | *(same FP8)* |
| **vLLM `0.22.1rc1` `FP8`** (same safetensors) | 9.44 GB (`9.22`) | 143.4 `[143.0–143.4]` | 12.8 `[12.4–13.5]` | 100.88 s | `8.80 GiB` weights + `11.79 GiB` KV (`85,824` tok) | +22,982* | container | 9.4870 |

*\*SGLang (`--mem-fraction-static 0.72`) and vLLM (`--gpu-memory-utilization 0.72`) preallocate a static KV pool at startup; Total VRAM Δ reflects that configured reservation, not minimum single-request memory. Weight and KV pool sizes are parsed directly from each container's startup log.*
*†WikiText-2 perplexity measured on identical `50 × 512` token IDs from `wiki.test.raw` (no BOS for Qwen3; scoring second-half positions `257..512` = `12,750` scored tokens). `Qwen3-8B-FP8` was scored on those exact token IDs via vLLM `/v1/completions` (`echo=true, logprobs=1`); `Palito Q8_0`, `Q6_K`, and `PLT1` were scored with `examples/perplexity --cuda-matmul int8-fast --kv-cache f16 --prefill`.*

### 8-Bit Class — Multi-Client Concurrency (`c = 1..16`, `128` output tokens, median of 3 repeats)

<p align="center">
  <img src="./charts/suite5-8bit-concurrency.svg" alt="Suite 5 8-Bit Class Multi-Client Concurrency Scaling (Palito 0.26.0 Native FP8 & Q8_0 vs SGLang FP8 vs vLLM FP8 vs llama.cpp Q8_0)" width="740">
</p>

All four engines were configured to serve **16 concurrent requests simultaneously** (`Palito`: `--context 65536 --parallel 16` = `4,096/req`; `llama.cpp`: `-c 65536 -np 16` = `4,096/req`; `SGLang`: `--context-length 8192 --mem-fraction-static 0.72`, `89,856`-token KV pool; `vLLM`: `--max-model-len 8192 --gpu-memory-utilization 0.72`, `85,760`-token KV pool).

#### Prefix Cache ON (`~1.3k`-token shared prefix, fresh suffix per request & repeat)

| Engine & Format | Ctx / Max Req | Ready (`s`) | VRAM Δ (`MiB`) | `c = 1` | `c = 2` | `c = 4` | `c = 8` | `c = 16` (`[min–max]`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `0.26.0` Native `FP8`** (same safetensors) | 4,096 / 16 | 3.66 s | +19,656 | **166.6** (19.5 ms) | **308.4** (**18.9 ms**) | **607.5** (**19.0 ms**) | **1,196.4** (**20.7 ms**) | **2,264.2** `[2,252–2,342]` (**28.3 ms**) |
| **Palito `0.26.0` `Q8_0`** (same GGUF) | 4,096 / 16 | **0.90 s** | +18,954 | 152.2 (23.1 ms) | 267.0 (30.5 ms) | 532.9 (27.6 ms) | 1,051.7 (33.5 ms) | 2,052.9 `[2,039–2,088]` (44.4 ms) |
| **`llama.cpp` `Q8_0`** (same GGUF) | 4,096 / 16 | 1.31 s | **+17,581** | 158.9 (**14.6 ms**) | 273.8 (70.2 ms) | 454.5 (160.9 ms) | 700.8 (311.8 ms) | 840.8 `[827–1,055]` (804.1 ms) |
| **SGLang `1.0.0` `FP8`** (same safetensors) | 8,192 / 16+ | 108.66 s | +24,502* | 144.6 (16.3 ms) | 279.2 (32.6 ms) | 563.6 (36.5 ms) | 1,091.8 (42.5 ms) | 2,035.0 `[1,944–2,036]` (45.8 ms) |
| **vLLM `0.22.1rc1` `FP8`** (same safetensors) | 8,192 / 16+ | 100.38 s | +22,991* | 141.1 (17.5 ms) | 273.5 (22.6 ms) | 533.0 (29.5 ms) | 972.9 (52.2 ms) | 1,696.5 `[1,642–1,701]` (67.1 ms) |

#### Prefix Cache OFF (Verified zero reuse: unique per-request nonces + cache-disable flags + `cached_tokens = 0` / log check)

| Engine & Format | Ctx / Max Req | `c = 1` | `c = 2` | `c = 4` | `c = 8` | `c = 16` (`[min–max]`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `0.26.0` Native `FP8`** (same safetensors) | 4,096 / 16 | **151.8** (**81.4 ms**) | **265.2** (152.3 ms) | **432.5** (**232.3 ms**) | **632.7** (**395.8 ms**) | **830.1** `[828–830]` (**719.5 ms**) |
| **Palito `0.26.0` `Q8_0`** (same GGUF) | 4,096 / 16 | 132.2 (125.0 ms) | 220.1 (236.9 ms) | 351.5 (362.7 ms) | 495.4 (602.2 ms) | 627.7 `[622–629]` (1,119.5 ms) |
| **`llama.cpp` `Q8_0`** (same GGUF) | 4,096 / 16 | 138.5 (131.5 ms) | 225.8 (199.5 ms) | 333.7 (372.4 ms) | 329.5 (677.1 ms) | 522.2 `[520–523]` (1,294.3 ms) |
| **SGLang `1.0.0` `FP8`** (same safetensors) | 8,192 / 16+ | 133.7 (87.7 ms) | 238.7 (**130.9 ms**) | 409.1 (253.3 ms) | 614.7 (417.6 ms) | 822.5 `[822–824]` (745.9 ms) |
| **vLLM `0.22.1rc1` `FP8`** (same safetensors) | 8,192 / 16+ | 128.3 (106.8 ms) | 219.7 (203.1 ms) | 385.3 (245.8 ms) | 572.1 (433.8 ms) | 759.0 `[754–760]` (795.8 ms) |

*\*SGLang Suite 5 logs report `8.81 GB` weights + `12.34 GB` KV pool (`89,856` tokens); vLLM Suite 5 logs report `8.80 GiB` weights + `11.78 GiB` KV pool (`85,760` tokens).*

### Palito `Q8_0` Multi-Slot Optimization History (`0.21.0` -> `0.24.0`)

In `0.21.0` (`6146c64`), `Q8_0` multi-slot fell back to un-graphed `batched_prefill_inner` without shared-prefix cascade (`641.4` PC ON / `338.6` PC OFF at `c = 16`). Between `0.22.0` and `0.24.0` (PRs `#98`, `#102`, `#104`), dedicated CUDA-graphed `Q8_0` multi-slot IMMA decode, exact shared-prefix cascade attention, 1-step overlap scheduling, and 2-CTA/SM `Q8P_STEP=64` + `ldmatrix.x4` prefill raised `c = 16` throughput by **`3.29×`** on PC ON (**`641.4 -> 2,112.8 tok/s`**, passing SGLang `FP8`) and **`1.77×`** on PC OFF (**`338.6 -> 598.6 tok/s`**, passing `llama.cpp Q8_0`).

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
| **Qwen3-8B `Q6_K`** (6.73 GB) | 512 | **215.5** (**48.3 ms**) | 199.6 (50.5 ms) | 179.6 (207.3 ms) | **+11,684** / +11,725 / +12,129 MiB | **370 MiB** / 6,852 / 12,901 MiB (**-94.6%**) |
| | 4,096 | **197.0** (**354.3 ms**) | 183.8 (362.9 ms) | 166.8 (692.9 ms) | | |
| | 16,384 | **162.2** (**1,636.9 ms**) | 151.6 (1,723.7 ms) | 140.7 (2,383.8 ms) | | |
| | 32,768 | **130.9** (**3,922.0 ms**) | 122.0 (4,248.0 ms) | 114.8 (6,112.3 ms) | | |
| **Qwen3-30B-A3B `Q4_K_M`** (18.56 GB) | 512 | 337.2 (45.5 ms) | **343.9** (**42.9 ms**) | 297.5 (216.5 ms) | **+21,700** / +21,713 / +21,755 MiB | **433 MiB** / 18,137 / 18,128 MiB (**-97.6%**) |
| | 4,096 | **306.2** (**283.0 ms**) | 291.6 (300.6 ms) | 257.0 (559.9 ms) | | |
| | 16,384 | **253.0** (**1,412.4 ms**) | 250.8 (1,529.9 ms) | 223.9 (1,996.2 ms) | | |
| | 32,768 | **204.5** (**3,677.7 ms**) | 198.3 (4,033.4 ms) | 183.0 (4,008.8 ms) | | |

---

## Suite 2 — Sub-8-Bit Quality-vs-Speed Pareto (`PLT1` vs `EXL3` vs `GGUF`)

Raw samples: [`raw/suite2_pareto.json`](./raw/suite2_pareto.json). Strictly `B = 1` pure decode (`PALITO_NO_EAGLE3=1`), matching context (`4096` for Llama-3.1-8B, `8192` for Qwen3-8B).

<p align="center">
  <img src="./charts/suite2-pareto-8b.svg" alt="Suite 2 8B Pure Decode — 8-Bit Class and Smaller Formats on RTX 5090" width="740">
</p>

### Qwen3-8B Smaller Formats (Separate from 8-Bit Class, `context = 8192`)

| Engine & Format | Eff. bpw | Disk Size | Pure Decode (`tok/s`, med `[min–max]`) | TTFT (`ms`, med `[min–max]`) | Cold Ready (`s`) | VRAM Δ (`MiB`) | Host RSS (`MiB`) | WikiText-2 PPL (12.75k tok) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `PLT1` (`3.0 bpw` layers + `Q6_K` head)** | 3.78 | **3.87 GB** | **336.6** `[325.7–336.6]` | 12.8 `[12.7–13.0]` | **0.72 s** | **+4,874** | **443** | 11.0362 |
| **Palito `Q6_K` (same GGUF)** | 6.57 | 6.73 GB | **214.8** `[214.8–214.8]` | **10.5** `[10.4–10.7]` | **0.85 s** | **+7,681** | **433** | **9.4959** |
| **`llama.cpp` CUDA 13 `Q6_K` (same GGUF)** | 6.57 | 6.73 GB | 202.0 `[201.2–205.3]` | 10.8 `[10.6–10.8]` | 1.10 s | +7,757 | 6,854 | *(same GGUF)* |

*(For engine-vs-engine comparison at ~8 bpw against SGLang FP8 and vLLM FP8, see the primary [8-Bit Class](#8-bit-class-palito-q8_0-vs-llamacpp-q8_0-vs-sglang-fp8-vs-vllm-fp8) table above. Palito `PLT1` at `3.78 bpw` achieves `2.27×` SGLang `FP8`'s and `2.35×` vLLM `FP8`'s `B = 1` speed primarily because its weights are `2.44×` smaller on disk, at a WikiText-2 PPL cost of `11.0362` vs `9.4870`.)*

### Llama-3.1-8B-Instruct (Sub-4-Bit Pareto, `context = 4096`)

| Engine & Format | Bits/Weight | Disk Size | Pure Decode (`tok/s`) | TTFT (`ms`) | Cold Ready (`s`) | VRAM Δ (`MiB`) | Host RSS (`MiB`) | WikiText-2 PPL (25.5k tok) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `PLT1 3.0 bpw`** | ~3.15 | 3.5 GB | **361.5** | 14.0 | 0.95 s | **+4,035** | **441** | **8.2534** |
| **`llama.cpp` `IQ3_XXS` (`Q6_K` head)** | ~3.10 | 3.3 GB | 341.2 | **10.4** | **0.75 s** | +4,167 | 3,830 | 9.0877 |
| **ExLlamaV3 1.7.2 `EXL3 3.0 bpw`** | 3.00 | 4.1 GB | 216.8 | 16.3 | 10.25 s | +5,011 (`4,085` torch) | — | 9.8579† |
| **Palito `F16` Reference** | 16.0 | 15.0 GB | 101.0 | 26.1 | **1.64 s** | **+15,393** | **430** | 7.7082 |
| **`llama.cpp` `F16` Reference** | 16.0 | 15.0 GB | **101.6** | **14.4** | 2.07 s | +15,623 | 15,776 | 7.6957 |

*†EXL3 PPL evaluated over 50×512 chunks of `wiki.test.raw` without BOS prefix.*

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

## Suite 5 — Smaller-Format Concurrency (`PLT1` & `Q6_K`), JSON Schema & Embeddings

Raw samples: [`raw/suite5_concurrency.json`](./raw/suite5_concurrency.json). Model: **Qwen3-8B** (`~1.3k`-token shared agent system prompt, `128` output tokens/request, median of 3 repeats after warmup). For the primary 8-bit class (`Q8_0` vs `FP8`) concurrency tables, see [8-Bit Class](#8-bit-class-palito-q8_0-vs-llamacpp-q8_0-vs-sglang-fp8-vs-vllm-fp8) above.

<p align="center">
  <img src="./charts/suite5-concurrency.svg" alt="Suite 5 Multi-Client Concurrency Scaling Across 8-Bit Class and Smaller Formats" width="740">
</p>

### Smaller-Format Concurrency Scaling (Aggregate `tok/s` & Median TTFT `ms`)

| Engine & Format (Mode) | Ctx / Max Req | Ready (`s`) | PPL | `c = 1` | `c = 2` | `c = 4` | `c = 8` | `c = 16` (`[min–max]`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Palito `0.24.0` `PLT1` (`3.78 bpw`, PC ON)** | 4,096 / 16 | **0.51 s** | 11.0362 | **285.2** (14.7 ms) | **514.3** (**14.4 ms**) | **1,009.3** (**16.6 ms**) | **1,921.7** (**23.8 ms**) | **3,201.6** `[3,094–3,206]` (**30.0 ms**) |
| **Palito `0.24.0` `PLT1` (`3.78 bpw`, PC OFF)** | 4,096 / 16 | 0.53 s | 11.0362 | 237.6 (105.5 ms) | 379.7 (185.8 ms) | 548.8 (237.6 ms) | 701.2 (446.9 ms) | 794.3 `[790–795]` (873.9 ms) |
| **Palito `0.24.0` `Q6_K` (`6.57 bpw`, PC ON)** | 4,096 / 16 | **0.70 s** | 9.4959 | **203.9** (23.1 ms) | **373.3** (**29.7 ms**) | **737.0** (**25.6 ms**) | **1,314.2** (**36.1 ms**) | **1,706.3** `[1,684–1,706]` (**45.5 ms**) |
| **Palito `0.24.0` `Q6_K` (`6.57 bpw`, PC OFF)** | 4,096 / 16 | 0.68 s | 9.4959 | **167.9** (**156.6 ms**) | **273.3** (277.5 ms) | **391.9** (**354.7 ms**) | **485.3** (**674.1 ms**) | **517.6** `[517–518]` (**1,322.4 ms**) |
| **`llama.cpp` `Q6_K` (`6.57 bpw`, PC ON)** | 4,096 / 16 | 1.00 s | *(same)* | 190.3 (**14.2 ms**) | 318.5 (68.9 ms) | 504.1 (165.4 ms) | 743.4 (331.8 ms) | 876.6 `[844–1,119]` (813.9 ms) |
| **`llama.cpp` `Q6_K` (`6.57 bpw`, PC OFF)** | 4,096 / 16 | 1.00 s | *(same)* | 154.9 (166.2 ms) | 237.1 (**252.2 ms**) | 329.7 (460.2 ms) | 325.9 (833.0 ms) | 467.1 `[466–468]` (1,584.2 ms) |

*(At `c = 16` PC ON, Palito `0.24.0` `PLT1` reaches `1.57×` SGLang `FP8` and `1.89×` vLLM `FP8` with `0.51 s` cold ready, while same-bytes Palito `Q6_K` sweeps `llama.cpp Q6_K` across every concurrency `c = 1..16` on both PC ON and PC OFF.)*

### High-Concurrency `c = 1..64`, `--paged-kv`, Non-Greedy `top_k = 40` & Concurrent JSON Schema (`Palito 0.24.0`)

Raw samples: [`raw/suite5_v024_c64_sampling.json`](./raw/suite5_v024_c64_sampling.json). Model: **Qwen3-8B `PLT1`** (`--parallel 64 --context 131072`, `2,048` tok/slot, Prefix Cache ON, median of 3 repeats).

| Mode & Workload | Ready (`s`) | `c = 1` | `c = 4` | `c = 8` | `c = 16` | `c = 32` | `c = 64` (p50 TTFT / p50 ITL) | Schema Valid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Contiguous — Greedy** | 0.55 s | 283.3 | 1,006.3 | 1,916.2 | **3,163.9** | 3,144.6 | 3,103.0 (172.9 ms / 19.1 ms) | — |
| **Contiguous — Sampled (`temp=0.7, top_p=0.9, top_k=40`)** | 0.55 s | 243.0 | 986.8 | 1,892.7 | 3,112.3 | **3,133.9** | 3,063.7 (156.4 ms / 19.5 ms) | — |
| **Contiguous — Concurrent Strict JSON (Greedy)** | 0.55 s | 351.0 | 1,010.4 | 1,901.2 | 3,123.2 | 3,201.9 | **3,222.1** (125.6 ms / 18.7 ms) | **192/192 (100%)** |
| **Contiguous — Concurrent Strict JSON (`top_k=40`)** | 0.55 s | 310.0 | 1,040.7 | 1,935.9 | 3,100.1 | 3,179.8 | 3,177.3 (120.4 ms / 18.8 ms) | **192/192 (100%)** |
| **`--paged-kv` — Greedy (Zero-Copy Radix CoW)** | 0.55 s | 187.0 | 918.4 | 1,567.9 | 2,365.5 | 2,391.0 | 2,402.0 (179.1 ms / 25.1 ms) | — |
| **`--paged-kv` — Sampled (`temp=0.7, top_p=0.9, top_k=40`)** | 0.55 s | 168.6 | 927.7 | 1,620.9 | 2,417.5 | 2,432.3 | 2,440.4 (**88.7 ms** / 25.6 ms) | — |
| **`--paged-kv` — Concurrent Strict JSON (Greedy)** | 0.55 s | 310.5 | 985.7 | 1,829.3 | 3,026.7 | 3,103.8 | 3,168.0 (**75.2 ms** / 19.4 ms) | **192/192 (100%)** |
| **`--paged-kv` — Concurrent Strict JSON (`top_k=40`)** | 0.55 s | 282.3 | 1,021.9 | 1,853.3 | 3,089.9 | 3,148.2 | **3,194.0** (**35.1 ms** / 19.6 ms) | **192/192 (100%)** |

### Constrained JSON Schema (`strict: true`, 6-field incident report, median of 3 runs)

| Track | Engine & Format | Decode (`tok/s`, med `[min–max]`) | TTFT (`ms`) | Wall Time (`ms`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **8-bit class** | **Palito `0.26.0` Native `FP8` (`llguidance`)** | **174.6** `[172.2–180.0]` | **12.7 ms** | **877.3 ms** | Fastest 8-bit decode, TTFT & wall (`-11.5%` vs SGLang) |
| **8-bit class** | **Palito `0.24.0` `Q8_0` (`llguidance` jump-forward)** | 158.8 `[158.7–158.8]` | 22.9 ms | 986.4 ms | Same GGUF as `llama.cpp Q8_0` |
| **8-bit class** | **SGLang `1.0.0` `FP8` (`XGrammar`)** | 149.6 `[149.6–149.7]` | 15.4 ms | 991.2 ms | Same FP8 safetensors as Palito `FP8` |
| **8-bit class** | **`llama.cpp` `Q8_0` (`GBNF`)** | 156.5 `[156.4–156.8]` | 22.9 ms | 1,084.4 ms | Same GGUF as Palito `Q8_0` |
| **8-bit class** | **vLLM `0.22.1rc1` `FP8`** | — | — | — | Failed (`HTTP 500 EngineCore error`) |
| **Smaller** | **Palito `0.24.0` `PLT1` (`3.78 bpw`, `llguidance`)** | **349.0** `[349.0–349.2]` | **10.3 ms** | **365.5 ms** | `3.78 bpw` (`11.04` PPL) |
| **Smaller** | **Palito `0.24.0` `Q6_K` (`6.57 bpw`, `llguidance`)** | **219.0** `[218.9–219.1]` | 22.5 ms | 894.8 ms | Same GGUF as `llama.cpp Q6_K` |
| **Smaller** | **`llama.cpp` `Q6_K` (`6.57 bpw`, `GBNF`)** | 185.4 `[185.1–187.4]` | 56.7 ms | **857.3 ms** | Same GGUF as Palito `Q6_K` |

### Embeddings (`/v1/embeddings` on `embeddinggemma-2:270m`)

| Engine | `batch = 1` | `batch = 8` | `batch = 32` |
| :--- | ---: | ---: | ---: |
| **Palito (Packed Varlen INT8 MMQ)** | **3.37 ms (`297.2 doc/s`)** | **7.41 ms (`1,079.8 doc/s`)** | **13.93 ms (`2,297.0 doc/s`)** |
| **`llama.cpp` CUDA 13** | 4.53 ms (`220.5 doc/s`) | 12.50 ms (`639.9 doc/s`) | 44.67 ms (`716.3 doc/s`) |

---

## Suite 6 — Disk Footprint, Cold Start & 24-Thread CPU (`AVX-VNNI`)

Raw samples: [`raw/suite6_footprint_cpu.json`](./raw/suite6_footprint_cpu.json). CPU host: **Intel Core i9-14900K** (`--threads 24`, `-ngl 0`).

| Engine | Install / Image Footprint | Cold Start to Ready (Qwen3-8B) | Host RAM on 30B MoE | `Phi-3-mini` CPU 24T (`tok/s` / TTFT) | `OLMoE-1B-7B` CPU 24T (`tok/s` / TTFT) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Palito** | **32.4 MB** (single binary) | **0.72–1.10 s** | **472 MiB** | **20.4 tok/s** (**97.3 ms**) | **59.1 tok/s** (**72.1 ms**) |
| **Ollama `0.30.7`** | 36.3 MB (+ GPU libs) | 1.6 s | 18,128 MiB | — | — |
| **`llama.cpp` CUDA 13** | 101.0 MB (`bin/` + `.so`) | 1.0–1.3 s | 18,137 MiB | 19.5 tok/s (127.0 ms) | 48.3 tok/s (98.0 ms) |
| **ExLlamaV3 `1.7.2`** | 98 MB (+ PyTorch cu130) | 10.2 s | — | — | — |
| **SGLang `1.0.0`** | 39.2 GB Docker image | 108.7–110.2 s | container | — | — |
| **vLLM `0.22.1rc1`** | 20.1 GB Docker image | 100.4–102.4 s | container | — | — |

---

## How to Replicate This Report on Your Own Computer

Everything needed to reproduce all 6 suites, WikiText-2 PPL, raw JSON logs, and SVG charts from scratch on any Linux machine with an NVIDIA GPU (24–32 GiB VRAM recommended for the 30B MoE, 16-slot Q8_0, and 65k long-context tests) is checked into this directory.

### 1. Prerequisites

- **OS & GPU:** Linux x86_64 with an NVIDIA GPU (Ampere `sm_80` or newer; Blackwell `sm_120` for exact parity), NVIDIA driver + Docker with NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`).
- **Python 3.10+** and [`uv`](https://docs.astral.sh/uv/) (for the isolated ExLlamaV3 venv) + `huggingface_hub`.
- **Engines:**
  - **Palito:** `cargo build --release --features cuda,qtip-research --bin palito --example perplexity` and export `PALITO_BIN=$PWD/target/release/palito`
  - **Ollama:** `curl -fsSL https://ollama.com/install.sh | sh`
  - **`llama.cpp` CUDA:** build `llama-server` with `-DGGML_CUDA=ON` (or point `LLAMA_SERVER_BIN` in [`run_big5.py`](./run_big5.py) to your binary).
  - **vLLM & SGLang (Docker, pinned by digest in `run_big5.py` & `versions.lock.json`):**
    ```sh
    docker pull vllm/vllm-openai@sha256:9c719fc0c869092c7d0533f8357d6985a38d5ff03b20ffb6a4620c2b4806dd4b
    docker pull lmsysorg/sglang@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97
    ```

### 2. Stage Environments & Checkpoints

```sh
bash benchmarks/big5/env/setup.sh
palito pull qwen3-8b
palito pull llama3.1
palito pull ollama:gemma4:e2b
palito pull ollama:qwen3.5:4b
palito pull ollama:embeddinggemma-2:270m
palito pull unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M
```

Ensure `models/compat-qwen3-8b/Qwen3-8B-Q8_0.gguf`, `models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf`, `models/compat-qwen3-8b/qwen3-8b.palito`, `target/big5-models/Qwen3-8B-FP8`, and `models/wikitext-2-raw/wiki.test.raw` are present (or set `PALITO_ASSETS_ROOT` when running from a git worktree).

> **Important:** Make sure no background `ollama` systemd service or other GPU compute workload is holding VRAM before starting (`nvidia-smi` should show no compute processes). Every script acquires `flock /tmp/palito-gpu.lock` and waits for GPU core temperature `< 50 °C` between runs.

### 3. Run the Suites & WikiText-2 PPL

```sh
# Suite 1: Same-Bytes GGUF Shootout (Palito vs llama.cpp vs Ollama)
python3 benchmarks/big5/run_big5.py suite1 --tokens 256 --runs 3 --warmups 1

# Suite 2: 8-Bit Class & Sub-8-Bit Quality-vs-Speed Pareto (all Qwen3-8B rows + Llama-3.1-8B)
python3 benchmarks/big5/run_quality_and_ruler.py suite2 --tokens 256

# WikiText-2 Perplexity on Qwen3-8B (PLT1, Q6_K, Q8_0, and FP8 on identical 50x512 token IDs)
python3 benchmarks/big5/run_quality_and_ruler.py ppl_qwen3_8b

# Suite 3: Long-Context Scaling (8k -> 65k) & Suite 3B: RULER 32k Accuracy Gate
python3 benchmarks/big5/run_big5.py suite3 --tokens 256 --runs 2
python3 benchmarks/big5/run_quality_and_ruler.py ruler32k

# Suite 4: Speculative Decoding (strictly separated EAGLE-3 + SuffixDecoding track)
python3 benchmarks/big5/run_big5.py suite4 --tokens 256

# Suite 5: Multi-Client Concurrency (c=1..16, 3 repeats), Prefix Cache ON/OFF, JSON Schema & Embeddings
python3 benchmarks/big5/run_big5.py suite5 --runs 3

# Suite 6: Disk Footprint & 24-Thread CPU (AVX-VNNI)
python3 benchmarks/big5/run_big5.py suite6
```

### 4. Regenerate All SVG Charts

```sh
python3 benchmarks/big5/gen_big5_charts.py
```

This deterministically rebuilds every light/dark SVG in [`./charts/`](./charts/) directly from [`./raw/*.json`](./raw/).
