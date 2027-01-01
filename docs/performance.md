# Performance vs The Big 5 (`Ollama`, `llama.cpp`, `ExLlamaV3`, `SGLang`, `vLLM`)

> **Newest results:** [Palito 0.31.0 against the other engines](../benchmarks/rivals-0.31.0/README.md) (2026-12-31), including tandem.cpp and Atomic Engine, with [Qwen4 in 0.32.0](../benchmarks/rivals-0.31.0/README.md#qwen4-decode-in-0320-against-tandemcpp) measured again on 2027-01-01, where Palito decodes faster than tandem.cpp. The sections below were measured with older versions of Palito and of the other engines, and some of their rankings have changed.

All benchmarks strictly separate **Pure Single-Token Decode (`PALITO_NO_EAGLE3=1`)** from **Speculative Decode (`EAGLE-3` + `SuffixDecoding`, `exact_parity=true`)** under interleaved ABBA or identical HTTP SSE streaming runs on an **NVIDIA GeForce RTX 5090 (32 GiB)** + **Intel Core i9-14900K (24C/32T)**.

## 0. Latest Big 5 Benchmark Summary (`Palito 0.26.0` vs `Ollama`, `llama.cpp`, `ExLlamaV3`, `SGLang`, `vLLM`)

Full tables, raw JSON telemetry, version digests, and reproduction instructions are in **[benchmarks/big5/README.md](../benchmarks/big5/README.md)**.

- **Identical-Weights `FP8` & 8-Bit Class (`Qwen3-8B`, `ctx = 8192`):**
  - **Single-user (`B = 1`):** **Palito Native `FP8`** (exact same `Qwen/Qwen3-8B-FP8` safetensors, WikiText-2 PPL `9.4754` vs vLLM `9.4870`) leads all engines at **`174.2 tok/s`** (`10.2 ms` TTFT, `3.56 s` ready, `+9,602 MiB` VRAM, `466 MiB` Host RSS) — beating `llama.cpp Q8_0` (`168.5 tok/s`), `SGLang 1.0.0 FP8` (`148.1 tok/s`, `110.2 s` ready), and `vLLM FP8` (`143.4 tok/s`, `100.9 s` ready). **Palito `Q8_0`** hits **`159.7 tok/s`**, **`9.9 ms` TTFT** (`#1`), **`0.86 s` ready**, and **`370 MiB` Host RSS** (`-95.8%` vs `llama.cpp` `8,746 MiB`).
  - **Multi-client concurrency (`c = 1..16`):** **Palito Native `FP8`** sweeps every concurrency level `c = 1, 2, 4, 8, 16` on both **Prefix Cache ON** (**`2,264.2 tok/s`** / `28.3 ms` TTFT @ `c = 16`, ahead of Palito `Q8_0` `2,052.9`, SGLang `FP8` `2,035.0`, vLLM `FP8` `1,696.5`, and `llama.cpp Q8_0` `840.8`) and **Prefix Cache OFF** (**`830.1 tok/s`** vs SGLang `822.5` and vLLM `759.0`).
  - **Strict JSON Schema (`strict: true`, 8-bit):** **Palito Native `FP8`** leads every metric (**`174.6 tok/s`**, **`12.7 ms` TTFT**, **`877.3 ms` wall** — `-11.5%` faster wall than SGLang `991.2 ms` and `-19.1%` faster than `llama.cpp Q8_0` `1,084.4 ms`).
- **Smaller-Format Track (`PLT1` & `Q6_K` on `Qwen3-8B`):**
  - **`PLT1` (`3.78 bpw`):** **`336.6 tok/s`** at `B = 1` (`0.51 s` ready), **`3,201.6 tok/s`** (`30.0 ms` TTFT) at `c = 16` PC ON, and scales to `c = 64` (**`3,194.0 tok/s`** with `--paged-kv`; **`3,222.1 tok/s`** concurrent strict JSON Schema).
  - **Same-bytes `Q6_K`:** Sweeps `llama.cpp Q6_K` across `c = 1..16` on both PC ON (**`1,706.3 tok/s`** / `45.5 ms` TTFT vs `876.6 tok/s` / `813.9 ms` — **`1.95×` faster, `17.9×` lower TTFT**) and PC OFF (**`517.6`** vs `467.1 tok/s`).
- **Llama-3.1-8B Sub-4-Bit Pareto (`3.0 bpw`, `ctx = 4096`):** Palito `PLT1` hits **`361.5 tok/s`**, **`0.95 s` ready**, **`+4,035 MiB` VRAM**, and **`8.2534` WikiText-2 PPL** — beating `llama.cpp IQ3_XXS` (`341.2 tok/s`, `9.0877` PPL) and `ExLlamaV3 3.0 bpw` (`216.8 tok/s`, `10.25 s` ready, `9.8579` PPL).
- **Same-Bytes GGUF Sweep (`Suite 1`):** Palito beats `llama.cpp` and Ollama on `gemma4:e2b` (**`464.2`** vs `370.6` / `290.6 tok/s` @ 512), `qwen3.5:4b` (**`354.9`** vs `323.7` / `257.8 tok/s`), `Qwen3-8B Q6_K` (**`214.6`** vs `199.6` / `179.6 tok/s`, `-93.7%` Host RSS), and `Qwen3-30B-A3B Q4_K_M` (**`350.2`** vs `343.9` / `297.5 tok/s`, `472 MiB` vs `18,137 MiB` Host RSS, `-97.4%`).
- **Batched Embeddings (`embeddinggemma-2:270m`), Speculative Decoding & 24T CPU:** Packed varlen INT8 MMQ hits **`13.93 ms` (`2,297.0 doc/s`)** at `b = 32` (**`3.21×`** vs `llama.cpp`); `EAGLE-3 + SuffixDecoding` hits **`572.2 tok/s`** on `Llama-3.1-8B` (**`1.66×`** vs `llama.cpp` spec) and **`432.2 tok/s`** on `Qwen3-8B` (**`2.09×`**); 24-thread `AVX-VNNI` CPU beats `llama.cpp` on `OLMoE-1B-7B` (**`59.1`** vs `48.3 tok/s`) and `Phi-3-mini` (**`20.4`** vs `19.5 tok/s`).

---

## Qwen4-35B-A3B under a VRAM cap (0.32.0 vs tandem.cpp)

<p align="center">
  <img src="charts/qwen4-vram-cap.svg" alt="Qwen4-35B-A3B decode speed under a VRAM cap: Palito vs tandem.cpp" width="720">
</p>

Measured on 2027-01-01 on the RTX 5090, both engines in one session, one request at a time, 8,192-token context, 512 generated tokens, two rounds. Both draft with the model's own MTP block. Decode is the mean of four short prompts; first token is for a 4,235-token document.

| Model | Cap | Palito 0.31.0 | Palito 0.32.0 | tandem.cpp 0.8.0 | First token, 0.31.0 | First token, 0.32.0 | First token, tandem.cpp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UD-IQ1_S` | 8 GiB | 263 | **433** | 300 | 4.4 s | 1.2 s | **0.9 s** |
| `UD-IQ1_S` | 12 GiB | 295 | **454** | 379 | 4.5 s | 1.1 s | **0.8 s** |
| `UD-IQ1_S` | 16 GiB | 295 | **452** | 343 | 4.5 s | 1.1 s | **0.8 s** |
| `AD-IQ3_S` | 8 GiB | 144 | **234** | 157 | 5.8 s | 1.5 s | **0.7 s** |
| `AD-IQ3_S` | 12 GiB | 235 | **345** | 289 | 4.4 s | 1.3 s | **0.7 s** |
| `AD-IQ3_S` | 16 GiB | 275 | **386** | 348 | 3.4 s | 1.2 s | **0.6 s** |
| `Q8_0` | 16 GiB | 130 | **188** | 166 | 6.8 s | 2.1 s | **1.2 s** |

- The 0.31.0 columns are from an earlier session the same day. Its `Q8_0` run was unusually slow; another session measured 150 tok/s.
- With 28 GiB of VRAM, 0.32.0 decodes `Q8_0` at 284 tok/s.
- With several requests at once, the total stays about level, because slots take turns. A short test with four prompts of 192 tokens gave 427 / 458 / 429 tok/s for 1 / 2 / 4 clients on `UD-IQ1_S` at 15 GiB (273 / 280 / 281 before the new decode kernels), and 247 / 286 / 263 on `AD-IQ3_S` at 11 GiB (208 / 232 / 205 before).
- Perplexity did not change measurably, but the generated text can differ from 0.31.0.

Atomic Engine and llama.cpp on the same test, the method and the raw data: [benchmarks/rivals-0.31.0](../benchmarks/rivals-0.31.0/README.md#qwen4-on-master-after-0310).

---

## Qwen4-35B-A3B before 0.30.0 (vs Atomic Engine r9 and llama.cpp)

`Qwen4-35B-A3B` with two public 2-shard GGUFs, `UD-IQ1_S` (unsloth) and `AD-IQ3_S` (AtomicChat), served with `palito serve --gpu-memory-limit <cap> --parallel 8 --context 32768 --draft mtp` on the RTX 5090. Experts that do not fit under the cap live in pinned host RAM (see [MoE expert offload](plt1-format.md#moe-expert-offload-under-a-vram-cap-qwen4exp)). The harness, prompts and VRAM accounting are in [benchmarks/qwen4-atomic](../benchmarks/qwen4-atomic/README.md): thinking on, 512 generated tokens, temperature 0, decode tok/s = (tokens - 1) / (last token - first token), median of 3 runs per prompt, mean over 4 prompts. Palito's measured VRAM peak (`nvidia-smi`, whole process) stayed under the cap in every cell.

**C1 decode tok/s.** Atomic Engine r9 and Palito were run back to back in the same session at 12 and 16 GiB. The 8 GiB Atomic numbers are from an earlier session (2026-12-20, `results/qwen4-atomic/r2-q0-atomic-r9`) of the same harness. That session also measured Atomic r9 higher at 12 and 16 GiB than the head-to-head did: 277 / 279 (`UD-IQ1_S` 12 / 16 GiB) and 259 / 294 (`AD-IQ3_S` 12 / 16 GiB), against 247 / 264 and 230 / 283. Palito still leads every C1 cell against either session, but by less: `UD-IQ1_S` at 12 GiB is about 6% ahead (293 vs 277) rather than 19%. Atomic's spread between sessions is 4-13% depending on the cell.

| Model | Cap | Palito (`--draft mtp`) | Atomic Engine r9 | llama.cpp `8b8662c` (best of with/without MTP) |
| :--- | :---: | :---: | :---: | :---: |
| `UD-IQ1_S` | 8 GiB | **289** | 267 (earlier run) | 92 |
| `UD-IQ1_S` | 12 GiB | **293** | 247 | 277 |
| `UD-IQ1_S` | 16 GiB | **299** | 264 | 273 |
| `AD-IQ3_S` | 8 GiB | **186** | 176 (earlier run) | 51 |
| `AD-IQ3_S` | 12 GiB | **273** | 230 | 72 |
| `AD-IQ3_S` | 16 GiB | **326** | 283 | 112 |

**Concurrency at 16 GiB, aggregate tok/s (C1 / C2 / C4 / C8).**

| Model | Palito | Atomic Engine r9 | llama.cpp `8b8662c` (best of with/without MTP) |
| :--- | :---: | :---: | :---: |
| `UD-IQ1_S` | **274** / 297 / 282 / 282 | 266 / 287 / 266 / 264 | 259 / **424 / 473 / 562** |
| `AD-IQ3_S` | **303 / 321 / 280 / 286** | 269 / 285 / 269 / 265 | 113 / 151 / 160 / 216 |

Palito's aggregate stays roughly flat from C2 up: its slots take turns on one engine instead of decoding as one batch, and with part of the experts in host RAM (`AD-IQ3_S` at 16 GiB keeps 8,837 of 10,496 experts in VRAM) it also decodes one request at a time by default (`PALITO_MAX_ACTIVE_DECODE`). `UD-IQ1_S` fits entirely in VRAM at 12 and 16 GiB (peak 10,104 and 11,192 MiB, 9.9 and 10.9 GiB), so no experts are offloaded there. llama.cpp batches decoding across requests; on `UD-IQ1_S`, which it holds entirely in VRAM at 16 GiB, that gives it the highest C4 and C8 throughput. Its numbers come from an earlier session (2026-12-18) of the same harness, with the cap emulated through `--n-cpu-moe`, while other jobs were compiling on the machine (load average 5-11); treat them as approximate, C4 and C8 especially (on `UD-IQ1_S` C4, +MTP gave 390 and plain 473). The C1 column of this table is the concurrency sweep's own C1 run, so it differs from the C1 table above (for llama.cpp `UD-IQ1_S`, 259 here vs 273 there).

**Accuracy at 16 GiB** (thinking off): GSM8K 250-question subset 96.8% (242/250) and tool calls 30/30 on both quants, Atomic Engine r5 scored 96.8% (`AD-IQ3_S`) and 95.6% (`UD-IQ1_S`), also with 30/30 tool calls, in an earlier run (2026-12-18); there is no accuracy run of Atomic r9. Greedy output is byte-identical with and without `--draft mtp`.

Raw per-cell JSON (local, not committed): `results/qwen4-atomic/r5-b9-h2h` (head-to-head), `r5-b9-ab` (8 GiB and A/B runs), `r5-acc` (accuracy); the llama.cpp baseline is in [`results/qwen4-atomic/README.md`](../results/qwen4-atomic/README.md).

---

## Qwen4-35B-A3B with experts on SSD

`Qwen4-35B-A3B` `Q8_0` (56 GB) on the RTX 5090, one request at a time, each engine drafting with the model's own MTP block. `RAM` is the host memory each engine may use for the model; experts beyond it are read from SSD. Four short prompts and one document of about 4,200 tokens, 512 generated tokens, three rounds. Decode is the mean over the five prompts; first token is the median.

| RAM | Engine | Decode tok/s | First token, short prompt | First token, document |
| :---: | :--- | :---: | :---: | :---: |
| 16 GiB | Palito | 50.7 | 1.04 s | 15.2 s |
| 16 GiB | llama.cpp | 49.2 | 1.22 s | 3.8 s |
| 16 GiB | tandem.cpp | **100.6** | **0.89 s** | **3.2 s** |
| 24 GiB | Palito | 57.3 | 0.62 s | 9.6 s |
| 24 GiB | llama.cpp | 70.9 | 0.79 s | 2.7 s |
| 24 GiB | tandem.cpp | **121.8** | **0.39 s** | **2.2 s** |
| 32 GiB | Palito | 62.9 | 0.45 s | 8.1 s |
| 32 GiB | llama.cpp | 89.3 | 0.53 s | **2.0 s** |
| 32 GiB | tandem.cpp | **129.1** | **0.32 s** | 2.1 s |

The Palito rows are 0.30.0, where tandem.cpp decoded about twice as fast and both engines started answering a long prompt sooner. The SSD was not the main reason, since that version decoded at 65.5 tok/s with every expert in RAM. Palito ran with a 15 GiB VRAM limit in this table; the other engines ran earlier the same day in a 16 GiB budget. Method, builds, conditions and raw data: [benchmarks/moe-ssd](../benchmarks/moe-ssd/README.md).

Since 0.31.0 the CPU computes the experts that are not in VRAM. In shorter runs of the same test Palito decodes at 89.5 tok/s with 16 GiB and 107.3 with 24 GiB; tandem.cpp made 96.1 and 110.7 in the same session. See [Decode With the SSD Tier After the CPU Path](../benchmarks/moe-ssd/README.md#decode-with-the-ssd-tier-after-the-cpu-path). Long prompts also start sooner, but both other engines are still ahead there.

---

## 1. Pure Single-Token Decode (No Speculative Decoding)

Measured token-by-token (`PALITO_NO_EAGLE3=1`, CUDA Graph, `tokens=128–256`, median across interleaved ABBA rounds) against `llama.cpp` CUDA (`-fa on`, no speculation):

| Model | Format / Size | Palito 0.20.0 (pure decode) | `llama.cpp` (`-fa on`, pure) | Ratio & Memory |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** | `.palito` (`3.0 bpw`, **11.1 GiB**) | **434.2 tok/s** (`428.0` @ 507, `382.0` @ 1k) | 361.5 tok/s (`347.0` @ 507, `339.4` @ 1k, `Q4_K_M`) | **1.20×–1.23× faster, 40% smaller (`-5.4 GiB` VRAM, `-97.8%` RSS)** |
| **Qwen3-30B-A3B MoE** | `Q4_K_M` GGUF (18.6 GiB, same file) | **385.5 tok/s** (`382.3` @ 507, `347.1` @ 1k) | 361.5 tok/s (`347.0` @ 507, `339.4` @ 1k) | **1.07×–1.10× faster, `-97.8%` host RSS** |
| **OLMoE-1B-7B MoE** | `Q4_K_M` GGUF (4.2 GiB, same file) | **1,016.7 tok/s** (`981.3` @ 512) | 963.5 tok/s (`922.1` @ 512) | **1.06× faster** |
| **Qwen3.5-0.8B Hybrid** | `Q4_K_M` GGUF (same file, WY `Gated-DeltaNet`) | **1,045.0 tok/s** (`967.4` @ 2k) | 695.1 tok/s (`685.6` @ 2k) | **1.41×–1.50× faster** (`O(1)` 18-layer Delta state) |
| **Qwen 3 8B** | `.palito` (`3.0 bpw`, **3.7 GiB**) | **348.7 tok/s** (`319.4` @ 1k) | 200.3 tok/s (`Q6_K`, 6.3 GiB @ 1k) | **1.59× faster, `-1.5 GiB` VRAM, `-94.7%` RSS** |
| **Llama 3.1 8B** | `.palito` (`3.0 bpw`, **3.5 GiB**) | **369.5 tok/s** (`338.7` @ 1k `Q8_0` KV) | 346.9 tok/s (`334.5` @ 1k, `IQ3_XXS`) | **1.07× faster, `-89.4%` host RSS** |
| **Phi-3-mini-128k** | `Q4_K_M` GGUF (2.4 GiB, same file) | **412.1 tok/s** | 408.9 tok/s | **1.01× faster** |
| **Llama 3.2 1B** | `QTIP3` (**0.9 GiB**) | **1,361 tok/s** | 1,053 tok/s (`IQ3_XXS`) | **1.29× faster** |

## 2. End-to-End Prefill (TTFT) & Decode (`palito serve` vs `llama-server -fa on`)

Unthrottled Blackwell `sm_120` `IMMA.16832` (`BN=128`) `PLT1` prefill + 3-CTA/SM `HMMA.F16` K/V-pipelined `cp.async` FlashAttention (`palito serve` `0.20.0`, `--no-prefix-cache`) vs `llama-server` (`1.0.0-dev` build `12434`, CUDA 13, `-ngl 99 -np 1 -fa on`, `cache_prompt: false`), greedy (`temperature: 0`), 128–256 output tokens over HTTP SSE, median of 3 runs (raw samples in `results/palito-scientist/benchmark-master-0.18.0-vs-llamacpp-full.json` and `benchmarks/vs-llama-cpp/*.json`):

| Model | Engine & Mode | Peak VRAM / Host RSS | 1k TTFT / Decode | 4k TTFT / Decode | 10k TTFT / Decode | 24k–40k TTFT / Decode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** (`.palito`, 11.1 GiB) | **Palito 0.20.0 (Default / Pure)** | **14.0 GiB / 402 MiB** | **42.6 ms / 382.0** | **167.9 ms / 332.5** | **543.4 ms / 291.4** | **4,232 ms / 189.9** (`40k`) |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | **Palito 0.20.0 (Default / Pure)** | 20.1 GiB / **401 MiB** | 73.6 ms / **347.1** | **231.9 ms / 306.6** | **691.6 ms** / 271.9 | **4,542 ms** / 181.0 (`40k`) |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | `llama-server -fa on` | 19.4 GiB / 18,138 MiB | **72.0 ms** / 339.4 | 293.6 ms / 293.1 | 838.0 ms / 283.7 | 5,419 ms / 184.9 (`127.8` `q8kv`, `40k`) |
| **Qwen 3 8B** (`.palito`, 3.7 GiB) | **Palito 0.20.0 (Pure)** | **7.2 GiB / 362 MiB** | **58.8 ms / 319.4** | **222.3 ms / 277.1** | **636.5 ms / 241.2** | — |
| **Qwen 3 8B** (`Q6_K`, 6.3 GiB) | `llama-server -fa on` | 8.7 GiB / 6,854 MiB | 87.2 ms / 200.3 | 352.9 ms / 185.7 | 973.4 ms / 169.6 | — |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.20.0 (Pure, F16 KV)** | 8.9 GiB / **406 MiB** | **53.9 ms / 335.7** | **207.4 ms** / 296.6 | **587.9 ms / 257.6** | **1,836.6 ms / 199.1** (`24k`) |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.20.0 (Pure, `Q8_0` KV)** | 7.2 GiB / 404 MiB | **53.1 ms / 338.7** | 227.8 ms / **307.3** | 713.9 ms / **276.7** | 2,556.1 ms / **230.7** (`24k`) |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.20.0 (Pure, `Q4_0` + `Quest 2048`)** | **6.2 GiB** / 486 MiB | 53.3 ms / 333.5 | 222.4 ms / **305.1** | 668.2 ms / **301.4** | 2,282.5 ms / **277.7** (`24k`) |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` (FP16 KV) | 7.6 GiB / 3,829 MiB | 70.8 ms / 334.5 | 265.5 ms / 298.4 | 737.6 ms / 257.3 | 2,189.7 ms / 195.2 (`24k`) |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` (`Q8_0` KV) | 5.8 GiB / 3,830 MiB | 73.8 ms / 316.9 | 275.6 ms / 283.7 | 766.9 ms / 247.8 | 2,296.7 ms / 191.1 (`24k`) |

## 3. Long-Context KV Quantization (`Q8_0` / Walsh-Hadamard `Q4_0`) & `Quest` Sparse Attention

Palito 0.20.0 includes a 3-tier automatic VRAM cascade (`F16 -> Q8_0 -> Q4_0`, expanding single- and multi-slot `-np` context capacity up to **3.2×**) and CUDA-graphed 128-CTA GQA Hyper-Rectangle Page-Sparse Attention (`--sparse-kv <TOKENS>`, **100%** multi-depth 24k Needle-in-a-Haystack passkey accuracy):

| Configuration (`Llama 3.1 8B`, Pure Decode HTTP SSE) | KV Bytes/Elem | `32k`–`50k` Peak VRAM | 24k Pure Decode | 46k Pure Decode (`50k` ctx) | Quality (`WikiText-2` / `24k NIAH`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama-server -fa on` (`IQ3_XXS`, FP16 KV)** | `2.000 B` | 7.6 GiB (`32k`) / 9.8 GiB (`50k`) | 195.2 tok/s | 141.4 tok/s | Baseline |
| **Palito Dense `F16` KV** | `2.000 B` | 8.9 GiB (`32k`) | 199.1 tok/s | 143.1–152.5 tok/s | `9.240` PPL / `100%` NIAH |
| **Palito Dense `Q8_0` KV** (`--kv-cache q8_0`) | `1.125 B` (`-43.8%`) | **7.2 GiB (`32k`, `-1.75 GiB`)** | **230.7 tok/s (`+18%` vs `llama.cpp`)** | 192.4 tok/s (`8.5 GiB`) | **`9.235` PPL (`-0.003`)** / `100%` NIAH |
| **Palito Dense Hadamard `Q4_0` KV** (`--kv-cache q4_0`) | **`0.625 B` (`-68.8%`)** | **6.2 GiB (`32k`) / 6.8 GiB (`50k`)** | **250.7 tok/s (`+28%`)** | **202.9 tok/s (`+43.5%`, `-2.9 GiB` vs `llama.cpp`)** | `9.337` PPL (`16/16` argmax) / `100%` NIAH |
| **Palito `Quest` Sparse KV** (`--sparse-kv 2048`, `Q4_0` / `Q8_0`) | `8.5%` KV read @ 24k | **6.2 GiB (`32k`) / 8.4 GiB (`50k`)** | **277.7 tok/s (`+42.3%` vs `llama.cpp`)** | **237.1 tok/s (`+67.7%` vs `llama.cpp`)** | **10/10 (`100%`)** 24k NIAH |

## 4. Speculative Decoding (`EAGLE-3` + `SuffixDecoding`, `0–64k` Context)

2-stage Shared-Prefix Split-KV Tensor-Core Tree FlashAttention (`attention_tree_prefix_mma` + `attention_tree_combine`, zero dynamic SMEM) and single-graph multi-step `EAGLE-3` drafting keep speculative decoding faster than pure decode across **0–64k** tokens on dense models with **100% exact greedy parity** (`exact_parity=true`), while MoE `.palito` models automatically stay on pipelined single-token `CudaGraph` on unconstrained prompts:

| Model | File Size | Workload | Palito 0.20.0 (`EAGLE-3` + `Suffix`) | `llama.cpp` | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | Short (`ctx=2k`) / 1k / 4k / 10k / 24k SSE | **468.0 / 402.2 / 355.7 / 329.7 / 379.3 tok/s** | 394 tok/s (short `EAGLE-3`) / 195.2 (24k no spec) | **1.19×** short, **1.94×** at 24k (`exact_parity=true`) |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | Code / Refactor | **484 / 1,116 tok/s** | 390 / 608 tok/s (`IQ3_XXS + EAGLE-3`) | **1.24× / 1.84×** |
| **Qwen 3 8B** (`3.0 bpw`) | **3.7 GiB** | 1k / 4k / 10k SSE (`palito serve`) | **463.3 / 392.9 / 322.5 tok/s** | 200.3 / 185.7 / 169.6 tok/s (`Q6_K`, no spec) | **1.90×–2.31×** (`1.21×` vs `Q3_K_M + EAGLE-3`) |
| **Qwen 3 8B** (`3.0 bpw`) | **3.7 GiB** | Coding / Refactor | **380 / 787 tok/s** | 310 / 459 tok/s (`Q3_K_M + EAGLE-3`) | **1.23× / 1.71×** |
| **Qwen3-30B-A3B MoE** (`3.0 bpw`) | **11.1 GiB** | Refactor (`SuffixDecoding`) | **609 tok/s** | 347 tok/s (`Q4_K_M`, no spec) | Speculative vs non-speculative baseline |

## 5. Streaming Cold-Start, Portable Vulkan `.palito`, CPU SIMD & Structured JSON

- **Zero-Double-Buffer Streaming Loader (`Storage::DeferredPacked` + `8 MiB` L3-resident staging):**
  - Cuts CUDA GGUF peak host RSS by **93.4%–98.5%** (`Phi-3 Q4_K_M`: `4,767 -> 315 MiB`; `Qwen3-8B Q6_K`: `13,059 -> 354 MiB`; `Qwen3-30B-A3B Q4_K_M`: `18,137 -> 386 MiB`; `Nemotron-3.5-Lightning 30B`: `24,702 -> 382 MiB`) and `.palito` host RSS by **78.7%** (`1,903 -> 405 MiB`), while accelerating cold load **3.6×–5.1×** (`Qwen3-30B-A3B .palito` loads `11.1 GiB` in **1.50 s**).
- **Portable Vulkan Backend (`--backend vulkan`, GGUF + Native `.palito`):**
  - Runs `.palito` (`PLT1 HYB Q=5` dense + MoE) natively on Vulkan GPUs (**94.7 tok/s** Llama 3.1 8B, **88.6 tok/s** Qwen 3 8B, **51.0 tok/s** Qwen3-30B-A3B MoE) and accelerates 2k-context Vulkan GGUF decode by **8.65×** (`18.1 -> 156.5 tok/s`, **-91%** host RSS).
- **Pure-Rust CPU SIMD (`AVX2 + FMA + F16C` + `T-MAC` / `AVX-VNNI`, 24 threads on i9-14900K):**
  - Zero-gather `vpshufb + F16C` `PLT1` LUT delivers **11.2 tok/s** on Llama 3.1 8B `.palito` (**3.05×** decode, **7.39×** prefill) and **20.7 tok/s** on Qwen3-30B-A3B `.palito` (**14.92×**). Zero-spill 14-format GGUF microkernels (`Q2_0`..`BF16`) + `3×4` L1-tiled prefill GEMM deliver **21.1 tok/s** on Phi-3 `Q4_K_M` (**4.54×**) and **23.9 tok/s** on Qwen3-30B-A3B `Q4_K_M` (**2.95×**).
- **Deterministic Grammar Jump-Forward Splicing (`llguidance` canonical BPE):**
  - Coalesces forced JSON schema and tool-call tokens into batched multi-token passes (`MAX_FF_BATCH=16`), accelerating structured `json_schema` generation to **479.0 tok/s** on Llama 3.1 8B (**1.46×**, `1.52×` wall) and **415.7 tok/s** on Qwen 3 8B (**1.38×**).

## 6. Head-to-Head Across All 22 Top Recent Local Ollama Models (`palito serve` vs `llama-server`)

Paired HTTP SSE / `/v1/embeddings` benchmark on a single 32 GiB NVIDIA RTX 5090 (`PALITO_NO_EAGLE3=1` pure decode, `temperature: 0`, `--no-prefix-cache`, `llama-server -ngl 99 -np 1 -fa on`, raw samples in `results/palito-scientist/benchmark-ollama-22-vs-llamacpp.json`). **Palito 0.20.0 runs all 22 / 22 (`100%`) recent Ollama local model families** in **339–522 MiB** of host RAM, whereas `llama-server` fails on **7 / 18** checkpoints (`qwen4` OOM, `inkling-2-mini` unsupported `inkling2_loop`, `tev1` / `d3` HTTP 501, and the 3 Ollama v2 sharded-safetensors families):

| Ollama Model | Architecture & Format | Disk | Palito 0.20.0 (Pure Decode) | Palito VRAM / RSS | `llama-server -ngl 99 -fa on` | `llama.cpp` VRAM / RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ollama:qwen4`** | `qwen4exp` (HC + QSA + 160M-row PLE) | 33.6 GiB | **51.3 tok/s** (`102.9 ms` TTFT) | **20.7 GiB / 490 MiB** | **OOM (`exited(1)` > 32 GiB)** | — |
| **`ollama:inkling-2-mini`** | `inkling2_loop` (26B-A5.4B 3-pass looped) | 16.4 GiB | **47.6 tok/s** (`190.0 ms` TTFT) | **17.3 GiB / 522 MiB** | **Unsupported (`inkling2_loop`)** | — |
| **`ollama:nemotron-3.5-lightning:30b`** | `nemotron_h_moe` (Mamba-2 + `ReLU²` MoE) | 23.7 GiB | **131.8 tok/s** (`85.3 ms` TTFT) | 23.2 GiB / **382 MiB (`-98.5%`)** | **369.9 tok/s** (`51.4 ms` TTFT) | 23.2 GiB / 24,702 MiB |
| **`ollama:flint-1.1`** | `flint` (40B-A2.5B MoE + `attn_sinks`) | 22.5 GiB | **60.8 tok/s** (`67.2 ms` TTFT) | 23.2 GiB / **393 MiB (`-98.3%`)** | **250.8 tok/s** (`29.6 ms` TTFT) | 23.2 GiB / 23,484 MiB |
| **`ollama:qwen3.6:35b`** *(+ `ornith-1.5:35b`)* | `qwen35moe` (35B-A3B hybrid + shared MoE) | 20.2 GiB | **65.4 tok/s** (`75.5 ms` TTFT) | 20.5 GiB / **431 MiB (`-98.0%`)** | **283.4 tok/s** (`39.1 ms` TTFT) | 20.3 GiB / 21,189 MiB |
| **`ollama:muse-glimmer:30b`** | `muse-glimmer` (30B SWA/NoPE gated) | 15.6 GiB | **66.7 tok/s** (`1,106.9 ms` TTFT) | 16.3 GiB / **360 MiB (`-97.8%`)** | **88.3 tok/s** (`101.1 ms` TTFT) | 15.7 GiB / 16,470 MiB |
| **`ollama:qwen3.5:0.8b`** | `qwen35` (WY `Gated-DeltaNet`) | 0.76 GiB | **796.5 tok/s (`+18.0%`, `4.0 ms` TTFT)** | 1.5 GiB / **420 MiB** | 675.3 tok/s | 1.4 GiB / 1,250 MiB |
| **`ollama:qwen3.5:4b`** *(+ `qwen3.8`, `mimo-v2.6`)* | `qwen35` (2:1 / 3:1 `GQA-DeltaNet`) | 2.47 GiB | **336.7 tok/s (`+3.2%`)** | 3.6 GiB / **422 MiB** | 326.3 tok/s | 3.2 GiB / 3,002 MiB |
| **`ollama:granite4.2:3b`** | `granite` (`attention.scale`) | 2.09 GiB | **420.1 tok/s (`+6.1%`)** | 3.1 GiB / **314 MiB** | 396.0 tok/s | 2.7 GiB / 2,562 MiB |
| **`ollama:lfm3:1.7b`** | `lfm3` (`ShortConv` + `CudaGraph` + SWA ring) | 1.03 GiB | **641.6 tok/s (`+20.1%`)** | **1.6 GiB / 402 MiB** | 534.2 tok/s | 1.7 GiB / 1,502 MiB |
| **`ollama:gemma4:e2b`** *(+ `medgemma2`)* | `gemma4` (Lazy `pread` PLE + `CudaGraph` + SWA ring) | 3.26 GiB | **464.2 tok/s (`+19.1%`, `18.0 ms` TTFT)** | **2.1 GiB / 486 MiB** | 389.8 tok/s | 2.2 GiB / 3,846 MiB |
| **`ollama:embeddinggemma-2:270m`** | `gemma-embedding2` (`/v1/embeddings`) | 0.28 GiB | **3.50 ms / embed (`+56.3%`)** | 1.1 GiB / **482 MiB** | 5.47 ms / embed | 0.8 GiB / 934 MiB |
| **`ollama:bonsai-2:2b`** | `qwen35` (`Q2_0` + fused `Hadamard+Q8_1` `__dp4a`) | 0.51 GiB | **679.4 tok/s (`+5.3%`, `7.0 ms` TTFT)** | 1.4 GiB / **418 MiB** | 645.5 tok/s | 1.3 GiB / 1,004 MiB |
| **`ollama:tev1:0.8b`** | `qwen35` (`+nextn` MTP decision) | 0.78 GiB | **749.4 tok/s** (`4.7 ms` TTFT) | 1.5 GiB / **420 MiB** | **HTTP 501 Unsupported** | — |
| **`ollama:d3:2b`** | `qwen35` (`causal=false` `vllm-d3`) | 2.38 GiB | **430.1 tok/s** (`9.1 ms` TTFT) | 3.2 GiB / **421 MiB** | **HTTP 501 Unsupported** | — |
| **`ollama:molmo3:4b`** | Ollama v2 `NVFP4` safetensors -> `qwen3` | 4.37 GiB | **255.9 tok/s** (`12.0 ms` TTFT) | 6.2 GiB / **382 MiB** | **No GGUF in Ollama** | — |
| **`ollama:pplx-decider-flash:4b`** | Ollama v2 `MXFP8` safetensors -> `qwen35` | 5.36 GiB | **209.2 tok/s** (`60.5 ms` TTFT) | 6.5 GiB / **422 MiB** | **No GGUF / Unsupported** | — |
| **`ollama:autotrust-jev:9b`** | Ollama v2 `MXFP8` safetensors -> `qwen35` | 8.88 GiB | **132.4 tok/s** (`35.0 ms` TTFT) | 10.1 GiB / **422 MiB** | **No GGUF / Unsupported** | — |

- **Cycles 21–31 Highlights (`Palito 0.20.0`):**
  - **32-Lane Warp-Parallel MoE Router (`qwen35moe`, `flint`, `nemotron_h_moe`, `inkling2_loop`, `qwen4exp`, `gemma4:26b`) + Full-Warp `width=512` `Q4_K`:** Eliminates `-12.0 ms/tok` of 1-thread router latency (**`10.47×`** pure decode speedup on 40L 256-expert `qwen35moe`, `75.3 -> 788.2 tok/s`).
  - **100% CUDA Quantized KV + `O(W)` SWA Ring Coverage:** Every CUDA backend (`CudaBackend`, `Gemma4Cuda`, `Lfm3Cuda`, `Qwen35Cuda`, `Wave3Cuda`, `Wave4Cuda`) now supports `F16` / `Q8_0` / Walsh-Hadamard `Q4_0` KV cache (`-50%` to `-95.5%` KV VRAM at `32k` context; `-5.16 GiB` on 48L `muse-glimmer`).
  - **256-Bit `AVX-VNNI` (`vpdpbusd`) + `BlockQ8K` CPU GGUF & MoE Kernels:** `Phi-3-mini Q4_K_M` CPU pure decode `+16.0%` (`13.45 -> 15.60 tok/s`) & 256-tok prefill **`1.87×`** (`7,066 -> 3,772 ms`); `OLMoE-1B-7B Q4_K_M` CPU pure decode **`+14.5%`** (`42.8 -> 49.0 tok/s`) & TTFT **`1.32×`**.
  - **Multi-Dialect Streaming `ReasoningSplitter`:** Splits Gemma 4 (`<|channel>thought…<channel|>`), `<thought>…</thought>`, `<|thought|>…<|/thought|>`, and `<think>…</think>` into `reasoning_content` / Anthropic `thinking` blocks across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.

## 7. Living Model 1-Bit Auto-Tuning & Vault Auto-Healing (`--auto-tune`)

Progressive rank-1 scaled 1-bit (`~1.07 bpw`) compression of cold MoE experts and 256-column dense blocks with surgical Vault auto-healing (full lifecycle charts and step tables in [docs/living-model-autotune.md](living-model-autotune.md), raw JSON traces in `benchmarks/autotune/`):

| Model | Baseline Weights / `VmRSS` | 50% Cold 1-Bit Weights / `VmRSS` | Peak Savings & Runtime Behavior |
| :--- | :---: | :---: | :--- |
| **`OLMoE-1B-7B` (`Q4_K_M`, 64 experts)** | `4,016.6 MiB` / `4,071.4 MiB` | **`2,510.6 MiB` / `2,977.1 MiB`** | **`-1,506 MiB` (`-37.5%`)** weights, **`-1,094 MiB`** OS `VmRSS`; auto-heals step-by-step on domain shift |
| **`Qwen3-0.6B` (`F16`, dense)** | `1,433.8 MiB` / `1,526.5 MiB` | **`1,041.9 MiB` / `1,129.0 MiB`** | **`-391.8 MiB` (`-27.3%`)** weights, **`+9.8%` CPU decode** (`42.8 -> 47.0 tok/s`), `0.00` reset diff |



