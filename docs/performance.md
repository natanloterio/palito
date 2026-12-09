# Performance vs `llama.cpp` (NVIDIA RTX 5090 & Intel Core i9-14900K)

All benchmarks strictly separate **Pure Single-Token Decode (`PALITO_NO_EAGLE3=1`)** from **Speculative Decode (`EAGLE-3` + `SuffixDecoding`, `exact_parity=true`)** under interleaved ABBA or identical HTTP SSE streaming runs.

## 1. Pure Single-Token Decode (No Speculative Decoding)

Measured token-by-token (`PALITO_NO_EAGLE3=1`, CUDA Graph, `tokens=128–256`, median across interleaved ABBA rounds) against `llama.cpp` CUDA (`-fa on`, no speculation):

| Model | Format / Size | Palito 0.18.0 (pure decode) | `llama.cpp` (`-fa on`, pure) | Ratio & Memory |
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

Unthrottled Blackwell `sm_120` `IMMA.16832` (`BN=128`) `PLT1` prefill + 3-CTA/SM `HMMA.F16` K/V-pipelined `cp.async` FlashAttention (`palito serve` `0.18.0`, `--no-prefix-cache`) vs `llama-server` (`1.0.0-dev` build `12434`, CUDA 13, `-ngl 99 -np 1 -fa on`, `cache_prompt: false`), greedy (`temperature: 0`), 128–256 output tokens over HTTP SSE, median of 3 runs (raw samples in `results/palito-scientist/benchmark-master-0.18.0-vs-llamacpp-full.json` and `benchmarks/vs-llama-cpp/*.json`):

| Model | Engine & Mode | Peak VRAM / Host RSS | 1k TTFT / Decode | 4k TTFT / Decode | 10k TTFT / Decode | 24k–40k TTFT / Decode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** (`.palito`, 11.1 GiB) | **Palito 0.18.0 (Default / Pure)** | **14.0 GiB / 402 MiB** | **42.6 ms / 382.0** | **167.9 ms / 332.5** | **543.4 ms / 291.4** | **4,232 ms / 189.9** (`40k`) |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | **Palito 0.18.0 (Default / Pure)** | 20.1 GiB / **401 MiB** | 73.6 ms / **347.1** | **231.9 ms / 306.6** | **691.6 ms** / 271.9 | **4,542 ms** / 181.0 (`40k`) |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | `llama-server -fa on` | 19.4 GiB / 18,138 MiB | **72.0 ms** / 339.4 | 293.6 ms / 293.1 | 838.0 ms / 283.7 | 5,419 ms / 184.9 (`127.8` `q8kv`, `40k`) |
| **Qwen 3 8B** (`.palito`, 3.7 GiB) | **Palito 0.18.0 (Pure)** | **7.2 GiB / 362 MiB** | **58.8 ms / 319.4** | **222.3 ms / 277.1** | **636.5 ms / 241.2** | — |
| **Qwen 3 8B** (`Q6_K`, 6.3 GiB) | `llama-server -fa on` | 8.7 GiB / 6,854 MiB | 87.2 ms / 200.3 | 352.9 ms / 185.7 | 973.4 ms / 169.6 | — |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.18.0 (Pure, F16 KV)** | 8.9 GiB / **406 MiB** | **53.9 ms / 335.7** | **207.4 ms** / 296.6 | **587.9 ms / 257.6** | **1,836.6 ms / 199.1** (`24k`) |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.18.0 (Pure, `Q8_0` KV)** | 7.2 GiB / 404 MiB | **53.1 ms / 338.7** | 227.8 ms / **307.3** | 713.9 ms / **276.7** | 2,556.1 ms / **230.7** (`24k`) |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.18.0 (Pure, `Q4_0` + `Quest 2048`)** | **6.2 GiB** / 486 MiB | 53.3 ms / 333.5 | 222.4 ms / **305.1** | 668.2 ms / **301.4** | 2,282.5 ms / **277.7** (`24k`) |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` (FP16 KV) | 7.6 GiB / 3,829 MiB | 70.8 ms / 334.5 | 265.5 ms / 298.4 | 737.6 ms / 257.3 | 2,189.7 ms / 195.2 (`24k`) |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` (`Q8_0` KV) | 5.8 GiB / 3,830 MiB | 73.8 ms / 316.9 | 275.6 ms / 283.7 | 766.9 ms / 247.8 | 2,296.7 ms / 191.1 (`24k`) |

## 3. Long-Context KV Quantization (`Q8_0` / Walsh-Hadamard `Q4_0`) & `Quest` Sparse Attention

Palito 0.18.0 includes a 3-tier automatic VRAM cascade (`F16 -> Q8_0 -> Q4_0`, expanding single- and multi-slot `-np` context capacity up to **3.2×**) and CUDA-graphed 128-CTA GQA Hyper-Rectangle Page-Sparse Attention (`--sparse-kv <TOKENS>`, **100%** multi-depth 24k Needle-in-a-Haystack passkey accuracy):

| Configuration (`Llama 3.1 8B`, Pure Decode HTTP SSE) | KV Bytes/Elem | `32k`–`50k` Peak VRAM | 24k Pure Decode | 46k Pure Decode (`50k` ctx) | Quality (`WikiText-2` / `24k NIAH`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`llama-server -fa on` (`IQ3_XXS`, FP16 KV)** | `2.000 B` | 7.6 GiB (`32k`) / 9.8 GiB (`50k`) | 195.2 tok/s | 141.4 tok/s | Baseline |
| **Palito Dense `F16` KV** | `2.000 B` | 8.9 GiB (`32k`) | 199.1 tok/s | 143.1–152.5 tok/s | `9.240` PPL / `100%` NIAH |
| **Palito Dense `Q8_0` KV** (`--kv-cache q8_0`) | `1.125 B` (`-43.8%`) | **7.2 GiB (`32k`, `-1.75 GiB`)** | **230.7 tok/s (`+18%` vs `llama.cpp`)** | 192.4 tok/s (`8.5 GiB`) | **`9.235` PPL (`-0.003`)** / `100%` NIAH |
| **Palito Dense Hadamard `Q4_0` KV** (`--kv-cache q4_0`) | **`0.625 B` (`-68.8%`)** | **6.2 GiB (`32k`) / 6.8 GiB (`50k`)** | **250.7 tok/s (`+28%`)** | **202.9 tok/s (`+43.5%`, `-2.9 GiB` vs `llama.cpp`)** | `9.337` PPL (`16/16` argmax) / `100%` NIAH |
| **Palito `Quest` Sparse KV** (`--sparse-kv 2048`, `Q4_0` / `Q8_0`) | `8.5%` KV read @ 24k | **6.2 GiB (`32k`) / 8.4 GiB (`50k`)** | **277.7 tok/s (`+42.3%` vs `llama.cpp`)** | **237.1 tok/s (`+67.7%` vs `llama.cpp`)** | **10/10 (`100%`)** 24k NIAH |

## 4. Speculative Decoding (`EAGLE-3` + `SuffixDecoding`, `0–64k` Context)

2-stage Shared-Prefix Split-KV Tensor-Core Tree FlashAttention (`attention_tree_prefix_mma` + `attention_tree_combine`, zero dynamic SMEM) and single-graph multi-step `EAGLE-3` drafting keep speculative decoding faster than pure decode across **0–64k** tokens on dense models with **100% exact greedy parity** (`exact_parity=true`), while MoE `.palito` models automatically stay on pipelined single-token `CudaGraph` on unconstrained prompts:

| Model | File Size | Workload | Palito 0.18.0 (`EAGLE-3` + `Suffix`) | `llama.cpp` | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | Short (`ctx=2k`) / 1k / 4k / 10k / 24k SSE | **468.0 / 402.2 / 355.7 / 329.7 / 379.3 tok/s** | 394 tok/s (short `EAGLE-3`) / 195.2 (24k no spec) | **1.19×** short, **1.94×** at 24k (`exact_parity=true`) |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | Code / Refactor | **484 / 1,116 tok/s** | 390 / 608 tok/s (`IQ3_XXS + EAGLE-3`) | **1.24× / 1.84×** |
| **Qwen 3 8B** (`3.0 bpw`) | **3.7 GiB** | 1k / 4k / 10k SSE (`palito serve`) | **463.3 / 392.9 / 322.5 tok/s** | 200.3 / 185.7 / 169.6 tok/s (`Q6_K`, no spec) | **1.90×–2.31×** (`1.21×` vs `Q3_K_M + EAGLE-3`) |
| **Qwen 3 8B** (`3.0 bpw`) | **3.7 GiB** | Coding / Refactor | **380 / 787 tok/s** | 310 / 459 tok/s (`Q3_K_M + EAGLE-3`) | **1.23× / 1.71×** |
| **Qwen3-30B-A3B MoE** (`3.0 bpw`) | **11.1 GiB** | Refactor (`SuffixDecoding`) | **609 tok/s** | 347 tok/s (`Q4_K_M`, no spec) | Speculative vs non-speculative baseline |

## 5. Streaming Cold-Start, Portable Vulkan `.palito`, CPU SIMD & Structured JSON

- **Zero-Double-Buffer Streaming Loader (`Storage::DeferredPacked` + `8 MiB` L3-resident staging):**
  - Cuts CUDA GGUF peak host RSS by **93.4%–97.9%** (`Phi-3 Q4_K_M`: `4,767 -> 315 MiB`; `Qwen3-8B Q6_K`: `13,059 -> 354 MiB`; `Qwen3-30B-A3B Q4_K_M`: `18,137 -> 386 MiB`) and `.palito` host RSS by **78.7%** (`1,903 -> 405 MiB`), while accelerating cold load **3.6×–5.1×** (`Qwen3-30B-A3B .palito` loads `11.1 GiB` in **1.50 s**).
- **Portable Vulkan Backend (`--backend vulkan`, GGUF + Native `.palito`):**
  - Runs `.palito` (`PLT1 HYB Q=5` dense + MoE) natively on Vulkan GPUs (**94.7 tok/s** Llama 3.1 8B, **88.6 tok/s** Qwen 3 8B, **51.0 tok/s** Qwen3-30B-A3B MoE) and accelerates 2k-context Vulkan GGUF decode by **8.65×** (`18.1 -> 156.5 tok/s`, **-91%** host RSS).
- **Pure-Rust CPU SIMD (`AVX2 + FMA + F16C` + `T-MAC` / `AVX-VNNI`, 24 threads on i9-14900K):**
  - Zero-gather `vpshufb + F16C` `PLT1` LUT delivers **11.2 tok/s** on Llama 3.1 8B `.palito` (**3.05×** decode, **7.39×** prefill) and **20.7 tok/s** on Qwen3-30B-A3B `.palito` (**14.92×**). Zero-spill 13-format GGUF microkernels + `3×4` L1-tiled prefill GEMM deliver **21.1 tok/s** on Phi-3 `Q4_K_M` (**4.54×**) and **23.9 tok/s** on Qwen3-30B-A3B `Q4_K_M` (**2.95×**).
- **Deterministic Grammar Jump-Forward Splicing (`llguidance` canonical BPE):**
  - Coalesces forced JSON schema and tool-call tokens into batched multi-token passes (`MAX_FF_BATCH=16`), accelerating structured `json_schema` generation to **479.0 tok/s** on Llama 3.1 8B (**1.46×**, `1.52×` wall) and **415.7 tok/s** on Qwen 3 8B (**1.38×**).

