# Performance vs `llama.cpp` (NVIDIA RTX 5090 & Intel Core i9-14900K)

All benchmarks strictly separate **Pure Single-Token Decode (`PALITO_NO_EAGLE3=1`)** from **Speculative Decode (`EAGLE-3` + `SuffixDecoding`, `exact_parity=true`)** under interleaved ABBA or identical HTTP SSE streaming runs.

## 1. Pure Single-Token Decode (No Speculative Decoding)

Measured token-by-token (`PALITO_NO_EAGLE3=1`, CUDA Graph, `tokens=128–256`, median across interleaved ABBA rounds) against `llama.cpp` CUDA (`-fa on`, no speculation):

| Model | Format / Size | Palito 0.18 (pure decode) | `llama.cpp` (pure decode) | Ratio & Memory |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** | `.palito` (`3.0 bpw`, **11.1 GiB**) | **433.7 tok/s** (`383.9` SSE @ 1k) | 339.8 tok/s (`Q4_K_M`, 18.6 GiB) | **1.28× faster, 40% smaller (`-5.7 GiB` VRAM)** |
| **Qwen3-30B-A3B MoE** | `Q4_K_M` GGUF (18.6 GiB, same file) | **374–380 tok/s** (`348.1` SSE @ 1k) | 339.8 tok/s (`Q4_K_M`, 18.6 GiB) | **1.10–1.12× faster, `-97.9%` host RSS** |
| **Qwen3.5-0.8B Hybrid** | `Q4_K_M` GGUF (same file, WY `Gated-DeltaNet`) | **1,066.7 tok/s** (`971.2` SSE @ 2k) | 684.0 tok/s (`Q4_K_M`, `-fa on`) | **1.42×–1.56× faster** (`O(1)` 18-layer Delta state) |
| **Llama 3.1 8B** | `.palito` (`3.0 bpw`, **3.5 GiB**) | **369.1 tok/s** | 341.0 tok/s (`IQ3_XXS`, 3.3 GiB) | **1.08× faster** |
| **Qwen 3 8B** | `.palito` (`3.0 bpw`, **3.7 GiB**) | **346.7 tok/s** | — | — |
| **Llama 3.2 1B** | `QTIP3` (**0.9 GiB**) | **1,361 tok/s** | 1,053 tok/s (`IQ3_XXS`) | **1.29× faster** |

## 2. End-to-End Prefill (TTFT) & Decode (`palito serve` vs `llama-server -fa on`)

Unthrottled Blackwell `sm_120` `IMMA.16832` (`BN=128`) `PLT1` prefill + 3-CTA/SM `HMMA.F16` K/V-pipelined `cp.async` FlashAttention (`palito serve`, `PALITO_NO_EAGLE3=1`, `--no-prefix-cache`) vs `llama-server` (`1.0.0-dev` CUDA 13, `-ngl 99 -np 1 -fa on`, `cache_prompt: false`), greedy (`temperature: 0`), 128 output tokens over HTTP SSE, median of 3 runs:

| Model | Engine & Mode | Peak VRAM / Host RSS | 1k TTFT / Decode | 4k TTFT / Decode | 10k TTFT / Decode | 24k TTFT / Decode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** (`.palito`, 11.1 GiB) | **Palito 0.18 (Pure)** | **14.1 GiB / 388 MiB** | **41.2 ms / 383.9** | **167.4 ms / 333.4** | **531.0 ms / 292.3** | — |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | **Palito 0.18 (Pure)** | 20.5 GiB / **386 MiB** | 71.8 ms / **348.1** | **228.0 ms / 307.7** | **677.6 ms** / 272.8 | — |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | `llama-server -fa on` | 19.8 GiB / 18,137 MiB | **70.6 ms** / 339.8 | 289.0 ms / 292.5 | 820.6 ms / **283.1** | — |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.18 (Pure, F16 KV)** | 9.1 GiB / **391 MiB** | **51.7 ms / 336.3** | **209.0 ms / 297.1** | **583.5 ms** / 258.2 | **1,806.9 ms / 199.3** |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito 0.18 (Pure, `Q4_0` + `Quest 2048`)** | **6.4 GiB** / 934 MiB | 53.8 ms / 335.4 | 211.9 ms / **307.0** | 660.2 ms / **302.1** | 2,237.6 ms / **279.1** |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` (FP16 KV) | 7.8 GiB / 3,828 MiB | 70.1 ms / 334.3 | 263.3 ms / 295.7 | 730.8 ms / 261.9 | 2,162.0 ms / 197.0 |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` (`Q8_0` KV) | 5.9 GiB / 3,829 MiB | 72.9 ms / 318.8 | 273.0 ms / 284.8 | 754.2 ms / 250.1 | 2,258.9 ms / 192.7 |

## 3. Long-Context KV Quantization (`Q8_0` / Walsh-Hadamard `Q4_0`) & `Quest` Sparse Attention

Palito 0.18 includes a 3-tier automatic VRAM cascade (`F16 -> Q8_0 -> Q4_0`, expanding single- and multi-slot `-np` context capacity up to **3.2×**) and CUDA-graphed 128-CTA GQA Hyper-Rectangle Page-Sparse Attention (`--sparse-kv <TOKENS>`, **100%** multi-depth 24k Needle-in-a-Haystack passkey accuracy):

| Configuration (`Llama 3.1 8B .palito`, Pure Decode) | KV Bytes/Elem | 32k Peak VRAM | 24k Pure Decode | 48k Pure Decode (`50k` ctx) | Quality (`WikiText-2` / `24k NIAH`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense `F16` KV** | `2.000 B` | 9,089 MiB | 208.8 tok/s | 143.1–152.5 tok/s (`11.3 GiB`) | `9.240` PPL / `100%` NIAH |
| **Dense `Q8_0` KV** (`--kv-cache q8_0`) | `1.125 B` (`-43.8%`) | **7,298 MiB (`-1.79 GiB`)** | **243.6 tok/s (`+17%`)** | 192.4 tok/s (`8.5 GiB`) | **`9.235` PPL (`-0.003`)** / `100%` NIAH |
| **Dense Hadamard `Q4_0` KV** (`--kv-cache q4_0`) | **`0.625 B` (`-68.8%`)** | **6,275 MiB (`-2.81 GiB`)** | **250.7 tok/s (`+20%`)** | **205.2 tok/s (`+43%`, `-4.32 GiB`)** | `9.337` PPL (`16/16` argmax) / `100%` NIAH |
| **`Quest` Sparse KV** (`--sparse-kv 2048`, `F16` / `Q8_0`) | `8.5%` KV read @ 24k | 7,393–9,185 MiB | **289.7 tok/s (`+39%`)** | **244.1 tok/s (`+60%`)** | **10/10 (`100%`)** 24k NIAH |

## 4. Speculative Decoding (`EAGLE-3` + `SuffixDecoding`, `0–64k` Context)

2-stage Shared-Prefix Split-KV Tensor-Core Tree FlashAttention (`attention_tree_prefix_mma` + `attention_tree_combine`, zero dynamic SMEM) and single-graph multi-step `EAGLE-3` drafting keep speculative decoding faster than pure decode across **0–64k** tokens on dense models with **100% exact greedy parity** (`exact_parity=true`):

| Model | File Size | Workload | Palito 0.18 (`EAGLE-3` + `Suffix`) | `llama.cpp` | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | Short General / 8k / 16k / 24k SSE | **454.8 / 385.3 / 334.9 / 381.7 tok/s** | 394 tok/s (short `EAGLE-3`) / 197.0 (24k no spec) | **1.15×** short, **1.94×** at 24k (`exact_parity=true`) |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | Code / Refactor | **484 / 1,116 tok/s** | 390 / 608 tok/s (`IQ3_XXS + EAGLE-3`) | **1.24× / 1.84×** |
| **Qwen 3 8B** (`3.0 bpw`) | **3.7 GiB** | Short General / Coding / Refactor | **370.0 / 380 / 787 tok/s** | 306 / 310 / 459 tok/s (`Q3_K_M + EAGLE-3`) | **1.21× / 1.23× / 1.71×** |
| **Qwen3-30B-A3B MoE** (`3.0 bpw`) | **11.1 GiB** | Refactor (`SuffixDecoding`) | **609 tok/s** | 340 tok/s (`Q4_K_M`, no spec) | Speculative vs non-speculative baseline |

## 5. Streaming Cold-Start, Portable Vulkan `.palito`, CPU SIMD & Structured JSON

- **Zero-Double-Buffer Streaming Loader (`Storage::DeferredPacked` + `8 MiB` L3-resident staging):**
  - Cuts CUDA GGUF peak host RSS by **93.4%–97.9%** (`Phi-3 Q4_K_M`: `4,767 -> 315 MiB`; `Qwen3-8B Q6_K`: `13,059 -> 354 MiB`; `Qwen3-30B-A3B Q4_K_M`: `18,137 -> 386 MiB`) and `.palito` host RSS by **78.7%** (`1,903 -> 405 MiB`), while accelerating cold load **3.6×–5.1×** (`Qwen3-30B-A3B .palito` loads `11.1 GiB` in **1.50 s**).
- **Portable Vulkan Backend (`--backend vulkan`, GGUF + Native `.palito`):**
  - Runs `.palito` (`PLT1 HYB Q=5` dense + MoE) natively on Vulkan GPUs (**94.7 tok/s** Llama 3.1 8B, **88.6 tok/s** Qwen 3 8B, **51.0 tok/s** Qwen3-30B-A3B MoE) and accelerates 2k-context Vulkan GGUF decode by **8.65×** (`18.1 -> 156.5 tok/s`, **-91%** host RSS).
- **Pure-Rust CPU SIMD (`AVX2 + FMA + F16C` + `T-MAC` / `AVX-VNNI`, 24 threads on i9-14900K):**
  - Zero-gather `vpshufb + F16C` `PLT1` LUT delivers **11.2 tok/s** on Llama 3.1 8B `.palito` (**3.05×** decode, **7.39×** prefill) and **20.7 tok/s** on Qwen3-30B-A3B `.palito` (**14.92×**). Zero-spill 13-format GGUF microkernels + `3×4` L1-tiled prefill GEMM deliver **21.1 tok/s** on Phi-3 `Q4_K_M` (**4.54×**) and **23.9 tok/s** on Qwen3-30B-A3B `Q4_K_M` (**2.95×**).
- **Deterministic Grammar Jump-Forward Splicing (`llguidance` canonical BPE):**
  - Coalesces forced JSON schema and tool-call tokens into batched multi-token passes (`MAX_FF_BATCH=16`), accelerating structured `json_schema` generation to **479.0 tok/s** on Llama 3.1 8B (**1.46×**, `1.52×` wall) and **415.7 tok/s** on Qwen 3 8B (**1.38×**).

