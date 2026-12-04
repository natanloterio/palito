# Performance vs `llama.cpp` (NVIDIA RTX 5090)

## Pure Single-Token Decode (No Speculative Decoding)

Measured token-by-token (`PALITO_NO_EAGLE3=1`, `f32-tiled`, CUDA Graph, `context=2048`, `tokens=128`, median of 3 runs) against `llama.cpp` CUDA (`-fa on`, no speculation):

| Model | Format / Size | Palito (pure decode) | `llama.cpp` (pure decode) | Ratio |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** | `.palito` (`3.0 bpw`, **11.1 GiB**) | **412–414 tok/s** | 340 tok/s (`Q4_K_M`, 18.6 GiB) | **1.21× faster, 40% smaller** |
| **Qwen3-30B-A3B MoE** | `Q4_K_M` GGUF (18.6 GiB, same file) | **374–380 tok/s** | 340 tok/s (`Q4_K_M`, 18.6 GiB) | **1.10–1.12× faster** |
| **Llama 3.1 8B** | `.palito` (`3.0 bpw`, **3.5 GiB**) | **347–355 tok/s** | 341 tok/s (`IQ3_XXS`) | **1.02–1.04×** |
| **Qwen 3 8B** | `.palito` (`3.0 bpw`, **3.7 GiB**) | **324–329 tok/s** | — | — |
| **Llama 3.2 1B** | `QTIP3` (**0.9 GiB**) | **1,361 tok/s** | 1,053 tok/s (`IQ3_XXS`) | **1.29×** |

### Long-Context Pure Decode (`.palito` `3.0 bpw`, FP16 KV Cache + Tensor Core Attention)

With `--cuda-matmul int8-fast` (default in `palito chat`/`serve`, FP16 KV cache + `attention_decode_mma_decode_f16`; automatic EAGLE-3 is gated above 4k context so long-context decode stays at full CUDA Graph speed with identical greedy output):

| Model (`.palito`, `3.0 bpw`) | Prompt Length | KV F32 (`f32-tiled`) | KV FP16 (`int8-fast`) | Speedup & KV VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** | 9,274 / 22,939 tok | 246.7 / 141.0 tok/s | **328.9 / 242.3 tok/s** | **+33% / +72%**, 50% less KV VRAM (`1.12 / 2.62 GiB`) |
| **Llama 3.1 8B** | 8,998 / 22,156 tok | 220.8 / 135.5 tok/s | **253.9 / 207.8 tok/s** | **+15% / +53%**, 50% less KV VRAM (`1.50 / 3.50 GiB`) |
| **Qwen 3 8B** | 9,274 / 22,939 tok | 200.2 / 120.0 tok/s | **241.5 / 190.3 tok/s** | **+21% / +59%**, 50% less KV VRAM (`1.69 / 3.94 GiB`) |

### End-to-End Prefill (TTFT) & Decode (`palito serve` vs `llama-server -fa on`)

Default `palito serve` (`int8-fast`, FP16 KV cache, large-M PLT1 Tensor Core prefill + FlashAttention, zero extra flags, `PALITO_NO_EAGLE3=1`, `--no-prefix-cache`) against `llama-server` CUDA (`-ngl 99 -np 1 -fa on`, `cache_prompt: false`), greedy (`temperature: 0`), 128 output tokens, median of 3 runs:

| Model | Engine | 1k TTFT / Decode | 4k TTFT / Decode | 10k TTFT / Decode |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3-30B-A3B MoE** (`.palito`, 11.1 GiB) | **Palito `serve`** | **46.8 ms / 403.7 tok/s** | **197.1 ms / 352.9 tok/s** | **614.6 ms / 309.0 tok/s** |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | **Palito `serve`** | **65.5 ms / 353.5 tok/s** | **222.6 ms / 328.8 tok/s** | **681.8 ms / 299.0 tok/s** |
| **Qwen3-30B-A3B MoE** (`Q4_K_M`, 18.6 GiB) | `llama-server -fa on` | 67.6 ms / 339.1 tok/s | 272.5 ms / 302.4 tok/s | 751.5 ms / 281.7 tok/s |
| **Llama 3.1 8B** (`.palito`, 3.5 GiB) | **Palito `serve`** | 85.4 ms / **339.6 tok/s** | 328.7 ms / **308.4 tok/s** | 888.4 ms / **264.9 tok/s** |
| **Llama 3.1 8B** (`IQ3_XXS`, 3.3 GiB) | `llama-server -fa on` | **64.2 ms** / 325.1 tok/s | **247.5 ms** / 297.8 tok/s | **668.4 ms** / 255.7 tok/s |

## With Speculative Decoding (`EAGLE-3` + `SuffixDecoding`)

Both Palito and `llama.cpp` support speculative decoding (`EAGLE-3` and n-gram/lookup). In the table below (`f32-tiled`, `ctx=2048`), Palito's Refactor column uses `EAGLE-3 + SuffixDecoding` while `llama.cpp` was measured with `EAGLE-3` only (without `--spec-type ngram-simple` / `ngram-mod`), and Qwen3-30B-A3B's `llama.cpp` baseline is non-speculative `Q4_K_M`. Shared-KV verification attention (`attention_split_group_shared*`) + split-group EAGLE-3 attention also accelerate forced long-context speculative decode (`PALITO_FORCE_EAGLE3=1`) by **1.3×–2.47×** at ~9k context:

| Model | File Size | Task | Palito (`EAGLE-3` + `Suffix`) | `llama.cpp` | Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Llama 3.1 8B** (`3.0 bpw`) | **3.5 GiB** | General / Coding / Refactor | **444 / 484 / 1,116 tok/s** | 394 / 390 / 608 tok/s (`IQ3_XXS + EAGLE-3`) | **1.13× / 1.24×** (`EAGLE-3` vs `EAGLE-3`); Refactor adds `SuffixDecoding` |
| **Qwen 3 8B** (`3.0 bpw`) | **3.7 GiB** | General / Coding / Refactor | **298 / 380 / 787 tok/s** | 306 / 310 / 459 tok/s (`Q3_K_M + EAGLE-3`) | **0.97× / 1.23×** (`EAGLE-3` vs `EAGLE-3`); Refactor adds `SuffixDecoding` |
| **Qwen3-30B-A3B MoE** (`3.0 bpw`) | **11.1 GiB** | Refactor (`SuffixDecoding`) | **609 tok/s** | 340 tok/s (`Q4_K_M`, no spec) | Speculative vs non-speculative baseline |

*All speculative runs are verified 100% bit-exact (`exact_parity=true`) against standard token-by-token generation and checked for coherent, non-degenerate output. See [reproducible benchmarks](../benchmarks/vs-llama-cpp/README.md) for identical-GGUF HTTP streaming benchmarks (including long context up to 40k tokens).*
