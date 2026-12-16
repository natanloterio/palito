# Flagship Benchmark Plan: Palito vs The Big 5

> **Status: Completed.** The full Big 5 benchmark suite has been executed and updated through **Palito `0.26.0`** (including Native `FP8`, `Q8_0`, `Q6_K`, and `PLT1` multi-client concurrency sweeps where Palito leads SGLang, vLLM, and `llama.cpp` across `c = 1..16`). See **[benchmarks/big5/README.md](./big5/README.md)** for the latest results, charts, and raw telemetry.

> **Objective:** Produce a reproducible, publication-grade benchmark report comparing **Palito** against the **5 most important LLM inference competitors** across single-GPU developer workflows, sub-4-bit quantization quality/speed, long-context serving, speculative decoding, concurrency scaling, and memory/cold-start footprint.

Related project references:
- Current `llama.cpp` HTTP SSE harness: [`../scripts/bench_long_context.py`](../scripts/bench_long_context.py)
- Current identical-GGUF `llama.cpp` report: [`./vs-llama-cpp/README.md`](./vs-llama-cpp/README.md)
- Performance summary & SVG generator: [`../docs/performance.md`](../docs/performance.md), [`../scripts/gen_readme_charts.py`](../scripts/gen_readme_charts.py)
- `.palito` format specs: [`../docs/plt1-format.md`](../docs/plt1-format.md), [`../docs/plt2-architecture.md`](../docs/plt2-architecture.md)

---

## 1. Competitors &Pinned Configurations ("The Big 5")

Every engine is benchmarked through its **native OpenAI-compatible HTTP SSE server** (`/v1/chat/completions` and `/v1/embeddings`) from the same external client process on the same host (**NVIDIA GeForce RTX 5090 32 GiB**, CUDA 13, **Intel Core i9-14900K** 24C/32T, DDR5):

| # | Competitor | Segment / Audience | Pinned Runtime & Fair Best-Practice Flags |
| :-: | :--- | :--- | :--- |
| **0** | **Palito** (`v0.20+` release tag) | Single-binary Rust + NVRTC (`.palito` `PLT1`/`PLT2` & GGUF) | `palito serve --backend cuda` — **Pure Decode (`PALITO_NO_EAGLE3=1`)** and **Speculative (`EAGLE-3 + SuffixDecoding`)** strictly separated |
| **1** | **Ollama** (latest stable) | Local UX & developer default | `ollama serve` with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_NUM_PARALLEL=1..8`, `OLLAMA_KV_CACHE_TYPE=f16\|q8_0\|q4_0` |
| **2** | **`llama.cpp` + `ik_llama.cpp`** | C++/CUDA GGUF reference & hardcore speed fork | `llama-server -ngl 99 -fa on -np 1..8 --jinja --reasoning-format none` (plus `-ctk q8_0 -ctv q8_0` / `q4_0` on long context) |
| **3** | **ExLlamaV3 (`EXL3`)** | Single-GPU low-bit trellis CUDA specialist | `TabbyAPI` / ExLlamaV3 OpenAI server with matched `3.0 bpw` & `4.0 bpw` `EXL3` checkpoints + `FP16`/`Q4` KV cache |
| **4** | **SGLang** (with FlashInfer) | Production GPU agent serving & RadixAttention | `python -m sglang.launch_server` with `AWQ-4bit` / `FP8` / `NVFP4`, CUDA Graphs enabled |
| **5** | **vLLM** *(+ optional Rust slice: `mistral.rs`)* | Industry-standard production OpenAI server | `vllm serve` (`v1` engine) with `AWQ-4bit` / `FP8` / `NVFP4`, `--enable-prefix-caching` matched to test mode |

*(Optional secondary slices: **`mistral.rs`** for a pure-Rust ecosystem chart, **`TensorRT-LLM`** `NVFP4` as the Blackwell `sm_120` hardware roofline ceiling, and **`MLX`** / **`llama.cpp` Vulkan** for portable GPU appendices.)*

---

## 2. Pre-Flight Gate Before Freezing the Benchmark Binary

Before locking the Palito release tag for public benchmarking:
1. **Finish Frontier Ollama MoE Speed Pass (`exp-024+`):** Ensure `qwen35moe` (`qwen3.6:35b`), `flint` (`flint-1.1`), `nemotron_h_moe` (`nemotron-3.5-lightning:30b`), and `muse-glimmer:30b` have warp-parallel `topk_moe`, `CudaGraph`, and `__dp4a` `Q8_1` enabled (`300–400+ tok/s` target).
2. **Native `NVFP4` / `MXFP8` Passthrough:** Keep Ollama v2 SafeTensors models (`molmo3:4b`) in native 4-bit/8-bit rather than inflated `Q8_0`.
3. **Cut Clean Release Tag:** Merge all admitted `scientist/main` PRs to `master` and publish an immutable release binary so external readers can test the exact released artifact.

---

## 3. Standard Model Matrix (4 Archetypes on 1× 32 GiB GPU)

| Archetype | Primary Checkpoint(s) | Why It Is Included |
| :--- | :--- | :--- |
| **1. Dense 8B Workhorse** | `Llama-3.1-8B-Instruct` & `Qwen3-8B` | Supported by 100% of engines; cleanest apples-to-apples kernel, quantization, and `EAGLE-3` baseline |
| **2. Sparse MoE (30B–35B, ~3B active)** | `Qwen3-30B-A3B-Instruct-2507` & `qwen3.6:35b` | Most popular single-GPU coding/agent class; highlights `.palito` `11.1 GiB` vs `18.6 GiB` `Q4_K_M` VRAM & `-98%` Host RSS |
| **3. 2026 Frontier Hybrid / Edge** | `gemma4:e2b` (`PLE + Shared KV`) & `Qwen3.5-4B` (`Gated-DeltaNet`) | Tests modern 2026 architectures (`O(W)` SWA Ring KV, lazy `pread` PLE, WY chunkwise `Gated-DeltaNet`) |
| **4. Embeddings (`270M–600M`)** | `Qwen3-Embedding-0.6B` & `embeddinggemma-2:270m` | Measures `/v1/embeddings` end-to-end latency (`ms`) and batch throughput |

---

## 4. The 6 Benchmark Suites & Industry Tools

### Suite 1 — Same-Bytes GGUF Shootout (`Palito` vs `Ollama` vs `llama.cpp` vs `ik_llama.cpp`)
- **Goal:** Eliminate all weight-quantization variables by loading the **exact same `.gguf` file (identical SHA256)** across every GGUF engine.
- **Harness:** Extended [`../scripts/bench_long_context.py`](../scripts/bench_long_context.py) (`temperature: 0`, `top_k: 1`, `max_tokens: 256`, prompt cache OFF, `PALITO_NO_EAGLE3=1`).
- **Prompt Grid:** `512`, `4,096`, `16,384`, and `32,768` tokens.
- **Metrics:** Client-side **TTFT (ms)**, **Pure Decode (`tok/s`)**, **Cold-Start Ready Time (`s`)**, **Peak GPU VRAM (`MiB`)**, and **Peak Host RSS (`VmHWM MiB`)**.

### Suite 2 — Sub-4-Bit Quality-vs-Speed Pareto Frontier (`PLT1`/`PLT2` vs `EXL3` vs `GGUF` vs `AWQ`/`NVFP4`)
- **Goal:** Prove `.palito` (`PLT1` `3.0 bpw` & `PLT2` `NVFP4`) wins on the **Quality × Speed × VRAM** Pareto frontier, not by trading away accuracy.
- **Quality Tools:**
  1. **`WikiText-2` Perplexity (PPL)** & **Full-Logit `KL-Divergence` (`KLD` vs BF16 reference)** (the `ExLlamaV3` / `llama.cpp` standard).
  2. **`lm-evaluation-harness`** (`MMLU-Pro`, `GSM8K`, `HumanEval+` via local OpenAI endpoint).
- **Deliverable:** 2D Pareto scatter plot (`KLD` / `MMLU-Pro` on Y-axis vs `Pure Decode tok/s` and `VRAM GiB` on X-axis) comparing `PLT1 3.0 bpw`, `PLT2 NVFP4`, `EXL3 3.0/4.0 bpw`, `IQ3_XXS`, `Q4_K_M`, `AWQ-4bit`, and `FP8`.

### Suite 3 — Long-Context Scaling (`8k -> 64k`) + `NVIDIA RULER` Accuracy Gate
- **Goal:** Benchmark long-context KV compression (`F16` vs `Q8_0` vs Walsh-Hadamard `Q4_0` vs `Quest` `--sparse-kv 2048`) while proving recall fidelity.
- **Tools:** HTTP SSE sweep at `8k`, `24k`, `32k`, `48k`, `64k` paired with **[NVIDIA RULER](https://github.com/NVIDIA/RULER)** (single/multi-needle NIAH, multi-hop variable tracing, word aggregation) at `32k`.
- **Metrics:** `tok/s`, `TTFT (ms)`, `KV Cache GiB`, and `RULER` score (`%`).

### Suite 4 — Speculative Decoding on `Spec-Bench` (Strictly Separated Track)
- **Goal:** Evaluate lossless speculative decoding across realistic, mixed-acceptance workloads without contaminating pure-decode tables.
- **Tool:** **[Spec-Bench](https://github.com/hemingkx/Spec-Bench)** (6 categories: Multi-turn MT-Bench, Translation, Summarization, QA, Math, Coding/Refactor) + repository code-refactoring prompt set.
- **Engines:** `Palito` (`EAGLE-3 + SuffixDecoding`, `exact_parity=true`) vs `llama.cpp` (`--draft-max` + `EAGLE-3`), `SGLang` (`EAGLE-3`), and `vLLM` (`EAGLE-3` / `ngram`).
- **Metrics:** End-to-end wall `tok/s`, speedup over each engine's own `B=1` baseline, and mean accepted tokens/step ($\tau$).

### Suite 5 — Multi-Client Concurrency, Prefix Caching & Agentic Structured Output
- **Goal:** Measure real serving behavior for local coding agents (Claude Code, Codex CLI, OpenCode, Cline) and show honest concurrency crossovers.
- **Tools:**
  1. **[NVIDIA AIPerf (`genai-perf`)](https://github.com/triton-inference-server/perf_analyzer)** & **`vLLM benchmark_serving.py`** on **ShareGPT** + shared-system-prompt multi-agent traces at concurrency `c = 1, 2, 4, 8, 16` (both Prefix Cache OFF and Prefix Cache ON).
  2. **[JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench)** — constrained JSON schema generation throughput (`tok/s` & wall time, highlighting `llguidance` jump-forward token splicing vs `XGrammar` and `GBNF`).
  3. **[BFCL (Berkeley Function Calling Leaderboard)](https://gorilla.cs.berkeley.edu/leaderboard.html)** subset — tool-call validity and latency across model families.
- **Honest Crossover Reporting:** Explicitly show both Palito's sweet spot (`c = 1..4` latency, instant startup, tiny RAM) and the high-concurrency regime (`c >= 8..16`) where `SGLang`/`vLLM` continuous batching pulls ahead.

### Suite 6 — Cold-Start, Footprint & Ecosystem Compatibility Scorecard
- **Metrics Table:**
  - Install / container disk footprint (`~60 MB` single binary vs multi-GB Python/CUDA wheels)
  - Cold-start time from process launch to first generated token (`0.6–1.6 s` vs `30–90 s`)
  - Peak Host RAM (`<500 MiB` vs `4–24 GiB`)
  - Out-of-the-box support for Ollama's 22 newest local models (`palito run ollama:<model>`)
  - Native protocol coverage (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, Anthropic `/v1/messages`, C/Python/Node/Go/Java/C# in-process FFI)
  - CPU-only (`AVX2` / `AVX-VNNI`, 24T) and Portable Vulkan (`--backend vulkan`) slices

---

## 5. Fairness & Anti-Illusion Protocol

1. **Exclusive Hardware Lock & Thermal Equalization:** Every engine run acquires `flock /tmp/palito-gpu.lock`, verifies `0` competing GPU processes, waits until GPU core temperature is `< 50 °C` before starting, runs `2` discarded warmups, and records `nvidia-smi` SM clock, power draw, temperature, and VRAM high-water mark alongside `VmHWM` Host RSS.
2. **Identical Client & Tokenizer Accounting:** Measure wall-clock `TTFT` (HTTP request write -> first non-empty content/reasoning delta) and `ITL` / `Decode tok/s` from the **exact same client script**; normalize cross-tokenizer comparisons (when model families differ) in both `tokens/s` and `UTF-8 bytes/s`.
3. **Strict Mode Separation:** Never mix speculative decoding (`EAGLE-3`, `MTP`, `SuffixDecoding`, `ngram`) with pure single-token decode in the same chart.
4. **Raw Artifact Transparency:** Commit all raw JSON run logs, `versions.lock.json` (git SHAs, container digests, model SHA256s), and deterministic SVG chart scripts under `benchmarks/big5/`.

---

## 6. Planned Repository Layout (`benchmarks/big5/`)

```text
benchmarks/big5/
├── README.md                  # Published flagship report + reproduction instructions
├── versions.lock.json         # Exact git SHAs, Docker digests, driver/CUDA versions, model SHA256s
├── env/                       # Reproducible setup scripts / Dockerfiles for Ollama, llama.cpp, EXL3, SGLang, vLLM
├── run_big5.py                # Unified SSE + embeddings + cold-start + VRAM/RSS orchestrator (under /tmp/palito-gpu.lock)
├── run_quality_and_ruler.py   # WikiText-2 PPL, KLD, lm-eval MMLU-Pro, RULER @ 32k, Spec-Bench, JSONSchemaBench
├── gen_big5_charts.py         # Generates light/dark SVG charts directly from raw/*.json
└── raw/                       # Per-engine raw JSON samples & hardware telemetry
```

---

## 7. Execution Sequence (~1–2 Days Automated Run Time)

1. **Step 1 (Prep — 1h):** Merge post-`v0.19.0` frontier speed PRs (`exp-021..exp-024+`), cut clean Palito release binary, and pin `versions.lock.json` for `Ollama`, `llama.cpp`, `ik_llama.cpp`, `ExLlamaV3`, `SGLang`, and `vLLM`.
2. **Step 2 (Checkpoints — 1–2h):** Stage matched checkpoints (`GGUF`, `.palito` `PLT1`/`PLT2`, `EXL3 3.0/4.0 bpw`, `AWQ`/`NVFP4`) for `Llama-3.1-8B`, `Qwen3-30B-A3B`, `gemma4:e2b`, `Qwen3.5-4B`, and `Qwen3-Embedding-0.6B`.
3. **Step 3 (Throughput & Latency — 3–4h):** Run `run_big5.py` across Suites 1, 3, 4, 5 (`AIPerf` / `benchmark_serving.py`), and 6.
4. **Step 4 (Quality & Agentic Gates — 3–4h):** Run `run_quality_and_ruler.py` (`WikiText-2` PPL + `KLD`, `RULER` @ 32k, `JSONSchemaBench`, `BFCL`).
5. **Step 5 (Charts & Write-Up — 1h):** Generate SVGs via `gen_big5_charts.py`, publish `benchmarks/big5/README.md`, and surface the 3 hero charts in the root [`../README.md`](../README.md).
