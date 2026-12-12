<p align="center">
  <img src="docs/palito_logo.png" alt="Palito: fast local LLM inference" width="480">
</p>

# Palito

Fast local LLM inference in a single Rust binary. Runs GGUF models and its own GPU-native `.palito` format on CUDA, Vulkan, Metal or CPU, with an OpenAI-compatible server. No Python, no `llama.cpp`.

## Install

**Linux and macOS**

```sh
curl -fsSL https://raw.githubusercontent.com/natanloterio/palito/master/install.sh | sh
```

**Windows** (PowerShell)

```powershell
irm https://raw.githubusercontent.com/natanloterio/palito/master/install.ps1 | iex
```

The installer picks the bundle for your system from the [latest release](https://github.com/natanloterio/palito/releases/latest), checks its sha256 and puts `palito` on your `PATH` (if it cannot do that for the current terminal, its last line says what to run). `PALITO_VERSION=0.20.0` installs a given version; running it again upgrades.

| System | GPU | Notes |
|---|---|---|
| Linux x86_64 | NVIDIA (CUDA) | CUDA 13 runtime compiler bundled; only the NVIDIA driver is needed. Without a GPU it runs on the CPU. |
| macOS Apple Silicon | Metal | GGUF models on the GPU by default (`--backend metal`). |
| Windows x86_64 | Vulkan (AMD, Intel, NVIDIA) | Both `.palito` (`PLT1`) and GGUF models on the GPU (`--backend vulkan`). |

`.palito` models run on CUDA, Vulkan or the CPU (`vpshufb + F16C` / `T-MAC` SIMD). On Linux with AMD or Intel GPUs (or any other Vulkan platform), install from source with `cargo install palito --features vulkan` — see [building from source](docs/building.md). The bundles are also on the [releases page](https://github.com/natanloterio/palito/releases).

### Libraries

[Python](bindings/README.md) · [Node.js](bindings/README.md) · [Java](bindings/README.md) · [C#](bindings/README.md) · [Go](bindings/README.md) · [Rust](https://crates.io/crates/palito) · [C](examples/c/chat.c)

## Get started

Run a ready-made `.palito` model in one command (auto-pulls if needed, uses CUDA when available):

```sh
palito run qwen3-8b
palito run llama3.1 "Explain Rust ownership in two sentences."
```

Or pull and chat explicitly:

```sh
palito pull qwen3-8b
palito chat --model qwen3-8b
```

`palito list --available` shows curated models (`qwen3-8b` / `qwen3` and `llama-3.1-8b` / `llama3.1`), `palito list` the ones you have, and `palito rm <model>` deletes one (`palito rm --yes <model>` skips confirmation in scripts). Models are stored in `~/.local/share/palito/models` (set `PALITO_MODELS` to use another disk); downloads resume where they stopped and are checked against their sha256. Gated repos use the token from `hf auth login` (or `HF_TOKEN`). The Llama model is Built with Llama and comes with the Llama 3.1 Community License.

Or pull and run directly from the **Ollama** library (`ollama:<model>[:<tag>]`, supporting both GGUF v3 blobs and streaming conversion of Ollama v2 `NVFP4` / `MXFP8` / `BF16` sharded safetensors):

```sh
palito run ollama:qwen3.5:4b "Explain Rust ownership in two sentences."
palito run ollama:gemma4:e2b
palito pull ollama:molmo3:4b
```

Or any GGUF model on Hugging Face, by repo and quantization (the same form as llama.cpp `-hf` and Ollama's `hf.co/`):

```sh
palito pull unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M
palito chat --model unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M
```

Without a tag, `palito pull user/repo` takes the repo's `.palito` file, its only GGUF, or its `Q4_K_M` one; an unknown tag lists the quantizations the repo has. `user/repo:file.gguf` names a file exactly, and a local path works too: `palito chat --model models/model.gguf`.

No GPU? Try a 105 MB model that runs on any CPU:

```sh
palito chat --pull --model bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M
```

In the chat, `/help` lists the commands and Ctrl-C stops a reply.

## OpenAI & Anthropic-compatible API

```sh
palito serve --model models/Qwen3-30B-A3B-Q4_K_M.gguf --parallel 2
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

Any OpenAI or Anthropic client (including **Claude Code**, **Codex CLI**, **OpenCode**, **Continue** and **Cline**) works directly with zero proxy:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="palito",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(reply.choices[0].message.content)
```

Endpoints:
- `POST /v1/chat/completions` and `POST /v1/completions` (streaming, `cached_tokens`, universal tool calling, jump-forward JSON schemas)
- `POST /v1/responses` (OpenAI Responses API with SSE, `function_call`, `json_schema` and reasoning)
- `POST /v1/embeddings` (`float` & `base64`, batch inputs, Matryoshka `dimensions`)
- `POST /v1/messages` and `POST /v1/messages/count_tokens` (native Anthropic Messages API for Claude Code via `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`)
- `GET /v1/models`, `GET /health`, and `--log-file <path.jsonl>` zero-latency audit logging

See the [server reference](docs/plt1-format.md) and [`PLT2` architecture guide](docs/plt2-architecture.md).

## The `.palito` format (`PLT1` & `PLT2`)

GGUF was designed for CPUs; on a GPU much of the time goes to unpacking weights. `.palito` stores weights already laid out for GPU tensor cores — either `PLT1` (`3.0 bpw` `HYB Q=5` warp-register LUT) or `PLT2` (`--codec nvfp4` Blackwell `sm_120a` `NVFP4` + `PagedK4V4` + `LayerGraphIr`) — in one self-contained file with the tokenizer and an optional `EAGLE-3` / `FastMTP` draft head:

```sh
palito convert -i models/Qwen3-8B-Q6_K.gguf -o models/qwen3-8b.palito
palito run models/qwen3-8b.palito
```

Qwen 3 8B fits in 3.7 GiB and Qwen3-30B-A3B in 11.1 GiB (down from 18.6 GiB as `Q4_K_M`), streaming straight to VRAM in ~0.6–1.5 s with `<405 MiB` of host RAM. Speculative decoding (`EAGLE-3` + `SuffixDecoding`) runs all the way up to 64k context on dense models via Shared-KV Tree FlashAttention and gives 100% identical output to token-by-token decoding. See the [`PLT1` guide](docs/plt1-format.md) and [`PLT2` architecture](docs/plt2-architecture.md).

## Performance

Pure decode on an RTX 5090 (`PALITO_NO_EAGLE3=1`), against `llama.cpp` CUDA (`-fa on`):

<p align="center">
  <img src="docs/charts/decode-vs-llama-cpp.svg" alt="Pure decode speed on RTX 5090: Qwen3-30B-A3B MoE 434 vs 362 tok/s, OLMoE-1B-7B Q4_K_M 1,017 vs 964, Qwen3.5-0.8B Hybrid 1,045 vs 695, Qwen 3 8B 319 vs 200, Llama 3.1 8B 369 vs 347 (Palito 0.20.0 vs llama.cpp)" width="720">
</p>

Long-context pure decode at 24k–48k tokens with Walsh-Hadamard `Q4_0` KV cache (`-68.75%` KV VRAM, automatic `F16 -> Q8_0 -> Q4_0` VRAM cascade) and `Quest` GQA Hyper-Rectangle Sparse Attention (`--sparse-kv 2048`):

<p align="center">
  <img src="docs/charts/long-context-decode.svg" alt="Long-context Llama 3.1 8B pure decode: 277.7 vs 195.2 tok/s (+42%) vs llama.cpp at 24k, 202.9 vs 141.4 (+43%) with Q4_0 KV at 46k, 237.1 vs 141.4 (+68%) with Quest sparse KV at 46k, and Qwen3-30B-A3B 189.9 vs 127.8 (+49% vs q8kv) at 40k" width="720">
</p>

End-to-end time to first token (`palito serve` vs `llama-server -fa on`, no prompt cache):

<p align="center">
  <img src="docs/charts/prefill-ttft-vs-llama-cpp.svg" alt="Time to first token on RTX 5090: Qwen3-30B-A3B .palito 43/168/543 ms vs llama.cpp Q4_K_M 72/294/838 ms at 1k/4k/10k tokens; Llama 3.1 8B .palito 54/207/588 ms vs llama.cpp IQ3_XXS 71/266/738 ms" width="720">
</p>

Across all **22** top recent local model families on Ollama (`palito` `0.20.0` vs `llama-server -ngl 99 -fa on` on a single 32 GiB RTX 5090), Palito runs **22 / 22 (`100%`)** with **339–572 MiB** of host RAM (**-97.8% to -98.5%** RSS on 30B–40B models) and **100% `F16`/`Q8_0`/`Q4_0` KV quantization + `O(W)` SWA ring buffers** across every CUDA runtime — beating `llama-server` on **`qwen3.5:0.8b`** (**796.5** vs 675.3 tok/s), **`bonsai-2:2b`** (**679.4** vs 645.5 tok/s via fused `Hadamard+Q8_1` `__dp4a`), **`lfm3:1.7b`** (**641.6** vs 534.2 tok/s via `CudaGraph`), **`gemma4:e2b`** (**464.2** vs 389.8 tok/s in **2.1 GiB VRAM** via lazy `pread` PLE + `CudaGraph`), **`granite4.2:3b`** (**420.1** vs 396.0 tok/s), and **`qwen3.5:4b`** (**336.7** vs 326.3 tok/s), while running **36.1 GB `ollama:qwen4`** in **20.7 GiB VRAM** (where `llama-server` OOMs), **`ollama:inkling-2-mini`**, and Ollama's v2 `NVFP4` / `MXFP8` sharded-safetensor models (`molmo3`, `pplx-decider-flash`, `autotrust-jev`):

<p align="center">
  <img src="docs/charts/ollama-recent-vs-llama-cpp.svg" alt="Ollama recent local models on RTX 5090: Palito 0.20.0 runs 22/22 families beating llama-server on qwen3.5:0.8b (797 vs 675 tok/s), bonsai-2:2b (679 vs 646 tok/s), lfm3:1.7b (642 vs 534 tok/s), gemma4:e2b (464 vs 390 tok/s in 2.1 GiB VRAM), granite4.2:3b (420 vs 396 tok/s), qwen3.5:4b (337 vs 326 tok/s), plus qwen4 36GB in 20.7 GiB VRAM and molmo3:4b NVFP4 (256 tok/s)" width="720">
</p>

With lossless speculative decoding (`EAGLE-3` + `SuffixDecoding`, `exact_parity=true`), Llama 3.1 8B reaches **468 tok/s** on general prompts (**402 / 356 / 330 / 379 tok/s** at **1k / 4k / 10k / 24k** context — **1.94×** vs `llama.cpp` at 24k — and **1,116 tok/s** on code refactoring) and Qwen 3 8B reaches **463 / 393 / 323 tok/s** at **1k / 4k / 10k** context (**1.90×–2.31×** vs `llama.cpp` `Q6_K`, and **787 tok/s** on refactoring).

### Palito vs The Big 5 (`Ollama`, `llama.cpp`, `ExLlamaV3`, `SGLang`, `vLLM`)

We benchmarked Palito `0.20.0` head-to-head against all five major inference engines on the same RTX 5090 + Core i9-14900K workstation across 6 suites — full tables, raw JSON telemetry, and step-by-step instructions to replicate on your own machine are in **[benchmarks/big5/README.md](benchmarks/big5/README.md)**.

<p align="center">
  <img src="benchmarks/big5/charts/suite2-pareto-8b.svg" alt="Palito vs llama.cpp, ExLlamaV3, SGLang, and vLLM on 8B models (RTX 5090)" width="720">
</p>

Key findings:
- **Same-bytes GGUF (`Qwen3-30B-A3B Q4_K_M`, 18.6 GB):** Palito hits **365.1 tok/s** (`47 ms` TTFT) vs Ollama **300.2** (`+22%`) and `llama.cpp` CUDA 13 **225.2** (`+62%`), with **704 MiB Host RAM** vs **18,139 MiB** (**-96.1% RSS**).
- **8B single-user (`B=1` pure decode) & cold start:** Palito `PLT1 3.0 bpw` hits **347.7 tok/s** in **1.35 s** (`+6.1 GiB` VRAM) — **2.32× faster** than **SGLang FP8** (`150.0 tok/s`, `112.7 s` startup) and **2.40× faster** than **vLLM FP8** (`145.1 tok/s`, `101.1 s` startup). On `Llama-3.1-8B` at 3.0 bpw, `PLT1` leads the quality/speed Pareto (**367.1 tok/s**, `8.25` PPL) over `llama.cpp IQ3_XXS` (`344.8 tok/s`, `9.09` PPL) and `ExLlamaV3 3.0 bpw` (`218.5 tok/s`).
- **Zero-overhead JSON Schema (`strict: true`):** Palito runs at **347.2 tok/s** (`371 ms` wall, `llguidance` jump-forward) vs `llama.cpp` (`188.4 tok/s`, `846 ms`) and SGLang (`150.2 tok/s`, `988 ms`).
- **65k Long-Context & 100% RULER 32k:** Quest `--sparse-kv 2048` hits **295.0 tok/s @ 32k** / **193.5 tok/s @ 65k** with **100.0% (6/6)** RULER 32k recall, while Walsh-Hadamard `Q4_0` KV saves **-4.22 GiB VRAM** with zero recall drop vs `FP16`.
- **29.5 MB binary & 24T CPU AVX-VNNI:** Palito beats `llama.cpp` on CPU (`OLMoE-1B-7B`: **61.0** vs `48.2 tok/s`, `+26.6%`; `Phi-3-mini`: **20.6** vs `19.8 tok/s`, `2.05×` faster TTFT).
- **Honest concurrency crossover (`c >= 4..16`):** Palito leads at `c = 1` (**269 tok/s**, `0.7 s` ready), while **SGLang** (`1,951 tok/s` @ `c=16`), **vLLM** (`1,651 tok/s`), and **`llama.cpp -np 8`** (`879 tok/s`) pull ahead under high multi-client concurrency where continuous batching shines (Palito `PLT1` currently serializes slots at `~244 tok/s`).

Full tables and methodology: [Big 5 Benchmark Report](benchmarks/big5/README.md) · [Performance Summary](docs/performance.md) · [Identical-GGUF vs llama.cpp](benchmarks/vs-llama-cpp/README.md).

## Supported models

- **Qwen:** Qwen 2 / 2.5 / 2.5-Coder, Qwen 3 (dense, `30B-A3B` MoE, `Qwen3-Embedding`), Qwen 3.5 / 3.6 / 3.8 (`GQA-DeltaNet` dense & `35B-A3B` shared-expert MoE), and **Qwen 4** (`qwen4exp`: 4-stream Hyper-Connections + Query-Sparse Lightning Indexer + lazy 160M-row N-gram PLE)
- **Google Gemma:** Gemma 2, Gemma 3, **Gemma 4** (`e2b`–`26b`, PLE + `shared_kv_layers` KV aliasing + parallel Dense/MoE), **MedGemma 2**, and **EmbeddingGemma 2** (`/v1/embeddings`)
- **Meta, NVIDIA, IBM & Liquid AI:** Llama 3 / 3.1 / 3.2, **Muse-Glimmer** (`30B`), **NVIDIA Nemotron 3.5 Lightning** (`nemotron_h_moe` Mamba-2 + `ReLU²` MoE), **IBM Granite 4.2**, and **Liquid AI LFM3** (`ShortConv` + gated GQA)
- **Frontier Agentic, Ternary & Sharded-Safetensor Models:** **Inkling-2-Mini** (`inkling2_loop` 3-pass looped MoE), **Flint 1.1** (`40B-A2.5B` MoE + learned attention sinks), **Ripple** (`ricursive`), **Bonsai 2** (`Q2_0` + Walsh-Hadamard), **Ornith 1.5**, **MiMo v2.6**, **Molmo 3** (`NVFP4`), **pplx-decider-flash** (`MXFP8`), **AutoTrust-JEV** (`MXFP8`), **d3**, **tev1**
- **Additional GGUF & Native Architectures:** `HYPERSPHERE-RESOLVENT` (O(1) spectral-guarded recurrent + absorbed `MLA`), Mistral, SmolLM2, Phi-3 (4K & 128K LongRoPE), StarCoder2, OLMo / OLMo 2 / OLMoE, GPT-2, Pythia, BLOOM, and Mamba. See the [compatibility matrix](docs/technical-reference.md).

## Documentation

- [`.palito` (`PLT1`) format, CLI and server reference](docs/plt1-format.md)
- [`.palito v2` (`PLT2`) Blackwell `NVFP4`, Paged `K4V4` & `LayerGraphIr` architecture](docs/plt2-architecture.md)
- [Performance](docs/performance.md) and [benchmarks vs `llama.cpp`](benchmarks/vs-llama-cpp/README.md)
- [Language bindings](bindings/README.md)
- [Building from source](docs/building.md)
- [Technical reference](docs/technical-reference.md) and [architecture](docs/architecture.md)
- [Releasing](docs/releasing.md)

## Works with OpenAI & Anthropic-compatible apps

`palito serve` natively speaks both the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`) and the Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`). Set `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` or `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` and accept either `Authorization: Bearer <key>` or `x-api-key: <key>`.

Universal grammar-constrained tool calling works out of the box across **all** supported chat families (Llama 3.1 / 3.2, Qwen 2.5 / 3 / 3.5, Mistral, Gemma 2 / 3, Phi-3, SmolLM2, OLMo-2), accelerated by deterministic jump-forward token splicing (`1.46×` faster structured JSON / tool calls).

### Chat interfaces

- [Open WebUI](https://github.com/open-webui/open-webui)
- [LibreChat](https://github.com/danny-avila/LibreChat)
- [Lobe Chat](https://github.com/lobehub/lobe-chat)
- [NextChat](https://github.com/ChatGPTNextWeb/ChatGPT-Next-Web)
- [big-AGI](https://github.com/enricoros/big-AGI)
- [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm)
- [Chatbox](https://github.com/Bin-Huang/Chatbox)
- [Cherry Studio](https://github.com/kangfenmao/cherry-studio)
- [Dify](https://github.com/langgenius/dify)
- [Perplexica](https://github.com/ItzCrazyKns/Perplexica)

### Code editors

- [Continue](https://github.com/continuedev/continue)
- [Cline](https://github.com/cline/cline)
- [Void](https://github.com/voideditor/void)
- [gptel](https://github.com/karthink/gptel) (Emacs)
- [Open Interpreter](https://github.com/OpenInterpreter/open-interpreter)

### Libraries and frameworks

- [LangChain](https://python.langchain.com/docs/integrations/chat/openai/) and [LangChain.js](https://js.langchain.com/docs/integrations/chat/openai/)
- [LlamaIndex](https://docs.llamaindex.ai/en/stable/examples/llm/openai_like/) (`OpenAILike`)
- [LiteLLM](https://github.com/BerriAI/litellm)
- [Haystack](https://github.com/deepset-ai/haystack)
- [Semantic Kernel](https://github.com/microsoft/semantic-kernel)
- [Spring AI](https://github.com/spring-projects/spring-ai)
- [LangChain4j](https://github.com/langchain4j/langchain4j)
- [crewAI](https://github.com/crewAIInc/crewAI)

### Terminal

- [aichat](https://github.com/sigoden/aichat)
- [llm](https://github.com/simonw/llm)

### Observability

- [Langfuse](https://github.com/langfuse/langfuse)
- [OpenLIT](https://github.com/openlit/openlit)

## License

Dual-licensed under **GNU AGPL-3.0-only** ([LICENSE](LICENSE)) for open-source and community use, and a **Commercial / OEM License** ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)) for embedding `libpalito` or redistributing Palito in closed-source software, appliances, or proprietary deployments. (Releases up to `v0.20.0` were published under MIT.)
