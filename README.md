<p align="center">
  <img src="docs/palito_logo.png" alt="Palito: Fast local AI Inference" width="480">
</p>

# Palito

Fast local AI Inference from a single Rust binary — no Python, no `llama.cpp`, no setup headaches.

Palito runs **GGUF**, **Ollama**, and its own GPU-native **`.palito`** models on **NVIDIA (CUDA)**, **Apple Silicon (Metal)**, **AMD / Intel (Vulkan)**, or **CPU**, and includes a built-in **OpenAI & Anthropic-compatible API server**.

---

## 1. Install

**Linux & macOS**

```sh
curl -fsSL https://raw.githubusercontent.com/natanloterio/palito/master/install.sh | sh
```

**Windows (PowerShell)**

```powershell
irm https://raw.githubusercontent.com/natanloterio/palito/master/install.ps1 | iex
```

The installer downloads the right binary for your machine from the [latest release](https://github.com/natanloterio/palito/releases/latest), verifies its SHA-256 checksum, and adds `palito` to your `PATH`. Run it again anytime to upgrade (or set `PALITO_VERSION=0.27.4` for a specific version).

| Platform | GPU Support | Requirements |
|---|---|---|
| **Linux x86_64** | NVIDIA (CUDA) | Only the NVIDIA driver (CUDA 13 runtime is bundled). Falls back to CPU automatically if no GPU is found. |
| **macOS Apple Silicon** | Metal | Works out of the box on M1/M2/M3/M4 Macs (`--backend metal`). |
| **Windows x86_64** | Vulkan (AMD, Intel, NVIDIA) | Works out of the box with `.palito` and GGUF models (`--backend vulkan`). |

> **Linux with AMD or Intel GPU?** Build with Vulkan support via `cargo install palito --features vulkan` — see [building from source](docs/building.md).

---

## 2. Run Your First Model

You don't need to download anything manually — `palito run` pulls the model automatically on first use:

```sh
# Start an interactive chat with Qwen 3 8B
palito run qwen3-8b

# Or ask a single question
palito run llama3.1 "Explain Rust ownership in two sentences."
```

**No GPU or low RAM?** Try a tiny 105 MB model that runs on any CPU:

```sh
palito run bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M
```

> Inside interactive chat, type `/help` for commands and press `Ctrl-C` to stop a reply.

### Where to Get Models

Palito works with models from four sources out of the box:

- **Curated models:** `palito run qwen3-8b` or `palito run llama3.1` (run `palito list --available` to see all shortcuts)
- **Ollama library:** `palito run ollama:qwen3.5:4b` or `palito run ollama:gemma4:e2b`
- **Hugging Face GGUF:** `palito run unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M` (omit `:Q4_K_M` to auto-pick `.palito` or `Q4_K_M`)
- **Local files:** `palito run ./path/to/model.gguf` (including multi-shard GGUFs like `model-00001-of-00002.gguf`)

### Common Commands

| Command | What it does |
|---|---|
| `palito run <model> [prompt]` | Download (if needed) and chat or answer a one-shot prompt |
| `palito pull <model>` | Download a model without starting a chat |
| `palito list` | List models downloaded on your machine |
| `palito list --available` | Show curated ready-to-run models |
| `palito rm <model>` | Delete a local model (`--yes` skips confirmation) |
| `palito serve --model <model>` | Start the OpenAI & Anthropic-compatible API server |
| `palito convert -i in.gguf -o out.palito` | Convert a GGUF model to the faster, smaller `.palito` format |
| `palito tune <model>` | Compress rarely used GGUF weights/experts to 1-bit in an active overlay |
| `palito reset <model>` | Remove the active 1-bit overlay and restore original Vault weights |

<details>
<summary>Storage location, resume, and gated Hugging Face repos</summary>

- Models are saved in `~/.local/share/palito/models` (override with `PALITO_MODELS=/path/to/dir`).
- Interrupted downloads resume automatically and are verified with SHA-256.
- For gated Hugging Face repos, log in with `hf auth login` or set `HF_TOKEN`.
- Llama 3.1 models are Built with Llama under the Llama 3.1 Community License.

</details>

---

## 3. Use with Your Favorite Apps & Code Editors

Start the local server:

```sh
palito serve --model qwen3-8b --parallel 2
```

By default, it listens on `http://127.0.0.1:8080` and speaks **both the OpenAI API and the Anthropic Messages API** natively — no proxy needed.

**Test with `curl`**

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

**Use with Python (OpenAI SDK)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="palito",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(reply.choices[0].message.content)
```

**Use with Claude Code**

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=unused claude
```

### Supported Endpoints

- **OpenAI API:** `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `GET /v1/models`, `GET /health`
- **Anthropic API:** `POST /v1/messages`, `/v1/messages/count_tokens`
- **Features:** Streaming, universal tool calling across all chat families, strict JSON schemas (`1.46×` faster via jump-forward decoding), and `--log-file <path.jsonl>` audit logging.

See [Works with OpenAI & Anthropic-compatible apps](#works-with-openai--anthropic-compatible-apps) below for the full list of supported UIs, editors, and frameworks.

### Language Bindings

Embed Palito directly in your own applications:

[Python](bindings/README.md) · [Node.js](bindings/README.md) · [Java](bindings/README.md) · [C#](bindings/README.md) · [Go](bindings/README.md) · [Rust](https://crates.io/crates/palito) · [C](examples/c/chat.c)

---

## Why Palito?

- **Fast out of the box:** Beats `llama.cpp` on pure decode, time-to-first-token, and long-context workloads on RTX 5090 — and starts in **~1 second** (100× faster than vLLM/SGLang).
- **Tiny memory footprint:** Streams weights straight to VRAM with **<500 MiB of host RAM** (up to **98% less RAM** than `llama.cpp` on 30B–40B models).
- **Runs models larger than your GPU:** Automatic 3-tier offloading (VRAM → Pinned RAM → SSD) with an adaptive MoE expert cache runs 56 GB models like `Qwen4-35B-A3B Q8_0` at **97.8 tok/s** on a single 32 GiB GPU.
- **Living Model 1-bit auto-tuning (`--auto-tune`):** Monitors which MoE experts and 256-column blocks fire during your workload, shrinks cold paths to ~1.07 bits/weight in RAM (**-37.5% / -1.5 GiB** on `OLMoE-1B-7B`), and surgically auto-heals from the untouched `.gguf` Vault when you switch topics — see the [Living Model report & charts](docs/living-model-autotune.md).
- **Optional `.palito` format:** Convert any GGUF into a GPU-native `.palito` file to shrink weights (~3.7 GiB for 8B, ~11.1 GiB for 30B-A3B) and unlock even higher speeds.

```sh
palito convert -i models/Qwen3-8B-Q6_K.gguf -o models/qwen3-8b.palito
palito run models/qwen3-8b.palito
```

---

## Performance

Pure decode speed on an RTX 5090 (`palito` vs `llama.cpp` CUDA `-fa on`):

<p align="center">
  <img src="docs/charts/decode-vs-llama-cpp.svg" alt="Pure decode speed on RTX 5090: Palito vs llama.cpp" width="720">
</p>

Head-to-head against **Ollama, llama.cpp, ExLlamaV3, SGLang, and vLLM** on 8B models (RTX 5090):

<p align="center">
  <img src="benchmarks/big5/charts/suite2-pareto-8b.svg" alt="Palito vs llama.cpp, ExLlamaV3, SGLang, and vLLM on 8B models (RTX 5090)" width="720">
</p>

<details>
<summary>More benchmarks: long context, time-to-first-token, 22 Ollama families & Big 5 details</summary>

#### Long-Context Decode (24k–48k tokens)

With automatic `F16 → Q8_0 → Q4_0` KV cache quantization and Quest sparse attention (`--sparse-kv 2048`):

<p align="center">
  <img src="docs/charts/long-context-decode.svg" alt="Long-context pure decode: Palito vs llama.cpp" width="720">
</p>

#### Time to First Token (`palito serve` vs `llama-server`)

<p align="center">
  <img src="docs/charts/prefill-ttft-vs-llama-cpp.svg" alt="Time to first token on RTX 5090: Palito vs llama.cpp" width="720">
</p>

#### 22 Recent Ollama Model Families (100% pass rate)

<p align="center">
  <img src="docs/charts/ollama-recent-vs-llama-cpp.svg" alt="Ollama recent local models on RTX 5090: Palito vs llama-server" width="720">
</p>

#### Key Highlights from the Big 5 Benchmark Suite

- **8-bit class (`Qwen3-8B` `Q8_0` vs `FP8`):** Palito `Q8_0` (`143.4 tok/s`) ties vLLM FP8 (`143.4 tok/s`) with **100×–109× faster cold start** (`1.01 s` vs `100–110 s`) and **-94.9% Host RAM** vs `llama.cpp` (`448 MiB` vs `8,746 MiB`).
- **`.palito` (`PLT1`) & `Q6_K`:** `PLT1` reaches **336.6 tok/s** at `B = 1` and **3,156.4 tok/s** at `c = 16` with prefix caching. On identical `Q6_K` bytes, Palito leads `llama.cpp` at both `B = 1` (`214.8` vs `202.0 tok/s`) and `c = 16` (`1,179.2` vs `876.6 tok/s`).
- **Same-bytes MoE (`Qwen3-30B-A3B Q4_K_M`):** **350.2 tok/s** vs `llama.cpp` `343.9` and Ollama `297.5`, using **472 MiB Host RAM** vs `18,137 MiB` (**-97.4%**).
- **Lossless speculative decoding (`EAGLE-3` + `SuffixDecoding`):** Llama 3.1 8B reaches **468 tok/s** on general prompts and **1,116 tok/s** on code refactoring with 100% identical output.
- **65k Long-Context & 100% RULER 32k:** Quest `--sparse-kv 2048` hits **295.0 tok/s @ 32k** / **193.5 tok/s @ 65k** with **100% (6/6)** RULER 32k recall.
- **CPU (24T AVX-VNNI):** Beats `llama.cpp` on `OLMoE-1B-7B` (**59.1** vs `48.3 tok/s`) and `Phi-3-mini` (**20.4** vs `19.5 tok/s`).
- **Hybrid 3-tier offloading:** Runs `Qwen4-35B-A3B Q8_0` (55.9 GB) at **97.8 tok/s** (`199.6 ms` TTFT) on a 32 GiB RTX 5090 with 100% bit-exact greedy parity.

</details>

Full reports and reproduction steps: [Big 5 Benchmark Report](benchmarks/big5/README.md) · [Performance Summary](docs/performance.md) · [Identical-GGUF vs llama.cpp](benchmarks/vs-llama-cpp/README.md).

---

## Supported Models

Palito supports most popular open-weight model families out of the box:

- **Qwen:** Qwen 2 / 2.5 / 2.5-Coder, Qwen 3 (dense, `30B-A3B` MoE, `Qwen3-Embedding`), Qwen 3.5 / 3.6 / 3.8, and **Qwen 4**
- **Google Gemma:** Gemma 2, Gemma 3, **Gemma 4** (`e2b`–`26b`), MedGemma 2, EmbeddingGemma 2
- **Meta, NVIDIA, IBM & Liquid AI:** Llama 3 / 3.1 / 3.2, Muse-Glimmer, NVIDIA Nemotron 3.5 Lightning, IBM Granite 4.2, Liquid AI LFM3
- **Other families:** Mistral, SmolLM2, Phi-3, StarCoder2, OLMo / OLMo 2 / OLMoE, Inkling-2-Mini, Flint 1.1, Bonsai 2, Molmo 3, MiMo v2.6, GPT-2, Pythia, BLOOM, Mamba

See the full [compatibility matrix](docs/technical-reference.md) for architecture-level details.

---

## Documentation

- [`.palito` (`PLT1`) format, CLI and server reference](docs/plt1-format.md)
- [`.palito v2` (`PLT2`) Blackwell `NVFP4`, Paged `K4V4` & `LayerGraphIr` architecture](docs/plt2-architecture.md)
- [Living Model 1-bit auto-tuning, Vault auto-healing & memory lifecycle charts](docs/living-model-autotune.md)
- [Performance](docs/performance.md) and [benchmarks vs `llama.cpp`](benchmarks/vs-llama-cpp/README.md)
- [Language bindings](bindings/README.md)
- [Building from source](docs/building.md)
- [Technical reference](docs/technical-reference.md) and [architecture](docs/architecture.md)
- [Releasing](docs/releasing.md)

---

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

---

## License

Dual-licensed under **GNU AGPL-3.0-only** ([LICENSE](LICENSE)) for open-source and community use, and a **Commercial / OEM License** ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)) for embedding `libpalito` or redistributing Palito in closed-source software, appliances, or proprietary deployments. *(Releases up to `v0.20.0` were published under MIT.)*
