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

The installer downloads the right binary for your machine from the [latest release](https://github.com/natanloterio/palito/releases/latest), verifies its SHA-256 checksum, and adds `palito` to your `PATH`. Run it again anytime to upgrade (or set `PALITO_VERSION=0.32.0` for a specific version).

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
| `palito serve --config palito.toml` | Serve several models (LLM, vision, speech-to-text, text-to-speech) by role from one manifest |
| `palito check --manifest palito.toml` | Validate a manifest and estimate whether its models fit in VRAM, without loading weights |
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
- **Audio (with `--config`):** `POST /v1/audio/transcriptions` (Whisper) and `POST /v1/audio/speech` (OuteTTS)
- **Features:** Streaming, universal tool calling across all chat families, strict JSON schemas (`1.46×` faster via jump-forward decoding), and `--log-file <path.jsonl>` audit logging.

See [Works with OpenAI & Anthropic-compatible apps](#works-with-openai--anthropic-compatible-apps) below for the full list of supported UIs, editors, and frameworks.

### Language Bindings

Embed Palito directly in your own applications:

[Python](bindings/README.md) · [Node.js](bindings/README.md) · [Java](bindings/README.md) · [C#](bindings/README.md) · [Go](bindings/README.md) · [Rust](https://crates.io/crates/palito) · [C](examples/c/chat.c)

---

## Why Palito?

- **Fast out of the box:** About level with the latest `llama.cpp` on decode, ahead of Ollama, vLLM and SGLang on an RTX 5090 ([0.31.0 results](benchmarks/rivals-0.31.0/README.md)) — and starts in **~1 second** (100× faster than vLLM/SGLang).
- **Tiny memory footprint:** Streams weights straight to VRAM with **<500 MiB of host RAM** (up to **98% less RAM** than `llama.cpp` on 30B–40B models).
- **Runs models larger than your GPU:** Automatic 3-tier offloading (VRAM → Pinned RAM → SSD) with an adaptive MoE expert cache runs 56 GB models like `Qwen4-35B-A3B Q8_0` at **284 tok/s** with 28 GiB of VRAM on a single GPU.
- **MoE under a tight VRAM cap:** With `--gpu-memory-limit 12GiB`, `Qwen4-35B-A3B` keeps its hot experts in VRAM, serves cold ones from pinned RAM, and drafts with its own MTP head: 345–454 tok/s on an RTX 5090 at 12–16 GiB, and 234–433 tok/s at 8 GiB. That is 11–49% faster than tandem.cpp. A 4,235-token document starts getting its answer in 1.1–1.5 s, later than in tandem.cpp (see [Palito against the other engines](benchmarks/rivals-0.31.0/README.md)).
- **MoE larger than your RAM:** When the experts of `Qwen4-35B-A3B` fit in neither VRAM nor RAM, Palito reads the rest from the GGUF file on SSD. `--ram-limit 16GiB` sets how much RAM they may take. The 56 GB `Q8_0` file decodes at about 90 tok/s with 16 GiB of VRAM and 16 GiB of RAM for experts; tandem.cpp is about 7% faster there (see [Experts on SSD](docs/performance.md#qwen4-35b-a3b-with-experts-on-ssd)).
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

`Qwen4-35B-A3B`, a 35B MoE model, against **tandem.cpp** under a VRAM cap:

<p align="center">
  <img src="docs/charts/qwen4-vram-cap.svg" alt="Qwen4-35B-A3B decode speed under a VRAM cap: Palito vs tandem.cpp" width="720">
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

- **Identical-Weights `FP8` & 8-Bit Class (`Qwen3-8B` vs SGLang, vLLM, `llama.cpp`):**
  - **Single-user (`B = 1`):** Palito Native `FP8` (running the exact same `Qwen/Qwen3-8B-FP8` safetensors) leads all engines at **174.2 tok/s** (`10.2 ms` TTFT, `3.56 s` ready, `466 MiB` Host RSS) — beating `llama.cpp Q8_0` (`168.5`), SGLang `1.0.0 FP8` (`148.1`, `110.2 s` ready), and vLLM `FP8` (`143.4`, `100.9 s` ready). Palito `Q8_0` hits **159.7 tok/s**, **9.9 ms TTFT** (`#1`), **0.86 s ready**, and **370 MiB Host RSS** (**-95.8%** vs `llama.cpp` `8,746 MiB`).
  - **Multi-client concurrency (`c = 1..16`):** Palito Native `FP8` sweeps every concurrency level on both Prefix Cache ON (**2,264.2 tok/s** / `28.3 ms` TTFT @ `c = 16`, ahead of Palito `Q8_0` `2,052.9`, SGLang `FP8` `2,035.0`, vLLM `FP8` `1,696.5`, and `llama.cpp Q8_0` `840.8`) and Prefix Cache OFF (**830.1 tok/s** vs SGLang `822.5` and vLLM `759.0`).
  - **Strict JSON Schema (`strict: true`, 8-bit):** Palito Native `FP8` leads every metric (**174.6 tok/s**, `12.7 ms` TTFT, `877.3 ms` wall — **-11.5%** faster wall than SGLang `991.2 ms` and **-19.1%** faster than `llama.cpp Q8_0` `1,084.4 ms`).
- **`.palito` (`PLT1`) & `Q6_K`:** `PLT1` reaches **336.6 tok/s** at `B = 1` (`0.51 s` ready), **3,201.6 tok/s** (`30.0 ms` TTFT) at `c = 16` with prefix caching, and scales to `c = 64` (**3,194.0 tok/s** with `--paged-kv`; **3,222.1 tok/s** concurrent strict JSON Schema). On identical `Q6_K` bytes, Palito sweeps `llama.cpp` at `B = 1` (**214.6** vs `199.6 tok/s`) and `c = 16` (**1,706.3 tok/s** / `45.5 ms` TTFT vs `876.6 tok/s` / `813.9 ms` — **1.95× faster, 17.9× lower TTFT**).
- **Llama-3.1-8B Sub-4-Bit Pareto (`3.0 bpw`):** Palito `PLT1` hits **361.5 tok/s** (`0.95 s` ready, `+4,035 MiB` VRAM, **8.25** WikiText-2 PPL) — beating `llama.cpp IQ3_XXS` (`341.2 tok/s`, `9.09` PPL) and ExLlamaV3 `3.0 bpw` (`216.8 tok/s`, `10.25 s` ready, `9.86` PPL).
- **Same-bytes GGUF (`gemma4:e2b`, `qwen3.5:4b`, `Qwen3-30B-A3B Q4_K_M`):** Palito beats `llama.cpp` and Ollama on `gemma4:e2b` (**464.2** vs `370.6` / `290.6 tok/s` @ 512), `qwen3.5:4b` (**354.9** vs `323.7` / `257.8 tok/s`), and `Qwen3-30B-A3B Q4_K_M` (**350.2** vs `343.9` / `297.5 tok/s`, using **472 MiB Host RSS** vs `18,137 MiB`, **-97.4%**).
- **Batched Embeddings (`embeddinggemma-2:270m`):** Packed varlen INT8 MMQ hits **13.93 ms (`2,297 doc/s`)** at `batch = 32` — **3.21× faster** than `llama.cpp` (`44.67 ms`, `716 doc/s`).
- **Lossless speculative decoding (`EAGLE-3` + `SuffixDecoding`):** On Spec-Bench, Palito hits **572.2 tok/s** on `Llama-3.1-8B` (**1.66×** vs `llama.cpp` spec `345.5`), **432.2 tok/s** on `Qwen3-8B` (**2.09×** vs `207.0`), and **427.9 tok/s** on `Qwen3-30B-A3B` (**1.21×** vs `355.0`).
- **65k Long-Context & 100% RULER 32k:** Quest `--sparse-kv 2048` hits **295.0 tok/s @ 32k** / **193.5 tok/s @ 65k** with **100% (6/6)** RULER 32k recall.
- **CPU (24T AVX-VNNI):** Beats `llama.cpp` on `OLMoE-1B-7B` (**59.1** vs `48.3 tok/s`) and `Phi-3-mini` (**20.4** vs `19.5 tok/s`).
- **Hybrid 3-tier offloading:** Runs `Qwen4-35B-A3B Q8_0` (55.9 GB) at **284 tok/s** (`140 ms` TTFT on short prompts) with 28 GiB of VRAM on an RTX 5090, drafting with the model's own MTP block.
- **`Qwen4-35B-A3B` under a VRAM cap (0.32.0 vs tandem.cpp 0.8.0, one request, decode tok/s):** `UD-IQ1_S` **433** vs 300 at 8 GiB, **454** vs 379 at 12 GiB and **452** vs 343 at 16 GiB; `AD-IQ3_S` **234** vs 157, **345** vs 289 and **386** vs 348; `Q8_0` **188** vs 166 at 16 GiB. tandem.cpp starts answering long prompts sooner. Method and raw data: [benchmarks/rivals-0.31.0](benchmarks/rivals-0.31.0/README.md#qwen4-decode-in-0320-against-tandemcpp). Before 0.30.0, GSM8K was 96.8% with 30/30 tool calls at 16 GiB on both small quants ([benchmarks/qwen4-atomic](benchmarks/qwen4-atomic/README.md)).

</details>

Full reports and reproduction steps: [Big 5 Benchmark Report](benchmarks/big5/README.md) · [Performance Summary](docs/performance.md) · [Identical-GGUF vs llama.cpp](benchmarks/vs-llama-cpp/README.md) · [Qwen4-35B-A3B under a VRAM cap](benchmarks/qwen4-atomic/README.md).

---

## Supported Models

Palito supports most popular open-weight model families out of the box:

- **Qwen:** Qwen 2 / 2.5 / 2.5-Coder, Qwen 3 (dense, `30B-A3B` MoE, `Qwen3-Embedding`), Qwen 3.5 / 3.6 / 3.8, and **Qwen 4**
- **Google Gemma:** Gemma 2, Gemma 3, **Gemma 4** (`e2b`–`26b`), MedGemma 2, EmbeddingGemma 2
- **Meta, NVIDIA, IBM & Liquid AI:** Llama 3 / 3.1 / 3.2, Muse-Glimmer, NVIDIA Nemotron 3.5 Lightning, IBM Granite 4.2, Liquid AI LFM3
- **DeepSeek:** DeepSeek-V4.1 Flash (`deepseek41`, experimental, CUDA with offloaded 384-expert MoE)
- **Other families:** Mistral, SmolLM2, Phi-3, StarCoder2, OLMo / OLMo 2 / OLMoE, Inkling-2-Mini, Flint 1.1, Bonsai 2, Molmo 3, MiMo v2.6, GPT-2, Pythia, BLOOM, Mamba
- **Vision:** Qwen2-VL / Qwen2.5-VL / UI-TARS (`qwen2vl`) and Qwen3-VL (`qwen3vl`) with an `mmproj` projector (`--mmproj`, `--image`); no accuracy numbers in-tree yet
- **Speech:** Whisper speech-to-text (whisper.cpp `.bin`) and OuteTTS + WavTokenizer text-to-speech (GGUF), served through `palito serve --config`; experimental, no quality numbers in-tree

See the full [compatibility matrix](docs/technical-reference.md) for architecture-level details.

---

## Documentation

- [`.palito` (`PLT1`) format, CLI and server reference](docs/plt1-format.md)
- [`.palito v2` (`PLT2`) Blackwell `NVFP4` format (experimental)](docs/plt2-architecture.md)
- [Living Model 1-bit auto-tuning, Vault auto-healing & memory lifecycle charts](docs/living-model-autotune.md)
- [Performance](docs/performance.md), [benchmarks vs `llama.cpp`](benchmarks/vs-llama-cpp/README.md) and the [Qwen4-35B-A3B VRAM-cap benchmark](benchmarks/qwen4-atomic/README.md)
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

MIT. See [LICENSE](LICENSE).
