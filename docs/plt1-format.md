# Palito `.palito` (`PLT1`) Format & Technical Guide

This guide covers the technical details behind Palito's GPU-native **`.palito` (`PLT1`)** model format, how to convert GGUF models to `PLT1`, how to bundle an `EAGLE-3` draft head, and all advanced CLI, server, and C API options.

> **`.palito v2` (`PLT2`)** is an experimental NVFP4 format for Blackwell GPUs. It runs only on CUDA, only for llama, qwen3 and qwen3moe models, and is much slower than PLT1 today. See [plt2-architecture.md](plt2-architecture.md) for what works.

---

## 1. How `.palito` (`PLT1`) Works

Standard GGUF files were designed for CPU SIMD, which forces GPUs to waste cycles unpacking unaligned bitstreams and running extra memory passes. `PLT1` is designed from the ground up for modern NVIDIA GPUs (Blackwell `SM_120` / Ampere+):

1. **Zero-SMEM Warp-Register LUT (`HYB Q=5`, `3.0 bpw`):**
   - Each `16×16` weight tile is encoded via a 2-pass circular (tail-biting) `L=10, B=6, V=2` bitshift trellis into **96 bytes** (`3.0` bits/weight) — fitting Llama 3.1 8B in **3.5 GiB** (`PPL = 7.64`), Qwen 3 8B in **3.7 GiB**, and Qwen3-30B-A3B MoE in **11.1 GiB** with coherent output.
   - Instead of expensive integer arithmetic (`1MAD`) or shared-memory lookup tables that reduce SM occupancy, the 32-entry `half2` codebook lives directly in warp registers (`__shfl_sync` + dual sign-flip `0x80008000` = 128 2D Gaussian centroids, **0 KB SMEM**, 100% SM occupancy).
   - *Note on `2.0 bpw` (`L=12, B=4, Q=5`):* Although the container format supports 2.0 bpw, post-training quantization at 2.0 bpw without blockwise fine-tuning degrades quality on 8B models (causing repetitive/degenerate output). Always use the default `3.0 bpw` (`L=10, B=6, Q=5`) preset for production models.
2. **Offline Rotation & `RMSNorm` Folding (`FOLDED_RMSNORM | FOLDED_RESIDUAL_RHT`):**
   - Layer `RMSNorm` weights ($\gamma$) and a shared global residual-stream Hadamard rotation $R_1$ are folded into the projection matrices offline during conversion.
   - At runtime, `hyb_r1_enter` / `hyb_r1_exit` run once per step instead of 14 transforms per layer, and `residual_unit_norm` fuses residual addition + unit-variance `RMSNorm` (eliminating 63 kernel launches per step).
3. **Unthrottled Tensor-Core Prefill (`IMMA.16832` + `HMMA.F16` FA) & Full-64k Speculative Decoding (`EAGLE-3` + `SuffixDecoding`):**
   - Tiles are pre-swizzled offline into exact `mma.sync.aligned` register order. On Blackwell (`sm_120`), large-M prefill dispatches unthrottled `INT8 m16n8k32` (`BN=128`, up to `2048`-token chunks) paired with 3-CTA/SM K/V-pipelined `HMMA.F16` FlashAttention, beating `llama.cpp` `IQ3_XXS` TTFT by **1.25×–1.36×** on 8B and **1.55×–1.73×** on 30B MoE.
   - **On-disk PTX caching** + **8 MiB L3-resident streaming upload** loads 8B `.palito` models in ~0.8 s and 30B MoE `.palito` (`11.1 GiB`) in ~1.5 s using `<405 MiB` of host RAM.
   - **CUDA-graphed `EAGLE-3` (`Q4_K` / `Q8_0`) + Shared-Prefix Split-KV Tree FlashAttention** drafts 3–7 tokens ahead in 1 `CudaGraph` launch and verifies across 0–64k context on dense models with zero dynamic SMEM, paired with zero-weight **`SuffixDecoding`**. Output is **100% lossless** (`exact_parity=true`).
   - `.palito` (`PLT1`) also runs natively on **Vulkan** (`--backend vulkan`) and **CPU** (`vpshufb + F16C` / `T-MAC` SIMD).

---

## 2. Step-by-Step: Converting & Running Models in `.palito` Format

### Prerequisites
- Linux x86_64 with an NVIDIA GPU and a CUDA 13 driver.
- `palito` with `convert`: the Linux bundle from the [installer](../README.md#1-install) includes it. From source, build with `--features cuda,qtip-research` (see [building from source](building.md)).

### Step 1 — Convert Any GGUF Model to `.palito` in One Command

`palito convert` automatically collects calibration Hessians on CUDA, quantizes all layers (`3.0 bpw` `HYB Q=5` with GPU Viterbi), strips the base GGUF to a compact skeleton, optionally embeds an `EAGLE-3` head, and writes **one** self-contained `.palito` file:

```sh
# One-command conversion (uses built-in calibration corpus automatically):
palito convert \
  --input models/Qwen3-8B-Q6_K.gguf \
  --output models/qwen3-8b.palito

# With full WikiText-2 calibration and an EAGLE-3 draft head:
palito convert \
  --input models/Qwen3-8B-Q6_K.gguf \
  --calibration-text models/wikitext-2-raw/wiki.train.raw \
  --eagle3 models/eagle3/eagle3-q4_k.palito \
  --output models/qwen3-8b.palito
```

*(To pack an `EAGLE-3` checkpoint from Hugging Face first:)*

```sh
hf download AngelSlim/Qwen3-8B_eagle3 --local-dir models/eagle3
python3 scripts/qtip/pack_eagle3_plt1.py \
  --input models/eagle3/pytorch_model.bin \
  --config models/eagle3/config.json \
  --output models/eagle3/eagle3-q4_k.palito \
  --quant q4_k --tap-layers 2,18,33
```

### Step 2 — Run with One Command (Auto CUDA + Speculative Decoding)

```sh
palito chat --model models/qwen3-8b.palito --stats
# Or OpenAI-compatible server:
palito serve --model models/qwen3-8b.palito
```

`convert` refuses to overwrite an existing `--output` unless you pass `-f` / `--force`. If it fails or you press Ctrl-C, it removes its temporary files (`*.hessians.tmp`, `*.layers.palito.tmp`) and the partial output; `--keep-temp` keeps the temporaries. Run `palito convert --help` for every option (`--bits`, `--hessians`, `--no-hessians`, `--chunks`, `--max-layers`, ...).

*(For step-by-step control or microbenchmarking, the standalone `collect-hessians-cuda`, `gguf-to-plt1`, `pack-palito`, `eagle3-spec-bench`, and `suffix-spec-bench` binaries remain available from a source build.)*

---

## 3. CLI & Server Reference

Every command documents its options: `palito <command> -h` shows the common ones and `palito <command> --help` all of them, with examples. `palito --version` lists the backends and features the binary was built with, and `palito completions <bash|zsh|fish|powershell>` prints a shell completion script.

Sizes such as `--gpu-memory-limit-bytes`, `--memory-limit-bytes` and `--prefix-cache-bytes` accept units (`20GiB`, `512MB`) and also have shorter names without `-bytes`.

### `palito chat` Options

| Option | What it does |
|---|---|
| `--no-thinking` | Turns off Qwen3's reasoning (`<think>`), for short, direct answers |
| `--system "You are..."` | Sets a system message |
| `--stats` | Prints tokens, time to first token, and tok/s after each reply |
| `--tokens N` | Caps each reply at N tokens (default: until stop or full context) |
| `--context N` | Uses N context tokens instead of the model's full context |
| `--no-stream` | Prints each reply only once it is complete |
| `--temperature T` | Sampling temperature (default 0: greedy, repeatable) |
| `--top-p P`, `--top-k K`, `--seed S` | Top-p / top-k sampling and deterministic seed |
| `--min-p P` | Drops tokens below `P * p_max` (default 0: off; llama.cpp uses 0.05) |
| `--repeat-penalty R`, `--repeat-last-n N` | Repetition penalty over last N tokens (default 64) |
| `--presence-penalty P`, `--frequency-penalty F` | OpenAI-style penalties |
| `--stop TEXT` | Stops generation at TEXT (repeatable) |
| `--no-prefix-cache` | Disables GPU prefix caching between chat turns |
| `--kv-cache auto\|f16\|q8_0\|q4_0\|f32` | CUDA KV cache precision (`--ctk`; `auto` cascades `f16 -> q8_0 -> q4_0` to fit up to `3.2×` longer context) |
| `--sparse-kv TOKENS` | Enables CUDA-graphed `Quest` GQA Hyper-Rectangle Page-Sparse Attention (`>= 256`, e.g. `2048`) |
| `--chat-template-file FILE` | Uses a Jinja template instead of the model's chat template |
| `--backend cpu\|cuda\|vulkan\|metal` | Picks the backend (`palito run <model> [prompt]` auto-selects GPU & auto-pulls) |
| `--gpu-device N` | GPU index (`--cuda-device` still works) |
| `--gpu-memory-limit SIZE` | Caps Palito's device buffers (e.g. `12GiB`); MoE models that do not fit keep cold experts in host RAM (see below) |
| `--ram-limit SIZE` | Host RAM for the experts of a Qwen4 MoE model that do not fit in VRAM (e.g. `24GiB`; default: free RAM minus 4 GiB). Experts beyond it are read from SSD (Linux only) |
| `--draft auto\|none\|mtp\|lookup\|mtp+lookup` | Speculative drafter (CUDA, `PALITO_DRAFT`; default `auto`). Output is identical to plain greedy decoding |
| `--draft-tokens N`, `--draft-adaptive on\|off` | Most draft tokens per verify step (1-7, default 3 for both MTP and lookup), and whether to stop drafting while it measures slower than plain decoding (default `on`) |
| `--mmproj FILE` | Vision projector GGUF (`mmproj-*.gguf`, `PALITO_MMPROJ`) for Qwen2-VL / Qwen2.5-VL / Qwen3-VL models |
| `--auto-tune` | Living Model 1-bit auto-tuning of cold weights (GGUF on CPU or CUDA; see [living-model-autotune.md](living-model-autotune.md)) |

`palito run <model> [prompt]` takes the same `--mmproj`, plus `--image FILE` (repeatable) to attach images to a one-shot prompt:

```sh
palito run ./Qwen3-VL-4B-Instruct-Q4_K_M.gguf --mmproj ./mmproj-Qwen3-VL-4B-F16.gguf \
  --image screenshot.png "Where is the Save button?"
```

Inside the chat, `/help` lists the commands, `/reset` clears the conversation and `/exit` (or Ctrl-D) quits. Ctrl-C stops the reply being generated; at the prompt it quits. To send text that starts with `/`, type it as `//text`. With input piped in (`echo question | palito chat ...`), a failed reply makes `palito` exit with status 1.

### `palito serve` Details
- **Options:** `--model` or `--config` (one is required), `--host` (default `127.0.0.1`), `--port` (default `8080`), `--uds <PATH>` (also listen on a Unix domain socket), `--backend`, `--context`, `--kv-cache` (`--ctk`), `--sparse-kv`, `--model-name` (the id `/v1/models` reports), `--parallel` / `-np`, `--queue`, `--api-key`, `--log-file <PATH>` (`PALITO_LOG_FILE`, zero-latency JSONL request/response & SSE audit log), `--no-prefix-cache`, `--gpu-device`, `--gpu-memory-limit-bytes`, `--mmproj` (enables `image_url` parts in chat requests), `--draft` / `--draft-tokens` / `--draft-adaptive`, `--auto-tune` (needs `--parallel 1`), and the sampling defaults of `chat`.
- **Startup:** the port is opened before the model loads, so a busy port fails at once; on a terminal, `serve` prints the Palito banner.
- **Endpoints:**
  - `POST /v1/chat/completions` & `POST /v1/completions` (streaming SSE + `usage.prompt_tokens_details.cached_tokens`)
  - `POST /v1/responses` (OpenAI Responses API: sync + SSE, `instructions`, `developer` role, flat/nested `tools`, `function_call` / `function_call_output`, `json_schema`, `reasoning.effort`)
  - `POST /v1/embeddings` (`float` & `base64`, batch strings or token arrays, Matryoshka `dimensions` truncation, L2-normalized across CPU, CUDA & Vulkan)
  - `POST /v1/messages` & `POST /v1/messages/count_tokens` (native Anthropic Messages API with `thinking_delta`, `text_delta`, `input_json_delta`, `tool_use` / `tool_result` for Claude Code)
  - `GET /v1/models` and `GET /health`
- **Reasoning:** `<think>` blocks are returned in `reasoning_content` (OpenAI), `reasoning` summary items (`/v1/responses`), or `thinking` blocks (`/v1/messages`); send `"reasoning_format": "none"` to inline or `"chat_template_kwargs": {"enable_thinking": false}` to disable.
- **Structured JSON & Jump-Forward:** `"response_format": {"type": "json_object"}` or `{"type": "json_schema", ...}` uses `llguidance` constrained decoding with canonical BPE deterministic jump-forward splicing (`MAX_FF_BATCH=16`, `1.46×` faster).
- **Universal Tool Calling:** Supports `tools`, `tool_choice` (`auto`, `required`, `none`, or named function), `parallel_tool_calls`, and multi-turn `tool` history across **all** supported chat families (Llama 3.1/3.2, Qwen 2.5/3/3.5, Mistral, Gemma 2/3, Phi-3, SmolLM2, OLMo-2).
- **Concurrency:** `--parallel N` (`-np N`, CUDA) serves up to N concurrent requests with `--queue` (default 16) and automatic `F16 -> Q8_0 -> Q4_0` slot KV planning.
- **Security:** Bound to `127.0.0.1` by default. Accepts both `Authorization: Bearer <key>` and `x-api-key: <key>` when `--api-key` (`PALITO_API_KEY`) is set.

### Speculative drafting (`--draft`)

`--draft` picks where draft tokens come from; the target model then checks them all in one multi-row verify step and keeps the longest prefix that matches its own greedy choice, so the text is the same as without drafting. Today the flag drives the `qwen4exp` (Qwen4-35B-A3B) CUDA path; other models keep their existing speculation (`EAGLE-3` / `SuffixDecoding` for `.palito`, `EB-MTP` for `PLT2`).

| Mode | Drafter |
|---|---|
| `auto` (default) | The model's MTP block plus prompt lookup when it has one, lookup alone when it does not. With experts offloaded, MTP only |
| `mtp` | The model's MTP (`nextn`) block. Falls back to plain decoding, with a notice, if the GGUF has none |
| `lookup` | Continues a sequence of at least 8 tokens already seen in the prompt or the output. No extra weights |
| `mtp+lookup` | Lookup when the context has a match, MTP otherwise |
| `none` | Plain decoding |

With `--draft-adaptive on` (the default) Palito times each verify width against plain decoding and narrows or stops drafting while it does not pay; an MTP step drafts up to 3 tokens. `--draft-adaptive off --draft-tokens N` fixes the width, which is useful for benchmarks. The older `PALITO_MTP=1|0` and `PALITO_MTP_ADAPTIVE=0` variables still work when the flags are absent.

### MoE expert offload under a VRAM cap (`qwen4exp`)

When the weights, work buffers and the KV cache of every `--parallel` slot do not fit in the budget (`--gpu-memory-limit`, or free VRAM), the `qwen4exp` path moves the routed experts to pinned host RAM and keeps a VRAM expert cache:

- The cache is seeded from a static router profile and rebalanced asynchronously from measured routing, with hysteresis and a per-window swap cap so it does not thrash when the prompt changes.
- While text is generated, the GPU manages that cache itself (with `--cuda-matmul int8-fast`, and experts in RAM rather than on SSD). An expert it reads over PCIe stays in VRAM if it has been picked more often, counting recent picks most, than the least used expert of the layer. The host takes the cache back while a prompt is read.
- A miss is read over PCIe directly by the GPU kernel. When few of the experts are cached (less than 45%, or 70% without the GPU-managed cache) and every offloaded layer has an AVX2 kernel, a CPU "doorbell" on threads pinned to physical cores computes missing experts on the host: half of them beside the GPU-managed cache, otherwise all of them.
- Only slot 0 is allocated at start; other slots take VRAM from the expert cache when a request needs them, so peak VRAM stays under the cap at any concurrency.
- With part of the experts in host RAM, the server decodes one request at a time by default (`palito: capping active decode slots to 1` in the log) to keep the cache from thrashing between prompts; the other requests wait in the queue and start in turn. Set `PALITO_MAX_ACTIVE_DECODE=N` to allow N, or `0` for no cap.
- When the experts do not fit in `--ram-limit` either, pinned RAM becomes a cache and the rest is read from the GGUF file on SSD with direct I/O. The weights are the same as in the all-in-RAM run; greedy text can still differ slightly in formats whose missing experts the CPU computes, because which experts are in VRAM changes the order of the sums. The limit must hold at least two layers of experts; a smaller one is refused with the minimum. Loading prints the split (`palito: experts: … in VRAM, … in RAM, … on SSD`). Speeds are in [benchmarks/moe-ssd](../benchmarks/moe-ssd/README.md).
- A long prompt is evaluated in chunks, and each chunk reads the experts it needs once. A chunk holds up to 2,048 tokens, or 1,024 when some experts are on the SSD. It is smaller (down to 32) when its buffers would take more than 1/10 of the VRAM left for experts, which happens at about 4 GiB for `UD-IQ1_S`. Only the experts see the whole chunk at once: attention takes it 256 tokens at a time, which keeps the buffers small. With `serve --parallel` above 1, a prompt advances at most 512 tokens per turn, so its chunks stay at 512. The chunk size also decides which kernel computes the large Q8_0 matrices outside the experts, and the two add in different orders, so greedy text can differ slightly between chunk sizes.
- With `--cuda-matmul int8-fast` (what `run`, `chat` and `serve` try first) on an Ampere or newer GPU, the large `Q4_K`, `Q5_K` and `Q8_0` matrices outside the experts are multiplied on int8 tensor cores while the prompt is read. Activations are rounded to about 15 bits, so results differ from the f32 kernels by about 0.002% per matrix and the generated text can change.
- Generation uses int8 tensor cores too, in kernels made for 1 to 4 tokens: one token and the three drafts checked with it cost the same. Activations are again rounded to about 15 bits, and each token gets the same bits however many run beside it.
- The rows of the n-gram table that a drafted token needs are read from the model file while the next token is still being drafted.
- The same switch covers the experts, for parts of a prompt with at least 128 tokens and every expert format of `UD-IQ1_S`, `AD-IQ3_S` and `Q8_0`. Only experts in VRAM take the int8 kernels. While the GPU computes the rest of a layer, up to 384 MiB of the next layer's experts are copied from RAM to VRAM, for chunks of at least 512 tokens; the ones that do not fit keep the f32 kernels, which read each weight over PCIe once. The copies take no extra VRAM: they borrow the cache slots of layers that are not running, which get their own experts back before they run. With experts on the SSD nothing is copied ahead. Which experts are in VRAM depends on earlier requests, so with offloaded experts the same prompt can give slightly different text. With every expert in VRAM, a chunk holds up to 512 tokens when its buffers fit, else 128.
- It also moves attention to FP16 tensor cores for parts of a prompt with at least 32 tokens, when the KV cache is `F16`: 8 tokens and 8 heads share each key and value read, and with sparse attention the keys that any of the 8 tokens selected. Results differ from the per-token kernels by rounding. A KV cache in `Q8_0` or `Q4_0` keeps the per-token kernels.
- KV cache precision steps down from `F16` to `Q8_0` and `Q4_0` under `--kv-cache auto` when needed to fit.

Tuning and diagnostic variables (defaults are what the benchmarks use):

| Variable | Effect |
|---|---|
| `PALITO_MAX_ACTIVE_DECODE` | `auto` (default: 1 under partial offload, else unlimited), `N`, or `0` (no cap) |
| `PALITO_BELL` | `1` forces the CPU doorbell on, `0` off; unset chooses automatically |
| `PALITO_BELL_THREADS` | Doorbell thread count (1-32) |
| `PALITO_BELL_PIN` | `0` stops pinning doorbell threads to physical cores |
| `PALITO_EXPERT_OFFLOAD` | `1` offloads experts even when they would fit |
| `PALITO_EXPERT_STATS` | `1` prints expert cache hit statistics, plus the RAM hit rate and MB read from SSD per token when the SSD tier is on |
| `PALITO_Q4E_INT8_PREFILL` | `0` keeps the prompt matrices, experts and attention of Qwen4 on the f32 kernels (kill switch; the output can differ slightly) |
| `PALITO_Q4E_FEW` | `0` generates text with the f32 kernels and the host-managed expert cache (kill switch; slower, and the output can differ slightly) |
| `PALITO_Q4E_UD_GROUPED`, `PALITO_Q4E_QK_PREFILL` | `0` turns off the grouped `UD-IQ1_S` MoE prefill or the `Q4_K`/`Q5_K` prefill matmuls (kill switches; output is bit-identical either way) |

### Several models from one manifest (`palito serve --config`)

`palito serve --config palito.toml` loads a set of models (`llm`, `vlm`, `stt`, `tts`, `embed`) declared in a TOML manifest and routes requests to them by role. Each model has a `source` (`registry:<name>`, `hf:<org>/<repo>[:<file>]`, or a local path; `registry:` and `hf:` sources are downloaded on first use; `gcs://`, `az://` and `http(s)://` sources are not supported yet and fail manifest validation with an error) and a `residency` (`pinned_gpu`, `evictable_gpu` or `cpu_only`). Profiles select different role assignments by available VRAM, and `--profile` overrides the choice:

```toml
manifest_version = 1

[runtime]
backend = "auto"

[models.vlm_4b]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"

[models.stt]
kind = "stt"
source = "registry:whisper-small"
residency = "cpu_only"
cpu_fallback = true

[models.tts]
kind = "tts"
source = "registry:outetts-0.3-500m"
vocoder = "registry:wavtokenizer-large-75"
residency = "cpu_only"
cpu_fallback = true

[roles]
planner = "vlm_4b"
stt = "stt"
tts = "tts"
```

`palito check --manifest palito.toml [--profile NAME]` prints the VRAM estimate per model and exits with an error if the selected profile does not fit; without `--manifest` it reads `./palito.toml` or the built-in default (profiles `compact_8gb`, a single `qwen3-vl-4b` for planner and grounder, and `dual_24gb`, a `qwen3-8b` planner with a `qwen3-vl-4b` grounder). It never loads model weights; `--dry-run` is accepted for compatibility and changes nothing.

In this mode the server exposes `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`, `GET /v1/models` (models and `role:<name>` entries), `GET /health`, and two audio endpoints:

- `POST /v1/audio/transcriptions`: OpenAI-style `multipart/form-data` with a `file` field (WAV or 16-bit PCM), or JSON with base64 `audio`. `response_format` is `json` (default), `text` or `verbose_json`.
- `POST /v1/audio/speech`: JSON `{"input": "...", "voice": ..., "speed": ...}`, answered as `wav` (default), `pcm` or `pcm_f32`.

The `model` field takes a model id or `role:<name>`; it may be omitted when only one model or a `default` role exists. An `x-palito-priority: realtime|interactive|standard|background` header sets the request's scheduling lane. `/v1/responses`, `/v1/embeddings` and `/v1/messages/count_tokens` are only served in `--model` mode.

### C Library (`libpalito.so`)

See [`include/palito.h`](../include/palito.h) and [`examples/c/chat.c`](../examples/c/chat.c):

```c
palito_engine *engine = palito_open("model.gguf", NULL, &error);
palito_message messages[] = {{"user", "Hello!"}};
palito_result result;
palito_chat(engine, messages, 1, NULL, print_text, NULL, &result, &error);
palito_result_free(&result);
palito_close(engine);
```

```sh
cc examples/c/chat.c -Iinclude -Llib -lpalito -Wl,-rpath,"$PWD/lib" -o chat
./chat models/Qwen3-30B-A3B-Q4_K_M.gguf "Hello!"
```

---

## 4. Troubleshooting

- **First run is slow to start:** Palito compiles its GPU kernels once and caches them in `~/.cache/palito/kernels`.
- **`context N tokens: M do not fit in device memory`:** Pass a smaller `--context N` or close other GPU apps.
- **`libcuda.so.1` or `libnvrtc.so.13` not found:** Update to an NVIDIA driver supporting CUDA 13; on source builds, set `LD_LIBRARY_PATH` to your CUDA 13 `lib64` directory.
- **Shared GPU:** Use `--gpu-memory-limit 20GiB` (or `--gpu-memory-limit-bytes`) to cap Palito's VRAM usage.
- **`error: port 8080 is already in use`:** Another server holds the port; pick another with `--port`.
