# Palito 0.31.0 against the other engines

Measured on 2026-12-31 on one machine: RTX 5090 (32 GB), i9-14900K, 62 GB of RAM. Palito is the released
0.31.0 Linux bundle. One engine ran at a time.

**In short:** Palito generates text faster than Ollama, ExLlamaV3, vLLM and SGLang, and is about level with llama.cpp on
models that fit in VRAM. On `Qwen4-35B-A3B` tandem.cpp decodes faster in every case, and Palito takes
the longest of all engines to start answering a long document.

| Engine | Version |
|---|---|
| tandem.cpp | 0.8.0 (`2fa26b70`) |
| Atomic Engine | r9 |
| llama.cpp | `0d80acad` |
| Ollama | 0.30.7 |
| ExLlamaV3 | 1.7.2 |
| vLLM | 0.26.0 |
| SGLang | 1.0.0 |
| KTransformers | 0.7.2 |

## Qwen4-35B-A3B under a VRAM cap

One request at a time, an 8,192-token context, thinking on, 512 generated tokens, two rounds. Every
engine drafts with the model's own MTP block. No engine went over its cap.

**Decode, tok/s** (mean of four short prompts):

| Model | Cap | Palito | tandem.cpp | Atomic r9 | llama.cpp |
|---|---:|---:|---:|---:|---:|
| `UD-IQ1_S` | 8 GiB | 266 | **293** | 247 | 207 |
| `UD-IQ1_S` | 12 GiB | 294 | **386** | 234 | 308 |
| `UD-IQ1_S` | 16 GiB | 293 | **361** | 275 | 308 |
| `AD-IQ3_S` | 8 GiB | 147 | **157** | 150 | 136 |
| `AD-IQ3_S` | 12 GiB | 241 | **293** | 199 | 193 |
| `AD-IQ3_S` | 16 GiB | 274 | **352** | 236 | 204 |
| `Q8_0` | 16 GiB | 150 | **161** | not supported here | 107 |

**First token of a 4,235-token document, seconds:**

| Model | Cap | Palito | tandem.cpp | Atomic r9 | llama.cpp |
|---|---:|---:|---:|---:|---:|
| `UD-IQ1_S` | 8 GiB | 4.4 | 0.9 | 2.4 | **0.8** |
| `UD-IQ1_S` | 12 GiB | 4.4 | 0.9 | **0.7** | 0.7 |
| `UD-IQ1_S` | 16 GiB | 4.5 | 0.6 | **0.5** | 0.8 |
| `AD-IQ3_S` | 8 GiB | 5.8 | **0.7** | 0.9 | 1.1 |
| `AD-IQ3_S` | 12 GiB | 4.4 | **0.7** | 0.8 | 0.8 |
| `AD-IQ3_S` | 16 GiB | 3.4 | **0.6** | 0.7 | 0.7 |
| `Q8_0` | 16 GiB | 6.8 | **1.2** | not supported here | 1.3 |

- `UD-IQ1_S` fits in VRAM at 12 and 16 GiB, and Palito still needs 4.4 s there. Expert offload is
  therefore not the main cause of the slow first token.
- The same prompt can vary by about 15% between the two rounds, so treat small gaps as ties.
- These numbers do not compare directly with the older ones in `docs/performance.md`, which used a
  32,768-token context, eight slots and an older llama.cpp.
- Atomic has no `Q8_0` row because this install has no tokenizer pack for that file.
- tandem.cpp and llama.cpp were told to stay 512 MiB under the cap, and Palito's limit is set 640 MiB
  under it. Atomic uses all the free VRAM.

## The same GGUF files, all in VRAM

Decode tok/s with a 4,096-token prompt, no drafting, median of three runs. First token in brackets.

| Model | Palito | llama.cpp | Ollama |
|---|---:|---:|---:|
| Qwen3-30B-A3B `Q4_K_M` | **328** (274 ms) | 307 (285 ms) | 263 (560 ms) |
| Qwen3-8B `Q6_K` | 197 (338 ms) | **200** (359 ms) | 171 (660 ms) |
| Gemma 4 E2B | **454** (59 ms) | 401 (83 ms) | 290 (486 ms) |
| Qwen3.5-4B | 357 (197 ms) | **379** (222 ms) | 256 (557 ms) |

llama.cpp is a newer build than in the [Big 5 report](../big5/README.md), and it is faster now: it
passed Palito on Qwen3-8B and Qwen3.5-4B.

## Llama 3.1 8B at about 3 bits per weight

| Engine | Decode tok/s | WikiText-2 perplexity (lower is better) |
|---|---:|---:|
| llama.cpp `IQ3_XXS` | **378** | 9.09 |
| Palito `PLT1` | 369 | **8.25** |
| ExLlamaV3 3.0 bpw | 221 | 9.86 |

## Qwen3-8B in 8 bits with several clients

Total tok/s, 128 tokens per request, prefix cache off, median of three runs.

| Clients | Palito `FP8` | SGLang `FP8` | vLLM `FP8` | Palito `Q8_0` | llama.cpp `Q8_0` |
|---:|---:|---:|---:|---:|---:|
| 1 | **153** | 135 | 129 | 132 | 147 |
| 2 | **272** | 241 | 226 | 220 | 235 |
| 4 | **449** | 414 | 385 | 361 | 351 |
| 8 | **660** | 621 | 576 | 511 | 348 |
| 16 | **851** | 830 | 764 | 639 | 562 |

SGLang answers sooner: at 16 clients the median first token takes 745 ms, against 799 ms for vLLM and
894 ms for Palito `FP8`. The prefix-cache case was not repeated for 0.31.0.

## KTransformers

KTransformers keeps the experts on the CPU, and Palito only does that for `Qwen4-35B-A3B`, so the two
have no test in common here. With every expert of Qwen3-30B-A3B `Q4_K_M` on eight CPU threads,
KTransformers decodes at 20.6 tok/s and llama.cpp at 33.5; the first token of a document takes 16.5 s
and 8.8 s. KTransformers used 5.3 GiB of VRAM and llama.cpp 2.4 GiB, because it keeps the rest of the
model in 16 bits.

## Not measured

mistral.rs and TensorRT-LLM are not installed on this machine, MLX needs a Mac, and TabbyAPI is a
server for ExLlamaV3 rather than an engine of its own.

## Running it again

- **Qwen4:** `benchmarks/qwen4-atomic/rivals.py`. Its docstring lists the paths it needs, and
  `QWEN4_Q8_0` adds the `Q8_0` file.
- **Same GGUF files and serving:** `benchmarks/big5/run_big5.py suite1` and `suite5 --only pc_off`.
  `BIG5_NATIVE=1` runs vLLM and SGLang from their Python installs instead of Docker.
- **3 bits:** `benchmarks/big5/run_quality_and_ruler.py suite2`.

ExLlamaV3, vLLM and SGLang compile CUDA code when they start. Here they needed g++ 13; vLLM and SGLang
also needed a newer `nvcc` than the system's 12.8 (13.3 worked).

Data, without the generated text: [`data/`](data/).
