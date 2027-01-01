# Palito 0.31.0 against the other engines

Measured on 2026-12-31 on one machine: RTX 5090 (32 GB), i9-14900K, 62 GB of RAM. Palito is the released
0.31.0 Linux bundle. One engine ran at a time.

**In short:** Palito generates text faster than Ollama, ExLlamaV3, vLLM and SGLang, and is about level with llama.cpp on
models that fit in VRAM. On `Qwen4-35B-A3B` tandem.cpp decodes faster in every case, and Palito takes
the longest of all engines to start answering a long document.

**In 0.32.0** Palito decodes `Qwen4-35B-A3B` faster than tandem.cpp in all seven cases, by 11 to 49%.
It starts answering the long document in 1.1 to 2.1 s instead of 3.4 to 6.8 s, which is still slower than
tandem.cpp. See [Qwen4 decode in 0.32.0](#qwen4-decode-in-0320-against-tandemcpp).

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

## Qwen4 on master, after 0.31.0

Measured on 2027-01-01 with Palito `277bd6e`, which has pull requests 184, 186 and 187. The setup, the other engines
and their versions are the same as above, and all of them were measured again. Palito ran inside a copy of the 0.31.0
bundle, and 0.31.0 itself was repeated right after it.

**First token of the 4,235-token document, seconds:**

| Model | Cap | Palito 0.31.0 | Palito master | tandem.cpp | Atomic r9 | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_S` | 8 GiB | 4.44 | 1.17 | 0.87 | 2.35 | **0.81** |
| `UD-IQ1_S` | 12 GiB | 4.46 | 1.10 | 0.88 | **0.68** | 0.73 |
| `UD-IQ1_S` | 16 GiB | 4.49 | 1.09 | 0.63 | **0.49** | 0.75 |
| `AD-IQ3_S` | 8 GiB | 5.78 | 1.53 | **0.68** | 0.91 | 1.12 |
| `AD-IQ3_S` | 12 GiB | 4.39 | 1.26 | **0.71** | 0.79 | 0.81 |
| `AD-IQ3_S` | 16 GiB | 3.37 | 1.18 | **0.65** | 0.66 | 0.71 |
| `Q8_0` | 16 GiB | 6.82 | 2.10 | **1.27** | not supported here | 1.29 |

Palito is now 1.4 to 2.3 times slower than the best engine here. In 0.31.0 it was 5 to 9 times slower.

**Decode, tok/s** (mean of four short prompts):

| Model | Cap | Palito 0.31.0 | Palito master | tandem.cpp | Atomic r9 | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_S` | 8 GiB | 263 | 257 | **291** | 244 | 205 |
| `UD-IQ1_S` | 12 GiB | 295 | 293 | **375** | 230 | 309 |
| `UD-IQ1_S` | 16 GiB | 295 | 292 | **355** | 280 | 309 |
| `AD-IQ3_S` | 8 GiB | 144 | 144 | **157** | 148 | 135 |
| `AD-IQ3_S` | 12 GiB | 235 | 235 | **288** | 175 | 193 |
| `AD-IQ3_S` | 16 GiB | 275 | 269 | **346** | 243 | 212 |
| `Q8_0` | 16 GiB | 130 | 146 | **168** | not supported here | 108 |

**Decode after the document, tok/s:**

| Model | Cap | Palito 0.31.0 | Palito master | tandem.cpp | Atomic r9 | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_S` | 8 GiB | 267 | 251 | **307** | 289 | 244 |
| `UD-IQ1_S` | 12 GiB | 294 | 288 | **382** | 305 | 356 |
| `UD-IQ1_S` | 16 GiB | 282 | 289 | **417** | 346 | 354 |
| `AD-IQ3_S` | 8 GiB | 125 | 122 | 155 | **162** | 139 |
| `AD-IQ3_S` | 12 GiB | 232 | 221 | **281** | 208 | 211 |
| `AD-IQ3_S` | 16 GiB | 280 | 276 | **361** | 291 | 238 |
| `Q8_0` | 16 GiB | 101 | 129 | **167** | not supported here | 115 |

- The `Q8_0` row of 0.31.0 is not a gain for master: one of its runs was unusually slow (74 tok/s). The first session,
  above, measured 150 tok/s for 0.31.0.
- Palito writes different text in the two versions, and decode speed with drafting depends on the text. Gaps of a few
  percent between them are within the noise.
- Atomic at 12 GiB with `AD-IQ3_S` was slower than in the first session (199 tok/s on short prompts, 232 after the
  document).

The other models did not change. Inside the same bundle, both versions decode Qwen3-30B-A3B, Qwen3.5-4B, Gemma 4 E2B and
Qwen3-8B `Q6_K` within 0.2% of each other, so the sections below were not repeated.

## Qwen4 decode in 0.32.0, against tandem.cpp

Measured on 2027-01-01 with the code that became 0.32.0, later than the section above, after the decode kernels for 1 to 4 tokens, the expert cache
managed by the GPU and the n-gram rows read ahead. Same setup, two rounds, both engines in one session. Only
tandem.cpp was measured again, because it was the engine ahead of Palito.

| Model | Cap | Palito, tok/s | tandem.cpp, tok/s | Gap | Palito after the document | tandem.cpp after the document | Palito first token | tandem.cpp first token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_S` | 8 GiB | **433** | 300 | +44% | **432** | 300 | 1.15 s | **0.93 s** |
| `UD-IQ1_S` | 12 GiB | **454** | 379 | +20% | **422** | 385 | 1.06 s | **0.83 s** |
| `UD-IQ1_S` | 16 GiB | **452** | 343 | +32% | **426** | 397 | 1.05 s | **0.77 s** |
| `AD-IQ3_S` | 8 GiB | **234** | 157 | +49% | **218** | 155 | 1.51 s | **0.71 s** |
| `AD-IQ3_S` | 12 GiB | **345** | 289 | +20% | **338** | 284 | 1.25 s | **0.72 s** |
| `AD-IQ3_S` | 16 GiB | **386** | 348 | +11% | **388** | 358 | 1.17 s | **0.64 s** |
| `Q8_0` | 16 GiB | **188** | 166 | +13% | **172** | 166 | 2.13 s | **1.17 s** |

- The first three numbers are means of four short prompts. "First token" is for the 4,235-token document.
- `Q8_0` is the closest case, because it waits most for experts in RAM. Four more rounds of it gave 185 tok/s for
  Palito. tandem.cpp dropped to 58-134 tok/s in some of those runs, for an unknown reason, and made about 170 in the
  others.
- Perplexity did not change measurably. Token by token on WikiText-2 (6,138 tokens), `Q8_0` gives 5.983, and the
  version before gives 5.960 to 5.988 depending on the VRAM limit and the prompt kernels. `AD-IQ3_S` gives 5.991
  against 5.975 to 5.991. `UD-IQ1_S` gives 5.935 against 5.932.
- With 28 GiB of VRAM, `Q8_0` decodes at 284 tok/s on the short prompts and 275 after the document. Its first token
  takes 0.14 s and 1.38 s. tandem.cpp was not run at this size.
- Data: [`qwen4-decode-after-0.31.0.jsonl`](data/qwen4-decode-after-0.31.0.jsonl).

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

To measure a new build of Palito, replace `bin/palito` in a copy of a release bundle and run the bundle's `palito`
script. A binary on its own compiles its kernels with the CUDA version installed on the system. With CUDA 12.8 instead
of the bundled 13.3, Qwen3-30B-A3B decoded 4% slower.

ExLlamaV3, vLLM and SGLang compile CUDA code when they start. Here they needed g++ 13; vLLM and SGLang
also needed a newer `nvcc` than the system's 12.8 (13.3 worked).

Data, without the generated text: [`data/`](data/).
