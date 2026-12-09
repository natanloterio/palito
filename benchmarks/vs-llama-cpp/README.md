# Palito 0.18.0 vs llama.cpp (RTX 5090)

Reproducible end-to-end HTTP streaming benchmarks comparing `palito serve` (`0.18.0`, default `int8-fast` profile, no speculative decoding on MoE/GGUF) against `llama-server` (`1.0.0-dev`, build 12434, commit `6b01a4767`, `-ngl 99 -np 1 --jinja --reasoning-format none -fa on`).

## Methodology

- **Identical measurement boundary:** both servers are queried through the same OpenAI streaming `/v1/chat/completions` client in [scripts/bench_long_context.py](../../scripts/bench_long_context.py) (`--palito-mode serve`), with greedy decoding (`temperature: 0`), fixed reply budget (`256` tokens), and prompt caching disabled (`--no-prefix-cache` / `cache_prompt: false`).
- **Metrics:** client-side wall-clock **TTFT** (request send to first non-empty content/reasoning SSE chunk) and **decode tok/s** (`(completion_tokens - 1) / (t_done - t_first_token)`).
- **Samples:** 1 discarded warm-up + 3 measured runs per prompt size; tables report medians. All raw samples and environment metadata are committed alongside this file.
- **Hardware:** NVIDIA GeForce RTX 5090 (32 GB VRAM, driver `615.71.09`, CUDA 13).

## Qwen3-30B-A3B MoE (`.palito` 11.1 GiB & `Q4_K_M` 18.6 GiB, context 40,960)

Raw samples: [qwen3-30b-a3b.json](./qwen3-30b-a3b.json) and [qwen3-30b-a3b-palito.json](./qwen3-30b-a3b-palito.json)

| Prompt tokens | Palito 0.18.0 `.palito` TTFT | Palito 0.18.0 `Q4_K_M` TTFT | llama.cpp `fa-on` TTFT | Palito 0.18.0 `.palito` decode | Palito 0.18.0 `Q4_K_M` decode | llama.cpp `fa-on` decode | llama.cpp `fa-on-q8kv` decode |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 507 | **25 ms** (-32%) | 45 ms | 37 ms | **428.0** (+23.3%) | **382.3** (+10.2%) | 347.0 | 321.5 |
| 2,907 | **123 ms** (-41%) | **164 ms** (-22%) | 209 ms | **349.4** (+12.7%) | **318.4** (+2.7%) | 309.9 | 281.8 |
| 10,003 | **537 ms** (-35%) | **666 ms** (-19%) | 826 ms | **292.2** (+4.4%) | 271.1 | 279.8 | 235.2 |
| 40,001 | **4,232 ms** (-22%) | **4,542 ms** (-16%) | 5,419 ms | **189.9** (+2.7% / +48.6% vs q8kv) | 181.0 (+41.6% vs q8kv) | 184.9 | 127.8 |

Host RSS: **401–402 MiB** on Palito 0.18.0 vs **18,138 MiB** on `llama-server` (**-97.8%**).

## OLMoE-1B-7B Q4_K_M (4.2 GB MoE, context 4,096)

Raw samples: [olmoe-1b-7b.json](./olmoe-1b-7b.json)

| Prompt tokens | Palito 0.18.0 TTFT ms | llama.cpp `fa-on` TTFT ms | Palito 0.18.0 decode tok/s | llama.cpp `fa-on` decode tok/s |
|---:|---:|---:|---:|---:|
| 512 | 15 | **14** | **981.3** (+6.4%) | 922.1 |
| 2,912 | **59** (-19%) | 73 | **828.6** (+6.4%) | 778.8 |

## Phi-3-mini-128k Q4_K_M (2.4 GB dense, context 4,096)

Raw samples: [phi3-mini-128k.json](./phi3-mini-128k.json)

| Prompt tokens | Palito 0.18.0 TTFT ms | llama.cpp `fa-on` TTFT ms | Palito 0.18.0 decode tok/s | llama.cpp `fa-on` decode tok/s |
|---:|---:|---:|---:|---:|
| 501 | 34 | **23** | 393.1 | **402.7** |
| 2,901 | 156 | **136** | 313.3 | **318.5** |

## Reproduce

```sh
python3 scripts/bench_long_context.py \
  --palito ~/.local/bin/palito \
  --model models/benchmark-qwen3/gguf/Qwen3-30B-A3B-Q4_K_M.gguf \
  --sizes 500 2900 10000 40000 \
  --context 40960 --tokens 256 --runs 3 \
  --llama-configs fa-on fa-on-q8kv \
  --palito-mode serve
```
