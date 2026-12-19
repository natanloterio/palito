# Qwen4-35B-A3B: reproduzir o benchmark "Atomic Engine r5 vs llama.cpp (+MTP)" no palito

Data: 2026-12-18
Origem: post de @edurdias (9 dez 2026) comparando Atomic Engine r5 e llama.cpp 8b8662c (+MTP)
em Qwen4-35B-A3B com 8 / 12 / 16 GiB de VRAM, C1 (4 prompts, thinking on), escala C1→C8 e
GSM8K 250 + 30 tool calls.

## Alvo

Rodar o mesmo protocolo no palito, na RTX 5090 (32 GiB) com `--memory-limit` de 8 / 12 / 16 GiB,
com os mesmos arquivos GGUF do post:

| Arquivo | Repo HF | Tamanho | Quants dos experts |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-IQ1_S-0000{1,2}-of-00002.gguf` | `unsloth/Qwen4-35B-A3B-GGUF` | 9,08 + 10,73 GiB | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, Q4_K |
| `Qwen4-35B-A3B-AD-IQ3_S-0000{1,2}-of-00002.gguf` | `AtomicChat/Qwen4-35B-A3B-GGUF` | 18,0 + 10,73 GiB | IQ3_S, IQ4_XS, Q4_K |

O shard `00002` de cada repo contém só `per_layer_token_embd.weight` (IQ4_NL, PLE de 160M linhas),
que o palito já lê sob demanda via `pread`. Os arquivos trazem 41 blocos com
`nextn_predict_layers = 1`: a camada MTP vem embutida (`blk.40.nextn.*`).

## O que falta (verificado no código em 2026-12-18)

1. **GGUF multi-shard** (`split.count = 2`): `src/gguf.rs` abre um arquivo só.
2. **5 tipos de quant**: IQ2_XXS (16), IQ2_XS (17), IQ1_S (19), IQ3_S (21), IQ1_M (29).
   `gguf::layout` (`src/gguf.rs:378`) recusa todos.
3. **Kernels CUDA** para esses tipos em `matrix_row<kind>` / prefill (`src/cuda/kernels.cu`) e no
   caminho MoE do wave4 (`src/cuda/wave4.cu`, `wave4_device/qwen4exp.rs`).
4. **Offload de experts** no qwen4exp: hoje o open falha se pesos + KV > budget
   (`wave4_device/qwen4exp.rs:460-495`). `split_memory.rs::SplitMoeLayerRuntime` existe mas só
   para NVFP4/PLT2 e não está ligado a nada.
5. **MTP**: o qwen4exp descarta a camada nextn. O EB-MTP existe só no runtime PLT2.
6. **Harness** do protocolo + baseline llama.cpp com CUDA e MTP (o `llama-server` do brew é
   Vulkan e não tem `draft-mtp`).

## Workstreams

### W1 — GGUF multi-shard + 5 quants IQ (CPU)
Arquivos: `src/gguf.rs` (+ novo `src/gguf/iq_tables.rs` com as grids).
- Abrir `*-00001-of-0000N.gguf`, ler `split.count`, juntar os tensores de todos os shards; cada
  `Storage::DeferredPacked` guarda o handle do shard de origem.
- `layout`: IQ2_XXS (256, 66), IQ2_XS (256, 74), IQ1_S (256, 50), IQ3_S (256, 110), IQ1_M (256, 56).
- Dequant CPU portado de `ggml-common.h` / `ggml-quants.c` (MIT, manter atribuição):
  grids `iq2xxs_grid`, `iq2xs_grid`, `iq3s_grid`, `iq1s_grid`, `ksigns_iq2xs`, `kmask_iq2xs`.
- `finite_packed` para os novos tipos.
- Testes: blocos aleatórios dequantizados vs `gguf-py 0.17.1` (`gguf.quants.dequantize`),
  erro máximo 0; teste de abertura multi-shard com fixture pequena gerada pelo gguf-py.

### W2 — Kernels CUDA para os 5 quants
Arquivos: `src/cuda/kernels.cu`, `src/cuda/wave4.cu`, `src/cuda.rs` (matvec_grid).
- Tabelas em `__constant__` / `__device__` memory; `block_dot` por tipo com load de 32 bits.
- `matrix_row<16|17|19|21|29>`, `SCALAR_ROW`, `prefill_matmul{,_8}` e o MoE grouped do wave4.
- Testes: matvec GPU vs CPU dequant × x em f64 para cada tipo (tolerância relativa 1e-4).
- Depende de W1 (dequant CPU = oráculo).

### W3 — Offload de experts frios para RAM (qwen4exp)
Arquivos: `src/cuda/wave4_device/qwen4exp.rs`, novo `src/cuda/wave4_device/expert_cache.rs`.
- Quando pesos > budget: trunk, atenção, shared experts, router e KV ficam na GPU; tensores
  `*_exps` vão para memória host pinned + device-mapped (`cuMemHostAlloc DEVICEMAP`).
- Cache de experts quentes na VRAM com o espaço que sobrar: slots por camada, promoção por
  frequência de roteamento (contador EMA por expert), cópia assíncrona num stream separado.
- Kernel MoE recebe tabela `expert -> ponteiro` (VRAM ou host mapeado); experts frios são lidos
  por zero-copy via PCIe na primeira versão. CPU-compute dos frios fica como opção posterior se o
  zero-copy não bastar.
- Saída idêntica ao caminho all-GPU (greedy, token a token) em 8 GiB.
- Depende de W2 para os quants IQ; o mecanismo pode ser feito e testado antes com Q4_K_M.

### W4 — MTP (nextn) como draft no qwen4exp
Arquivos: `src/reference/wave4/qwen4exp.rs`, `src/cuda/wave4_device/qwen4exp.rs`.
- Carregar `blk.40` + `nextn.{eh_proj,enorm,hnorm,hc_head_*}`; forward MTP de 1 camada sobre o
  hidden final + embedding do token.
- Draft de até 2 tokens (igual ao `--spec-draft-n-max 2` do post), verificação em lote pelo
  caminho de prefill (n = 2–3) e aceitação greedy sem perda.
- Rollback: snapshot do estado recorrente GDN (DeltaNet) e da conv antes da verificação; o KV de
  atenção é truncado por posição.
- Funciona com slots (C>1) e com o offload do W3.
- Teste: saída greedy com MTP idêntica à sem MTP em 4 prompts × 512 tokens; taxa de aceitação.
- Toca os mesmos arquivos do W3: fazer depois do W3.

### W5 — Harness do benchmark + baseline llama.cpp
Arquivos: `benchmarks/qwen4-atomic/` (scripts e README), nada em `src/`.
- Build do llama.cpp com CUDA no commit do post (`8b8662c`) fora do repo palito.
- C1: 4 prompts diversos, thinking on, 512 tokens, tok/s de decode.
- Concorrência C1, C2, C4, C8 com 16 GiB, tok/s agregado.
- GSM8K 250 + 30 tool calls (acurácia).
- Matriz: {UD-IQ1_S, AD-IQ3_S} × {8, 12, 16 GiB} × {palito, palito+MTP, llama.cpp, llama.cpp+MTP}.
- Gráfico no mesmo formato do post + JSON bruto em `results/`.

## Ordem e paralelismo

```
W1 ──► W2 ──┐
            ├──► W3 ──► W4 ──► rodada final (W5)
W5 (harness, baseline llama.cpp) ─┘
```
W1→W2 e W5 rodam em paralelo. W3 pode começar o mecanismo com Q4_K_M em paralelo a W2.

## Pré-requisitos do usuário

- Download dos modelos: UD-IQ1_S ≈ 21,3 GB, AD-IQ3_S ≈ 30,8 GB (≈ 52 GB no total).
  Espaço livre hoje: 47 GB em `/media/loterio/workspace`, 40 GB em `/`. Não cabem os dois no mesmo disco.
- Gate pré-PR: benchmark com modelo real antes de abrir PR (regra do projeto).

## Status (2026-12-18)

| Workstream | State | Where |
|---|---|---|
| W1 IQ dequant (CPU) + split GGUF | done, golden vectors from gguf-py | `src/gguf/iq.rs`, `src/gguf/shards.rs` |
| W2 IQ CUDA kernels | done: element path + warp super-block path (`iq_row_part`) | `kernels.cu`, `wave4.cu`, `src/cuda/iq_tests.rs` |
| W3 expert offload | done: mapped host memory + VRAM slot cache, rebalanced every 32 tokens | `wave4_device/expert_cache.rs` |
| W4 MTP | done: `PALITO_MTP=1`, 2 draft tokens, greedy output bit-identical to plain decode | `wave4_device/qwen4exp.rs` (`mtp_*`) |
| W5 harness + llama.cpp baseline | separate session / branch `claude/qwen4-atomic-bench-harness-b75a57` | `benchmarks/qwen4-atomic/` |

Measured on RTX 5090, UD-IQ1_S, f32-tiled, 256-token code prompt:

- plain decode ~150 tok/s; MTP ~155-159 tok/s (acceptance 86 %, 3.7 tokens per verify).
- The verify of 3 rows still costs ~2.5 decode steps: decode is bound by small-matvec
  latency (MoE expert matvec 1.6 MB in ~10 us), not by bandwidth (~1.5 GB/token).
- Offload (8 GiB cap): 137 tok/s, 8857/10240 experts cached; output identical.
- AD-IQ3_S loads and generates correctly; with experts offloaded MTP loses
  (more distinct experts per verify read from host memory).

Follow-ups: CUDA graphs / kernel fusion for decode; IQ table lookups from shared
memory; MTP auto-disable when experts are offloaded; cross-slot batched decode for C8.

## Next targets after the full matrix (2026-12-18)

Same-GPU result: palito matches Atomic without MTP on UD-IQ1_S (166-192 vs 163-180 tok/s);
Atomic's MTP adds +55-70 % while palito's costs 20-25 %. On AD-IQ3_S palito trails even
without MTP (56-132 vs 150-218 tok/s).

| Task | Goal | Done when |
|---|---|---|
| T1 MTP that never loses | verify of 3 tokens costs ~1 decode step; MTP backs off when it loses | palito+MTP >= palito on every C1 cell, greedy output unchanged |
| T1a | MoE experts of all verify tokens in one launch per matrix (`batched = k_used` groups) | hash unchanged, verify time down |
| T1b | adaptive MTP: compare measured ms/token with and without drafting, keep the faster | no cell where MTP is slower |
| T1c | CUDA graphs / fused hyper-connection kernels for decode and verify | decode closer to bandwidth |
| T2 CPU experts | experts outside VRAM computed on CPU threads instead of read over PCIe; async swaps | AD-IQ3_S 8/12 GiB closer to Atomic |
| T3 IQ3_S/IQ4_XS kernels | profile and optimize the AD-IQ3_S matvec path | AD-IQ3_S 16 GiB closer to 218 tok/s |

## T1 result (2026-12-18)

Harness C1 (4 prompts, thinking on, 512 tokens, median of 3), RTX 5090. `results/qwen4-atomic/t1/` (plain) and `t1c/` (MTP).

| Model | Cap | palito | palito +MTP before T1 | palito +MTP after T1 |
|---|---|---|---|---|
| UD-IQ1_S | 8 GiB | 166 | 121 | 166 (MTP off: experts offloaded) |
| UD-IQ1_S | 12 GiB | 194 | 151 | 196 (math 222) |
| UD-IQ1_S | 16 GiB | 193 | 150 | 196 (math 222) |
| AD-IQ3_S | 8 GiB | 64 | 43 | 63 (MTP off) |
| AD-IQ3_S | 12 GiB | 103 | 75 | 102 (MTP off) |
| AD-IQ3_S | 16 GiB | 130 | 102 | 129 (MTP off) |

What changed: grouped MoE in verify, per-row decode attention in verify, Q4_K multi-column matvec,
adaptive drafting (`mtp_policy.rs`: probe both modes, watch drafting while it runs, stop after 2 losing
windows), and MTP is not loaded when the experts do not all fit in VRAM (`PALITO_MTP_OFFLOAD=1` keeps it).
Left: drafting still costs ~3% on code/prose when on; drafting wins big only on "math".

## T2/T3 result (2026-12-19)

Harness C1 tok/s (`results/qwen4-atomic/t3/`), palito / palito +MTP, before -> after:

| Model | Cap | palito | palito +MTP |
|---|---|---|---|
| UD-IQ1_S | 8 GiB | 166 -> 192 | 166 -> 191 |
| UD-IQ1_S | 12 GiB | 194 -> 206 | 196 -> 208 |
| UD-IQ1_S | 16 GiB | 193 -> 205 | 196 -> 208 |
| AD-IQ3_S | 8 GiB | 64 -> 78 | 63 -> 78 |
| AD-IQ3_S | 12 GiB | 103 -> 138 | 102 -> 138 |
| AD-IQ3_S | 16 GiB | 130 -> 179 | 129 -> 180 |

GSM8K and tool calls unchanged (UD-IQ1_S 241/250, AD-IQ3_S 242/250, 30/30).

- IQ4_XS had no fast path in `w4_matvec_fast` (scalar fallback, 95 GB/s); `iq4_xs_row_part` does 538-674 GB/s.
- I-quants in VRAM: one warp per row (IQ3_S 446 -> 543 GB/s). Offloaded IQ3_S/IQ4_XS keep more warps
  (PCIe-bound), see `offload_warps_per_row`.
- Wave4 Q8_0 with four blocks in flight per lane: 914 -> 1245 GB/s (AD-IQ3_S reads ~2 GB of dense Q8_0 per token).
- Expert cache: decay 0.95, rebalance every 16 tokens (hits 83% -> 86% at 8 GiB).
- Router top-k arrays kept in registers (7.3 -> 5.6 us).
- CPU compute of offloaded experts not done: GPU already reads host memory at ~17 GB/s vs 55 GB/s CPU DRAM,
  no fast CPU i-quant kernels exist, and it needs 40 host syncs per token.
- Left: ~2 ms/token in small kernels (hc norms, router, GDN) -> fusion / CUDA graphs.

## T3 round 2 (2026-12-19)

Harness C1 tok/s (`results/qwen4-atomic/t3b/`), palito, round 1 -> round 2:
UD-IQ1_S 192 -> 207 (8 GiB), 206 -> 221 (12 GiB), 205 -> 221 (16 GiB);
AD-IQ3_S 78 -> 82 (8 GiB), 138 -> 146 (12 GiB), 179 -> 195 (16 GiB). palito +MTP follows, except
UD-IQ1_S 12 GiB (209, drafting probes).

- `w4_packed_qkv_rows` / `w4_packed_gate_up_rows`: wave4 copies of the packed kernels with the fast Q8_0 path (QKV 20 -> 15 us).
- `w4_hc_grouped_rms_norm`: one pass from registers, warp-shuffle sum (4.3 -> 1.9 us, 84 per token).
- Router top-k: 64-bit keys, only the winning lane rescans (GPU test vs CPU, also covers nemotron_h/inkling2 gating).
- `w4_gdn_update_regs`: GDN state read and written once, coalesced, in registers (test vs the old kernel).
- Left: `w4_matvec_fast` ~3 ms/token; ~1 us hyper-connection kernels need fusion.

## Drafter selection flags (2026-12-19)

`--draft auto|none|mtp|lookup|mtp+lookup`, `--draft-tokens N`, `--draft-adaptive on|off`
(generate, chat, serve; `PALITO_DRAFT`, and `PALITO_MTP` / `PALITO_MTP_ADAPTIVE` still
honored). Verification is shared; drafters are sources (`lookup.rs`, MTP block). The
policy (`draft_policy.rs`) measures arms against plain decoding. `auto` = mtp+lookup
(lookup alone without an MTP block). Verify buffers now count in the VRAM budget.

CLI, UD-IQ1_S full GPU, 512 tokens, same output hash in every mode:
prose 208 (none) / 220 (mtp) / 219 (mtp+lookup); rewrite-this-code 220 / 267 / 296
(lookup accepted 238/252).

Harness C1 (`results/qwen4-atomic/draft/`, thinking on, no repeated context), auto vs plain:
UD-IQ1_S 205/207, 216/221, 217/221; AD-IQ3_S 80/82, 145/146, 189/195. Lookup has
nothing to copy in these prompts and costs 1-3% in probes and misses there.
