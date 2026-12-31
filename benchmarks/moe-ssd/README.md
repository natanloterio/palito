# MoE SSD Tier — Task 1 Routing Traces & Simulation (Go/No-Go Gate)

This directory contains the offline three-tier (VRAM → RAM → NVMe SSD) MoE expert cache simulator (`simulate.py`), its unit tests (`test_simulate.py`), and the compact simulation results (`results.json`) for Task 1 of the MoE SSD tier plan.

## Decision

- **Gate:** At least **10 tok/s** decode SSD-bandwidth ceiling with half of the experts in RAM (`6.2 GB/s` measured SSD bandwidth).
- **Result:** **GO** — passes by **> 14× to 135×** across all 5 workloads, both eviction policies, and every tier interpretation:
  - **VRAM 16 GiB (4,239 slots) × RAM 16 GiB (5,140 slots = 49.0% of experts), exclusive:** aggregate **1,356.78 tok/s** ceiling (LRU) / **1,358.57 tok/s** (decayed-freq), worst workload **974.77 tok/s** (`4.57 MB/tok` from SSD — almost purely compulsory first-touch cold misses).
  - **VRAM 16 GiB × RAM 16 GiB, non-inclusive (worst-case VRAM/RAM overlap):** aggregate **579.14 tok/s** (LRU, worst workload **500.27 tok/s**) vs **350.66 tok/s** (decayed-freq).
  - **Strictest 50% total resident bound (5,248 / 10,496 experts across VRAM+RAM combined):**
    - `VRAM 16 GiB (4,239) + RAM 3.14 GiB (1,009)`: **163.83 tok/s** (LRU, worst workload **144.04 tok/s**).
    - `VRAM 0 GiB + RAM 16.34 GiB (5,248)`: **170.05 tok/s** (LRU, worst workload **145.80 tok/s**).
- **Important — What the Ceiling Measures:** The tok/s ceiling (`6.2 GB/s / SSD bytes per decode token`) counts **SSD bandwidth only** — it does **not** include GPU/CPU compute time, PCIe transfer time, or NVMe random-read latency, so it is an upper bound rather than an expected decode speed. Even when the SSD ceiling exceeds 1,000 tok/s, real decode speed is still bounded by GPU/CPU compute (today's all-in-RAM speed is **78.25 tok/s** mean) and by any unhidden NVMe read latency on cold misses.
- **Policy selected for Task 3 (`RamTier`):** **LRU**.
  - LRU outperforms decayed-frequency (`decay=0.95`, hysteresis `1.05 / 0.05` from `expert_cache.rs`) in every capacity-constrained regime: **-10.3%** SSD reads at exclusive `VRAM 16 GiB × RAM 8 GiB` (`434.99` vs `390.26 tok/s`), **-18.3% to -20.9%** across all 5 workloads at the strict 50%-total bound, and **-39.4% to -48.9%** in non-inclusive mode.
  - Because `expert_cache.rs` (VRAM) already filters the hottest ~40% of experts (~89.8% of reads), RAM sees the remaining ~10% tail where local phase/topic recency dominates over long-horizon EWMA frequency. On an SSD miss, the 3.34 MB block is already in host memory, so unconditionally admitting it into RAM (LRU) avoids repeated misses caused by hysteresis blocking. LRU is also O(1) with no decay sweeps or tuning knobs.

## Hardware, Model, and Baseline All-in-RAM Speed

- **Model:** `Qwen4-35B-A3B-Uncensored-Q8_0` (`Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf`, 2 shards)
  - 41 MoE layers (40 trunk + 1 MTP), 256 experts/layer, top-8 active/token → **10,496 total experts**.
  - Per-expert size (Q8_0 gate + up + down): **3,342,336 bytes** (3.1875 MiB). Total routed experts: **32.672 GiB**.
- **GPU & Runtime Flags:** NVIDIA GeForce RTX 5090, `--backend cuda --gpu-memory-limit 16GiB --context 8192 --cuda-matmul int8-fast`
  - Under `--gpu-memory-limit 16GiB --context 8192`, Palito caches **4,239 of 10,496 experts** (13.20 GiB) in VRAM, with 2.80 GiB used by non-expert weights, KV cache, and workspace.
  - Note: `--gpu-memory-limit 16GiB` is the CUDA VRAM cap flag in `palito bench` (whereas `--memory-limit` is the CPU policy flag); `--context 8192` is passed explicitly to avoid automatic context shrinking.
- **Measured SSD Speed:** `6.2 GB/s` (`6.2e9 B/s`). Ceiling formula: `6.2e9 / ssd_bytes_per_decode_token`.
- **Raw Traces (not committed to git):** Stored at `/tmp/claude-1000/s/917381125225/scratchpad/exec/tmp-moe-ssd-task1/traces/{code,portuguese_chat,long_document,tool_calls,mixed}.jsonl`.

### Workloads, Speculative Token Breakdown, and All-in-RAM Speed (1,000 Decode Tokens Each)

| Workload | Prompt tok | Decode tok | Non-spec tok | Spec accepted / proposed | Spec share | Batches (pre / dec / ver / mtp) | All-in-RAM speed (untraced) |
|---|---:|---:|---:|---:|---:|---|---:|
| `code` | 303 | 1,000 | 597 | 403 / 576 (70.0%) | 40.3% | 5 / 81 / 516 / 576 | **92.28 tok/s** |
| `portuguese_chat` | 351 | 1,000 | 558 | 442 / 556 (79.5%) | 44.2% | 6 / 53 / 505 / 556 | **92.96 tok/s** |
| `long_document` | 3,110 | 1,000 | 439 | 561 / 796 (70.5%) | 56.1% | 49 / 3 / 436 / 796 | **33.24 tok/s** |
| `tool_calls` | 575 | 1,000 | 586 | 414 / 546 (75.8%) | 41.4% | 9 / 101 / 485 / 546 | **82.44 tok/s** |
| `mixed` | 373 | 1,000 | 558 | 442 / 559 (79.1%) | 44.2% | 6 / 48 / 510 / 559 | **90.35 tok/s** |
| **Mean** | — | **1,000** | **548** | **452 / 607** | **45.2%** | — | **78.25 tok/s** |

In every `verify` batch `[anchor, d_1, ..., d_k]` at `pos`, `anchor` is non-speculative, `pos+1..pos+accepted` are accepted speculative tokens, `pos+accepted+1..pos+drafts` are rejected speculative drafts, and the final bonus token is non-speculative. All `mtp_draft` passes (`committed=0`) are speculative and their layer-40 reads are counted in decode SSD bytes.

## Simulation Results (Decode Only, Prefill Warms Cache)

All aggregate percentages below are access-weighted across the 5 workloads (matching `results.json`).

### Primary Matrix: VRAM 16 GiB (4,239 slots) × RAM 8, 16, 24, 32 GiB (Exclusive Tiers)

| RAM GiB (slots) | Policy | VRAM hit | RAM hit | SSD miss | SSD MB/tok | Aggregate Ceiling | Worst Workload Ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| **8 GiB** (2,570) | **LRU** | 89.80% | 8.74% | 1.46% | 14.25 | **434.99 tok/s** | 359.08 tok/s (`tool_calls`) |
| **8 GiB** (2,570) | Decayed-freq | 89.79% | 8.58% | 1.63% | 15.89 | **390.26 tok/s** | 309.78 tok/s (`tool_calls`) |
| **16 GiB** (5,140) | **LRU** | 89.80% | 9.73% | 0.47% | 4.57 | **1,356.78 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **16 GiB** (5,140) | Decayed-freq | 89.80% | 9.73% | 0.47% | 4.56 | **1,358.57 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **24 GiB** (7,710) | **LRU** | 89.80% | 9.74% | 0.46% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **24 GiB** (7,710) | Decayed-freq | 89.80% | 9.74% | 0.46% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **32 GiB** (10,280) | **LRU** | 89.80% | 9.74% | 0.46% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **32 GiB** (10,280) | Decayed-freq | 89.80% | 9.74% | 0.46% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |

Why RAM 16 → 24 → 32 GiB plateaus at ~4.53 MB/tok: across a 1,000-token decode, each workload touches 8,639–9,608 unique experts total (of 10,496). Once `VRAM + RAM >= 9,379` slots (RAM 16 GiB exclusive), capacity misses drop near zero and remaining SSD traffic is almost purely compulsory first-touch cold misses for experts never seen during prefill (477 on `long_document` up to 1,903 on `portuguese_chat`).

### Sensitivity: Non-Inclusive RAM & Strict 50%-Total Bounds

| Configuration | Policy | VRAM hit | RAM hit | SSD miss | SSD MB/tok | Aggregate Ceiling | Worst Workload Ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| VRAM 16 GiB × RAM 8 GiB (non-inclusive) | **LRU** | 89.80% | 7.88% | 2.32% | 22.61 | **274.24 tok/s** | 240.10 tok/s (`tool_calls`) |
| VRAM 16 GiB × RAM 8 GiB (non-inclusive) | Decayed-freq | 89.75% | 5.71% | 4.54% | 44.26 | **140.07 tok/s** | 112.33 tok/s (`tool_calls`) |
| VRAM 16 GiB × RAM 16 GiB (non-inclusive) | **LRU** | 89.80% | 9.10% | 1.10% | 10.71 | **579.14 tok/s** | 500.27 tok/s (`mixed`) |
| VRAM 16 GiB × RAM 16 GiB (non-inclusive) | Decayed-freq | 89.80% | 8.39% | 1.81% | 17.68 | **350.66 tok/s** | 288.71 tok/s (`tool_calls`) |
| Strict 50% total: VRAM 16 GiB (4,239) + RAM 3.14 GiB (1,009) | **LRU** | 89.85% | 6.26% | 3.88% | 37.84 | **163.83 tok/s** | 144.04 tok/s (`tool_calls`) |
| Strict 50% total: VRAM 16 GiB (4,239) + RAM 3.14 GiB (1,009) | Decayed-freq | 89.75% | 5.50% | 4.75% | 46.29 | **133.95 tok/s** | 110.63 tok/s (`long_document`) |
| Strict 50% total: VRAM 0 GiB + RAM 16.34 GiB (5,248) | **LRU** | 0.00% | 96.26% | 3.74% | 36.46 | **170.05 tok/s** | 145.80 tok/s (`tool_calls`) |
| Strict 50% total: VRAM 0 GiB + RAM 16.34 GiB (5,248) | Decayed-freq | 0.00% | 95.27% | 4.73% | 46.08 | **134.54 tok/s** | 108.67 tok/s (`long_document`) |

## Measured Speed (Task 5)

Same machine and Q8_0 file, 16 GiB VRAM, `int8-fast`, 256 greedy decode tokens after a
2,000- or 300-token prompt, one run per row, fresh process each time. "RAM" is the share of
expert bytes the RAM tier may hold; "all" is the normal offload path with the tier off.
Every row of one prompt length produced the same tokens. Raw data: `data/`.

| Prompt | Draft | RAM | Prefill tok/s | Decode tok/s | RAM hit | SSD MB/tok | SSD wait ms/tok | Total ms/tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | mtp | all | 161.4 | 46.8 | - | - | - | 21.36 |
| 2,000 | mtp | 50% | 148.1 | 42.0 | 88.0% | 10.68 | 2.43 | 23.79 |
| 2,000 | mtp | 25% | 134.9 | 40.1 | 81.1% | 16.74 | 3.70 | 24.95 |
| 300 | mtp | all | 70.8 | 92.1 | - | - | - | 10.85 |
| 300 | mtp | 50% | 64.7 | 73.6 | 88.5% | 11.32 | 2.61 | 13.58 |
| 300 | mtp | 25% | 54.5 | 65.6 | 80.0% | 19.57 | 4.30 | 15.25 |

The time lost to the tier is now almost entirely the wait for SSD reads. The handshake
between GPU and host costs under 0.02 ms per token. PCIe and compute are not separated: both
modes run the same kernels on the same VRAM misses.

What changed, in order (50% RAM):

| Change | Effect |
|---|---|
| The server thread no longer sleeps in the middle of a GPU step | 2,000-token prompt, no draft: decode 14.1 -> 29.5, prefill 55.1 -> 114.0 tok/s |
| A new prompt may promote up to `slots - n_expert` experts to VRAM instead of 256 | 2,000-token prompt, no draft: prefill 114.0 -> 138.1 tok/s |
| RAM slots are filled at load with the most routed experts | 300-token prompt, mtp: decode 68.6 -> 73.6, prefill 50.3 -> 64.7 tok/s; load about 2 s longer |
| Rejected: evict the RAM copy of promoted experts first | 300-token prompt, mtp: decode 73.6 -> 70.1 tok/s |

With the tier off, `palito bench` against master (A-B-B-A, 3 runs each, 192 tokens) differs by
-0.15% in decode time and -0.16% in prefill time.

These speeds are far below the simulated ceiling, which counts SSD bandwidth only.

```bash
cargo run --profile release-dev --features cuda --example moe-ssd-bench -- MODEL.gguf 16 0.5 2000 256 int8-fast mtp
```

## Comparison with llama.cpp and tandem.cpp (Task 7)

**The target is not met.** The plan asked for at least 90% of the faster competitor's decode
speed at two of the three RAM limits. Palito reaches 49% at 16 GiB, 49% at 24 GiB and 50% at
32 GiB.

Same machine and Q8_0 file, 16 GiB VRAM, 8,192 context, one request at a time, each engine
drafting with the MTP block inside the file. Five prompts (four of 57-85 tokens, one document
of about 4,200), 512 tokens each, three rounds. Mean decode; median time to first token.

| RAM | Engine | Decode tok/s | Short prompts | Document | First token, short | First token, document | SSD MB/tok |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 GiB | Palito | 48.9 | 54.2 | 27.5 | 2.79 s | 62.0 s | 36 |
| 16 GiB | llama.cpp | 49.2 | 49.8 | 47.1 | 1.22 s | 3.8 s | 69 |
| 16 GiB | tandem.cpp | 100.6 | 100.0 | 103.0 | 0.89 s | 3.2 s | 29 |
| 24 GiB | Palito | 59.3 | 66.6 | 30.3 | 2.15 s | 52.6 s | 12 |
| 24 GiB | llama.cpp | 70.9 | 71.2 | 69.6 | 0.79 s | 2.7 s | 31 |
| 24 GiB | tandem.cpp | 121.8 | 119.5 | 131.1 | 0.39 s | 2.2 s | 10 |
| 32 GiB | Palito | 65.1 | 73.7 | 30.5 | 2.07 s | 50.7 s | 2 |
| 32 GiB | llama.cpp | 89.3 | 88.5 | 92.5 | 0.53 s | 2.0 s | 10 |
| 32 GiB | tandem.cpp | 129.1 | 127.5 | 135.5 | 0.32 s | 2.1 s | 2 |
| 44 GiB (no SSD use) | Palito | 67.4 | 76.5 | 31.2 | 2.00 s | 49.9 s | 0 |

What the numbers say:

- **The SSD is not the main loss.** With every expert in RAM Palito decodes at 67.4 tok/s, only
  4% faster than at 32 GiB and still about half of tandem.cpp at 32 GiB. The loss is in the
  offload path the tier sits on.
- **Long prompts are the worst case.** The document takes 50 s to the first token even when
  nothing comes from the SSD. Mostly fixed since; see
  [Long Prompts After the Fix](#long-prompts-after-the-fix).
- **Decode after the document is less than half of Palito's short-prompt speed.** The others
  keep theirs. Not explained yet.

Conditions to know about:

- Builds: llama.cpp `0d80acad`, tandem.cpp `2fa26b70` (v0.8.0), Palito `f2aee99` (`release-dev`).
- `compare.py` limits RAM with a cgroup and drops the file from the page cache with
  `posix_fadvise` before each engine. MemAvailable never fell by more than the limit.
- The 16 GiB rows and the two competitor rows at 24 GiB ran with no VRAM left for the desktop,
  which froze GNOME from 14:00. The script now leaves it 1 GiB. Peak VRAM of llama.cpp and
  tandem.cpp is the same before and after; Palito's rose from 15,128 to 16,152 MiB, so its 24,
  32 and 44 GiB rows had about 1 GiB more than the others. The script's limit for Palito was
  lowered afterwards, so a new run will give it less.
- tandem.cpp warns that a separate, newer MTP head would draft faster; it was not used.

```bash
PALITO_BIN=target/release-dev/palito LLAMA_DIR=... TANDEM_DIR=... MODEL=/path/to/Q8_0-00001-of-00002.gguf \
  python3 benchmarks/moe-ssd/compare.py --out /tmp/compare.jsonl
```

## Long Prompts After the Fix

Same script and conditions as the comparison above, Palito only, three rounds. Raw data:
`data/long-prompt.jsonl`.

| RAM | First token, document: before | after | First token, short: before | after | Decode: before | after |
|---:|---:|---:|---:|---:|---:|---:|
| 16 GiB | 62.0 s | 15.2 s | 2.79 s | 1.04 s | 48.9 | 50.7 |
| 24 GiB | 52.6 s | 9.6 s | 2.15 s | 0.62 s | 59.3 | 57.3 |
| 32 GiB | 50.7 s | 8.1 s | 2.07 s | 0.45 s | 65.1 | 62.9 |
| 44 GiB (no SSD use) | 49.9 s | 7.9 s | 2.00 s | 0.43 s | 67.4 | 65.5 |

llama.cpp takes 2.0-3.8 s and tandem.cpp 2.1-3.2 s for the document. The decode columns do not
compare one change: Palito's VRAM limit was 16 GiB before and 15 GiB after, to leave room for
the desktop.

What was slow, found with `nsys`:

- Q8_0 experts outside VRAM were read over PCIe again for every prompt token that used them.
  They are now read once per chunk, with the same bits.
- The n-gram table takes 16 small random reads per token. They ran one at a time while the GPU
  waited, about 0.6 ms per token; they now run in parallel.
- With offload a chunk was at most 96 tokens. With Q8_0 experts and at
  least 14 GiB of VRAM it is now 512. One run of each at 16 and 44 GiB of RAM: the document's
  first token goes from 20.9 to 14.6 s and from 15.0 to 8.0 s, and short-prompt decode loses 5%
  because the buffers take VRAM from the expert cache.

What is left, at 512-token chunks: reading experts over PCIe was 42% of the prefill time when it
was profiled. Decode after the document is still less than half of the short-prompt speed; there
the experts outside VRAM take about 60% of the time and choosing attention tokens
(`w4_qsa_select_tokens`) 21%.

UD-IQ1_S, before and after in A-B-B-A order at 8 and 24 GiB of VRAM: same tokens, decode within
0.6%.

## Decode After the Offload Fix

Same script, server and prompts. Palito master is `24e74f3`. Raw data: `data/offload-decode.jsonl`.
Mean decode tok/s, 512 tokens per prompt; two rounds at 44 GiB, one at 24 GiB.

| RAM | Engine | All prompts | Short prompts | Document |
|---:|---|---:|---:|---:|
| 44 GiB (no SSD use) | Palito, before | 64.8 | 74 | 29 |
| 44 GiB (no SSD use) | Palito, after | 132.3 | 136 | 116 |
| 44 GiB (no SSD use) | tandem.cpp | 160.0 | 162 | 153 |
| 24 GiB | Palito, before | 57.3 | 65 | 28 |
| 24 GiB | Palito, after | 63.8 | 66 | 56 |

What was slow, found with `nsys`:

- The GPU read Q8_0 experts outside VRAM over PCIe while computing them: 45% of the decode time
  without a drafter and 54% with MTP, where every row read the same expert again. The CPU now
  computes them, as it already did for IQ3_S, IQ4_XS and Q4_K.
- Past 2,048 tokens, choosing the attended tokens took 2.6 ms per attention layer. It now uses a
  bisection and picks the same tokens.
- Sparse attention used one GPU block per head. It is now split like dense attention.

At that point the CPU path needed every expert in RAM, so the 24 GiB row gained only from the two
attention changes. The next section removes that limit. With the CPU path the greedy text can differ from the PCIe path: the sums are added in
another order. UD-IQ1_S at 8 GiB of VRAM gives the same tokens, within 0.6% of the speed before.

## Decode With the SSD Tier After the CPU Path

The CPU now also computes the experts that sit in the SSD tier's RAM slots. Before, the GPU read
them over PCIe, which took 42% of the decode time at `--ram-limit 22GiB` (`nsys`, MTP); waiting
for the tier, SSD reads included, took 26% and remains.

Same script, server and prompts. "Before" is `8275e78`, the previous section's build. The binaries
are named `palito-pr` (before) and `palito-ssd` (after) in `data/offload-decode.jsonl`.

| RAM | Engine | All prompts | Short prompts | Document |
|---:|---|---:|---:|---:|
| 24 GiB | Palito, before | 63.8 | 66 | 56 |
| 24 GiB | Palito, after (2 rounds) | 107.3 | 107 | 108 |
| 24 GiB | tandem.cpp | 110.7 | 105 | 132 |
| 16 GiB | Palito, before | 57.0 | 59 | 50 |
| 16 GiB | Palito, after | 89.5 | 89 | 93 |
| 16 GiB | tandem.cpp | 96.1 | 94 | 103 |

One round each unless noted. In three other rounds one prompt fell to 7-12 tok/s: Palito before at
24 GiB (document), Palito after at 16 GiB (prose) and tandem.cpp at 16 GiB (code). Each of the
three stalled without reading more from the SSD than in its normal round, so the drive is the
likely cause, but this was not confirmed. The table leaves those rounds out and the data file
keeps them.

## 512-Token Prompt Chunks for Every Format

Outside Q8_0 at 14 GiB or more, a prompt chunk was still 96 tokens, or 32 below 14 GiB, so the
experts outside VRAM were read over PCIe again for every chunk. A chunk is now up to 512 tokens
with every format, as long as its buffers take at most 1/16 of the VRAM left for experts. The
n-gram layer and the MTP block work through it 64 tokens at a time, which cuts the buffers by
about 40%.

`palito bench`, the 4,200-token document, MTP, 256 tokens. "VRAM" is `--gpu-memory-limit`. Before
is `f9822a2`. Every pair of runs generated the same tokens. Rows are in
`data/prefill-chunk.jsonl`; where there are two runs the table has their mean.

| Model | VRAM | RAM limit | First token before | After | Decode before | After |
|---|---:|---:|---:|---:|---:|---:|
| AD-IQ3_S | 7 GiB | none | 13.0 s | 6.4 s | 176 | 164 |
| AD-IQ3_S | 15 GiB | none | 4.7 s | 4.3 s | 299 | 288 |
| UD-IQ1_S | 4 GiB | none | 9.2 s | 6.3 s | 107 | 96 |
| UD-IQ1_S | 7 GiB | none | 6.1 s | 4.6 s | 220 | 217 |
| Q8_0 | 7 GiB | none | 32.9 s | 9.3 s | 69 | 65 |
| Q8_0 | 7 GiB | 16 GiB | 46.7 s | 33.1 s | 47 | 44 |
| Q8_0 | 15 GiB | none | 7.1 s | 7.0 s | 131 | 133 |
| Q8_0 | 15 GiB | 22 GiB | 8.2 s | 8.5 s | 112 | 114 |

Decode is slower because the buffers leave room for fewer experts. After a short prompt, over six
runs of each build, it loses 4% with AD-IQ3_S at 7 GiB and UD-IQ1_S at 4 GiB, and 1% with AD-IQ3_S
at 15 GiB.

What was left: the Q8_0 matrices outside the experts (`q4e_q8_0_c8_4r`) took about 1.85 s of this
document whatever the chunk, which was 46% of the prefill time with AD-IQ3_S at 15 GiB. The next
section makes them faster.

## Faster Q8_0 Matrices Outside the Experts

`q4e_q8_0_tiled` computes 64 rows x 64 tokens per GPU block and reads each weight once for them.
It is used when there are at least 128 such blocks, for example 8192 rows x 64 tokens; below that
`q4e_q8_0_c8_4r` is faster and still runs. Same document and options as above. Rows are in
`data/q8-tiled-prefill.jsonl`; the 15 GiB "after" rows and both AD-IQ3_S 15 GiB rows are means of
two runs, the others one run.

| Model | VRAM | First token before | After | Same 256 tokens |
|---|---:|---:|---:|---|
| AD-IQ3_S | 7 GiB | 6.4 s | 5.6 s | yes |
| AD-IQ3_S | 15 GiB | 4.3 s | 3.4 s | yes |
| UD-IQ1_S | 7 GiB | 4.7 s | 4.7 s | yes |
| Q8_0 | 7 GiB | 9.3 s | 8.4 s | no, from token 51 |
| Q8_0 | 15 GiB | 7.1 s | 6.1 s | no, from token 51 |

**It is not bit-exact with the previous kernel.** It adds the same products in another order. One
matrix differs by less than one part in a million, but the difference grows through the model: after
this document the Q8_0 logits differ by at most 0.38 (cosine 0.9991), with the same five most likely
tokens in the same order. Greedy text can therefore differ from earlier versions, and between chunk
sizes. Five designs that kept the old order made no difference on the real model.

## Usage

### Record a Trace

```bash
PALITO_EXPERT_TRACE=/tmp/trace.jsonl \
  palito bench --backend cuda \
    --model /path/to/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf \
    --gpu-memory-limit 16GiB --context 8192 --cuda-matmul int8-fast \
    --warmups 0 --repetitions 1 --tokens 1001 --prompt-file prompt.txt
```

When `PALITO_EXPERT_TRACE` is unset or empty, no trace buffers or files are allocated (zero overhead). Each line is JSON:

```json
{"pos": 303, "kind": "verify", "tokens": 2, "committed": 2, "accepted": 1, "drafts": 1, "speculative": true, "layers": [[...], ...]}
```

`kind` is one of `"prefill"`, `"decode"`, `"verify"`, or `"mtp_draft"`. `layers` always has one list per MoE layer (`41` with MTP, `40` with `--draft none`).

### Run the Simulator and Self-Tests

```bash
python3 benchmarks/moe-ssd/simulate.py --self-test
PYTHONPATH=benchmarks/moe-ssd python3 -m unittest -v benchmarks/moe-ssd/test_simulate.py
python3 benchmarks/moe-ssd/simulate.py --trace /path/to/trace.jsonl --vram-gib 16 --ram-gib 16
```
