# MoE SSD Tier — Task 1 Routing Traces & Simulation (Go/No-Go Gate)

This directory contains the offline three-tier (VRAM → RAM → NVMe SSD) MoE expert cache simulator (`simulate.py`), its unit tests (`test_simulate.py`), and the compact simulation results (`results.json`) for Task 1 of the MoE SSD tier plan.

## Decision

- **Gate:** At least **10 tok/s** decode bandwidth ceiling with half of the experts in RAM (`6.2 GB/s` measured SSD bandwidth).
- **Result:** **GO** — passes by **> 14× to 135×** across all 5 workloads, both eviction policies, and every tier interpretation:
  - **VRAM 16 GiB (4,239 slots) × RAM 16 GiB (5,140 slots = 49.0% of experts), exclusive:** aggregate **1,356.6 tok/s** ceiling (LRU) / **1,358.6 tok/s** (decayed-freq), min workload **974.8 tok/s** (`4.57 MB/tok` from SSD — almost purely compulsory first-touch cold misses).
  - **VRAM 16 GiB × RAM 16 GiB, non-inclusive (worst-case VRAM/RAM overlap):** aggregate **528.0 tok/s** (LRU, min **472.0 tok/s**) vs **352.5 tok/s** (decayed-freq).
  - **Strictest 50% total resident bound (5,248 / 10,496 experts across VRAM+RAM combined):**
    - `VRAM 16 GiB (4,239) + RAM 3.14 GiB (1,009)`: **165.2 tok/s** (LRU, min **145.4 tok/s**).
    - `VRAM 0 GiB + RAM 16.34 GiB (5,248)`: **170.1 tok/s** (LRU, min **145.8 tok/s**).
- **Policy selected for Task 3 (`RamTier`):** **LRU**.
  - LRU outperforms decayed-frequency (`decay=0.95`, hysteresis `1.05 / 0.05` from `expert_cache.rs`) in every capacity-constrained regime: **-6.0%** SSD reads at exclusive `VRAM 16 GiB × RAM 8 GiB` (`434.3` vs `408.5 tok/s`), **-12.4% to -14.3%** across all 5 workloads at the strict 50%-total bound, and **-33.3% to -40.0%** in non-inclusive mode.
  - Because `expert_cache.rs` (VRAM) already filters the hottest ~40% of experts (~89–92% of reads), RAM sees the remaining ~8–11% tail where local phase/topic recency dominates over long-horizon EWMA frequency. On an SSD miss, the 3.34 MB block is already in host memory, so unconditionally admitting it into RAM (LRU) avoids repeated misses caused by hysteresis blocking. LRU is also O(1) with no decay sweeps or tuning knobs.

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

### Primary Matrix: VRAM 16 GiB (4,239 slots) × RAM 8, 16, 24, 32 GiB (Exclusive Tiers)

| RAM GiB (slots) | Policy | Mean VRAM hit | Mean RAM hit | Mean SSD miss | Mean SSD MB/tok | Aggregate Ceiling | Worst Workload Ceiling |
|---|---|---:|---:|---:|---:|---:|---:|
| **8 GiB** (2,570) | **LRU** | 90.41% | 8.12% | 1.46% | 14.27 | **434.34 tok/s** | 359.08 tok/s (`tool_calls`) |
| **8 GiB** (2,570) | Decayed-freq | 90.40% | 8.04% | 1.55% | 15.18 | **408.52 tok/s** | 333.57 tok/s (`tool_calls`) |
| **16 GiB** (5,140) | **LRU** | 90.41% | 9.12% | 0.47% | 4.57 | **1,356.58 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **16 GiB** (5,140) | Decayed-freq | 90.41% | 9.12% | 0.47% | 4.56 | **1,358.57 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **24 GiB** (7,710) | **LRU** | 90.41% | 9.13% | 0.47% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **24 GiB** (7,710) | Decayed-freq | 90.41% | 9.13% | 0.47% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **32 GiB** (10,280) | **LRU** | 90.41% | 9.13% | 0.47% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |
| **32 GiB** (10,280) | Decayed-freq | 90.41% | 9.13% | 0.47% | 4.53 | **1,368.39 tok/s** | 974.77 tok/s (`portuguese_chat`) |

Why RAM 16 → 24 → 32 GiB plateaus at ~4.53 MB/tok: across a 1,000-token decode, each workload touches 8,639–9,608 unique experts total (of 10,496). Once `VRAM + RAM >= 9,379` slots (RAM 16 GiB exclusive), capacity misses drop near zero and remaining SSD traffic is almost purely compulsory first-touch cold misses for experts never seen during prefill (477 on `long_document` up to 1,903 on `portuguese_chat`).

### Sensitivity: Non-Inclusive RAM & Strict 50%-Total Bounds

| Configuration | Policy | Mean SSD MB/tok | Aggregate Ceiling | Worst Workload Ceiling |
|---|---|---:|---:|---:|
| VRAM 16 GiB × RAM 8 GiB (non-inclusive) | **LRU** | 24.74 | **250.56 tok/s** | 222.21 tok/s |
| VRAM 16 GiB × RAM 8 GiB (non-inclusive) | Decayed-freq | 41.27 | **150.22 tok/s** | 123.26 tok/s |
| VRAM 16 GiB × RAM 16 GiB (non-inclusive) | **LRU** | 11.74 | **528.04 tok/s** | 472.01 tok/s |
| VRAM 16 GiB × RAM 16 GiB (non-inclusive) | Decayed-freq | 17.59 | **352.47 tok/s** | 297.37 tok/s |
| Strict 50% total: VRAM 16 GiB (4,239) + RAM 3.14 GiB (1,009) | **LRU** | 37.52 | **165.23 tok/s** | 145.43 tok/s |
| Strict 50% total: VRAM 16 GiB (4,239) + RAM 3.14 GiB (1,009) | Decayed-freq | 42.84 | **144.71 tok/s** | 121.54 tok/s |
| Strict 50% total: VRAM 0 GiB + RAM 16.34 GiB (5,248) | **LRU** | 36.46 | **170.05 tok/s** | 145.80 tok/s |
| Strict 50% total: VRAM 0 GiB + RAM 16.34 GiB (5,248) | Decayed-freq | 42.54 | **145.74 tok/s** | 119.93 tok/s |

**Caveat:** These ceilings bound steady-state SSD *bandwidth* (`6.2 GB/s / bytes_per_token`), not synchronous random-read tail latency. Real decode speed in Tasks 2–4 will depend on overlapping NVMe reads (e.g., parallel `pread`/`O_DIRECT` across missed experts in a layer) with GPU compute so cold misses do not serialize the forward pass.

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
