# Experiments: throughput cost of expert offload and of auto-tune shrinking

Date: 2026-12-18
Why: a reader asked "how much throughput do you give up when the weights shrink or offload
dynamically compared to keeping them static?". The draft reply had two claims we cannot back up yet:

1. "Offloading costs roughly 3.5–4×". That compares Qwen4-35B Q8_0 offloaded (97.8 tok/s) with a
   *different* model, Qwen3-30B-A3B Q4_K_M, fully resident (~350–385 tok/s).
2. "Auto-tune is not a constant per-token tax". No experiment has measured this, and the data we
   already have points the other way (see below).

## What the existing data already says (read before running anything)

From `benchmarks/autotune/*.json` on `feat/living-model-phase2-gpu`
(worktree `~/.local/share/opencode/worktree/673124/living-model-auto-tune`). All runs: CPU backend, 16 threads.

| Run | Baseline decode | Decode with cold experts/blocks in 1-bit | Change |
|---|---|---|---|
| OLMoE-1B-7B Q4_K_M, 5-min soak (16 tok/turn) | median 59.5 tok/s (warmup) | median 49.2 (progressive search), 50.0 (equilibrium, ~38% cold) | **about −16%** |
| OLMoE-1B-7B Q4_K_M, timeline (8 tok/turn) | 60.1–65.4 | 43.7–49.8 (steady state, ~45% cold) | **about −25%** |
| Qwen3-0.6B F16 dense, timeline (12 tok/turn) | 42.5–43.2 | 44.0–47.2 | **about +10%** |

Reading: on dense F16 the 1-bit blocks save bandwidth (16 → ~1.07 bpw), so decode gets faster.
On a Q4_K_M MoE the saving is small (~4.5 → ~1.07 bpw on cold experts only) and the 1-bit path looks
slower than the Q4_K kernel. Two problems with the numbers: 8–16 tokens per turn is far too short (the
per-turn overhead dominates), and the soak's post-reset sample (54.2) is also below its warmup (59.5),
so some of the drop may be drift. Experiment B below is designed to separate these effects.

Until B has run, **the reply must not say auto-tune is free per token.**

---

## Experiment A: offload cost on the same model

### Question
For one model and one set of GGUF bytes, how much decode speed does Palito lose as the VRAM budget
shrinks below the model size, and how does that compare with llama.cpp offloading the same model?

### Design
Reuse the Qwen4 Atomic harness (`benchmarks/qwen4-atomic/`). It already caps Palito with
`--gpu-memory-limit-bytes`, emulates the same cap for llama.cpp with a calibrated `--n-cpu-moe`,
measures decode tok/s from SSE timestamps the same way for both engines, and records peak VRAM, CPU load
and other GPU users.

- **A1, the main curve (same model, resident vs offloaded):** `Qwen3-30B-A3B-Instruct-2507-Q6_K.gguf`
  (`models/compat-qwen3-30b-2507/`, ~25 GB, so it fits fully on the 5090).
  VRAM caps: **uncapped (fully resident)**, 24, 16, 12, 8 GiB. Engines: palito, llama.cpp 8b8662c.
  The uncapped Palito cell is the "static" baseline the reader asked about.
- **A2, the claim as written:** Qwen4-35B-A3B Q8_0 (55.9 GB, the file the article quotes). A Q8_0 is
  on disk at `/media/loterio/workspace/models/llm/Qwen4-35B-A3B-Uncensored-GGUF/` (the *Uncensored*
  variant; check it is the same file the 97.8 tok/s was measured on, or use it and say so). Run Palito
  and llama.cpp `--n-cpu-moe` at the full 32 GiB. There is no resident baseline for this one, so llama.cpp offload is the comparison.
  Also re-measure the 97.8 tok/s: I could not find its raw JSON in the repo, so record prompt length and
  context next to it this time.
- **A3 (optional):** the same curve on `Qwen4-35B-A3B-AD-IQ3_S` (29 GB on disk). It may only just
  fit uncapped; if it doesn't, start at 24 GiB.

Workloads per cell (all already in the harness):
- C1: the 4 prompts (code, math, prose, explanation), 512 tokens, temperature 0, 3 repeats, median.
- **Cold vs warm cache (new):** time the first request after loading separately from requests after
  warmup. The expert cache starts empty, and the harness's warmup request currently hides that cost.
- **Domain switch (new):** send 3 code prompts, then 3 prose prompts, in one server session. Record
  per-token gaps to show the cache-miss burst when the active experts change.

### Metrics
- Decode tok/s (harness definition), TTFT, peak VRAM, and `within_cap`.
- Expert-cache hit rate per request, if Palito exposes it (check the logs or metrics; adding a counter
  is a small change if it doesn't).
- PCIe traffic: run `nvidia-smi dmon -s t -d 1` next to each cell.
- Greedy parity: tokens at each cap must equal the uncapped run's tokens (exact match per prompt).

### Controls
Same GGUF bytes for both engines, same context (32768) and slot count, GPU with no other users (the
harness records other users: reject cells that had any), CPU governor set to `performance`, and the
cell order shuffled so drift does not line up with the cap.

### Output and how it changes the reply
Plot decode tok/s against the fraction of the model offloaded (1 − cap / model size), one line per
engine. The reply then quotes "Qwen3-30B Q6_K: X tok/s fully on the GPU, Y tok/s with only Z GiB of VRAM
(N× slower), versus llama.cpp's W tok/s at the same cap". That replaces the cross-model 3.5–4×.

Cost: A1 is about 10 cells × (C1 + 2 new workloads). Expect 1–2 hours of GPU time including calibration.
A2 needs no download (the Q8_0 is already on disk).

---

## Experiment B: per-token cost of auto-tune

### Question
Does decoding with some weights shrunk to 1-bit cost speed per token, on CPU and on CUDA, for MoE and
for dense models? And how long do the pauses during compression and healing last?

### Hypotheses (decide pass or fail before running)
- H1 (overhead): auto-tune on with nothing compressed yet is within ±3% of auto-tune off. This tests
  the router counting and telemetry.
- H2 (steady state): with X% cold in 1-bit, decode stays within ±5% of the baseline.
  Expected from existing data: **fails on Q4_K_M MoE** on CPU, passes on F16 dense.
- H3 (heal stall): restoring an expert during a domain switch adds no inter-token gap above 50 ms
  (p99 inter-token latency).
- H4 (idle compression): a request that arrives while compression is running gets a TTFT within 2× of normal.

### Conditions
Run each condition as one block of **10 runs × 256 generated tokens**, with the canary prompts fixed
and greedy decoding. Interleave the blocks A-B-A-B (baseline, treatment, baseline, ...) instead of
running all the baselines first. That way any drift shows up in the baselines and can be measured.

| Id | Condition | How |
|---|---|---|
| B0 | auto-tune off | plain `palito run` / `serve` |
| B1 | auto-tune on, 0% cold | `--auto-tune`, prompt before the first idle window |
| B2 | steady state at 25 / 50 / 65 % cold | force the target with `--moe-percentile` / `--dense-percentile`, then wait for compression to finish |
| B3 | decoupled policy | `--dense-percentile 0 --moe-percentile 75` (the article's "decoupled" result) |
| B4 | domain switch and heal | in the 50% state, switch from Rust prompts to PT/FR prose; record every token's timestamp |
| B5 | request during compression | send a request at a known time after the idle window starts |
| B6 | after `palito reset` | must match B0; if it doesn't, the session has drift or a leak |

### Models and backends
- OLMoE-1B-7B Q4_K_M (`models/compat-olmoe/`): the MoE case that showed the drop.
- Qwen3-0.6B F16: the dense case that showed a gain.
- Qwen3-30B-A3B Q6_K: a larger MoE closer to what readers run (CPU run optional, it is slow).
- Backends: CPU (16 threads, pinned with `taskset`) **and** CUDA (`--backend cuda --auto-tune`).
  None of the existing numbers are from CUDA.

### Tooling
- B0–B3 and B6: extend `examples/autotune_memory_trace.rs` (branch `feat/living-model-phase2-gpu`).
  It already has `--backend`, `--tokens`, `--threads`, the percentile flags and `--soak-secs`.
  Changes: `--tokens 256`, a `--repeats N` loop, and per-token timestamps in the JSON
  (it only stores one `decode_tok_s` per turn now).
- B4 and B5 need streaming per-token timing. Use `palito serve --auto-tune` with the SSE client from
  `benchmarks/qwen4-atomic/client.py`, which already timestamps every delta. **Open question:** check
  whether `serve` lets you force a compression target and trigger the idle window from outside. If it
  can't, add a debug-only endpoint or environment variable for it.
- For B2 and B3 on CPU, also record which kernel the cold experts run through (perf or a counter). If H2
  fails, that is where to look: the 1-bit expert matvec compared with the Q4_K one.

### Analysis
- For each condition: median and interquartile range of decode tok/s, and the ratio to the next B0
  block, with a bootstrap 95% confidence interval (10k resamples).
- H2 passes if the whole confidence interval of the ratio lies within [0.95, 1.05].
- For B4 and B5: the inter-token latency trace with heal events marked, p50, p99 and the largest gap.

### Output and how it changes the reply
- H2 passes on MoE: keep the "no per-token tax" line and add the measured number.
- H2 fails on MoE but passes on dense, which is likely: say it plainly. "On a dense F16 model the
  shrunk weights are ~10% *faster* (less bandwidth); on a Q4 MoE they currently cost ~X% per token,
  because the 1-bit expert kernel is slower than Q4_K. The point of auto-tune is memory, and the speed
  gap is next on the list."
- Use B4 for the heal cost: "a domain switch costs a pause of N ms the first time an expert comes back."

---

## Order of work
1. B on OLMoE and Qwen3-0.6B, CPU and CUDA (small models, fast). This tells us whether the reply needs
   correcting at all.
2. A1 on Qwen3-30B Q6_K with the existing harness.
3. A2 on the Q8_0 already on disk, if we still want to quote the 55.9 GB number.

Real-model benchmarks like these are also the pre-PR gate for any fix that comes out of B.
