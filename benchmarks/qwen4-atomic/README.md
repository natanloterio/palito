# Qwen4-35B-A3B "Atomic" benchmark protocol

Reproduces the protocol of the public post "Atomic Engine r5 vs llama.cpp 8b8662c (+MTP)"
(Qwen4-35B-A3B, 8 / 12 / 16 GiB of VRAM) on one RTX 5090 (32 GiB) with 125 GiB of DDR5, for
palito and for llama.cpp at the post's commit. Plan: `docs/superpowers/plans/2026-12-18-qwen4-atomic-benchmark-parity.md` (workstream W5).

Matrix: {UD-IQ1_S, AD-IQ3_S} × {8, 12, 16 GiB} × {palito, palito +MTP, llama.cpp, llama.cpp +MTP}.

| Workload | What is measured | Where |
|---|---|---|
| C1 | 4 prompts (code, math, prose, explanation) run one at a time, thinking on, 512 generated tokens (`ignore_eos`), temperature 0, each 3 times (`--c1-repeats`). Decode tok/s per prompt (median run) and the mean over the 4 prompts. | every cap |
| Concurrency | C1, C2, C4, C8: N requests released together (the 4 prompts in rotation), 512 tokens each. Aggregate tok/s = all generated tokens / wall time from the first request to the last token. Each level 3 times (`--conc-repeats`), median kept. | 16 GiB |
| GSM8K | 250 questions, fixed subset (seed `20261218`) of the 1319-question test set, in `data/gsm8k_test_250.jsonl`. Exact match of the final number (`#### N`, else `\boxed{N}`, else the last number). | 16 GiB |
| Tool calls | 30 single-call prompts over 8 tools (`tool_cases.py`). A pass needs a tool call with the right name, arguments that parse as a JSON object, and the expected values. | 16 GiB |

Accuracy runs once per model and engine (at 16 GiB): the weights are the same at every cap,
and a lossless MTP or expert offload should not change greedy output. Run it at another cap
with `--accuracy-caps 8 12 16` to check that.

## How the speed is measured

All requests go to the OpenAI-compatible `/v1/chat/completions` endpoint, streaming, with
`chat_template_kwargs.enable_thinking` set. The client (`client.py`) timestamps every SSE delta
that carries text, reasoning or a tool call, and takes the token count from `usage`
(`stream_options.include_usage`), falling back to llama.cpp's `timings.predicted_n` and then
to the number of deltas.

- decode tok/s = (completion tokens − 1) / (last token time − first token time). This counts
  the tokens an MTP step emits together once each, so engines with and without speculation
  are timed the same way. llama.cpp's own `timings` are kept next to it in the raw JSON.
- A warmup request runs before anything is measured.

## The VRAM cap

The cap is checked with what `nvidia-smi --query-compute-apps` reports for the server process
and its children: CUDA context, cuBLAS workspaces and compute buffers included. A background
sampler records the peak during the run (`vram_peak_mib`) and `within_cap` in the JSON says
whether it stayed under the cap.

- **llama.cpp** has no memory limit, so the harness emulates one: it keeps every layer on the
  GPU (`-ngl 999 --fit off`) and moves the experts of the first N layers to the CPU with
  `--n-cpu-moe N`. `servers.calibrate_n_cpu_moe` finds the smallest N whose settled VRAM after
  a warmup is at most cap − 256 MiB (two probes fit a line, then it walks ±1). The results are
  cached in `results/qwen4-atomic/calibration.json`; `--recalibrate` redoes them.
- **palito** is given the cap directly: `--gpu-memory-limit-bytes` (maps to
  `CudaOptions::memory_limit_bytes`). That limit covers device buffers only, not the driver
  context or JIT, so check `vram_peak_mib` after the run. If it is over the cap, set
  `cap_margin_mib` for the palito engines in `engines.json` (the flag gets cap − margin).

Both servers run with the same context (32768 tokens, unified across 8 slots) and 8 parallel
slots in every cell, so C1 and C8 use the same memory layout.

## llama.cpp baseline build (commit 8b8662c)

Commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d` (2026-12-07) exists upstream and already has
`qwen4exp` with its nextn/MTP layer and `--spec-type draft-mtp`, so the baseline uses exactly
the post's commit. It lives outside the repo, as a worktree of the local llama.cpp clone:

```bash
cd /media/loterio/workspace/workspace/gaia/local_inference_rust/llama.cpp
git fetch origin && git worktree add --detach ../llama.cpp-8b8662c 8b8662c
```

This machine has GCC 15 and glibc 2.43, and CUDA 12.8's `nvcc` fails on both: GCC 15 is not a
supported host compiler, and glibc 2.43 declares `sinpi`/`cospi`/`rsqrt` `noexcept`, which
clashes with CUDA's `crt/math_functions.h`. The build uses `g++-13` as host compiler and a
shadow toolkit, so the system CUDA is not touched: a copy of `bin/` and `include/` of
`/usr/local/cuda-12.8` (symlinks for the rest) with `noexcept (true)` added to those six
declarations.

```bash
S=/media/loterio/workspace/workspace/gaia/local_inference_rust/cuda-12.8-shadow
R=/usr/local/cuda-12.8
mkdir -p $S/targets/x86_64-linux
cp -a $R/bin $S/bin
cp -a $R/targets/x86_64-linux/include $S/targets/x86_64-linux/include
ln -s $R/targets/x86_64-linux/lib $S/targets/x86_64-linux/lib
for d in nvvm nvml extras share version.json; do ln -s $R/$d $S/$d; done
ln -s targets/x86_64-linux/include $S/include && ln -s targets/x86_64-linux/lib $S/lib64
sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(rsqrt|rsqrtf|sinpi|sinpif|cospi|cospif)\((double|float) x\));/\1 noexcept (true);/' \
  $S/targets/x86_64-linux/include/crt/math_functions.h
```

```bash
cd /media/loterio/workspace/workspace/gaia/local_inference_rust/llama.cpp-8b8662c
cmake -S . -B build -G Ninja -DGGML_CUDA=ON -DCUDAToolkit_ROOT=$S \
  -DCMAKE_CUDA_COMPILER=$S/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON
cmake --build build -j 24 --target llama-server llama-bench llama-cli
```

The brew `llama-server` is a Vulkan build without `draft-mtp`; do not use it as the baseline.

## Running

Models (both are 2-shard GGUFs; point `models` in `engines.json` at shard 00001):

| key | file | shards |
|---|---|---|
| `ud-iq1_s` | `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-UD-IQ1_S-0000{1,2}-of-00002.gguf` | 9.08 + 10.73 GiB |
| `ad-iq3_s` | `AtomicChat/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-AD-IQ3_S-0000{1,2}-of-00002.gguf` | 18.0 + 10.73 GiB |

The runner skips a model whose shards are missing or still growing.

```bash
cd benchmarks/qwen4-atomic
python3 -m unittest test_harness.py            # graders and templates, no GPU
python3 run_matrix.py --dry-run --engines llamacpp llamacpp-mtp palito palito-mtp
python3 run_matrix.py --engines llamacpp llamacpp-mtp
python3 plot.py                                 # chart + summary table
```

Re-measuring one phase: `--skip` leaves that phase out, and the phases a run skipped are
copied from the cell's previous JSON (listed under `phases_from_previous_run`). For example,
`--caps 16 --skip c1 accuracy` redoes only the concurrency sweep.

Useful flags: `--models ud-iq1_s`, `--caps 8 12`, `--skip accuracy`, `--gsm8k-limit 20` (smoke
test), `--accuracy-thinking` (see below), `--concurrency-caps 8 12 16`, `--warmup` (runs one
unrecorded pass per C1 prompt immediately before its recorded repeats to avoid cold-cache skew),
`--fixed-width N` (passes `--draft-adaptive off --draft-tokens N` to palito engines to remove
adaptive MTP jitter), `--palito-extra-args="..."` (any extra flags for palito engines), and
`--ab BIN_A BIN_B` (interleaves two palito binaries per cell in ABBA order and writes `ab/` +
`ab_summary.json` with per-cell delta %, pooled-SE noise estimate, and Student's *t* 95% verdict;
`--ab-rounds N` repeats ABBA N times — use `>= 2` for `df=6`, `t_crit=2.447`).
Paths can also come from `LLAMA_DIR` and `PALITO_BIN`.

```bash
# Fixed MTP width N=3 (max_w=4, no adaptive window switching)
PALITO_BIN=/path/to/palito python3 run_matrix.py \
  --engines palito-mtp --models ad-iq3_s --caps 12 --skip accuracy concurrency --fixed-width 3

# Interleaved ABBA comparison between two palito binaries
python3 run_matrix.py --engines palito-mtp --models ad-iq3_s --caps 12 \
  --skip accuracy concurrency --fixed-width 3 \
  --ab /path/to/palito-a /path/to/palito-b --out /tmp/ab-run
```

Output in `results/qwen4-atomic/`:

- `raw/<engine>__<model>__<cap>g.json`: everything for one cell (command, engine version, GPU,
  `n_cpu_moe`, VRAM idle/peak, `loadavg_start`/`loadavg_end`, per-request timings, per-repeat
  `*_stats` with median/mean/min/max/stdev, every GSM8K and tool-call answer).
- `ab/<tag>__<engine>__<model>__<cap>g.json` and `ab_summary.json`: per-run JSONs and delta/noise
  table for `--ab` runs (kept separate from `raw/` so `plot.py` never collides keys).
- `calibration.json`: the `--n-cpu-moe` probes for llama.cpp.
- `logs/`: server logs for every run and calibration probe.
- `qwen4-atomic.png`: one row per model, C1 bars grouped by VRAM cap on the left, the
  concurrency lines at 16 GiB on the right (the layout of the original post).
- `summary.md` / `summary.json`: the table behind the chart, with VRAM and accuracy.

## Running the palito side

The palito engines are already in `engines.json`. Once the engine work in the plan has landed
(W1 multi-shard + IQ quants, W2 kernels, W3 expert offload, W4 MTP):

1. Build and install the binary from the branch that has it (`cargo build --release --features cuda`),
   or point `PALITO_BIN` at `target/release/palito`.
2. Check the MTP flag name. `engines.json` uses `--mtp` for `palito-mtp` as a placeholder;
   change the last element of its `cmd` to whatever W4 adds (for example a
   `--speculative-mtp 2` draft count, to match the post's `--spec-draft-n-max 2`).
3. Smoke test one cell:
   ```bash
   PALITO_BIN=../../target/release/palito python3 run_matrix.py \
     --engines palito --models ud-iq1_s --caps 16 --gsm8k-limit 20 --out /tmp/qwen4-smoke
   ```
   Check in the JSON that `within_cap` is true and that `c1.per_prompt[*].completion_tokens`
   is 512. palito has no `ignore_eos`; if a prompt stops early its tok/s is still valid, but
   say so in the comparison.
4. Full run, then re-plot (the chart picks up every engine found in `raw/`):
   ```bash
   python3 run_matrix.py --engines palito palito-mtp
   python3 plot.py
   ```
5. If `within_cap` is false, raise `cap_margin_mib` in the palito entries and rerun that cell.

## Choices that differ from, or are not stated in, the post

- Accuracy runs with thinking **off** by default (GSM8K max 1024 tokens, tool calls max 256),
  so 280 prompts finish in minutes. `--accuracy-thinking` turns it on (raise
  `--gsm8k-max-tokens` to 4096 or more then). The C1 and concurrency runs always use thinking on.
- Context 32768 shared by 8 slots in every cell; the post does not state its context.
- The concurrency aggregate includes prefill time (prompts are ~60–100 tokens, so it is small).
- `--spec-draft-n-max 2` for llama.cpp +MTP, as in the post.
