# Qwen4-35B-A3B Atomic protocol: llama.cpp baseline (2026-12-18)

Harness and method: `benchmarks/qwen4-atomic/README.md`. Chart: `qwen4-atomic.png`. Table:
`summary.md`. Everything per cell: `raw/*.json`. `--n-cpu-moe` probes: `calibration.json`.

- llama.cpp commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d` (the post's commit), CUDA 12.8, sm_120.
- RTX 5090 32 GiB, 125 GiB DDR5. Context 32768 shared by 8 slots, flash attention on.
- VRAM cap emulated with `--n-cpu-moe`; every cell's measured peak stayed under its cap.
- +MTP: `--spec-type draft-mtp --spec-draft-n-max 2`.

## C1 decode tok/s (thinking on, 512 tokens, mean of 4 prompts, median of 3 runs each)

| model | engine | 8 GiB | 12 GiB | 16 GiB |
|---|---|---|---|---|
| UD-IQ1_S | llama.cpp | 92.4 (ncmoe 18) | 214.2 (ncmoe 0) | 205.3 (ncmoe 0) |
| UD-IQ1_S | llama.cpp +MTP | 81.7 (ncmoe 24) | 277.2 (ncmoe 0) | 272.7 (ncmoe 0) |
| AD-IQ3_S | llama.cpp | 43.1 (ncmoe 32) | 63.7 (ncmoe 21) | 107.9 (ncmoe 9) |
| AD-IQ3_S | llama.cpp +MTP | 50.6 (ncmoe 35) | 71.6 (ncmoe 23) | 111.9 (ncmoe 12) |

## Concurrency at 16 GiB, aggregate tok/s (median of 3)

| model | engine | C1 | C2 | C4 | C8 |
|---|---|---|---|---|---|
| UD-IQ1_S | llama.cpp | 213.9 | 315.7 | 473.2 | 554.1 |
| UD-IQ1_S | llama.cpp +MTP | 259.1 | 423.8 | 389.7 | 562.4 |
| AD-IQ3_S | llama.cpp | 111.2 | 151.2 | 160.4 | 215.5 |
| AD-IQ3_S | llama.cpp +MTP | 112.6 | 139.3 | 155.9 | 186.2 |

## Accuracy at 16 GiB (thinking off)

| model | engine | GSM8K 250 | tool calls 30 |
|---|---|---|---|
| UD-IQ1_S | llama.cpp | 242 (96.8%) | 29 |
| UD-IQ1_S | llama.cpp +MTP | 241 (96.4%) | 30 |
| AD-IQ3_S | llama.cpp | 240 (96.0%) | 30 |
| AD-IQ3_S | llama.cpp +MTP | 241 (96.4%) | 29 |

## Reading these numbers

- UD-IQ1_S fits whole on the GPU at 12 and 16 GiB (10.8 GiB, 11.8 GiB with MTP), so those two
  columns are the same configuration; the difference between them is run-to-run noise.
- At 8 GiB MTP is slower for UD-IQ1_S: the MTP layer and its draft context take ~1 GiB, which
  pushes 6 more layers of experts to the CPU (24 instead of 18).
- MTP helps at C1–C2 and stops helping from C4 up, where the batch already keeps the GPU busy.
- Other sessions were compiling palito on the same machine during the runs (load average 5–11).
  The cells with experts on the CPU and the C8 runs are the most affected: the three UD-IQ1_S
  C8 runs without MTP gave 534, 706 and 554 tok/s. Medians are reported; every run is in the
  raw JSON (`decode_tok_s_runs`, `aggregate_tok_s_runs`). Rerun on a quiet machine before
  quoting C8 numbers.
- The two models answer GSM8K the same within noise (240–242 of 250), and MTP does not change
  accuracy, as expected for greedy speculative decoding.
