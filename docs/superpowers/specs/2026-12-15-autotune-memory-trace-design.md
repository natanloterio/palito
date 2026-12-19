# Auto-Tune In-Memory Footprint & Lifecycle Chart Harness

**Date:** 2026-12-15
**Status:** Approved

## Intent & Why

Verify and visualize how the Living Model runtime changes a model's live RAM footprint across realistic multi-turn execution: warmup at $100\%$ Vault precision, progressive $1\text{-bit}$ idle compression ($25\% \to 50\%$), compressed steady-state decode, partial recovery during domain-shift Vault auto-healing, and full restoration on reset.

## Goals & Non-Goals

### Goals
- Support progressive in-place demotion (`Untuned -> 25% -> 50%` cold blocks/experts), in-place full Vault restoration, and live block/expert telemetry inspection (`AutoTuneLiveStats`) on `CpuBackend` without reopening the model, releasing freed heap arenas back to the OS on Linux (`malloc_trim(0)`).
- Provide a standalone example binary `autotune-memory-trace` (`examples/autotune_memory_trace.rs`) that runs a 5-phase lifecycle on either a real GGUF model (`--model <path>`, auto-detecting local `Qwen3-0.6B` when omitted) or a deterministic `--synthetic` GGUF fixture.
- Record **Model Weight RAM (MiB)** (`weights_allocated_bytes`), **OS Process `VmRSS` (MiB)** (`/proc/self/status` on Linux), active cold block/expert ratios, and decode `tok/s` after every turn/event, emitting:
  1. `results/autotune_memory_timeline.svg` (zero-dependency light/dark SVG chart with phase bands and milestone annotations)
  2. `results/autotune_memory_timeline.json` (structured time-series trace)
  3. A compact ASCII timeline chart and table on stdout.

### Non-Goals
- External plotting dependencies (`matplotlib`, Python runtime requirements, or browser-only JS libraries).
- Mutating the base `.gguf` Vault file.

## Constraints

- Zero new crate dependencies in `Cargo.toml`; must compile cleanly under both default features and `--no-default-features`.
- Runs without `--auto-tune` remain untouched.
- Generated benchmark artifacts under `results/` remain untracked scratch outputs unless explicitly committed by the user.
