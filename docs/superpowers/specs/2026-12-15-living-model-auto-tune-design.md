# Living Model Runtime: Usage-Driven 1-Bit Auto-Tuning & Vault Auto-Healing

**Date:** 2026-12-15
**Status:** Approved

## Intent & Why

Local users routinely run general-purpose LLMs on focused personal workloads (such as Rust coding or English/Portuguese chat), leaving large fractions of Mixture-of-Experts (MoE) routed experts and dense FFN/attention channel groups underutilized. The Living Model runtime lets `palito` observe real execution paths with near-zero overhead, progressively quantize cold experts and cold $256$-column dense blocks to $1\text{-bit}$ in active memory to cut RAM footprint and accelerate matmuls, while preserving the untouched original model file on disk as a read-only Vault for instant full reset or surgical on-the-fly auto-healing when the user switches domains.

## Goals, Non-Goals & Anti-Goals

### Goals
- Keep the base `.gguf` file strictly read-only on disk (the **Vault**), storing runtime state in verifiable sidecars (`<model>.autotune.stats` and `<model>.autotune.overlay`, or under `PALITO_AUTOTUNE_DIR`).
- Collect MoE per-expert router hit counts and per-channel input activation second moments ($\sum x_j^2$) during normal inference with negligible latency overhead.
- Quantize bottom-percentile MoE experts and $256$-column dense blocks to $1\text{-bit}$ (packed sign bits + activation-weighted learned row-block and column `f16` scales) either via `palito tune <model>` or automatically at idle request boundaries under `--auto-tune`, immediately freeing the cold high-precision bytes from RAM.
- Support instant full restoration via `palito reset <model>` and automatic surgical restoration from the Vault on the fly if sliding-window telemetry detects a domain-shift traffic spike into a $1\text{-bit}$ region.

### Non-Goals (Phase 1 Scope)
- Native GPU (`CUDA` / `Metal` / `Vulkan`) $1\text{-bit}$ overlay shaders and `.palito` (`PLT1`/`PLT2`) container re-quantization are deferred to a separate Phase 2 GPU kernel plan so Phase 1 ships a complete, hardware-portable GGUF + CPU + CLI subsystem first.
- Quantizing embeddings (`token_embd`), normalization vectors, biases, MoE router gates (`ffn_gate_inp`), or the `output` LM head.

### Anti-Goals
- Never mutate or overwrite the user's original `.gguf` file.
- Never scatter per-element $1\text{-bit}$ and multi-bit weights inside the same inner loop (which causes SIMD/warp divergence and metadata bloat).
- Never crash an active generation turn if a sidecar write fails or the Vault file becomes temporarily unavailable during an auto-heal attempt.

## Constraints

- **Rust 2024 / `rustc 1.87+`**, zero new external crate dependencies; must compile cleanly with both default features and `--no-default-features`.
- Every GGUF quantization block size supported by `palito` (`1, 32, 64, 256`) divides `256`, so dense tuning operates strictly at `BIT1_BLOCK_COLS = 256` column-block boundaries on 2D matrices with `width >= 512` and `width % 256 == 0`.
- Runs without `--auto-tune` must execute the exact existing `CpuBackend` code paths with zero extra allocations, zero file checks, and identical `numerical_reservation_bytes`.
- Sidecar files must embed a `VaultFingerprint` (`file_bytes` + 64-bit FNV-1a hash of the first $64\text{ KiB}$) and be written atomically via temp-file rename.

## Approaches Considered

1. **Element-wise sparse bitmask mixed precision (Rejected):** Tracking individual weights breaks SIMD/GPU memory coalescing and spends $\ge 1\text{ bit/weight}$ on mask/index metadata alone, eliminating both memory and speed gains.
2. **Whole-file GGUF rewrite on disk (Rejected):** Rewriting multi-gigabyte model files on every tune pass risks data loss, doubles disk usage, and prevents fast surgical single-expert/single-block auto-healing.
3. **Read-Only Vault + Binary Sidecar Overlay over MoE Experts & Contiguous 256-Column Splits (Selected):** Keeps the base `.gguf` immutable, partitions dense matrices into contiguous `hot` GGUF sub-matrices + `cold` `Bit1Matrix` slabs (and MoE 3D tensors into per-expert `Hot(Tensor)` / `Cold(Bit1Matrix)` slots), frees cold RAM immediately, runs uniform SIMD loops on each partition, and restores individual cold experts or $256$-column blocks via targeted file-offset reads from the Vault.

## Key Design Decisions

1. **Vault + Sidecars:** `<model>.autotune.stats` (`PLTTEL01`) and `<model>.autotune.overlay` (`PLTOVL01`, $128\text{B}$-aligned payloads), redirectable via `PALITO_AUTOTUNE_DIR` for read-only model directories.
2. **4-Domain Activation Telemetry:** A Transformer layer's $7$ projections share $4$ input vectors (`AttnNorm`, `AttnOut`, `FfnNorm`, `FfnDown`). Recording $\sum x_j^2$ on those $4$ vectors plus MoE router hits captures exact channel second moments for all $7$ matrices in $< 0.1\%$ of matmul FLOPs, flushed asynchronously off the token path.
3. **Rank-1 Scaled `Bit1Matrix` (`~1.07 bpw`):** $\hat{W}_{r,c} = \alpha_{r, \lfloor c/256 \rfloor} \cdot S_{r,c} \cdot \gamma_c$, fitted via 2-step activation-weighted alternating least squares. At runtime, $\tilde{x}_c = \gamma_c x_c$ folds into the input vector before the row loop so inner dot products remain pure sign-bit accumulations (`AVX2` + portable scalar).
4. **CLI & Auto-Heal Policy:**
   - `--auto-tune` flag on `run`, `chat`, `serve`, `generate`, and `bench`.
   - `palito tune <MODEL> [--percentile 25] [--min-tokens 1024] [--json]`
   - `palito reset <MODEL> [--keep-stats] [--json]`
   - Sliding-window spike detector (`heal_window_tokens = 128`, `heal_spike_ratio = 2.0` over layer median) triggers surgical Vault reads to promote spiked $1\text{-bit}$ experts or $256$-column blocks back to original GGUF precision on the fly.
