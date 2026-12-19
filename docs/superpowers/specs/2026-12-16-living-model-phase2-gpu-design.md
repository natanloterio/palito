# Living Model Phase 2: Native CUDA GPU 1-Bit Overlays & Decoupled MoE/Dense Policy

**Date:** 2026-12-16
**Status:** Approved

## Intent & Why

Phase 1 delivered the Living Model runtime on CPU (`PLTTEL01` telemetry, `PLTOVL01` 1-bit overlays, idle tuning, and surgical Vault auto-healing), and 5-minute soak testing on `Qwen3-30B-A3B` ($30\text{B}$ MoE) revealed that MoE routed experts tolerate $65\%\text{–}85\%$ 1-bit compression while serial dense attention ($Q, K, V, O$ across $48$ layers) requires a much gentler ceiling ($\le 25\%$). Phase 2 brings the full Living Model lifecycle natively to **NVIDIA GPUs (`--backend cuda --auto-tune`)**—shrinking active **VRAM** on load and during idle tuning, running fast warp-parallel `Bit1` CUDA kernels, and auto-healing in VRAM—while decoupling MoE vs. dense target percentiles.

## Goals & Non-Goals

### Goals
- **Decoupled MoE / Dense Compression Policy (`TunePolicy` & CLI):** Add `moe_bottom_percentile: Option<u8>` and `dense_bottom_percentile: Option<u8>` (CLI flags `--moe-percentile` and `--dense-percentile` on `palito tune` and `autotune-memory-trace`) so MoE models can aggressively compress cold experts without degrading dense attention layers.
- **Zero-Peak VRAM Overlay Loading on CUDA:** When opening a `.gguf` model with `--backend cuda --auto-tune` and a verified `.autotune.overlay`, upload **only** hot 256-column blocks / hot MoE experts as GGUF `DeviceTensor`s and cold regions as `CudaBit1Matrix` ($\approx 1.07\text{ bpw}$), immediately reducing physical VRAM usage from startup.
- **Native CUDA `Bit1` Kernels & Device Telemetry (`src/cuda/autotune.cu`, `src/cuda/autotune.rs`):**
  - Execute `CudaBit1Matrix` ($256$-column dense splits and per-expert MoE slabs) via NVRTC CUDA kernels (`bit1_gather_blocks_f32`, `bit1_matmul_add_f32`, `bit1_moe_gate_up_swiglu_f32`, `bit1_moe_down_f32`).
  - Accumulate 4-domain channel energy ($\sum x_j^2$) and MoE router hit counts in small device buffers with zero per-token D2H synchronization, syncing to `TelemetryStore` only at `heal_window_tokens` / request boundaries.
- **Live VRAM Idle Tuning, Auto-Healing & Reset:** Free cold GGUF `CudaSlice<u8>` device allocations on idle tune (`weights_allocated_bytes` and `cuMemGetInfo` free VRAM improve immediately), surgically restore spiked experts/blocks from `VaultReader` to VRAM on domain shifts, and support `--backend cuda` in `examples/autotune_memory_trace.rs` (recording real GPU VRAM alongside `weights_allocated_bytes`).

### Non-Goals
- Multi-slot (`--parallel > 1`) concurrent server auto-tuning on CUDA (`--parallel > 1` with `--auto-tune` is explicitly rejected in Phase 2; single-slot `run`, `chat`, `serve`, `generate`, `bench` are supported).
- `.palito` (`PLT1`/`PLT2`) container re-quantization and Apple `Metal` / `Vulkan` shader overlays (deferred to Phase 2B).

## Constraints
- Runs without `--auto-tune` (`CudaOptions::auto_tune == None`) must keep `CudaBackend`'s exact existing code paths, `CudaGraph` capture, `EAGLE-3`, and VRAM reservations 100% untouched.
- Base `.gguf` Vault remains strictly read-only; sidecar formats (`PLTTEL01` v1 and `PLTOVL01` v1) remain 100% compatible between `--backend cpu` and `--backend cuda` (an overlay tuned on CPU loads directly on CUDA and vice versa).
- When `CudaOptions::auto_tune.is_some()`, disable `decode_graph` and `eagle3` capture so dynamic VRAM buffer swaps during idle tune and auto-heal never leave stale device pointers inside captured CUDA graphs.
