# Design: Dense Model Layer-by-Layer Offloading (GPU + Pinned RAM + SSD)

Date: 2026-12-14
Branch: `feat/dense-layer-offload`
Status: Proposed (awaiting approval)

## Intent & Why

Today, Palito's CUDA backend (`src/cuda.rs`) is all-or-nothing: if model weights + KV cache + workspace exceed the available VRAM budget (`admit()`), CUDA initialization fails and Palito falls back 100% to CPU. This prevents running large dense GGUF models (e.g., 70B+ or large `Q8_0` builds) on consumer 12–32 GiB GPUs like an RTX 5090.

This design introduces **automatic 3-tier layer-by-layer offloading (VRAM → Pinned RAM → SSD)** for dense GGUF models, keeping 100% of compute on the GPU via **double-buffered asynchronous PCIe streaming**.

This is **Project 1 of 3** in the Palito hybrid-offload roadmap:
1. Dense layer-by-layer offloading (this design)
2. MoE adaptive Expert Cache (GPU + RAM + SSD) for GGUF MoEs
3. Native GGUF MTP + adaptive Prompt Lookup speculative decoding

## Goals

- Run dense GGUF models larger than VRAM (and larger than VRAM + RAM) on CUDA without falling back to CPU.
- Keep **100% of attention, MLP, and KV-cache compute on the GPU** (no CPU/GPU backend switching mid-forward pass).
- Overlap PCIe transfer of layer `L+1` with GPU compute of layer `L` using a dedicated `dma_stream` and 2 ping-pong VRAM staging buffers.
- Automatically determine `gpu_layers` (resident in VRAM) and `ram_layers` (resident in pinned host RAM), with overflow layers streamed from SSD via `Storage::DeferredPacked`.
- Preserve **zero overhead** when a model fits entirely in VRAM (`gpu_layers == total_layers`).
- Maintain bit-exact / logit-gate parity with the full-VRAM CUDA path.

## Non-Goals

- MoE expert-level caching (covered in Project 2).
- Desktop/TUI/UX changes.
- CPU-side execution of offloaded layers.
- Vulkan/Metal offloading (CUDA first; architecture should stay clean for future backends).

## Anti-Goals

- Regressing single-slot or multi-slot performance when a model fits in VRAM.
- OOMing host RAM when a model exceeds RAM (must spill to SSD tier cleanly).
- Duplicating CUDA kernel code for offloaded vs. resident layers (kernels should receive identical device pointers whether pointing into a resident layer or a staging slot).

## Constraints

- Must work directly on standard single-file and multi-shard split GGUFs (no conversion required).
- Must respect existing VRAM headroom reservation (`2 GiB` in `admit()`) and `--fit-context` behavior.
- Must work for both prefill (`batch`/`prefill`) and single-token / batched-slot decode.

## Approaches Considered

### Approach A — GPU + CPU Split by Layer (`llama.cpp -ngl` style)
- Layers `0..gpu_layers` run on CUDA; layers `gpu_layers..total` run on CPU.
- **Trade-off:** Simpler, but long-context prefill and cold layers are bottlenecked by CPU compute, and activations/KV must cross between CUDA and CPU backends.

### Approach B — Double-Buffered PCIe Layer Streaming (Selected)
- Layers `0..gpu_layers` stay resident in VRAM.
- Layers `gpu_layers..ram_layers` live in **pinned host RAM** (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_PORTABLE`); layers `ram_layers..total` stay on **SSD** (`Storage::DeferredPacked`, read into a reusable pinned bounce buffer).
- Two VRAM staging slots (`staging[0]`, `staging[1]`), each sized to the largest offloaded layer, alternate via `dma_stream` + `CudaEvent`:
  - While `compute_stream` executes layer `L` in `staging[L % 2]`, `dma_stream` asynchronously copies layer `L+1` into `staging[(L + 1) % 2]`.
  - Before `compute_stream` starts layer `L`, it waits on `dma_done[L % 2]`.
  - Before `dma_stream` overwrites `staging[slot]`, it waits on `compute_done[slot]`.
- **Why selected:** On PCIe Gen5 x16 (RTX 5090), PCIe bandwidth (~50–60 GB/s) keeps Tensor Cores fed during prefill and delivers competitive decode without leaving the GPU or duplicating kernels. The `dma_stream` + pinned-memory + staging infrastructure also directly serves Project 2 (MoE).

## Architecture Overview

### 1. Memory Tiers & Auto-Sizing
At CUDA model load (`src/cuda.rs`):
1. Compute non-layer fixed VRAM cost: `token_embd` (or keep off-GPU if needed), `output_norm`, `output` (`lm_head`), KV cache, and workspace.
2. If all layers fit in `vram_budget`: **fast path** (`offload = None`, zero overhead, identical to today).
3. Otherwise:
   - Reserve `2 * max_layer_bytes` in VRAM for the two ping-pong staging buffers.
   - Assign `gpu_layers` = max prefix of layers `0..gpu_layers` whose weights fit in `vram_budget - fixed_bytes - 2 * max_layer_bytes`.
   - For remaining layers `gpu_layers..total`:
     - Query available host RAM (e.g., `/proc/meminfo` `MemAvailable` on Linux, preserving a configurable safety margin, e.g., 4 GiB).
     - Place as many layers as fit into **Tier 2 (Pinned Host RAM)** (`cuMemHostAlloc`); fall back to pageable host RAM if pinned allocation hits OS `mlock`/ulimit limits.
     - Keep any remaining layers in **Tier 3 (SSD)** as `Storage::DeferredPacked` slices, reading into a double-buffered host bounce buffer on a background reader thread (or synchronously before H2D) during streaming.
4. Optional CLI / env override: `--gpu-layers <N>` / `PALITO_GPU_LAYERS=<N>` to force a specific resident layer count (useful for testing and benchmarking).

### 2. Layer Storage Representation
- Each dense layer's packed weight matrices (`wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`, plus small 1D norms kept resident in VRAM) are stored in a single contiguous byte slab per offloaded layer so each layer transfers in **one `cuMemcpyHtoDAsync`** call (with precomputed byte offsets for each weight matrix inside the slab).
- Resident layers (`0..gpu_layers`) use the existing device allocations unchanged.
- Offloaded layers (`gpu_layers..total`) bind their weight views to `staging[slot].base_ptr + offset` right before launching the existing CUDA kernels.

### 3. Execution Pipeline (Prefill & Decode)
- Before layer `gpu_layers` starts (e.g., while `compute_stream` is finishing layer `gpu_layers - 1`), kick off `prefetch_layer(gpu_layers, slot = 0)` on `dma_stream`.
- For each offloaded layer `l` in `gpu_layers..total`:
  - `slot = (l - gpu_layers) % 2`
  - `compute_stream.wait(dma_done[slot])`
  - If `l + 1 < total`, kick off `prefetch_layer(l + 1, 1 - slot)` on `dma_stream` (waiting on `compute_done[1 - slot]`).
  - Run the exact same layer attention + MLP kernels using `staging[slot]` weight pointers.
  - Record `compute_done[slot]` on `compute_stream`.

### 4. Verification Plan
- Unit tests for tier sizing (`gpu_layers`, `ram_layers`, SSD spill) and slab offset packing.
- Parity test: run a small dense GGUF with `--gpu-layers 0` and `--gpu-layers 2` and assert logit parity (`max_abs_diff < 1e-4`) against full-VRAM execution.
- Real-world benchmark on RTX 5090 with `Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf` forced to partial offload (`--gpu-layers 16`, `--gpu-layers 32`) to measure PCIe streaming tok/s and prefill speed.

## Left to the Builder

- Exact struct names and module placement (e.g., `src/cuda/layer_offload.rs`).
- Whether Tier 3 (SSD) prefetch uses a single worker thread or synchronous `pread` into a pinned host buffer before `cuMemcpyHtoDAsync`.
- Graceful fallback from `cuMemHostAlloc` to pageable host memory if pinned allocation fails.
