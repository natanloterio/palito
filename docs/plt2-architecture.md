# `.palito v2` (`PLT2`) Architecture & Tier 1–3 Runtime Guide (experimental)

> **Status: experimental.** PLT2 is a research prototype. Most of what this guide describes is not usable from the `palito` CLI yet, and the numbers in it are design targets, not measurements. Use PLT1 (`.palito` v1) or GGUF for real work.
>
> What works today (checked on an RTX 5090, December 2026):
>
> - `palito convert --codec nvfp4` converts llama, qwen3 and qwen3moe GGUF models.
> - Those files load and run on **CUDA only**. Vulkan, CPU and Metal refuse them.
> - Dense models give coherent output but are slow: Qwen3-8B decodes at 38.5 tok/s, against 343 tok/s for the same model as PLT1. The NVFP4 file (6.83 GB) is also larger than the Q6_K GGUF (6.73 GB).
> - qwen3moe files run, but a full 30B model has not been checked end to end. This path has no expert offload, so the whole file must fit in VRAM.
>
> What is not usable yet: everything in Tier 2 and Tier 3 (EB-MTP, FastMtpHead, Split-MoE, Zero-Copy DDR5 KV, GatedDeltaNet, MLA, Engram, DeltaStateCheckpointer) exists only in the runtime's tests. The converter can't write those layers and the file loader refuses them. The T-MAC CPU path and `palito pull --optimize-host` do nothing: the command writes a cache that no code reads. Block-TEAL is switched off in the CLI backend.
>
> None of the headline figures below (SQNR gain, routing flip rate, KL divergence, stall and retrieval latencies, CPU bandwidth) has a benchmark or result file behind it in this repository.

`PLT2` (`PALITO2\0`, `PLT2_VERSION = 2`) extends `PLT1` into a dual-ISA, hybrid-topology container and runtime co-designed for **NVIDIA Blackwell (`sm_120a`, RTX 5090)** and **modern x86_64 / ARM CPUs (`AVX2 + FMA + AVX-VNNI`, `NEON`)**. All existing `PLT1` (`PALITO1\0`) bundles remain 100% supported.

---

## 1. Overview by Tier

### Tier 1 — Zero-Retraining RTX 5090 (`sm_120a`), Paged `K4V4` KV & Dual-ISA CPU

*Partly usable: NVFP4 conversion and CUDA decode for dense and MoE GQA models. The CPU parts are not reachable.*

- **Blackwell Native `Codec::NvFp4Blk16 (20)` (`src/nvfp4.rs`, `src/cuda/nvfp4.{cu,rs}`):**
  - Encodes weights in 4-bit `E2M1` nibbles with 16-element `UE4M3` microscaling factors (`4.50 bpw`, `+4.53 dB` higher SQNR than `QtipHybQ5 3.0 bpw`).
  - NVRTC automatically compiles with `--gpu-architecture=compute_120a` on Blackwell (`compute_cap == (12, 0)`), dispatching zero-spill `cvt.rn.f16x2.e2m1x2` Warp-GEMV for `M = 1..4`, `W4A16` MMA for `M = 8..64` verification, and native `OMMA.SF.16864` (`W4A4`) Tensor Cores for large-`M` prefill.
- **Tail-Weight Compression (`Codec::RouterFp16 = 22`, `Codec::LmHeadTwoStage = 23`):**
  - `RouterFp16` folds `R_1` + `FWHT-256` (not `ffn_norm`, which stays a runtime vector) into 10-bit-mantissa `FP16` (`0.000%` Top-8 routing flip rate vs `F32`, halving router traffic).
  - `LmHeadTwoStage` runs a fast Stage-1 `NVFP4` full-vocabulary scan followed by an exact Stage-2 `FP16` dot-product rescore on the `Top-256` candidates (`100%` Top-1/Top-5 recall, `8×` lower KL divergence than `Q6_K`).
- **Lossless SwiGLU Channel-Sorting `P` + `Block-TEAL` (`K_BLK = 16`):**
  - Keeps `R_1` Hadamard rotation on the residual stream (`QKV`, `Gate+Up`), leaves the SwiGLU intermediate unrotated, and sorts channels offline by magnitude (`W_gate P`, `W_up P`, `P^T W_down`) so `K_BLK = 16` skips entire cold `128 B` GDDR7 lines and `> 4 KiB` CPU pages.
- **`DualStateArena` Pool A (`src/cuda/paged_kv.{cu,rs}`):**
  - 16-token paged KV blocks with inline warp-register `FWHT-128` key rotation (`K4V4Hadamard` = `544 B/tok/layer`, `3.76×` compression; `Fp8E4M3Hadamard` = `1.88×`), optional `64`-token exact `FP16` hot-tail ring, sequential-extent CoW page allocator, and chained 64-bit `RadixPrefixTable` for instant multi-turn `opencode` prefix reuse.
- **Dual-ISA `T-MAC` CPU LUT & `8 MiB` Hybrid-Core Dispatcher (`src/cpu/tmac.rs`):**
  - `palito pull <model> --optimize-host` transcodes eligible `.palito` tensors into Full-M `K_BLK = 16` `vpshufb` (`AVX2`) / `tbl` (`NEON`) bit-plane slabs under `~/.cache/palito/isa/`.
  - `HybridCpuDispatcher` disables SMT siblings and dispatches `< 8 MiB` payloads strictly to physical **P-cores** (`8P`) and `>= 8 MiB` payloads to **`P + E` physical cores** via lock-free atomic tile stealing (`54.45 GB/s` sustained on dual-channel DDR5).

### Tier 2 — Lossless `EB-MTP` (`E_max = 24`) & `>32 GiB` Hybrid VRAM/DDR5 Execution

*Not usable yet: tests only.*

- **Two-Tier Expert-Budgeted Multi-Token Verification (`src/speculative.rs`, `src/cuda/eb_mtp.rs`):**
  - Solves the MoE speculative fanout explosion (`38–42` union experts on `M=8`) by pre-pruning candidate trees via `TokenExpertCache` and enforcing an in-layer `uint4` 128-bit active-expert union cap (`DEFAULT_MOE_EXPERT_BUDGET = 24`) while always protecting root node `0` (100% lossless under both `verify_greedy` and SpecInfer `verify_stochastic`).
  - Cold-miss budgeting is cache-aware: `MoeExpertCache` (`src/cuda/moe_cache.rs`, Zipfian frequency with TinyLFU admission and `L -> L+1` router-probe prefetch) keeps a 384-bit `[u64; 6]` VRAM-resident expert mask, so verification counts only experts that would miss VRAM against the budget, for models with up to 384 experts.
  - Includes `FastMtpHeadRuntime` (`SectionKind::FastMtpHead = 12`) sharing `PagedKvArena` pages with zero duplicate draft KV allocation, lifting auto-speculation up to `EB_MTP_MAX_AUTO_CONTEXT = 65,536`.
- **Concurrent Split-MoE & Zero-Copy Paged DDR5 KV (`src/cpu/vnni_moe.rs`, `src/cuda/split_memory.rs`):**
  - `SplitMoeLayerRuntime` overlaps GDDR7 `NVFP4` hot experts with `8P`-pinned `AVX-VNNI` (`_mm256_dpbusd_avx_epi32`) DDR5 cold experts over pinned PCIe 5.0 `8 KiB` hidden-state buffers.
  - `ZeroCopyPagedKvPool` stores `64`-token pages in device-mapped DDR5 (`CU_MEMHOSTALLOC_DEVICEMAP`) paired with L2-resident `INT8+FP16` page centroids in GDDR7 for `< 25 µs` `Top-B` exact retrieval across `128k–512k` contexts.

### Tier 3 — `PLT2` Typed `LayerGraphIr`, `3:1 Gated-DeltaNet` & `Engram` Memory

*Not usable yet: tests only. The file loader refuses every layer type other than GQA softmax attention with a dense or sparse MoE FFN.*

- **Typed Operator-Graph Hybrid Runtime (`src/plt2.rs`, `src/cuda/plt2_runtime.rs`):**
  - Replaces `PLT1`'s fixed 7-projection layer lock-in with `SectionKind::LayerGraphIr`, supporting arbitrary mixes of `SeqMixerKind::{GqaSoftmax, GatedDeltaNet, AbsorbedMla, SlidingWindowGqa}` and `FfnKind::{DenseSwiGlu, SparseMoe, SharedPlusSparseMoe}` with captured `CudaGraph` decode replay.
  - Keeps `GatedDeltaNet` `[n_v_heads, state_dim, state_dim]` recurrent states in L2-resident `BF16` (`36 MiB` for 36 layers inside RTX 5090's `96 MiB L2`), executes `C = 64` linear-time WY chunkwise prefill, and pairs `PagedKvArena` with `DeltaStateCheckpointer` (`4,096`-token async pinned-DDR5 ring snapshots) for exact multi-turn prefix restoration across hybrid layers.
- **Token-ID Deterministic `Engram` DDR5 Conditional Memory (`src/cuda/engram.rs`):**
  - Tiered storage (`src/cuda/engram_store.rs`): a row-level L1 cache in front of a batched `io_uring` backing store, with retry and desync handling.
  - Resolves rolling `N = 3` N-gram buckets at `t = 0` from input token IDs before Layer 0 begins, streams rows over a non-blocking PCIe 5.0 `dma_stream` overlapped with early GPU layers, and applies context-gated residual injection at `inject_layers` with `< 1 µs` net stall.

---

## 2. CLI Commands

```sh
# Convert a GGUF model into a single-file PLT2 NVFP4 bundle (llama, qwen3, qwen3moe; CUDA only):
palito convert \
  --input models/Qwen3-30B-A3B-Q6_K.gguf \
  --codec nvfp4 \
  --output models/qwen3-30b-a3b-plt2.palito

```
