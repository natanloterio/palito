# Native SoloSpec LoRA Speculative Decoding in Palito

**Date:** 2026-12-16
**Status:** Approved

## Intent & Why

Autoregressive LLM decoding at batch size $1$ is memory-bandwidth bound, while traditional speculative decoding (`EAGLE-3`, draft-target pairs, `MTP` heads) requires a separate draft model or dedicated multi-token head weights and often a second KV cache. NVIDIA's **SoloSpec** turns a frozen target LLM into its own parallel block-diffusion drafter using a small low-rank adapter (`LoRA`, typically $33\text{M}\text{–}368\text{M}$ parameters on attention/recurrent projections) over the **exact same base weights and single KV cache**:
- **Draft pass (`LoRA` enabled):** Proposes a $32$-token block in one forward pass with bidirectional attention inside the draft block, seeded by the pending token, a family `[MASK]` token, and top-$8$ soft-embedding carryover from the previous round's unused verifier logits.
- **Verify pass (`LoRA` disabled):** Scores the drafted chain or `LiteTree` candidate tree in one causal forward pass using the untouched base model, preserving the exact target distribution and committing only accepted KV rows.

Palito's CUDA attention (`attention.cu`) and `PagedKvArena` (`paged_kv.cu`) already evaluate arbitrary $64 \times 64$ `[u64; 64]` visibility bitmasks (`MAX_TREE_NODES = 64`), allowing both Two-pass bidirectional $32$-token drafting and future One-pass $64$-row packed verify+draft without rewriting FlashDecoding.

## Goals, Non-Goals & Anti-Goals

### Goals
- Expose `--solospec <DIR_OR_HF_REPO>` (`PALITO_SOLOSPEC`) across `palito run`, `palito chat`, `palito serve`, `palito generate`, and `palito bench`, plus `EngineOptions::solospec`.
- Load standard Hugging Face PEFT SoloSpec checkpoints (`adapter_config.json` + `adapter_model.safetensors`, optional `manifest.json` and `litetree/{config.json,head.safetensors}`) as FP16 (`f16`) device sidecars alongside any quantized `.gguf`, `.palito` (`PLT1`), or `PLT2` base model without modifying or re-quantizing base weights.
- Implement Two-pass $M = 32$ bidirectional drafting with top-$8$ soft-embedding **Prediction Carry**, optional **LiteTree** $32$-node tree construction, causal `SpecTree` verification with `LoRA` disabled, and exact KV / recurrent-state rollback.
- Build CUDA LoRA kernels (`solospec_lora_down_f16_k` + `solospec_lora_up_add_f16_k`) and soft-embedding kernels (`solospec_soft_embed_f32_k`) with explicit `[row_start, row_end)` row bounds so One-pass $M = 64$ packed verify+draft (`0..32` base verify + `33..64` LoRA draft) reuses the exact same kernels when checkpoints ship.
- Guard split GPU+CPU MoE offloading during the draft pass ("lossy drafting") by clamping cold CPU-resident experts out of draft routing so drafting never stalls on DDR5/PCIe cold expert reads while verification remains $100\%$ exact.
- Automatically bypass SoloSpec and fall back to standard autoregressive decoding (with `LoRA` off) on individual requests that enable JSON/grammar constraints, repetition/presence/frequency penalties, or host-logit sampling.

### Non-Goals (Phase 1 Scope)
- Apple Metal (`--backend metal`) and Vulkan (`--backend vulkan`) SoloSpec shader pipelines (deferred to Phase 2 for $8\text{ GB}$ MacBook support once CUDA parity and checkpoints settle).
- Multi-slot (`--parallel > 1`) batched SoloSpec execution and One-pass $M = 64$ scheduler activation (checkpoints not yet published upstream; kernel interfaces are `[row_start, row_end)` ready).
- On-device LoRA training inside Palito (adapters are trained via `NVlabs/SoloSpec` PyTorch / Model Optimizer recipes).

### Anti-Goals
- Never merge LoRA weights into quantized base tensors (which would introduce quantization drift and break lossless verification).
- Never allocate a second KV cache for drafting; draft KV writes must share the trailing $M \le 64$ scratch region of the active sequence cache and rewind cleanly before verification.
- Never return HTTP 400 from `palito serve` when a client sends `response_format` / tool grammars or repetition penalties against a `--solospec` server; seamlessly decode that request autoregressively on the frozen base model.

## Constraints

- **Rust 2024 / `rustc 1.87+`**, zero new external crate dependencies in `Cargo.toml`; must compile and pass unit tests under both default features and `--no-default-features`.
- Base modelruns without `--solospec` must execute identical existing code paths with zero extra device memory allocations and zero kernel launch changes.
- `SOLOSPEC_BLOCK_LEN = 32`, `SOLOSPEC_CARRY_TOPK = 8`, `MAX_TREE_NODES = 64`.
- Passing `--solospec` with a non-CUDA backend (`cpu`, `vulkan`, `metal`, `reference`), `--parallel > 1`, or alongside `--speculative-window > 0` / an embedded EAGLE-3 head must fail explicitly with `Error::Invalid` (or disable auto-EAGLE-3 in favor of explicit `--solospec`).

## Approaches Considered

1. **Merge/Unmerge LoRA into Base Weights Each Pass (Rejected):** Quantized `GGUF` (`Q4_K`, `IQ1_S`), `PLT1` (`QTIP`), and `NVFP4` weights cannot be losslessly mutated and restored at sub-millisecond decode granularity.
2. **CPU-Side Soft Embedding + Separate Draft KV Buffer (Rejected):** Copying `[32, d_model]` embeddings over PCIe every round and maintaining a duplicate KV cache wastes VRAM and adds host syncs on every block.
3. **Device FP16 LoRA Sidecar + Row-Selective Additive Projections + Shared Trailing-Block KV Rewind (Selected):** Stores $(A, B)$ in compact device `f16`, computes `[32, d_model]` prediction-carry soft embeddings on GPU directly from the base embedding table, runs bidirectional $M = 32$ drafting with `[0xFFFF_FFFF; 32]` attention mask, rewinds `position` (and hybrid recurrent state) before causal `LoRA`-off verification, and clamps split-MoE draft routing to GPU-resident experts.

## Key Design Decisions

1. **PEFT Safetensors Loader (`palito::solospec`):** Zero-dependency parser for `adapter_config.json` (supporting both list `target_modules` like `["o_proj", "out_proj"]` and regex `target_modules` like `^model\.language_model\.layers\.[0-9]+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$`), `adapter_model.safetensors` (`F32`/`BF16`/`F16` $\to$ `f16`), optional `manifest.json`, and optional `litetree/{config.json,head.safetensors}`. When `--hub` is enabled and the argument is a `<org>/<repo>` ID rather than an existing directory, resolves/downloads snapshot files into Palito's Hugging Face cache.
2. **Mask Token & Prediction Carry:** Resolves `mask_token_id` from `manifest.json` if present, else probes `["<|fim_pad|>", "<mask>", "<|mask|>", "<unused0>"]` in the base tokenizer. Suppresses `mask_token_id` in both draft argmax and carry top-$8$ softmax (`-inf`). Shifts unverified verifier rows `count .. width - 1` into next-round draft positions `1 .. 1 + carry_length` (`carry_length = width.saturating_sub(count + 1)`).
3. **Row-Selective NVRTC Kernels (`src/cuda/solospec.cu`):**
   - `solospec_lora_down_f16_k`: computes `tmp[m - row_start, r] = dot(x[m, :], A[r, :])` for `m in [row_start, row_end)`.
   - `solospec_lora_up_add_f16_k`: accumulates `y[m, o] += scale * dot(tmp[m - row_start, :], B[o, :])` with `scale = lora_alpha / r` (or `lora_alpha / sqrt(r)` when `use_rslora`).
   - `solospec_soft_embed_f32_k` & `solospec_suppress_and_topk8_k`: keep draft input preparation and carry extraction $100\%$ on GPU.
4. **Hybrid & Split-MoE Safety:** Snapshots/restores recurrent conv/SSM state around the draft pass when present, and passes a `draft_gpu_only_experts` flag to split-MoE layers during drafting so cold CPU experts are masked out before top-$k$ selection.
5. **CLI & Seamless Engine Fallback:** `Engine` routes greedy/eligible requests through `Executor::generate_streaming` $\to$ `CudaBackend::sample_tokens_streaming` (`sample_solospec_tokens`), while constrained/penalized requests automatically take `Executor::generate_constrained` where `evaluate` runs single-token base decoding with `LoRA` disabled.
