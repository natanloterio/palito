# Metal PLT1 Support + FP16 KV & Working-Set Auto-Context Design

## Intent & Why
Bring the Apple Metal backend (`src/metal.rs`, `src/metal/shaders.metal`) to `PLT1` parity with CUDA, CPU, and Vulkan, and fix Metal's default memory footprint so a ~3.7 GiB `PLT1` Qwen 8B model runs smoothly out of the box on an 8 GB MacBook without swap thrashing.

## Goals
1. **PLT1 support on Metal** (Phase 1):
   - Remove `crate::plt1::reject_on_backend(path, "Metal")` from `src/metal.rs`.
   - Switch `MetalBackend::open` from `Weights::open` to `Weights::open_deferred` + streaming upload into `StorageModeShared` Metal buffers, eliminating the 2× load-time unified-memory spike.
   - Stream `PLT1` `HYB_Q5` / `Qtip` tensors directly into Metal buffers, supporting `r1_signs` (256-point Hadamard), `folded_rmsnorm`, and both dense and MoE layers (mirroring `src/vulkan.rs`).
   - Add MSL compute kernels in `src/metal/shaders.metal` for `HYB_Q5` matvec/matmul (decode + prefill) and R1 Hadamard transform.
2. **FP16 KV cache + working-set auto-context capping** (Phase 2):
   - Store Metal KV cache buffers in `half` (FP16) instead of `float` (FP32), cutting KV memory in half (`kv_elements * 2` bytes per K/V tensor).
   - Update `cache_kv`, `cache_kv_batch`, `attention`, and `attention_batch` in `src/metal/shaders.metal` to read/write `device half *` KV buffers while keeping accumulation in `float`.
   - Query `device.recommended_max_working_set_size()` in `open_metal` / `MetalBackend::open`, reserve OS headroom, and auto-cap default `context_tokens` (when not explicitly overridden by `--context`) so `weights + kv + workspace + logits` fits inside the working-set budget.

## Non-Goals / Anti-Goals
- No `PLT2` support on Metal in this change.
- No SSD-to-RAM hybrid layer streaming in this change (separate follow-up if needed for models larger than RAM).
- Do not regress existing GGUF Metal tests or greedy-token parity with CPU.

## Constraints
- Local dev machine is Linux; Metal compilation and runtime tests execute on macOS CI (`macos-latest` in `.github/workflows/cli-bundles.yml` and `release.yml`).
- Keep MSL kernels compatible with Apple Silicon Metal (MSL 2.x+, `simd_sum()`, `half`).
- `width % 256 == 0` required when `r1_signs` is present (same as Vulkan).

## Approaches Considered
1. **Port Vulkan's streaming `PLT1` + `Weights::open_deferred` pattern to Metal, then add FP16 KV + working-set auto-context** *(chosen)*:
   - Mirrors `src/vulkan.rs` closely, reuses `crate::plt1` and `crate::cpu::plt1::fold_router_rmsnorm_r1`, eliminates the 2× load spike, and makes 8B `PLT1` work out of the box on 8 GB Macs.
2. **Strictly `PLT1` on Metal without KV/memory fixes**:
   - Rejected because default 32k FP32 KV (~9.66 GiB) would still cause immediate swap thrashing on an 8 GB MacBook even with a 3.7 GiB `PLT1` model.
3. **Full SSD-to-RAM hybrid layer streaming first**:
   - Rejected because `PLT1` + FP16 KV fits 8B completely in unified memory (~100 GB/s) instead of bottlenecking on SSD (~3–6 GB/s).

## Verification
- Unit/host tests on Linux (`cargo test` for shared `plt1` / `engine` / context-capping logic).
- Metal shader compile (`xcrun -sdk macosx metal -c src/metal/shaders.metal`) and Metal backend parity tests (`cargo test --release --features metal --test metal -- --include-ignored`) on macOS CI.
