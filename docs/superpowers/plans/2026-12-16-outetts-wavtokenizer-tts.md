# OuteTTS + WavTokenizer Native GGUF TTS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement 100% native Rust/CUDA GGUF Text-to-Speech in `palito` using `OuteTTS` (`OuteTTS-0.3-500M` / `OuteTTS-0.2`) + `WavTokenizer-Large-75-F16.gguf` (`wavtokenizer-dec` ConvNeXt + PosNet + 24 kHz iSTFT), wire it into `ModelManager::tts`, and pin verified TTS artifacts in `registry/models.json`.

**Architecture:** `src/audio/wavtokenizer.rs` loads `ggml-org/WavTokenizer` (`general.architecture = "wavtokenizer-dec"`, 161 tensors) via `Gguf::open` and runs its Embedding -> Conv1d -> 6-layer PosNet (GroupNorm32 + SiLU ResBlocks + non-causal self-attention) -> LayerNorm -> 12-layer ConvNeXt -> Output Linear (`1282` bins) -> 1280-point Hann-windowed iSTFT (`hop = 320`, `24_000 Hz`) on CPU or CUDA (`GpuRuntime`). `src/audio/outetts.rs` formats OuteTTS v0.2/v0.3 prompts with embedded default speaker profile (`en_male_1`), fast `<|...|>` tag-aware tokenization, word guide tokens, and `<|0|>..<|4095|>` codebook extraction, while `OuteTtsEngine` in `src/manager/client.rs` bridges `Executor` / `SlotEngine` token generation into `WavTokenizer` streaming `AudioFrame`s with immediate `CancelFlag` barge-in.

**Tech Stack:** Rust 2024, `palito` `Gguf` loader, `cudarc` NVRTC CUDA kernels on shared `Arc<GpuRuntime>`, `ModelManager` 4-lane scheduler.

**Spec:** Handoff Item 1 (`OuteTTS + WavTokenizer` native 24 kHz GGUF TTS in `palito/src/audio/`, `ModelManager` wiring, and `registry/models.json` pins).

## Global Constraints

- Zero Python, zero external FFI/sidecars, zero new Cargo dependencies, and zero compiler warnings (`cargo check --tests` and `cargo check --features cuda --tests` must emit 0 warnings).
- All CUDA allocations and kernels must execute on `Arc<GpuRuntime>`'s shared `CudaContext` and dedicated non-blocking `CudaStream` without creating extra primary contexts.
- Every output `AudioFrame` must have `sample_rate_hz == 24_000` and strictly finite `f32` PCM samples clamped to `[-1.0, 1.0]`.
- `CancelFlag` cancellation must abort both OuteTTS token generation and WavTokenizer decoding promptly, returning `Err(crate::Error::Cancelled)`.
- `registry/models.json` entries must carry verified Hugging Face `repo`, immutable commit `revision`, exact byte `size`, and lowercase 64-hex `sha256`.

## Review Focus

1. Singleton 2D bias/norm shapes in `WavTokenizer-Large-75-F16.gguf` (`[1, 768]` on `conv1d.bias`, `convnext.*.dw.bias`, `posnet.*.bias`, `posnet.*.norm*.weight/bias`) must normalize cleanly to `[768]` instead of failing shape validation.
2. `Tokenizer::tokenize` appends `self.eos` and scans 5,149 special tokens linearly per match; OuteTTS prompt encoding must use an `O(1)` special-token map + `Tokenizer::encode_fragment` without appending EOS at the end of the prompt.
3. `Llama-OuteTTS-1.0-1B-Q4_K_M.gguf` (`tokenizer.chat_template = "outetts-1.0"`) uses 2-codebook DAC (`<|c1_*|>`/`<|c2_*|>`), not 1-codebook `WavTokenizer` (`<|0|>..<|4095|>`); pairing an `outetts-1.0` model with `WavTokenizer` in `OuteTtsEngine` must fail fast with a clear `Error::Invalid` message rather than producing silent/corrupt audio.
4. Empty or whitespace/punctuation-only `TtsRequest.text` must return `Err(Error::Invalid)` cleanly before running LLM prefill or `WavTokenizer` `n_codes == 0` underflow.
5. `iSTFT` division by `window_sum_sq` and `mag = exp(log_mag)` must guard against `mag > 100.0`, `window_sum_sq <= 1e-8`, and non-finite floats so output PCM never contains `NaN` or `Inf`.

---

### Task 1: Native `WavTokenizer` GGUF Loader & 24 kHz ConvNeXt + PosNet + iSTFT Vocoder

**Files:**
- Create: `src/audio/wavtokenizer.rs`
- Modify: `src/audio/mod.rs`

**Interfaces:**
- Consumes: `crate::gguf::{Gguf, Storage, Tensor, Value}`, `crate::slots::CancelFlag`, `crate::manager::GpuRuntime` (under `#[cfg(feature = "cuda")]`).
- Produces (re-exported from `src/audio/mod.rs`):
  - `pub const WAVTOKENIZER_SAMPLE_RATE_HZ: u32 = 24_000;`
  - `pub struct WavTokenizerConfig { pub vocab_size: usize, pub features_length: usize, pub hidden_size: usize, pub ffn_size: usize, pub posnet_blocks: usize, pub convnext_blocks: usize, pub group_norm_groups: usize, pub group_norm_eps: f32, pub layer_norm_eps: f32, pub n_fft: usize, pub hop_length: usize }`
  - `pub struct WavTokenizerWeights { pub config: WavTokenizerConfig, ... }` with `pub fn from_gguf(path: &Path) -> Result<Self>` and `pub fn validate(&self) -> Result<()>`
  - `pub struct CpuWavTokenizer` with `pub fn new(weights: WavTokenizerWeights) -> Result<Self>`, `pub fn config(&self) -> &WavTokenizerConfig`, `pub fn decode_codes(&self, codes: &[u32], cancel: &CancelFlag) -> Result<Vec<f32>>`
  - `#[cfg(feature = "cuda")] pub struct CudaWavTokenizer` with `pub fn new(runtime: Arc<GpuRuntime>, weights: &WavTokenizerWeights) -> Result<Self>`, `pub fn decode_codes(&self, codes: &[u32], cancel: &CancelFlag) -> Result<Vec<f32>>`
  - `pub fn is_wavtokenizer_gguf(path: &Path) -> bool`

- [ ] **Step 1: Write failing unit tests in `src/audio/wavtokenizer.rs`**

Add unit tests covering:
1. `test_istft_1280_hann_reconstruction_finite`: verifies `embd_to_audio_istft` on synthetic `[n_codes, 1282]` log-magnitude + phase frames produces `(n_codes - 1) * 320 + 1280 - 960` (`(n_codes + 1) * 320` for `n_fft=1280, hop=320, pad=480`) finite samples in `[-1.0, 1.0]`, clamps `exp(50.0)` magnitude spikes at `100.0` without `Inf`/`NaN`, and rejects `n_codes == 0`.
2. `test_cpu_wavtokenizer_synthetic_forward_and_cancel`: constructs a small synthetic `WavTokenizerWeights` (`vocab_size=16, features_length=8, hidden_size=16, ffn_size=32, posnet_blocks=6, convnext_blocks=2, group_norm_groups=4, n_fft=64, hop_length=16`), verifies `CpuWavTokenizer::decode_codes(&[1, 5, 9, 2], &CancelFlag::new())` outputs finite non-empty PCM, rejects out-of-range code `16`, and returns `Err(Error::Cancelled)` when pre-cancelled.
3. `test_cuda_wavtokenizer_matches_cpu_within_1e3` (`#[cfg(feature = "cuda")]`): runs `CudaWavTokenizer` vs `CpuWavTokenizer` on the same synthetic weights and asserts max absolute difference `< 1e-3`.
4. `test_load_real_wavtokenizer_gguf_if_present`: if `/tmp/opencode/WavTokenizer-Large-75-F16.gguf` exists, loads `WavTokenizerWeights::from_gguf`, asserts `vocab_size == 4096`, `features_length == 512`, `hidden_size == 768`, `convnext_blocks == 12`, and decodes 12 real speech codes `&[257, 740, 636, 913, 788, 1703, 127, 201, 191, 774, 700, 532]` on CPU (and CUDA when enabled) into finite non-silent 24 kHz PCM.

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test --lib audio::wavtokenizer`
Expected: FAIL (module/types not yet implemented).

- [ ] **Step 3: Implement `src/audio/wavtokenizer.rs` and export in `src/audio/mod.rs`**

Follow the exact `llama.cpp` `wavtokenizer-dec.cpp` + `embd_to_audio` graph:
1. GGUF loader (`WavTokenizerWeights::from_gguf`):
   - Check `general.architecture == "wavtokenizer-dec"`.
   - Normalize 2D singleton tensors (`dims == [1, C]` or `[C, 1]`) into 1D `[C]` for biases and PosNet norm weights/biases.
   - Load `token_embd.weight` (`[features_length, vocab_size]`, GGUF `dims=[512, 4096]`), `conv1d.{weight,bias}` (`dims=[7, 512, 768]`, `pad=3`), `posnet.0..5` (layers `0,1,3,4`: `norm1, conv1(k=3,pad=1), norm2, conv2(k=3,pad=1)`; layer `2`: `attn_norm, attn_q, attn_k, attn_v, attn_output` all `k=1`; layer `5`: `attn_norm`), `token_embd_norm.{weight,bias}`, `convnext.0..11` (`dw` depthwise `dims=[7, 1, 768]` `pad=3`, `norm`, `pw1` `dims=[768, 2304]`, `pw2` `dims=[2304, 768]`, `gamma` `[768]`), `output_norm.{weight,bias}`, `output.{weight,bias}` (`dims=[768, 1282]`).
   - Note GGUF 2D weight layout: `dims = [in_dim, out_dim]` means row `o` of length `in_dim` is at `weight[o * in_dim .. (o + 1) * in_dim]`; GGUF 3D Conv1d weight `dims = [K, in_c, out_c]` has `k` fastest (`weight[(oc * in_c + ic) * K + k]`). Verify stride order against `src/audio/loader.rs::take_tts_conv1d`.
2. Forward pass (`[C, T]` channel-major layout):
   - Lookup `codes` -> `[features_length, T]`.
   - `conv1d` (`k=7, stride=1, pad=3`) + bias -> `[hidden_size, T]`.
   - PosNet `0,1,3,4`: `GroupNorm(groups=32, eps=1e-6)` across each group `(g * group_channels .. (g+1) * group_channels)` over all `T` positions (`(C/G) * T` elements per group, matching `ggml_group_norm`!) -> `SiLU` -> `Conv1d(k=3, pad=1)` + bias -> `GroupNorm` -> `SiLU` -> `Conv1d(k=3, pad=1)` + bias -> `+ residual`.
   - PosNet `2`: `GroupNorm` -> `Q, K, V` (`1x1` conv + bias) -> for each query frame `tq`, softmax over key frames `tk` of `dot(Q[:, tq], K[:, tk]) / sqrt(hidden_size)` -> weighted sum of `V[:, tk]` -> `attn_output` (`1x1` conv + bias) -> `+ residual`.
   - PosNet `5`: `GroupNorm` (no residual).
   - `token_embd_norm`: per-frame `LayerNorm(hidden_size, eps)` across the `hidden_size` channels at each frame `t`.
   - ConvNeXt `0..11`: depthwise `Conv1d(k=7, pad=3, groups=hidden_size)` + bias -> per-frame `LayerNorm` -> `pw1` (`hidden -> ffn`) + bias -> exact `GELU` (`0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))`) -> `pw2` (`ffn -> hidden`) + bias -> `* gamma` -> `+ residual`.
   - `output_norm` (per-frame `LayerNorm`) -> `output` linear (`hidden -> n_fft + 2`) + bias -> `[T, n_fft + 2]`.
3. Fast iSTFT (`n_fft = 1280 = 5 * 256` or arbitrary even `n_fft`):
   - Reconstruct full complex spectrum of length `n_fft` via Hermitian conjugate symmetry (`S[n_fft - k] = conj(S[k])` for `k = 1 .. n_fft/2`), compute inverse FFT (`O(N log N)` mixed-radix `5 * 2^8` when `n_fft == 1280`, general DFT fallback for tiny synthetic `n_fft`), scale by `1.0 / n_fft as f32`, apply periodic Hann window `0.5 * (1.0 - cos(2*pi*j / n_fft))`, overlap-add with `hop_length = 320`, strip `pad = (n_fft - hop_length) / 2` from both ends (when `n_out > 2 * pad`), divide by `fold(hann^2)` where `> 1e-8`, and clamp finite `[-1.0, 1.0]`.
4. `CudaWavTokenizer` (`#[cfg(feature = "cuda")]`):
   - Compile NVRTC kernels on `runtime.context()` + dedicated non-blocking stream for Conv1D, depthwise Conv1D, GroupNorm, per-frame LayerNorm, linear + bias, GELU, SiLU, channel scale + residual add, executing the heavy neural backbone on GPU and running the fast `O(N log N)` iSTFT on downloaded `[T, 1282]` spectral frames.

- [ ] **Step 4: Run tests and check zero warnings**

Run: `cargo test --features cuda --lib audio::wavtokenizer`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/audio/wavtokenizer.rs src/audio/mod.rs
git commit -m "feat(audio): add native GGUF WavTokenizer ConvNeXt + iSTFT 24kHz vocoder"
```

---

### Task 2: OuteTTS Prompt/Code Processor + `ModelManager` Native GGUF TTS Wiring

**Files:**
- Create: `src/audio/outetts.rs`
- Modify: `src/audio/mod.rs`
- Modify: `src/manager/manifest.rs`
- Modify: `src/manager/client.rs`
- Modify: `src/manager/mod.rs`

**Interfaces:**
- Consumes: `CpuWavTokenizer`, `CudaWavTokenizer`, `WavTokenizerWeights`, `WAVTOKENIZER_SAMPLE_RATE_HZ` from Task 1; `Tokenizer`, `Gguf`, `Executor`, `SlotEngine`, `CpuBackend`.
- Produces:
  - In `src/audio/outetts.rs` (re-exported from `src/audio/mod.rs`):
    - `pub enum OuteTtsVersion { V0_2, V0_3 }`
    - `pub struct OuteTtsVocabulary` with `pub fn from_gguf(gguf: &Gguf) -> Result<Self>`, `pub fn detect_gguf_path(path: &Path) -> Result<Option<OuteTtsVersion>>`, `pub fn encode_prompt(&self, tokenizer: &Tokenizer, raw_text: &str, speaker_json: Option<&str>, speed: f32) -> Result<(Vec<i32>, Vec<i32>)>` (returns `(prompt_tokens, guide_tokens)`), `pub fn is_stop_token(&self, token_id: i32) -> bool`, `pub fn audio_code_from_token(&self, token_id: i32) -> Option<u32>`, `pub fn newline_token_id(&self) -> i32`
    - `pub fn normalize_outetts_text(text: &str, version: OuteTtsVersion) -> Result<String>`
  - In `src/manager/manifest.rs`:
    - `ModelSpec.vocoder: Option<String>` (`#[serde(default)]`) and `ModelOverlay.vocoder: Option<String>` (`#[serde(default)]`)
    - Updated `EMBEDDED_DEFAULT_TOML` `[models.tts]` using `source = "registry:outetts-0.3-500m"` and `vocoder = "registry:wavtokenizer-large-75"`
  - In `src/manager/client.rs`:
    - `pub struct OuteTtsEngine` implementing `ManagedEngine` + `EvictableModel`
  - In `src/manager/mod.rs`:
    - `default_engine_factory` `ModelKind::Tts` branch dispatching to `OuteTtsEngine` when `spec.vocoder.is_some()` or `OuteTtsVocabulary::detect_gguf_path(&path)?` is `Some(_)` (defaulting vocoder source to `"registry:wavtokenizer-large-75"`), else falling back to legacy `load_tts_weights_from_gguf` + `TtsEngine`.

- [ ] **Step 1: Write failing tests in `src/audio/outetts.rs` and `src/manager/manifest.rs`**

Add unit tests covering:
1. `test_normalize_outetts_text_numbers_punctuation_and_empty`: `"Click 2 buttons in 1.5s!"` -> `"click<|space|>two<|space|>buttons<|space|>in<|space|>one<|space|>point<|space|>five<|space|>s"` for `V0_3` (`<|text_sep|>` for `V0_2`), and `""` / `"   !!!   "` -> `Err(Error::Invalid)`.
2. `test_outetts_v1_dac_rejected_for_wavtokenizer`: if `/tmp/opencode/Llama-OuteTTS-1.0-1B-Q4_K_M.gguf` exists (and via synthetic metadata test with `tokenizer.chat_template = "outetts-1.0"`), `OuteTtsVocabulary::from_gguf` returns `Err(Error::Invalid)` mentioning DAC (`<|c1_`) vs `WavTokenizer`.
3. `test_outetts_v03_prompt_and_code_extraction`: using `/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf` (plus a synthetic unit test when absent), verifies `encode_prompt` produces tokens starting with `<|im_start|>` (`151644`), containing `<|text_start|>`, `<|text_end|>`, `<|audio_start|>` (`151667`), NOT ending with `<|im_end|>` (`151645`), and maps `151672 -> Some(0)`, `155767 -> Some(4095)`, `155772 -> None`, `151668 (<|audio_end|>) -> is_stop_token == true`.
4. `test_manifest_tts_vocoder_field_and_embedded_default`: parses a `palito.toml` with `vocoder = "file:/tmp/vocoder.gguf"` and asserts `Manifest::embedded_default()` resolves `models.tts.source == "registry:outetts-0.3-500m"` and `models.tts.vocoder.as_deref() == Some("registry:wavtokenizer-large-75")`.

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test --lib outetts`
Expected: FAIL (module and fields not yet defined).

- [ ] **Step 3: Implement `src/audio/outetts.rs`, `ModelSpec.vocoder`, `OuteTtsEngine`, and `ModelManager` factory**

Key implementation details:
1. `src/audio/outetts.rs`:
   - Build `special_map: HashMap<String, i32>` from `tokenizer.ggml.tokens` for all `<|...|>` tokens; verify `<|0|>`..`<|4095|>`, `<|im_start|>`, `<|im_end|>`, `<|text_start|>`, `<|text_end|>`, `<|audio_start|>`, `<|audio_end|>` exist. Reject `outetts-1.0` / `<|c1_0|>` models with a clear error message.
   - Embed the `en_male_1` reference speaker words/durations/codes from `llama.cpp`'s OuteTTS reference, scaling speaker word durations by `1.0 / speed.clamp(0.5, 2.0)` when formatting `<|t_X.XX|>` tags so `TtsRequest.speed` naturally controls speaking rate!
   - Segment prompt strings at `<|...|>` boundaries in `O(len)` time: lookup `<|...|>` in `special_map` and encode ordinary text segments via `tokenizer.encode_fragment(seg, &mut out)` (never appending `self.eos`).
   - Prepare `guide_tokens`: newline token (`\n`) followed by the first token of each normalized word, injected whenever the previous sampled token is `\n` (`newline_token_id`) and the sampled token is not control/stop (matching `llama.cpp` `tts.cpp:888-896` to prevent word skipping/hallucination).
2. `OuteTtsEngine` in `src/manager/client.rs`:
   - Dedicated worker thread (like `RealLlmEngine`, supporting `Evict` / `Reload` / `Synthesize { request, use_cpu, cancel, tx }`) so CUDA context thread-affinity and `VramArbiter` eviction work identically to `RealLlmEngine`.
   - Uses `Sampler` with `top_k = 4, temperature = 0.4, repeat_penalty = 1.1` (OuteTTS recommended sampling without greedy collapse), capped at `(words * 90).clamp(256, 2048)` decode steps, checking `cancel.is_cancelled()` every token!
   - Splits long `request.text` at sentence boundaries (`.`, `!`, `?`, `;`, `\n`) so multi-sentence TTS streams the first sentence's `AudioFrame`s to the speaker while synthesizing subsequent sentences!
   - Zeroes or applies a smooth 20 ms cosine fade-in on the first 480 samples (instead of harsh speaker pop at `t=0`) and streams `chunk_samples = 4_800` (200 ms @ 24 kHz) `AudioFrame`s via `AudioStreamSender`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `cargo test --features cuda --lib outetts && cargo test --features cuda --lib manager`
Expected: PASS with 0 warnings.

- [ ] **Step 5: Commit**

```bash
git add src/audio/outetts.rs src/audio/mod.rs src/manager/manifest.rs src/manager/client.rs src/manager/mod.rs
git commit -m "feat(tts): wire OuteTTS prompt/code generator to WavTokenizer in ModelManager"
```

---

### Task 3: Pin Verified GGUF TTS Models in `registry/models.json` & Live RTX 5090 End-to-End Verification

**Files:**
- Modify: `registry/models.json`
- Modify: `src/hub/registry.rs`
- Create: `tests/outetts_wavtokenizer_e2e.rs`

**Interfaces:**
- Consumes: `ModelManager`, `Manifest`, `Target`, `RoleId`, `TtsRequest`, `CancelFlag`, `SttClient` (`whisper-small`).
- Produces: Verified registry entries `outetts-0.3-500m`, `outetts-1.0-1b`, and `wavtokenizer-large-75` in `registry/models.json` + end-to-end CUDA/CPU synthesis & STT intelligibility test.

- [ ] **Step 1: Write failing registry & end-to-end tests**

1. In `src/hub/registry.rs` tests, assert `Registry::embedded()` resolves:
   - `"outetts-0.3-500m"` (alias `"outetts"`) -> `repo == "OuteAI/OuteTTS-0.3-500M-GGUF"`, `revision == "ae0577d4386cfb6f442a610a1ec5f2a27d935fc4"`, `file == "OuteTTS-0.3-500M-Q4_K_M.gguf"`, `size == 403406592`, `sha256 == "b53906ffb95c7d7f14c668..."` (`b53906ffb95c7d7f14c658fd342e036c1f41bf3ff57eb79a9edb412d424d0129`).
   - `"outetts-1.0-1b"` -> `repo == "OuteAI/Llama-OuteTTS-1.0-1B-GGUF"`, `revision == "f0a131bce9ca77922d38da5af18db11d29b6b768"`, `file == "Llama-OuteTTS-1.0-1B-Q4_K_M.gguf"`, `size == 818168800`, `sha256 == "4713e9f50ec53500bb6cff56a95940d944ad5e637f6abc8a4780f07e2a71d41f"`.
   - `"wavtokenizer-large-75"` (alias `"wavtokenizer"`) -> `repo == "ggml-org/WavTokenizer"`, `revision == "0c97fdc098158ec9bf4e703cd5f81a5aa20520e6"`, `file == "WavTokenizer-Large-75-F16.gguf"`, `size == 130186688`, `sha256 == "2356baa8631cc2995ea3465196a017a2733600d849a91180c0f97fa7fb375bbe"`.
2. In `tests/outetts_wavtokenizer_e2e.rs`:
   - `test_registry_sha256_matches_cached_artifacts_if_present`: verifies `verify_file_sha256` on `/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf`, `/tmp/opencode/Llama-OuteTTS-1.0-1B-Q4_K_M.gguf`, and `/tmp/opencode/WavTokenizer-Large-75-F16.gguf` when present.
   - `test_model_manager_outetts_cuda_and_whisper_roundtrip`: when `/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf` and `/tmp/opencode/WavTokenizer-Large-75-F16.gguf` exist, builds a `ModelManager` from TOML (`kind = "tts"`, `source = "file:/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf"`, `vocoder = "file:/tmp/opencode/WavTokenizer-Large-75-F16.gguf"`), synthesizes `"Hello world, system is ready."`, verifies `sample_rate_hz == 24_000`, `pcm.len() > 12_000`, all samples finite in `[-1.0, 1.0]`, RMS `> 0.005`, tests `CancelFlag` mid-stream barge-in, and (when `/tmp/opencode/ggml-small-q5_1.bin` is also present) resamples 24 kHz -> 16 kHz and transcribes via `ModelManager::stt` asserting the transcript contains `"hello"` or `"ready"` or `"system"`.

- [ ] **Step 2: Run tests to verify RED**

Run: `cargo test --features cuda --test outetts_wavtokenizer_e2e`
Expected: FAIL (registry entries missing).

- [ ] **Step 3: Update `registry/models.json` (`min_palito: "0.21.0"` or matching current `Cargo.toml` version so `Entry::supported()` is true!) and verify tests**

Check `Cargo.toml` `version` (note `whisper-small` / `qwen3-vl-4b` vs `CARGO_PKG_VERSION`) and set `min_palito` to the current crate version in `Cargo.toml` so `Entry::supported()` returns `true` for the new entries!

- [ ] **Step 4: Run full test suite & live CUDA verification**

Run: `cargo test --features cuda --lib hub::registry && cargo test --features cuda --test outetts_wavtokenizer_e2e -- --nocapture`
Expected: PASS with 0 warnings and intelligible speech verified end-to-end on RTX 5090.

- [ ] **Step 5: Commit**

```bash
git add registry/models.json src/hub/registry.rs tests/outetts_wavtokenizer_e2e.rs
git commit -m "feat(registry): pin outetts-0.3-500m, outetts-1.0-1b, and wavtokenizer-large-75"
```
