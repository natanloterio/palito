# Phase 3: Native CUDA Voice Pipeline (VAD + STT + TTS) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement 100% local, native Rust/CUDA Speech-to-Text (Whisper/Moonshine), Text-to-Speech (Kokoro), and CPU Voice Activity Detection (VAD) directly inside `palito` under `ModelManager`'s `EvictableGpu` VRAM arbiter, expose `SttClient` / `TtsClient` + `/v1/audio/transcriptions` & `/v1/audio/speech`, and wire voice barge-in + mic toggle into `palito-dive`.

**Architecture:** `palito::audio` provides native PCM framing, log-mel spectrogram extraction, CPU VAD (`CpuOnly`), and native NVRTC CUDA kernels for encoder-decoder STT (`src/audio/cuda_stt.rs`) and acoustic+vocoder TTS (`src/audio/cuda_tts.rs`), both registered as `EvictableGpu` models under `VramArbiter` (with automatic CPU fallback on 8 GB GPUs). `ModelManager` exposes typed `SttClient` and `TtsClient` on the `P0 RealtimeAudio` priority lane with bounded PCM channels and `CancelFlag` preemption. `palito-dive` connects microphone PCM input → VAD → `SttClient` → `DiveSession` (triggering barge-in cancellation on speech onset) and optional `TtsClient` spoken feedback.

**Tech Stack:** Rust (edition 2024, MSRV 1.87), `cudarc` / NVRTC CUDA C kernels, `palito::manager`, `axum` (audio HTTP endpoints), `palito-dive`.

**Spec:** `docs/superpowers/specs/2026-12-16-palito-skydive-design.md`

## Global Constraints

- 100% local execution; native Rust/CUDA kernels inside `palito` (no external Python, `whisper-rs`, `ort`, or `espeak-ng` sidecars).
- `palito::audio` and `palito::manager` remain runtime-agnostic (`std::thread`, channels, `Arc<AtomicBool>`).
- STT and TTS run as `EvictableGpu { cpu_fallback: true }` on 8–12 GB GPUs and `PinnedGpu` on 24–32 GB GPUs via `VramArbiter`.
- Voice runs on `Priority::RealtimeAudio (P0)` and respects `CancelFlag` (`<10 ms` barge-in / Kill Switch abort).
- `palito` stays pure inference engine + `ModelManager`; mic/speaker/island UX lives in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`.

## Review Focus

1. **Audio DSP & CUDA STT parity:** Log-mel spectrogram + CUDA encoder-decoder STT output must match CPU reference (`cosine_similarity >= 0.999` on encoder states and identical greedy token IDs) (covered in Task 1).
2. **CUDA TTS vocoder numerical stability & bounded PCM backpressure:** Native CUDA TTS must produce finite, non-clipping `f32` PCM (`[-1.0, 1.0]`) and never block the scheduler when a consumer pauses reading (covered in Task 2).
3. **Barge-in preemption (`P0` over `P1`):** Speech onset from VAD while `palito-dive` is mid-action or mid-TTS must immediately cancel the active `CancelFlag`, flush audio playback, and route the new transcript into `DiveSession` (covered in Task 3 & Task 5).
4. **8 GB GPU CPU fallback for STT/TTS:** When `VramArbiter` cannot reclaim VRAM for `EvictableGpu` STT/TTS during a Wayland spike, `SttClient`/`TtsClient` must seamlessly fall back to CPU execution instead of returning OOM (covered in Task 3).
5. **OpenAI audio endpoint compatibility:** `/v1/audio/transcriptions` and `/v1/audio/speech` must resolve `role:` → `RoleId` → `ModelId` and return `400` on capability mismatch (e.g., sending an LLM role to `/v1/audio/speech`) (covered in Task 4).

---

### Task 1 (`palito`): Audio DSP, Local VAD & Native CUDA STT Kernels (`src/audio/mod.rs`, `src/audio/cuda_stt.rs`)

**Files:**
- Create: `src/audio/mod.rs`
- Create: `src/audio/vad.rs`
- Create: `src/audio/cuda_stt.rs`
- Modify: `src/lib.rs` (export `pub mod audio;`)
- Test: `tests/cuda_stt_tests.rs`

**Interfaces:**
- Produces: `AudioFrame { sample_rate_hz: u32, pcm: Arc<[f32]> }`, `VadDetector::process_frame(&mut self, &[f32]) -> VadEvent::{Silence, SpeechStart, SpeechContinue, SpeechEnd}`, `compute_log_mel(&[f32], &MelConfig) -> Vec<f32>`, `CudaSttEngine::transcribe(&self, pcm: &[f32], cancel: &CancelFlag) -> Result<SttTranscript>`.

- [ ] **Step 1:** Write failing tests in `tests/cuda_stt_tests.rs` covering `VadDetector` speech-start/end transitions, `compute_log_mel` invariants, CUDA vs CPU STT encoder parity (`cosine_similarity >= 0.999`), and `CancelFlag` abort.
- [ ] **Step 2:** Implement `src/audio/mod.rs`, `src/audio/vad.rs` (energy + zero-crossing / lightweight neural VAD hook, `CpuOnly`), and `src/audio/cuda_stt.rs` (NVRTC CUDA kernels for Conv1D stem, LayerNorm, self/cross-attention, and FFN on `GpuRuntime`).
- [ ] **Step 3:** Run `cargo test --features cuda --test cuda_stt_tests` and `cargo test --test cuda_stt_tests`.
- [ ] **Step 4:** Commit (`feat(audio): add local VAD, mel DSP, and native CUDA STT kernels`).

---

### Task 2 (`palito`): Native CUDA TTS Kernels (`src/audio/cuda_tts.rs`)

**Files:**
- Create: `src/audio/cuda_tts.rs`
- Modify: `src/audio/mod.rs`
- Test: `tests/cuda_tts_tests.rs`

**Interfaces:**
- Produces: `TtsRequest { text: String, voice: Option<String>, speed: f32 }`, `CudaTtsEngine::synthesize_stream(&self, req: TtsRequest, cancel: &CancelFlag) -> Result<AudioPcmStream>` yielding bounded `AudioFrame` chunks (`[-1.0, 1.0]`).

- [ ] **Step 1:** Write failing tests in `tests/cuda_tts_tests.rs` verifying CUDA vs CPU acoustic+vocoder parity (`cosine_similarity >= 0.999`), finite non-clipping PCM output, and mid-stream `CancelFlag` abort.
- [ ] **Step 2:** Implement `src/audio/cuda_tts.rs` with NVRTC CUDA kernels for Conv1D / transposed-Conv1D upsampling, snake/SiLU activations, and residual blocks running on `GpuRuntime` with CPU fallback.
- [ ] **Step 3:** Run `cargo test --features cuda --test cuda_tts_tests` and `cargo test --test cuda_tts_tests`.
- [ ] **Step 4:** Commit (`feat(audio): add native CUDA TTS acoustic and vocoder kernels`).

---

### Task 3 (`palito`): `SttClient` & `TtsClient` on `ModelManager` (`src/manager/client.rs`, `src/manager/mod.rs`)

**Files:**
- Modify: `src/manager/client.rs`
- Modify: `src/manager/mod.rs`
- Test: `tests/model_manager_tests.rs`

**Interfaces:**
- Consumes: `CudaSttEngine` (Task 1), `CudaTtsEngine` (Task 2), `VramArbiter` (`EvictableGpu { cpu_fallback: true }`).
- Produces: `ModelManager::stt(Target) -> Result<SttClient>`, `ModelManager::tts(Target) -> Result<TtsClient>`, `Priority::RealtimeAudio` lane wiring, bounded non-blocking audio streams, and automatic CPU fallback under VRAM pressure.

- [ ] **Step 1:** Write failing tests in `tests/model_manager_tests.rs` covering `manager.stt(Target::Role("stt"))`, `manager.tts(Target::Role("tts"))`, `CapabilityMismatch` on wrong role, `EvictableGpu` CPU fallback, and `CancelFlag` abort.
- [ ] **Step 2:** Implement `SttClient`, `TtsClient`, and `ManagedEngine` adapters for STT/TTS in `src/manager/`.
- [ ] **Step 3:** Run `cargo test --test model_manager_tests` and `cargo test --features cuda --test model_manager_tests`.
- [ ] **Step 4:** Commit (`feat(manager): expose SttClient and TtsClient on ModelManager with RealtimeAudio priority`).

---

### Task 4 (`palito`): OpenAI-Compatible Audio HTTP/UDS Endpoints (`src/server/mod.rs`)

**Files:**
- Modify: `src/server/mod.rs` (and `src/server/facade.rs` if applicable)
- Test: `tests/server_role_routing_tests.rs`

**Interfaces:**
- Consumes: `ModelManager::stt`, `ModelManager::tts` (Task 3).
- Produces: `POST /v1/audio/transcriptions` and `POST /v1/audio/speech` resolving `role:` → `RoleId` → `ModelId` and returning `400` on capability mismatch.

- [ ] **Step 1:** Write failing tests in `tests/server_role_routing_tests.rs` verifying `/v1/audio/transcriptions`, `/v1/audio/speech`, and `400` on capability mismatch.
- [ ] **Step 2:** Wire both endpoints into the `ModelManager` Axum router.
- [ ] **Step 3:** Run `cargo test --test server_role_routing_tests`.
- [ ] **Step 4:** Commit (`feat(server): add /v1/audio/transcriptions and /v1/audio/speech over ModelManager`).

---

### Task 5 (`palito-dive`): Modular Voice Pipeline, Mic Toggle & Barge-In (`src/voice.rs`, `src/agent.rs`)

**Files (in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`):**
- Create: `src/voice.rs`
- Modify: `src/lib.rs`
- Modify: `src/agent.rs`
- Modify: `src/main.rs`
- Test: `tests/voice_bargein_tests.rs`

**Interfaces:**
- Consumes: `VadDetector`, `SttClient`, `TtsClient` from `palito`.
- Produces: `VoiceController` (mic mute/unmute toggle, VAD → barge-in `CancelFlag` trigger → `SttClient` transcript → `DiveSession::run_instruction` → optional `TtsClient` playback), CLI `--voice` flag.

- [ ] **Step 1:** Write failing tests in `tests/voice_bargein_tests.rs` simulating speech onset mid-action and verifying barge-in triggers `CancelFlag`, flushes `InputInjector`, transcribes the new utterance, and redirects `DiveSession`.
- [ ] **Step 2:** Implement `src/voice.rs` and wire `--voice` + mic toggle into `src/agent.rs` and `src/main.rs`.
- [ ] **Step 3:** Run `cargo test` in `/media/loterio/workspace/workspace/gaia/local_inference_rust/palito-dive`.
- [ ] **Step 4:** Commit (`feat(voice): add local VAD, STT/TTS pipeline, mic toggle, and barge-in`).
