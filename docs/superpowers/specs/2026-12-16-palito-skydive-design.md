# Local Skydive ("Palito Dive") — Design Document

**Date:** 2026-12-16  
**Status:** Approved  
**Provisional Name:** `palito-dive` (CLI subcommand `palito dive` / workspace crate — *our call, open to rename*)

---

## 1. Intent & Why

Build an open-source, **100% local** real-time computer-use desktop agent inside the `palito` ecosystem, inspired by OpenAI's Skydive.

The goal is a local alternative that can see the screen, receive text or voice instructions, and operate the desktop with **high precision and speed** without cloud lock-in, usage caps, or privacy compromises. Crucially, **all AI inference** (reasoning LLM, vision/GUI grounding, speech-to-text, text-to-speech) is implemented **natively in `palito` (including custom CUDA kernels from scratch)** and managed centrally inside **one `palito` process**. Centralizing all models under a single `palito` runtime gives full control over VRAM budgets, quantization (PLT1/PLT2/GGUF), KV-cache reuse, scheduling, and hardware-specific optimizations—enabling the product to run on high-end workstations (RTX 5090) and scale down to **modest GPUs (8–12 GB VRAM)** in the near future.

Where existing open-source models hit speed or GUI-grounding ceilings, the team has compute resources on **Google Cloud Platform (GCP)** and **Azure AI Foundry** to fine-tune, distill, or train custom compact models tailored for `palito` (e.g., a 2B–4B PLT1/PLT2 GUI Grounder).

---

## 2. Phased Delivery Roadmap (User-Directed)

Development proceeds in three strict capability phases so each layer is rock-solid before adding the next:
1. **Phase 1 — Text + Desktop Control Foundation + `ModelManager`:**
   - In-process `ModelManager` with shared CUDA context and VRAM budgeting in `palito`.
   - Pluggable `OsAdapter` trait + `WaylandAdapter` (PipeWire `ScreenCast`, `RemoteDesktop`/`libei` input injection, floating island UI with **Kill Switch button**).
   - Text-driven agent loop with grammar-constrained action output and `--record` opt-in local trajectory logging.
2. **Phase 2 — Native CUDA Vision & High-Speed GUI Grounding:**
   - Port `palito`'s vision encoder (`src/vision/`) from CPU Rayon to **native CUDA kernels**.
   - Enable **leading-text KV prefix caching** and **chunk-interruptible prefill** in `src/slots/run.rs` (eliminating `backend.reset()` on every multimodal turn).
   - Two-pass adaptive crop-to-click (`[0, 1000]` normalized coordinates mapped directly to PipeWire `ei_region`) and transparent Wayland overlay (`wlr-layer-shell` with graceful degradation on GNOME Mutter).
   - Optional v2 Dual-Model activation (`Planner` + custom distilled 2B–4B `Grounder` trained on GCP/Azure AI Foundry).
3. **Phase 3 — Native CUDA Voice Pipeline (VAD + STT + TTS):**
   - Implement native CUDA/Rust STT (e.g., Whisper / Moonshine) and TTS (e.g., Kokoro) engines directly inside `palito`, scheduled by `ModelManager` alongside the VLM/LLM.
   - Local VAD + barge-in support, seamlessly switchable with text in the floating island.

---

## 3. Goals, Non-Goals, and Anti-Goals

### Goals
- **Real-time desktop control:** Low-latency loop that perceives the screen and executes mouse, keyboard, and shortcut actions accurately on the user's live desktop session.
- **100% local, single-process inference:** Zero cloud dependencies and zero external inference sidecars (no Python/Ollama/whisper-rs wrappers); all models run natively in `palito` with custom CUDA kernels.
- **Multi-model memory management in `palito`:** A single `palito` process manages multiple concurrent/scheduled models (VLM, Planner, Grounder, STT, TTS) under explicit VRAM budgets.
- **Pluggable OS Adapter architecture:** Clean OS abstraction layer so macOS, Windows, and X11 can be plugged in one by one; **first target is Linux on Wayland**.
- **Simple, reliable Kill Switch:** Agent operates freely in the user's current session; clicking the **Kill Switch button on the floating island** immediately cancels `palito` generation and flushes pending input events (no privileged `evdev` setup required).
- **Modest GPU scaling:** Runs smoothly on 8–12 GB GPUs (Single-Model profile + CPU/evictable audio) and unlocks higher speed/intelligence on 24–32 GB GPUs (Dual-Model profile).

### Non-Goals (v1)
- **Sensitive action guard / confirmation prompts** (explicitly deferred out of v1).
- **Privileged `evdev` physical-mouse monitoring** (Kill Switch is the floating island button).
- **AT-SPI2 / OS accessibility tree integration in v1** (Wayland hides global window coordinates from AT-SPI2, Electron disables it by default, and D-Bus walks stall 150–800 ms; kept strictly as an optional `None` hook on `OsAdapter`).
- Native end-to-end audio+video *omni* streaming models in v1.
- macOS, Windows, and X11 adapters in v1.

### Anti-Goals
- **Slow screenshot-loop feel:** Shipping vision on the existing CPU Rayon ViT (~450–1,100 ms/frame) or resetting KV cache on every turn.
- **Fragmented VRAM:** Spawning separate processes with duplicate CUDA contexts (~300–500 MB wasted each) that fight over GPU memory.
- **Hardcoded Wayland/Linux assumptions in the core loop:** Making future macOS/Windows adapters require rewriting the agent engine.

---

## 4. Chosen Architecture: `Planner` + `Grounder` (Approach A→C)

Unanimously selected after evaluating 3 candidates across Latency/VRAM, Wayland Grounding, Multi-Model Runtime, and Custom Training ROI:

- **Approach A (Vision-First Single-Model):** Lowest VRAM (~4.2 GB for 4B Q4/PLT1), zero double-encoding, works on 100% of Wayland apps.
- **Approach B (Hybrid Vision + AT-SPI2):** Rejected for v1—broken global coordinates under Wayland fractional scaling, D-Bus stalls, and 3×–5× cross-OS adapter maintenance cost.
- **Approach C (Dual-Model Planner + Grounder):** Highest ceiling for complex reasoning + ultrafast clicks, but OOMs 8 GB GPUs and risks double vision-encoding if forced on day 1 before a custom distilled grounder exists.

**Chosen Architecture (A→C):**
- Core agent defines separate `Planner` and `Grounder` traits backed by `palito`'s `ModelManager`.
- **Single-Model Profile (v1 default / 8–12 GB GPUs):** One GUI-capable VLM fulfills both `Planner` and `Grounder` in a single forward pass.
- **Dual-Model Profile (v2 / 24–32 GB GPUs):** A reasoning LLM plans while a compact, custom-distilled **2B–4B PLT1/PLT2 Grounder** (trained on GCP / Azure AI Foundry) executes rapid clicks.
- **Decomposed Action Grammar (`src/grammar/`):** Even in Single-Model mode, the grammar emits `{ "thought", "target_desc", "action", "x", "y" }` so local `--record` trajectories directly feed v2 Grounder distillation.

---

## 5. Multi-Model `ModelManager` & Declarative Manifest (`palito.toml`)

Today `palito` opens one model per `Engine` / `SlotEngine`, allocates VRAM greedily up to `free_vram - 2 GiB`, and mutates primary CUDA context state. To manage multiple heterogeneous models (LLM, VLM, Grounder, native CUDA STT, native CUDA TTS) cleanly inside a single `palito` process—and let any application swap models without code changes—we introduce a **Hybrid `ModelManager`** driven by a declarative **`palito.toml` manifest**:

### 5.1 Orchestration Boundary (Hybrid: In-Process Library + Thin Server Facade)
- **Core Library (`palito::manager::ModelManager`, runtime-agnostic Rust):** Owns `palito.toml` parsing, `GpuRuntime` (single shared `CudaContext`), `VramArbiter`, model lifecycle/eviction, 4-lane priority scheduling, and hierarchical `CancelToken`. Knows **nothing** about agent loops, screen coordinates, or Wayland.
- **Application (`palito-dive`):** Links `ModelManager` directly in-process (zero-copy PipeWire frames and PCM audio, `<10 ms` Kill Switch via `AtomicBool`) and owns all agent policy (`Planner`/`Grounder` loop, action grammar, `OsAdapter`).
- **Thin Server/Daemon Facade (`palito serve --config palito.toml` / `palito dive --serve`):** Axum HTTP + Unix Domain Socket (`$XDG_RUNTIME_DIR/palito.sock`) over the same `Arc<ModelManager>`, so external apps (Open WebUI, IDE plugins) share the single `CudaContext` and `VramArbiter` without spawning competing processes.

### 5.2 Application Interaction APIs & Role-Based Routing
- **Logical `RoleId` vs. Physical `ModelId`:** Applications address roles (`planner`, `grounder`, `stt`, `tts`). In Single-Model mode (8–12 GB GPUs), `planner` and `grounder` alias the same `Arc<ModelHandle>` (zero duplicate weights/KV) while applying role-specific sampling, priority, and grammar defaults via `RoleBinding`.
- **Typed Modality Clients:** `manager.llm(target)` (Text + Vision), `manager.stt(target)`, `manager.tts(target)`, `manager.embed(target)`, backed internally by a minimal modality-agnostic `ManagedEngine` trait (avoiding forcing STT/TTS into `SlotTask`).
- **Priority, Cancellation & Backpressure:**
  - 4 priority lanes: `RealtimeAudio (P0)` > `Interactive (P1)` > `Standard (P2)` > `Background (P3)`.
  - Hierarchical `CancellationToken` → lock-free `CancelFlag(Arc<AtomicBool>)` checked per chunk in `SlotRun::prompt_turn_multimodal` (chunk cap ≤ 512 tokens for interactive tiers) and `generate_turn`.
  - Bounded non-blocking output channels (`PausedBackpressure` slot state so a slow consumer never stalls the GPU worker).
- **External HTTP/UDS Compatibility:** Standard OpenAI/Anthropic `model` field resolves `role:<name>` → `RoleId` → `ModelId` across `/v1/chat/completions`, `/v1/messages`, `/v1/embeddings`, `/v1/audio/transcriptions`, and `/v1/audio/speech`.

### 5.3 GPU Memory Arbiter (`GpuRuntime` + `VramArbiter`)
- **Single Shared `CudaContext` + Non-Blocking Per-Model Streams:** Eliminates legacy stream-0 implicit sync and per-process CUDA context overhead (~300–500 MiB).
- **3 Segregated Memory Pools (Zero Fragmentation):**
  1. **Shared `ScratchArena` (384–512 MiB):** Pre-allocated once and leased per forward pass across LLM, ViT, Grounder, STT, and TTS—saving 0.6–1.5 GiB of idle workspace VRAM on 8–12 GB GPUs.
  2. **Shared `PagedKvArena`:** Reuses `src/cuda/paged_kv.rs` (`K4V4Hadamard` / `Q8_0` / `F16`) with per-model `kv_min_bytes` floor and elastic growth.
  3. **Dedicated `weight_pool` (`CU_MEMPOOL_ATTR_RELEASE_THRESHOLD = 0`):** Holds `EvictableGpu` model weights (e.g., STT/TTS) backed by read-only shadow copies in pinned host RAM—O(1) eviction (`cuMemPoolTrimTo(0)`), ~15 ms async reload via `dma_stream`, and automatic CPU fallback under Wayland VRAM spikes.
- **Dynamic Wayland Headroom Guard:** `wayland_reserve = clamp(12% of VRAM, 768 MiB, 2048 MiB)` checked against `cuMemGetInfo` before any reload/expansion to prevent NVIDIA Sysmem Fallback.

### 5.4 Declarative Manifest (`palito.toml`) & Pre-Flight Validation
- **Schema (`manifest_version = 1`):** `[runtime]`, `[models.<id>]` (`kind`, `source` supporting `registry:`, `hf:`, `file:`, `gcs://`, `az://`, `format`, `residency`, `kv`, `vision`, `audio`), `[roles]`, and `[profiles.<name>]` (declarative hardware overlays such as `compact_8gb` and `dual_24gb`, auto-selected by GPU VRAM/backend or explicit `--profile`).
- **Pre-Flight Dry-Run (`palito check --dry-run`):** Computes exact VRAM ledger (weights + KV + vision + scratch vs. usable VRAM) from `registry/models.json` (`schema_version: 2` additive `meta` block) or 64 KB file/HTTP Range headers **before** downloading multi-GB weights.
- **Immutability:** Startup-immutable in Phase 1; explicit warm-reload (`palito reload` with drain → swap) in Phase 2+.

---

## 6. Core Components & `OsAdapter` (Linux Wayland)

- **`OsAdapter` Trait:**
  - `ScreenCapture`: `xdg-desktop-portal` (`ScreenCast`) + **PipeWire** continuous in-memory frame stream (single selected monitor/window in v1; `[0, 1000]` normalized coordinates bound directly to `ei_region`).
  - `InputInjector`: `xdg-desktop-portal` (`RemoteDesktop`) + **`libei`** for pointer movement, clicks, scroll, and keyboard input.
  - `FloatingIsland & Overlay`: Minimal floating island window with **Kill Switch button**, text input (and mic toggle in Phase 3), and status indicator; optional transparent click-through `wlr-layer-shell` target highlights (gracefully degraded to island-only on GNOME Mutter).
  - `AccessibilityProvider`: Optional hook returning `None` in v1.

---

## 7. What's Left to the Builder

- Exact workspace crate layout and Cargo feature flags (`dive`, `wayland`).
- Specific Rust crate versions for PipeWire, `ashpd` (portal), `rei` (`libei`), and Wayland UI toolkit.
- Exact CUDA kernel architecture for porting `src/vision/` (Qwen2.5-VL / Qwen3-VL ViT) and later native Whisper/Moonshine (STT) and Kokoro (TTS) implementations.
- Exact action JSON/grammar schema and two-pass crop dimensions.
- Visual styling of the floating island and Kill Switch button.
