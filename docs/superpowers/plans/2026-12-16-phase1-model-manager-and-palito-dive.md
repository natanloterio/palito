# Phase 1: `ModelManager`, `palito.toml` Manifest, and Text-First `palito dive` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `palito`'s in-process multi-model `ModelManager` (driven by a declarative `palito.toml` manifest with pre-flight VRAM budgeting, role routing, priority scheduling, and `<10 ms` chunk-level cancellation) and the Phase 1 text-driven `palito dive` desktop agent on Linux Wayland with a pluggable `OsAdapter` and floating-island Kill Switch.

**Architecture:** `palito::manager` is a runtime-agnostic Rust module inside the `palito` crate owning `Manifest`, `GpuRuntime` (single shared `CudaContext` + `VramArbiter`), `ModelManager`, and typed modality clients (`LlmClient`). `palito serve` becomes a thin Axum HTTP/UDS facade over `Arc<ModelManager>` with `role:` → `RoleId` → `ModelId` resolution. `palito dive` links `ModelManager` in-process and drives a `WaylandAdapter` (PipeWire `ScreenCast`, `RemoteDesktop`/`libei`, and floating island UI with Kill Switch button) through a decomposed `Planner` + `Grounder` trait boundary.

**Tech Stack:** Rust (edition 2024, MSRV 1.87), `toml`, `serde`, `cudarc`, `axum`, `ashpd` (xdg-desktop-portal), `pipewire`, `rei` (`libei`), `tokio` (server/portal async only; `palito::manager` core remains runtime-agnostic).

**Spec:** `docs/superpowers/specs/2026-12-16-palito-skydive-design.md`

**Scope Note:** This plan covers **Phase 1** (Text + `ModelManager` + `palito.toml` + `WaylandAdapter` + Floating Island Kill Switch). **Phase 2** (Native CUDA ViT, multimodal KV prefix caching, two-pass adaptive crop, `wlr-layer-shell` overlay) and **Phase 3** (Native CUDA STT/TTS + VAD) will each have their own follow-up plans once Phase 1 is verified.

## Global Constraints

- 100% local execution; zero cloud inference dependencies and zero external inference sidecars.
- Rust edition 2024, `rust-version = "1.87"`, existing `PalitoEngine` C FFI ABI (`src/ffi.rs`) remains 100% backward-compatible.
- `palito::manager` core must be runtime-agnostic (`std::thread`, channels, `Arc<AtomicBool>` — no mandatory `tokio` or `axum`).
- Single shared `CudaContext` per GPU device; no legacy stream-0 fallback; dynamic Wayland headroom reserve `clamp(12% of VRAM, 768 MiB, 2048 MiB)`.
- Startup-immutable manifest (`manifest_version = 1`) in Phase 1; pre-flight dry-run VRAM check (`palito check --dry-run`) must fail before downloading weights.
- Kill Switch is the floating island button only (no privileged `evdev` setup); no sensitive action guard in v1; `OsAdapter::accessibility_tree()` returns `None` in v1.
- Action grammar must emit `{ "thought", "target_desc", "action", "x", "y" }` and support opt-in local `--record` trajectory logging.

## Review Focus

1. **Corrupt or oversized `palito.toml` on an 8 GB GPU:** Manifest specifies `pinned_gpu` models exceeding `usable_vram`; `palito check --dry-run` must return a non-zero exit code with a per-model VRAM ledger and concrete remediation hint before any download starts (covered in Task 2).
2. **Kill Switch clicked mid-prefill:** Clicking the Kill Switch while `SlotRun` is inside a long prompt prefill must abort within `<10 ms` (chunk boundary) and flush any queued `InputInjector` actions so zero post-abort clicks occur (covered in Task 4 & Task 8).
3. **Role aliasing (`planner == grounder`) in Single-Model mode:** Both roles point to the same `ModelId`; `ModelManager` must load weights and KV cache **once** while applying each role's distinct sampling/priority/grammar defaults (covered in Task 5).
4. **Role capability mismatch:** Binding `"grounder"` to a text-only LLM or sending an `stt` role to `/v1/chat/completions` must fail fast with `CapabilityMismatch` / HTTP `400` rather than panicking mid-inference (covered in Task 5 & Task 6).
5. **Wayland portal denial or missing compositor support:** If the user cancels the `xdg-desktop-portal` `ScreenCast`/`RemoteDesktop` prompt, `WaylandAdapter` must return a structured `OsError::PermissionDenied` and exit cleanly without crashing or leaving dangling portal sessions (covered in Task 7).

---

## File Structure

- `Cargo.toml` — Add `toml` dependency and optional `dive` / `wayland` feature flags.
- `src/manager/mod.rs` — Public `ModelManager`, `ModelId`, `RoleId`, `Target`, `RoleBinding`, `ModelCapabilities`, `Priority`, `CancelFlag`, `LlmClient`.
- `src/manager/manifest.rs` — `Manifest` (`manifest_version = 1`), `[runtime]`, `[models.*]`, `[roles]`, `[profiles.*]`, profile selection, and pre-flight VRAM estimator (`PreflightReport`).
- `src/manager/arbiter.rs` — `GpuRuntime`, `VramArbiter`, `ResidencyPolicy`, `ModelBudget`, `ModelLease`, dynamic Wayland reserve, and `EvictableGpu` LRU eviction logic.
- `src/cuda.rs` — Add `CudaBackend::open_with_runtime` accepting injected `Arc<CudaContext>`, non-blocking `CudaStream`, and explicit `VramArbiter` budget (keeping existing `open` intact).
- `src/slots/run.rs` & `src/slots/scheduler.rs` — Add `CancelFlag` (`Arc<AtomicBool>`) checked per prefill chunk (interactive cap ≤ 512 tokens) and per decode step; add `PausedBackpressure` slot state.
- `src/server/mod.rs` — Refactor `AppState` to wrap `Arc<ModelManager>`, resolve `role:` → `RoleId` → `ModelId` on the `model` field, and add optional Unix Domain Socket listener.
- `src/dive/mod.rs` — `Planner` and `Grounder` traits, Single-Model unified implementation, decomposed action grammar `{ thought, target_desc, action, x, y }`, agent loop, and `--record` local trajectory logger.
- `src/dive/os/mod.rs` — Pluggable `OsAdapter` trait (`ScreenCapture`, `InputInjector`, `FloatingIsland`, optional `accessibility_tree()` returning `None`).
- `src/dive/os/wayland.rs` — `WaylandAdapter` (`ashpd` `ScreenCast` + PipeWire, `RemoteDesktop` + `libei`, floating island window with Kill Switch button).
- `src/main.rs` — Wire `palito check --dry-run --manifest <path>`, `palito serve --config <path>`, and `palito dive [--manifest <path>] [--profile <name>] [--record <dir>] [--serve <addr>]`.

---

### Task 1: Declarative Manifest Schema & Profile Resolution (`palito.toml`)

**Files:**
- Modify: `Cargo.toml`
- Create: `src/manager/manifest.rs`
- Create: `src/manager/mod.rs`
- Test: `tests/manifest_tests.rs`

**Interfaces:**
- Produces: `Manifest::from_toml_str(&str) -> Result<Manifest>`, `Manifest::embedded_default() -> Manifest`, `Manifest::resolve_profile(&self, hw: &HardwareProbe, explicit: Option<&str>) -> Result<ResolvedManifest>`, `RoleId`, `ModelId`, `ModelKind`, `ModelCapabilities`, `ResidencyPolicy`.

- [ ] **Step 1: Write failing tests for manifest parsing, role aliasing, and profile selection**

In `tests/manifest_tests.rs`:
- `test_parse_manifest_v1_and_alias_roles`: parses a TOML manifest with `manifest_version = 1`, `[runtime]`, `[models.vlm_4b]`, `[roles]` (`planner = "vlm_4b"`, `grounder = "vlm_4b"`), verifies both roles resolve to the same `ModelId` and unused models are excluded from `active_models()`.
- `test_auto_select_profile_by_vram`: verifies `HardwareProbe { vram_mb: 8192, backend: "cuda" }` selects `compact_8gb` and `HardwareProbe { vram_mb: 32768, backend: "cuda" }` selects `dual_24gb`.
- `test_reject_unsupported_manifest_version`: verifies `manifest_version = 99` returns a clear `Err`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test manifest_tests`
Expected: FAIL (module `palito::manager::manifest` not found).

- [ ] **Step 3: Add `toml` to `Cargo.toml` and implement `src/manager/manifest.rs` + `src/manager/mod.rs`**

Implement `Manifest`, `RuntimeConfig`, `ModelSpec`, `ProfileSpec`, `HardwareProbe`, `ResolvedManifest`, and `Manifest::embedded_default()` (zero-config default manifest). Reject unknown `manifest_version` and conflicting residency/backend settings.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test manifest_tests`
Expected: PASS (3/3).

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml src/manager/mod.rs src/manager/manifest.rs tests/manifest_tests.rs
git commit -m "feat(manager): add declarative palito.toml manifest schema and profile resolution"
```

---

### Task 2: Pre-Flight Dry-Run VRAM Estimator (`palito check --dry-run`)

**Files:**
- Modify: `src/manager/manifest.rs`
- Modify: `src/main.rs`
- Test: `tests/manifest_tests.rs`

**Interfaces:**
- Consumes: `ResolvedManifest`, `HardwareProbe` (Task 1).
- Produces: `estimate_vram(&ResolvedManifest, &HardwareProbe, &dyn MetadataResolver) -> PreflightReport`, `PreflightStatus::{Pass, Warn, Fail}`, CLI subcommand `palito check --dry-run [--manifest <path>] [--profile <name>]`.

- [ ] **Step 1: Write failing tests for VRAM ledger calculation and OOM pre-flight failure**

In `tests/manifest_tests.rs`:
- `test_preflight_fails_on_8gb_oom_with_remediation_hint`: mocks a 8192 MiB GPU with `desktop_vram_reserve_mb = 1200` and a `pinned_gpu` 14B model (`weights = 9000 MiB`); asserts `report.status == PreflightStatus::Fail` and `report.hints` is non-empty.
- `test_preflight_passes_compact_8gb_profile`: asserts a 4B VLM (`weights = 3200 MiB`, `kv = 900 MiB`) + `cpu_only` STT/TTS returns `PreflightStatus::Pass`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test manifest_tests`
Expected: FAIL (`estimate_vram` not defined).

- [ ] **Step 3: Implement `estimate_vram`, `PreflightReport`, and `palito check --dry-run` CLI**

Compute dynamic Wayland reserve `clamp(12% of total_vram, 768 MiB, 2048 MiB)` (overridable via `desktop_vram_reserve_mb`), sum `PinnedGpu` + `max(EvictableGpu)` + `ScratchArena`, print a per-model VRAM ledger table, and exit non-zero on `PreflightStatus::Fail`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test manifest_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manager/manifest.rs src/main.rs tests/manifest_tests.rs
git commit -m "feat(manager): add pre-flight dry-run VRAM estimator and palito check CLI"
```

---

### Task 3: `VramArbiter`, `ResidencyPolicy`, and Shared `GpuRuntime`

**Files:**
- Create: `src/manager/arbiter.rs`
- Modify: `src/manager/mod.rs`
- Modify: `src/cuda.rs`
- Test: `tests/arbiter_tests.rs`

**Interfaces:**
- Consumes: `ModelId`, `ResidencyPolicy` (Task 1).
- Produces: `VramArbiter::new(total_vram: u64, wayland_reserve: u64) -> VramArbiter`, `VramArbiter::register(ModelId, ResidencyPolicy, ModelBudget, Arc<dyn EvictableModel>)`, `VramArbiter::acquire(ModelId) -> Result<ModelLease>`, `GpuRuntime` (feature-gated `cuda`), `CudaBackend::open_with_runtime(...)`.

- [ ] **Step 1: Write failing unit tests for `VramArbiter` admission, LRU eviction, and CPU fallback**

In `tests/arbiter_tests.rs` (pure CPU/mock tests, no GPU required):
- `test_arbiter_evicts_lru_evictable_model_under_pressure`: registers `PinnedGpu` VLM (4 GiB) + two `EvictableGpu` models (1.5 GiB each) in a 6 GiB usable budget; acquiring the second evictable model triggers `evict_gpu()` on the first and succeeds.
- `test_arbiter_returns_cpu_fallback_on_wayland_spike`: simulates `driver_free < wayland_reserve` and asserts `acquire()` returns `ModelLease::CpuFallback` when `cpu_fallback == true`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test arbiter_tests`
Expected: FAIL.

- [ ] **Step 3: Implement `src/manager/arbiter.rs` and `CudaBackend::open_with_runtime` in `src/cuda.rs`**

Implement `VramArbiter` with `ModelLedger`, LRU `EvictableGpu` eviction, dynamic Wayland headroom guard, and `GpuRuntime` holding a single shared `Arc<CudaContext>` + per-model `CU_STREAM_NON_BLOCKING` stream (removing legacy stream-0 fallback when opened via `open_with_runtime`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test arbiter_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manager/arbiter.rs src/manager/mod.rs src/cuda.rs tests/arbiter_tests.rs
git commit -m "feat(manager): add VramArbiter, ResidencyPolicy, and shared GpuRuntime"
```

---

### Task 4: Chunk-Level `CancelFlag` (`<10 ms` Abort) & Non-Blocking Backpressure in `src/slots/`

**Files:**
- Modify: `src/slots/run.rs`
- Modify: `src/slots/scheduler.rs`
- Test: `tests/slot_cancel_tests.rs`

**Interfaces:**
- Produces: `CancelFlag(Arc<AtomicBool>)` with `CancelFlag::cancel()` and `CancelFlag::is_cancelled()`, interactive prefill chunk cap (`INTERACTIVE_PREFILL_CHUNK = 512`), `SlotState::PausedBackpressure`.

- [ ] **Step 1: Write failing tests for mid-prefill cancellation and backpressure pausing**

In `tests/slot_cancel_tests.rs`:
- `test_cancel_flag_aborts_between_prefill_chunks`: flips `CancelFlag` after the first chunk and asserts `SlotRun` terminates immediately with `FinishReason::Cancelled` without evaluating remaining chunks.
- `test_full_bounded_channel_pauses_slot_without_blocking_other_slots`: fills slot 0's bounded output channel and asserts `Scheduler::round()` marks slot 0 `PausedBackpressure` while advancing slot 1 normally.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test slot_cancel_tests`
Expected: FAIL.

- [ ] **Step 3: Refactor `src/slots/run.rs` and `src/slots/scheduler.rs`**

Check `CancelFlag` between every prefill chunk (capping interactive turns at ≤ 512 tokens) and before every decode step; add `PausedBackpressure` handling on `try_send` full.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test slot_cancel_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/slots/run.rs src/slots/scheduler.rs tests/slot_cancel_tests.rs
git commit -m "feat(slots): add chunk-level CancelFlag and non-blocking PausedBackpressure"
```

---

### Task 5: In-Process `ModelManager`, Role Routing & `LlmClient`

**Files:**
- Modify: `src/manager/mod.rs`
- Create: `src/manager/client.rs`
- Test: `tests/model_manager_tests.rs`

**Interfaces:**
- Consumes: `ResolvedManifest` (Task 1), `VramArbiter` (Task 3), `CancelFlag` (Task 4).
- Produces: `ModelManager::from_manifest(ResolvedManifest) -> Result<Arc<ModelManager>>`, `ModelManager::llm(Target) -> Result<LlmClient>`, `ModelManager::cancel_all()`, `Target::{Role(RoleId), Model(ModelId)}`, `Priority::{RealtimeAudio, Interactive, Standard, Background}`.

- [ ] **Step 1: Write failing tests for role aliasing, capability mismatch, and priority routing**

In `tests/model_manager_tests.rs`:
- `test_single_model_role_aliasing_loads_once`: binds `planner` and `grounder` to the same `ModelId`; asserts physical load count == 1 while `planner` and `grounder` retain distinct `RoleBinding` defaults.
- `test_capability_mismatch_fails_fast`: attempts `manager.llm(Target::Role("stt".into()))` and asserts `Err(ManagerError::CapabilityMismatch { .. })`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test model_manager_tests`
Expected: FAIL.

- [ ] **Step 3: Implement `ModelManager`, `ManagedEngine`, `RoleBinding`, and `LlmClient`**

Wire `ModelManager` with 4-lane priority scheduling, shared `CancelFlag` tree, and `LlmClient::generate_stream(LlmRequest, CancelFlag)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test model_manager_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/manager/mod.rs src/manager/client.rs tests/model_manager_tests.rs
git commit -m "feat(manager): implement in-process ModelManager with role routing and LlmClient"
```

---

### Task 6: Thin HTTP/UDS Server Facade over `Arc<ModelManager>`

**Files:**
- Modify: `src/server/mod.rs`
- Modify: `src/main.rs`
- Test: `tests/server_role_routing_tests.rs`

**Interfaces:**
- Consumes: `Arc<ModelManager>`, `Target`, `Priority` (Task 5).
- Produces: `palito serve --config <palito.toml> [--uds <path>]`, OpenAI/Anthropic `model` field resolution (`role:<name>` → `RoleId` → `ModelId`), enriched `GET /v1/models`.

- [ ] **Step 1: Write failing tests for HTTP role resolution and capability error mapping**

In `tests/server_role_routing_tests.rs`:
- `test_http_model_field_resolves_role_and_model_id`: verifies `"model": "grounder"` and `"model": "role:grounder"` route to the bound engine, unknown model returns `404`, and capability mismatch returns `400`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test server_role_routing_tests`
Expected: FAIL.

- [ ] **Step 3: Refactor `src/server/mod.rs` to delegate to `Arc<ModelManager>` and add optional UDS listener**

Preserve existing single-model CLI flags (`palito serve <model>`) by synthesizing a 1-model `ResolvedManifest` internally.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test server_role_routing_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/server/mod.rs src/main.rs tests/server_role_routing_tests.rs
git commit -m "feat(server): route OpenAI/Anthropic endpoints through ModelManager roles + UDS"
```

---

### Task 7: Pluggable `OsAdapter` Trait & `WaylandAdapter` (Portal + PipeWire + `libei` + Floating Island)

**Files:**
- Modify: `Cargo.toml`
- Create: `src/dive/os/mod.rs`
- Create: `src/dive/os/wayland.rs`
- Test: `tests/os_adapter_tests.rs`

**Interfaces:**
- Produces: `OsAdapter` trait (`capture_frame`, `inject_action`, `flush_pending_input`, `accessibility_tree() -> None`, `kill_switch_flag() -> CancelFlag`), `NormalizedCoord { u: u16, v: u16 }` (`0..=1000`), `map_normalized_to_region(NormalizedCoord, RegionRect) -> (f64, f64)`, `WaylandAdapter` (feature `wayland`), `MockOsAdapter` for headless tests.

- [ ] **Step 1: Write failing tests for coordinate mapping, `MockOsAdapter`, and portal-denial error handling**

In `tests/os_adapter_tests.rs`:
- `test_normalized_coord_mapping_invariant_to_region_offset_and_scale`: verifies `(0, 0)`, `(500, 500)`, `(1000, 1000)` map accurately onto arbitrary `ei_region` rectangles with fractional scaling.
- `test_portal_denial_returns_permission_denied`: verifies cancelled portal response maps cleanly to `OsError::PermissionDenied` without panic.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test os_adapter_tests`
Expected: FAIL.

- [ ] **Step 3: Implement `src/dive/os/mod.rs` and `src/dive/os/wayland.rs`**

Add `ashpd`, `pipewire`, and `rei` behind the `wayland` feature flag; implement `ScreenCast` + `RemoteDesktop`/`libei` session setup, `flush_pending_input()`, and the minimal floating island window containing the **Kill Switch button** wired directly to `CancelFlag::cancel()`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --test os_adapter_tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml src/dive/os/mod.rs src/dive/os/wayland.rs tests/os_adapter_tests.rs
git commit -m "feat(dive): add pluggable OsAdapter trait and Linux WaylandAdapter"
```

---

### Task 8: Phase 1 Text-Driven `palito dive` Agent Loop (`Planner` + `Grounder`, Grammar, `--record`)

**Files:**
- Create: `src/dive/mod.rs`
- Modify: `src/lib.rs`
- Modify: `src/main.rs`
- Test: `tests/dive_loop_tests.rs`

**Interfaces:**
- Consumes: `Arc<ModelManager>`, `LlmClient` (Task 5), `OsAdapter`, `MockOsAdapter` (Task 7).
- Produces: `Planner` and `Grounder` traits, `UnifiedSingleModelAgent`, `ActionSchema` (`{ thought, target_desc, action, x, y }`), `DiveSession::run_instruction(&str)`, `--record <dir>` JSONL trajectory logger, CLI `palito dive [--manifest <path>] [--profile <name>] [--record <dir>] [--serve <addr>]`.

- [ ] **Step 1: Write failing tests for the decomposed action grammar, Kill Switch abort, and `--record` trajectory output**

In `tests/dive_loop_tests.rs`:
- `test_action_grammar_parses_decomposed_payload`: verifies `{ "thought": "...", "target_desc": "Save button", "action": "click", "x": 500, "y": 250 }` deserializes cleanly and rejects malformed coordinates (`> 1000`).
- `test_kill_switch_stops_loop_and_flushes_input`: triggers `CancelFlag` mid-turn on `MockOsAdapter` and asserts zero subsequent actions are injected and `flush_pending_input()` was called.
- `test_record_flag_writes_local_trajectory_jsonl`: runs a 2-step mock session with `--record` into a temp dir and verifies `trajectory.jsonl` contains `(thought, target_desc, action, x, y)`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --test dive_loop_tests`
Expected: FAIL.

- [ ] **Step 3: Implement `src/dive/mod.rs` and wire `palito dive` in `src/main.rs`**

Wire `ModelManager` in-process, optional `--serve` co-hosting, `Planner`/`Grounder` traits backed by `Target::Role("planner")` / `Target::Role("grounder")`, grammar-constrained action decoding via `src/grammar/`, and `--record` local JSONL logging.

- [ ] **Step 4: Run full test suite**

Run: `cargo test --tests`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/dive/mod.rs src/lib.rs src/main.rs tests/dive_loop_tests.rs
git commit -m "feat(dive): add Phase 1 text-driven palito dive agent loop and --record logger"
```
