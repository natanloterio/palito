pub mod arbiter;
pub mod client;
pub mod manifest;

#[cfg(feature = "cuda")]
pub use arbiter::GpuRuntime;
pub use arbiter::{
    DriverFreeProbe, EvictableModel, GpuLease, MAX_WAYLAND_RESERVE_BYTES,
    MIN_WAYLAND_RESERVE_BYTES, ModelBudget, ModelLease, ModelLedger, ModelLedgerEntry,
    ResidencyState, VramArbiter, default_wayland_reserve,
};
pub use client::{
    AudioStreamSender, DEFAULT_AUDIO_STREAM_CHANNEL_CAPACITY, DEFAULT_OUTETTS_VOCODER_SOURCE,
    DEFAULT_STREAM_CHANNEL_CAPACITY, ImageInput, LlmChunk, LlmClient, LlmFinish, LlmRequest,
    LlmStream, LlmStreamEvent, LlmStreamSender, ManagedEngine, OuteTtsEngine, RealLlmEngine,
    SttClient, SttEngine, TtsClient, TtsEngine, resolve_model_source,
};
pub use manifest::{
    ArtifactAuthMode, HardwareProbe, Manifest, ModelCapabilities, ModelId, ModelKind, ModelSpec,
    ProfileSpec, ResidencyPolicy, ResolvedManifest, RoleId, RuntimeConfig, SourceUri,
    verify_file_sha256, verify_sha256_bytes,
};
pub use crate::slots::CancelFlag;

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, SyncSender, sync_channel};
#[cfg(feature = "cuda")]
use std::sync::OnceLock;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::audio::{AudioPcmStream, SttTranscript, TtsRequest};

use crate::grammar::JsonSchema;
use crate::manager::manifest::{DefaultMetadataResolver, MetadataResolver};
use crate::sampling::Sampling;

/// Logical or physical target for model routing.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    Role(RoleId),
    Model(ModelId),
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Target::Role(role) => write!(f, "role:{role}"),
            Target::Model(model) => write!(f, "model:{model}"),
        }
    }
}

/// 4-lane scheduling priority (`RealtimeAudio` > `Interactive` > `Standard` > `Background`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    Background = 0,
    #[default]
    Standard = 1,
    Interactive = 2,
    RealtimeAudio = 3,
}

impl Priority {
    /// 0-based lane index where `0` is highest priority (`RealtimeAudio`) and `3` is lowest (`Background`).
    pub const fn lane_index(self) -> usize {
        match self {
            Priority::RealtimeAudio => 0,
            Priority::Interactive => 1,
            Priority::Standard => 2,
            Priority::Background => 3,
        }
    }

    pub const fn is_interactive(self) -> bool {
        matches!(self, Priority::RealtimeAudio | Priority::Interactive)
    }
}

/// Per-role defaults applied when addressing a physical model via [`Target::Role`].
#[derive(Clone, Debug, PartialEq)]
pub struct RoleBinding {
    pub role: RoleId,
    pub model_id: ModelId,
    pub default_priority: Priority,
    pub default_sampling: Sampling,
    pub default_max_tokens: Option<u32>,
    pub default_json_schema: Option<JsonSchema>,
    pub default_stop: Vec<String>,
    pub system_prompt: Option<String>,
}

impl RoleBinding {
    /// Constructs sensible role-specific defaults for a resolved `(role, model_id)` binding.
    pub fn default_for(role: RoleId, model_id: ModelId) -> Self {
        match role.as_str() {
            "planner" => Self {
                role,
                model_id,
                default_priority: Priority::Interactive,
                default_sampling: Sampling {
                    temperature: 0.2,
                    ..Sampling::GREEDY
                },
                default_max_tokens: Some(1024),
                default_json_schema: None,
                default_stop: Vec::new(),
                system_prompt: None,
            },
            "grounder" => Self {
                role,
                model_id,
                default_priority: Priority::Interactive,
                default_sampling: Sampling::GREEDY,
                default_max_tokens: Some(128),
                default_json_schema: None,
                default_stop: Vec::new(),
                system_prompt: None,
            },
            "stt" | "tts" => Self {
                role,
                model_id,
                default_priority: Priority::RealtimeAudio,
                default_sampling: Sampling::GREEDY,
                default_max_tokens: None,
                default_json_schema: None,
                default_stop: Vec::new(),
                system_prompt: None,
            },
            _ => Self {
                role,
                model_id,
                default_priority: Priority::Standard,
                default_sampling: Sampling::GREEDY,
                default_max_tokens: None,
                default_json_schema: None,
                default_stop: Vec::new(),
                system_prompt: None,
            },
        }
    }
}

/// Summary of role and model changes applied by [`ModelManager::reload_roles`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReloadReport {
    /// Previous profile name, if any.
    pub previous_profile: Option<String>,
    /// New profile name, if any.
    pub new_profile: Option<String>,
    /// Roles newly added in the reloaded manifest.
    pub added_roles: Vec<RoleId>,
    /// Roles whose target `ModelId` changed: `(role, old_model, new_model)`.
    pub updated_roles: Vec<(RoleId, ModelId, ModelId)>,
    /// Roles removed in the reloaded manifest.
    pub removed_roles: Vec<RoleId>,
    /// Physical models newly added to the manager's active table.
    pub added_models: Vec<ModelId>,
    /// Physical models retained across the reload (reusing loaded engines when specs match).
    pub kept_models: Vec<ModelId>,
    /// Physical models removed from the manager's active table.
    pub removed_models: Vec<ModelId>,
    /// Number of in-flight or queued jobs drained before swapping the role table.
    pub drained_jobs: usize,
}

/// Structured errors returned by [`ModelManager`] and modality clients.
#[derive(Debug, thiserror::Error)]
pub enum ManagerError {
    #[error("unknown role '{0}'")]
    UnknownRole(RoleId),

    #[error("unknown model '{0}'")]
    UnknownModel(ModelId),

    #[error(
        "capability mismatch for target {target} (model '{model_id}'): required {required}, available {available:?}"
    )]
    CapabilityMismatch {
        target: Target,
        model_id: ModelId,
        required: &'static str,
        available: ModelCapabilities,
    },

    #[error("failed to load model '{model_id}': {source}")]
    EngineLoad {
        model_id: ModelId,
        #[source]
        source: crate::Error,
    },

    #[error("request cancelled")]
    Cancelled,

    #[error("scheduler error: {0}")]
    Scheduler(String),

    #[error(transparent)]
    Core(#[from] crate::Error),
}

pub type ManagerResult<T> = std::result::Result<T, ManagerError>;

/// Factory invoked at most once per physical [`ModelId`] to instantiate its [`ManagedEngine`].
pub type EngineFactory =
    Arc<dyn Fn(&ModelId, &ModelSpec) -> crate::Result<Arc<dyn ManagedEngine>> + Send + Sync>;

/// Thin adapter allowing `Arc<dyn ManagedEngine>` to be registered with [`VramArbiter`].
struct EvictableAdapter(Arc<dyn ManagedEngine>);

impl EvictableModel for EvictableAdapter {
    fn evict_gpu(&self) -> crate::Result<()> {
        self.0.evict_gpu()
    }

    fn reload_gpu(&self) -> crate::Result<()> {
        self.0.reload_gpu()
    }
}

struct ModelSlot {
    spec: ModelSpec,
    engine: Mutex<Option<Arc<dyn ManagedEngine>>>,
    load_count: AtomicUsize,
}

/// Hierarchical cancellation tree backing `ModelManager::cancel_all()`.
struct CancelTree {
    next_id: AtomicU64,
    active_flags: Mutex<BTreeMap<u64, CancelFlag>>,
}

impl CancelTree {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            active_flags: Mutex::new(BTreeMap::new()),
        }
    }

    fn register_owned(self: &Arc<Self>, flag: CancelFlag) -> CancelRegistration {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .active_flags
            .lock()
            .expect("CancelTree mutex poisoned");
        guard.retain(|_, existing| !existing.is_cancelled());
        guard.insert(id, flag);
        CancelRegistration {
            id,
            tree: Arc::clone(self),
        }
    }

    fn child_handle(self: &Arc<Self>) -> CancelHandle {
        let flag = CancelFlag::new();
        let reg = self.register_owned(flag.clone());
        CancelHandle { flag, _reg: reg }
    }

    fn cancel_all(&self) {
        let mut guard = self
            .active_flags
            .lock()
            .expect("CancelTree mutex poisoned");
        for flag in guard.values() {
            flag.cancel();
        }
        guard.clear();
    }
}

struct CancelRegistration {
    id: u64,
    tree: Arc<CancelTree>,
}

impl Drop for CancelRegistration {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tree.active_flags.lock() {
            guard.remove(&self.id);
        }
    }
}

/// RAII handle to a child [`CancelFlag`] linked to [`ModelManager::cancel_all`].
///
/// Automatically unregisters itself from the manager's cancellation tree when dropped,
/// preventing memory growth in long-running sessions.
pub struct CancelHandle {
    flag: CancelFlag,
    _reg: CancelRegistration,
}

impl CancelHandle {
    pub fn flag(&self) -> CancelFlag {
        self.flag.clone()
    }

    pub fn cancel(&self) {
        self.flag.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.is_cancelled()
    }
}

impl std::ops::Deref for CancelHandle {
    type Target = CancelFlag;

    fn deref(&self) -> &Self::Target {
        &self.flag
    }
}

enum JobPayload {
    Llm {
        request: LlmRequest,
        sender: LlmStreamSender,
    },
    Stt {
        pcm: Arc<[f32]>,
        reply: SyncSender<ManagerResult<SttTranscript>>,
    },
    Tts {
        request: TtsRequest,
        sender: AudioStreamSender,
    },
}

fn fail_job_payload(payload: JobPayload, err: ManagerError) {
    match payload {
        JobPayload::Llm { sender, .. } => {
            sender.send_terminal(LlmStreamEvent::Error(err));
        }
        JobPayload::Stt { reply, .. } => {
            let _ = reply.try_send(Err(err));
        }
        JobPayload::Tts { sender, .. } => {
            let core_err = match err {
                ManagerError::Cancelled => crate::Error::Cancelled,
                ManagerError::Core(e) => e,
                other => crate::Error::Backend(other.to_string()),
            };
            sender.send_error(core_err);
        }
    }
}

struct ScheduledJob {
    model_id: ModelId,
    engine: Arc<dyn ManagedEngine>,
    payload: JobPayload,
    cancel: CancelFlag,
    _cancel_reg: CancelRegistration,
}

struct SchedulerState {
    lanes: [VecDeque<ScheduledJob>; 4],
    in_flight: usize,
    completed_jobs: u64,
    shutdown: bool,
}

impl SchedulerState {
    fn new() -> Self {
        Self {
            lanes: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
            in_flight: 0,
            completed_jobs: 0,
            shutdown: false,
        }
    }

    fn pop_highest(&mut self) -> Option<ScheduledJob> {
        for lane in &mut self.lanes {
            if let Some(job) = lane.pop_front() {
                return Some(job);
            }
        }
        None
    }

    fn has_work(&self) -> bool {
        self.lanes.iter().any(|lane| !lane.is_empty())
    }

    fn queued_count(&self) -> usize {
        self.lanes.iter().map(VecDeque::len).sum()
    }
}

struct PriorityScheduler {
    state: Mutex<SchedulerState>,
    cv: Condvar,
    drain_cv: Condvar,
}

impl PriorityScheduler {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SchedulerState::new()),
            cv: Condvar::new(),
            drain_cv: Condvar::new(),
        })
    }

    fn enqueue(&self, priority: Priority, job: ScheduledJob) -> ManagerResult<()> {
        let mut guard = self.state.lock().expect("PriorityScheduler mutex poisoned");
        if guard.shutdown {
            return Err(ManagerError::Scheduler("scheduler has shut down".into()));
        }
        guard.lanes[priority.lane_index()].push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    /// Waits for all queued and in-flight jobs to complete cleanly without cancelling them.
    fn drain(&self) -> usize {
        let mut guard = self.state.lock().expect("PriorityScheduler mutex poisoned");
        let start_completed = guard.completed_jobs;
        let initial_pending = guard.in_flight + guard.queued_count();
        while !guard.shutdown && (guard.in_flight > 0 || guard.has_work()) {
            guard = self
                .drain_cv
                .wait(guard)
                .expect("PriorityScheduler mutex poisoned");
        }
        let completed_delta = guard.completed_jobs.saturating_sub(start_completed) as usize;
        completed_delta.max(initial_pending)
    }

    fn cancel_queued(&self) {
        let mut guard = self.state.lock().expect("PriorityScheduler mutex poisoned");
        let mut cancelled = Vec::new();
        for lane in &mut guard.lanes {
            while let Some(job) = lane.pop_front() {
                job.cancel.cancel();
                cancelled.push(job);
            }
        }
        if guard.in_flight == 0 && !guard.has_work() {
            self.drain_cv.notify_all();
        }
        drop(guard);
        for job in cancelled {
            fail_job_payload(job.payload, ManagerError::Cancelled);
        }
    }

    fn shutdown(&self) {
        let mut guard = self.state.lock().expect("PriorityScheduler mutex poisoned");
        guard.shutdown = true;
        self.cv.notify_all();
        self.drain_cv.notify_all();
    }
}

struct InFlightGuard {
    scheduler: Arc<PriorityScheduler>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.scheduler.state.lock() {
            guard.in_flight = guard.in_flight.saturating_sub(1);
            guard.completed_jobs = guard.completed_jobs.wrapping_add(1);
            if guard.in_flight == 0 && !guard.has_work() {
                self.scheduler.drain_cv.notify_all();
            }
        }
    }
}

fn spawn_scheduler_worker(
    scheduler: Arc<PriorityScheduler>,
    arbiter: Arc<VramArbiter>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("palito-model-manager".into())
        .spawn(move || {
            loop {
                let job = {
                    let mut guard = scheduler
                        .state
                        .lock()
                        .expect("PriorityScheduler mutex poisoned");
                    while !guard.shutdown && !guard.has_work() {
                        guard = scheduler
                            .cv
                            .wait(guard)
                            .expect("PriorityScheduler mutex poisoned");
                    }
                    if let Some(job) = guard.pop_highest() {
                        guard.in_flight += 1;
                        job
                    } else if guard.shutdown {
                        break;
                    } else {
                        continue;
                    }
                };
                let _in_flight = InFlightGuard {
                    scheduler: Arc::clone(&scheduler),
                };

                if job.cancel.is_cancelled() {
                    fail_job_payload(job.payload, ManagerError::Cancelled);
                    continue;
                }

                let lease = match arbiter.acquire(job.model_id.clone()) {
                    Ok(lease) => lease,
                    Err(err) => {
                        fail_job_payload(job.payload, ManagerError::Core(err));
                        continue;
                    }
                };
                let use_cpu = lease.is_cpu_fallback();

                match job.payload {
                    JobPayload::Llm { request, sender } => {
                        let outcome =
                            job.engine
                                .generate_llm_stream(request, job.cancel.clone(), &sender);
                        drop(lease);

                        match outcome {
                            Ok(finish) => {
                                if job.cancel.is_cancelled() {
                                    sender.send_terminal(LlmStreamEvent::Error(
                                        ManagerError::Cancelled,
                                    ));
                                } else {
                                    sender.send_terminal(LlmStreamEvent::Finished(finish));
                                }
                            }
                            Err(crate::Error::Cancelled) => {
                                sender.send_terminal(LlmStreamEvent::Error(
                                    ManagerError::Cancelled,
                                ));
                            }
                            Err(err) => {
                                sender.send_terminal(LlmStreamEvent::Error(ManagerError::Core(
                                    err,
                                )));
                            }
                        }
                    }
                    JobPayload::Stt { pcm, reply } => {
                        let outcome =
                            job.engine
                                .transcribe_stt(&pcm, use_cpu, job.cancel.clone());
                        drop(lease);

                        let res = match outcome {
                            Ok(_) if job.cancel.is_cancelled() => Err(ManagerError::Cancelled),
                            Ok(transcript) => Ok(transcript),
                            Err(crate::Error::Cancelled) => Err(ManagerError::Cancelled),
                            Err(err) => Err(ManagerError::Core(err)),
                        };
                        let _ = reply.try_send(res);
                    }
                    JobPayload::Tts { request, sender } => {
                        let outcome = job.engine.synthesize_tts_stream(
                            request,
                            use_cpu,
                            job.cancel.clone(),
                            &sender,
                        );
                        drop(lease);

                        match outcome {
                            Ok(()) => {
                                if job.cancel.is_cancelled() {
                                    sender.send_error(crate::Error::Cancelled);
                                }
                            }
                            Err(crate::Error::Cancelled) => {
                                sender.send_error(crate::Error::Cancelled);
                            }
                            Err(err) => {
                                sender.send_error(err);
                            }
                        }
                    }
                }
            }
        })
        .expect("failed to spawn palito-model-manager worker thread")
}

fn resolve_local_model_path(id: &ModelId, spec: &ModelSpec) -> crate::Result<std::path::PathBuf> {
    resolve_model_source(id, &spec.source).map_err(|err| match err {
        ManagerError::Core(core_err) => core_err,
        ManagerError::EngineLoad { source, .. } => source,
        other => crate::Error::Invalid(other.to_string()),
    })
}

#[cfg(feature = "cuda")]
struct SharedGpuRuntime {
    device: usize,
    arbiter: Arc<VramArbiter>,
    wire_arbiter_probe: bool,
    runtime: OnceLock<Arc<GpuRuntime>>,
    init_lock: Mutex<()>,
}

#[cfg(feature = "cuda")]
impl SharedGpuRuntime {
    fn new(device: usize, arbiter: Arc<VramArbiter>, wire_arbiter_probe: bool) -> Self {
        Self {
            device,
            arbiter,
            wire_arbiter_probe,
            runtime: OnceLock::new(),
            init_lock: Mutex::new(()),
        }
    }

    fn get_or_init(&self) -> crate::Result<Arc<GpuRuntime>> {
        if let Some(rt) = self.runtime.get() {
            return Ok(Arc::clone(rt));
        }
        let _guard = self
            .init_lock
            .lock()
            .expect("SharedGpuRuntime init_lock poisoned");
        if let Some(rt) = self.runtime.get() {
            return Ok(Arc::clone(rt));
        }
        let context = cudarc::driver::CudaContext::new(self.device).map_err(|e| {
            crate::Error::Backend(format!("CUDA: failed to create shared context: {e}"))
        })?;
        context.bind_to_thread().map_err(|e| {
            crate::Error::Backend(format!("CUDA: failed to bind shared context: {e}"))
        })?;
        if self.wire_arbiter_probe {
            let probe_ctx = Arc::clone(&context);
            self.arbiter.set_driver_free_probe(Arc::new(move || {
                probe_ctx.bind_to_thread().ok()?;
                cudarc::driver::result::mem_get_info()
                    .ok()
                    .map(|(free, _)| free as u64)
            }));
        }
        let rt = Arc::new(GpuRuntime::with_arbiter(
            self.device,
            context,
            Arc::clone(&self.arbiter),
        ));
        let _ = self.runtime.set(Arc::clone(&rt));
        Ok(rt)
    }
}

fn default_engine_factory(
    gpu_device: usize,
    #[cfg(feature = "cuda")] shared_gpu: Arc<SharedGpuRuntime>,
) -> EngineFactory {
    Arc::new(move |id, spec| match spec.kind {
        ModelKind::Llm | ModelKind::Vlm => {
            #[cfg(feature = "cuda")]
            let engine = {
                let wants_gpu = spec.residency != ResidencyPolicy::CpuOnly
                    && !spec
                        .backend
                        .as_deref()
                        .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
                let runtime = if wants_gpu {
                    shared_gpu.get_or_init().ok()
                } else {
                    None
                };
                RealLlmEngine::open_with_runtime(id.clone(), spec, gpu_device, runtime)?
            };
            #[cfg(not(feature = "cuda"))]
            let engine = RealLlmEngine::open(id.clone(), spec, gpu_device)?;
            Ok(Arc::new(engine))
        }
        ModelKind::Stt => {
            let path = resolve_local_model_path(id, spec)?;
            let weights = crate::audio::load_stt_weights_from_gguf(&path)?;
            #[cfg(feature = "cuda")]
            let engine = {
                let wants_gpu = spec.residency != ResidencyPolicy::CpuOnly
                    && !spec
                        .backend
                        .as_deref()
                        .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
                let runtime = if wants_gpu {
                    match shared_gpu.get_or_init() {
                        Ok(rt) => Some(rt),
                        Err(_) if spec.cpu_fallback => None,
                        Err(err) => return Err(err),
                    }
                } else {
                    None
                };
                SttEngine::from_weights_with_runtime(id.clone(), spec, weights, runtime)?
            };
            #[cfg(not(feature = "cuda"))]
            let engine = SttEngine::from_weights(id.clone(), spec, weights, gpu_device)?;
            Ok(Arc::new(engine))
        }
        ModelKind::Tts => {
            let path = resolve_local_model_path(id, spec)?;
            let is_outetts = spec.vocoder.is_some()
                || crate::audio::OuteTtsVocabulary::detect_gguf_path(&path)?.is_some();
            if is_outetts {
                #[cfg(feature = "cuda")]
                let engine = {
                    let wants_gpu = spec.residency != ResidencyPolicy::CpuOnly
                        && !spec
                            .backend
                            .as_deref()
                            .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
                    let runtime = if wants_gpu {
                        match shared_gpu.get_or_init() {
                            Ok(rt) => Some(rt),
                            Err(_) if spec.cpu_fallback => None,
                            Err(err) => return Err(err),
                        }
                    } else {
                        None
                    };
                    OuteTtsEngine::open_with_runtime(id.clone(), spec, gpu_device, runtime)?
                };
                #[cfg(not(feature = "cuda"))]
                let engine = OuteTtsEngine::open(id.clone(), spec, gpu_device)?;
                Ok(Arc::new(engine))
            } else {
                let weights = crate::audio::load_tts_weights_from_gguf(&path)?;
                #[cfg(feature = "cuda")]
                let engine = {
                    let wants_gpu = spec.residency != ResidencyPolicy::CpuOnly
                        && !spec
                            .backend
                            .as_deref()
                            .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
                    let runtime = if wants_gpu {
                        match shared_gpu.get_or_init() {
                            Ok(rt) => Some(rt),
                            Err(_) if spec.cpu_fallback => None,
                            Err(err) => return Err(err),
                        }
                    } else {
                        None
                    };
                    TtsEngine::from_weights_with_runtime(id.clone(), spec, weights, runtime)?
                };
                #[cfg(not(feature = "cuda"))]
                let engine = TtsEngine::from_weights(id.clone(), spec, weights, gpu_device)?;
                Ok(Arc::new(engine))
            }
        }
        other => Err(crate::Error::Invalid(format!(
            "model '{id}' ({other:?}) does not have a built-in engine loader yet"
        ))),
    })
}

fn estimate_model_budget(id: &ModelId, spec: &ModelSpec) -> ModelBudget {
    if spec.residency == ResidencyPolicy::CpuOnly {
        return ModelBudget::new(0, true);
    }
    let est = DefaultMetadataResolver
        .estimate_model(id, spec)
        .unwrap_or_default();
    const MIB: u64 = 1024 * 1024;
    ModelBudget {
        weights_bytes: est.weights_mb.saturating_mul(MIB),
        kv_min_bytes: est.kv_mb.saturating_mul(MIB),
        vision_bytes: est.vision_mb.saturating_mul(MIB),
        scratch_bytes: est.overhead_mb.saturating_mul(MIB),
        cpu_fallback: spec.cpu_fallback,
    }
}

struct RoleTable {
    manifest: Arc<ResolvedManifest>,
    roles: BTreeMap<RoleId, RoleBinding>,
    models: BTreeMap<ModelId, Arc<ModelSlot>>,
}

/// Runtime-agnostic in-process orchestrator for heterogeneous local models.
///
/// Owns a [`ResolvedManifest`], [`VramArbiter`], per-role [`RoleBinding`] defaults,
/// deduplicated physical model loading, 4-lane priority scheduling, warm role reload,
/// and a shared [`CancelFlag`] tree.
pub struct ModelManager {
    table: RwLock<RoleTable>,
    reload_lock: Mutex<()>,
    arbiter: Arc<VramArbiter>,
    #[cfg(feature = "cuda")]
    gpu_runtime: Arc<SharedGpuRuntime>,
    factory: EngineFactory,
    cancel_tree: Arc<CancelTree>,
    scheduler: Arc<PriorityScheduler>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ModelManager {
    /// Constructs a [`ModelManager`] from a validated [`ResolvedManifest`] using
    /// probed hardware VRAM limits and the default local GGUF engine loader.
    pub fn from_manifest(resolved: ResolvedManifest) -> ManagerResult<Arc<Self>> {
        let device = resolved.runtime.device.unwrap_or(0);
        let hw = HardwareProbe::detect(resolved.runtime.backend.as_deref(), device);
        const MIB: u64 = 1024 * 1024;
        let total_vram = hw.vram_mb.saturating_mul(MIB);
        let wayland_reserve = manifest::compute_desktop_vram_reserve_mb(
            hw.vram_mb,
            resolved.runtime.desktop_vram_reserve_mb,
        )
        .saturating_mul(MIB);
        let arbiter = Arc::new(VramArbiter::new(total_vram, wayland_reserve));
        #[cfg(feature = "cuda")]
        let shared_gpu = Arc::new(SharedGpuRuntime::new(device, Arc::clone(&arbiter), true));
        let factory = default_engine_factory(
            device,
            #[cfg(feature = "cuda")]
            Arc::clone(&shared_gpu),
        );
        Self::from_manifest_inner(
            resolved,
            arbiter,
            factory,
            #[cfg(feature = "cuda")]
            shared_gpu,
        )
    }

    /// Constructs a [`ModelManager`] with an explicit [`VramArbiter`] and [`EngineFactory`].
    pub fn from_manifest_with_factory(
        resolved: ResolvedManifest,
        arbiter: Arc<VramArbiter>,
        factory: EngineFactory,
    ) -> ManagerResult<Arc<Self>> {
        #[cfg(feature = "cuda")]
        let shared_gpu = Arc::new(SharedGpuRuntime::new(
            resolved.runtime.device.unwrap_or(0),
            Arc::clone(&arbiter),
            false,
        ));
        Self::from_manifest_inner(
            resolved,
            arbiter,
            factory,
            #[cfg(feature = "cuda")]
            shared_gpu,
        )
    }

    fn from_manifest_inner(
        resolved: ResolvedManifest,
        arbiter: Arc<VramArbiter>,
        factory: EngineFactory,
        #[cfg(feature = "cuda")] gpu_runtime: Arc<SharedGpuRuntime>,
    ) -> ManagerResult<Arc<Self>> {
        let mut roles = BTreeMap::new();
        for (role_id, model_id) in &resolved.roles {
            if !resolved.models.contains_key(model_id) {
                return Err(ManagerError::UnknownModel(model_id.clone()));
            }
            roles.insert(
                role_id.clone(),
                RoleBinding::default_for(role_id.clone(), model_id.clone()),
            );
        }

        let mut models = BTreeMap::new();
        for (model_id, spec) in &resolved.models {
            models.insert(
                model_id.clone(),
                Arc::new(ModelSlot {
                    spec: spec.clone(),
                    engine: Mutex::new(None),
                    load_count: AtomicUsize::new(0),
                }),
            );
        }

        let scheduler = PriorityScheduler::new();
        let worker = spawn_scheduler_worker(Arc::clone(&scheduler), Arc::clone(&arbiter));

        Ok(Arc::new(Self {
            table: RwLock::new(RoleTable {
                manifest: Arc::new(resolved),
                roles,
                models,
            }),
            reload_lock: Mutex::new(()),
            arbiter,
            #[cfg(feature = "cuda")]
            gpu_runtime,
            factory,
            cancel_tree: Arc::new(CancelTree::new()),
            scheduler,
            worker: Mutex::new(Some(worker)),
        }))
    }

    pub fn manifest(&self) -> Arc<ResolvedManifest> {
        Arc::clone(
            &self
                .table
                .read()
                .expect("ModelManager table lock poisoned")
                .manifest,
        )
    }

    pub fn arbiter(&self) -> &Arc<VramArbiter> {
        &self.arbiter
    }

    /// Returns the shared per-device [`GpuRuntime`] owned by this [`ModelManager`],
    /// lazily initializing the CUDA context at most once.
    #[cfg(feature = "cuda")]
    pub fn shared_gpu_runtime(&self) -> Option<Arc<GpuRuntime>> {
        self.gpu_runtime.get_or_init().ok()
    }

    /// Atomically warm-reloads role bindings and active models from a new [`ResolvedManifest`].
    ///
    /// 1. Validates the incoming manifest before mutating any state (all role targets must exist
    ///    in `manifest.models` and every model source URI must pass [`SourceUri::parse`]).
    /// 2. Drains in-flight and queued scheduler jobs so running requests finish cleanly without
    ///    being dropped or cancelled.
    /// 3. Atomically swaps the [`RoleTable`], preserving loaded engines for models whose specs
    ///    did not change and preserving custom [`RoleBinding`] overrides for unchanged bindings.
    pub fn reload_roles(&self, manifest: ResolvedManifest) -> ManagerResult<ReloadReport> {
        for model_id in manifest.roles.values() {
            if !manifest.models.contains_key(model_id) {
                return Err(ManagerError::UnknownModel(model_id.clone()));
            }
        }
        for spec in manifest.models.values() {
            SourceUri::parse(&spec.source)?;
        }

        let _reload_guard = self
            .reload_lock
            .lock()
            .expect("ModelManager reload_lock poisoned");
        let drained_jobs = self.scheduler.drain();

        let mut table = self
            .table
            .write()
            .expect("ModelManager table lock poisoned");

        let previous_profile = table.manifest.profile.clone();
        let new_profile = manifest.profile.clone();

        let mut added_roles = Vec::new();
        let mut updated_roles = Vec::new();
        let mut removed_roles = Vec::new();
        let mut new_roles = BTreeMap::new();

        for (role_id, new_model_id) in &manifest.roles {
            match table.roles.get(role_id) {
                Some(existing) if &existing.model_id == new_model_id => {
                    new_roles.insert(role_id.clone(), existing.clone());
                }
                Some(existing) => {
                    updated_roles.push((
                        role_id.clone(),
                        existing.model_id.clone(),
                        new_model_id.clone(),
                    ));
                    new_roles.insert(
                        role_id.clone(),
                        RoleBinding::default_for(role_id.clone(), new_model_id.clone()),
                    );
                }
                None => {
                    added_roles.push(role_id.clone());
                    new_roles.insert(
                        role_id.clone(),
                        RoleBinding::default_for(role_id.clone(), new_model_id.clone()),
                    );
                }
            }
        }
        for old_role in table.roles.keys() {
            if !manifest.roles.contains_key(old_role) {
                removed_roles.push(old_role.clone());
            }
        }

        let mut added_models = Vec::new();
        let mut kept_models = Vec::new();
        let mut removed_models = Vec::new();
        let mut new_models = BTreeMap::new();

        for (model_id, new_spec) in &manifest.models {
            match table.models.get(model_id) {
                Some(existing_slot) if &existing_slot.spec == new_spec => {
                    kept_models.push(model_id.clone());
                    new_models.insert(model_id.clone(), Arc::clone(existing_slot));
                }
                Some(_) => {
                    kept_models.push(model_id.clone());
                    new_models.insert(
                        model_id.clone(),
                        Arc::new(ModelSlot {
                            spec: new_spec.clone(),
                            engine: Mutex::new(None),
                            load_count: AtomicUsize::new(0),
                        }),
                    );
                }
                None => {
                    added_models.push(model_id.clone());
                    new_models.insert(
                        model_id.clone(),
                        Arc::new(ModelSlot {
                            spec: new_spec.clone(),
                            engine: Mutex::new(None),
                            load_count: AtomicUsize::new(0),
                        }),
                    );
                }
            }
        }
        for old_model in table.models.keys() {
            if !manifest.models.contains_key(old_model) {
                removed_models.push(old_model.clone());
            }
        }

        *table = RoleTable {
            manifest: Arc::new(manifest),
            roles: new_roles,
            models: new_models,
        };

        Ok(ReloadReport {
            previous_profile,
            new_profile,
            added_roles,
            updated_roles,
            removed_roles,
            added_models,
            kept_models,
            removed_models,
            drained_jobs,
        })
    }

    /// Returns the current [`RoleBinding`] for `role`, if declared in the manifest.
    pub fn role_binding(&self, role: &RoleId) -> Option<RoleBinding> {
        self.table
            .read()
            .expect("ModelManager table lock poisoned")
            .roles
            .get(role)
            .cloned()
    }

    /// Updates the [`RoleBinding`] defaults (priority, sampling, grammar, system prompt)
    /// for a role bound to an active model.
    pub fn set_role_binding(&self, binding: RoleBinding) -> ManagerResult<()> {
        let mut table = self
            .table
            .write()
            .expect("ModelManager table lock poisoned");
        if !table.models.contains_key(&binding.model_id) {
            return Err(ManagerError::UnknownModel(binding.model_id));
        }
        table.roles.insert(binding.role.clone(), binding);
        Ok(())
    }

    /// Resolves a string identifier from external APIs (`"role:<name>"`, `<role>`, or `<model_id>`)
    /// into a typed [`Target`].
    pub fn resolve_model_name(&self, name: &str) -> ManagerResult<Target> {
        let table = self
            .table
            .read()
            .expect("ModelManager table lock poisoned");
        if let Some(role_name) = name.strip_prefix("role:") {
            let role = RoleId::from(role_name);
            return if table.roles.contains_key(&role) {
                Ok(Target::Role(role))
            } else {
                Err(ManagerError::UnknownRole(role))
            };
        }

        let as_role = RoleId::from(name);
        if table.roles.contains_key(&as_role) {
            return Ok(Target::Role(as_role));
        }

        let as_model = ModelId::from(name);
        if table.models.contains_key(&as_model) {
            return Ok(Target::Model(as_model));
        }

        Err(ManagerError::UnknownModel(as_model))
    }

    /// Resolves `target` into its optional [`RoleBinding`], physical [`ModelId`], and [`ModelSpec`].
    pub fn resolve_target(
        &self,
        target: &Target,
    ) -> ManagerResult<(Option<RoleBinding>, ModelId, ModelSpec)> {
        let table = self
            .table
            .read()
            .expect("ModelManager table lock poisoned");
        match target {
            Target::Role(role) => {
                let binding = table
                    .roles
                    .get(role)
                    .cloned()
                    .ok_or_else(|| ManagerError::UnknownRole(role.clone()))?;
                let slot = table
                    .models
                    .get(&binding.model_id)
                    .ok_or_else(|| ManagerError::UnknownModel(binding.model_id.clone()))?;
                Ok((Some(binding.clone()), binding.model_id, slot.spec.clone()))
            }
            Target::Model(model_id) => {
                let slot = table
                    .models
                    .get(model_id)
                    .ok_or_else(|| ManagerError::UnknownModel(model_id.clone()))?;
                Ok((None, model_id.clone(), slot.spec.clone()))
            }
        }
    }

    /// Pre-registers an already-loaded [`ManagedEngine`] for `model_id`.
    pub fn register_engine(
        &self,
        model_id: ModelId,
        engine: Arc<dyn ManagedEngine>,
    ) -> ManagerResult<()> {
        let slot = self
            .table
            .read()
            .expect("ModelManager table lock poisoned")
            .models
            .get(&model_id)
            .cloned()
            .ok_or_else(|| ManagerError::UnknownModel(model_id.clone()))?;
        let mut guard = slot.engine.lock().expect("ModelSlot mutex poisoned");
        if guard.is_none() {
            let budget = estimate_model_budget(&model_id, &slot.spec);
            if !self.arbiter.ledger().entries.contains_key(&model_id) {
                self.arbiter.register(
                    model_id,
                    slot.spec.residency,
                    budget,
                    Arc::new(EvictableAdapter(Arc::clone(&engine))),
                )?;
            }
            *guard = Some(engine);
            slot.load_count.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }

    /// Returns how many times the physical model for `model_id` was instantiated.
    pub fn physical_load_count(&self, model_id: &ModelId) -> usize {
        self.table
            .read()
            .expect("ModelManager table lock poisoned")
            .models
            .get(model_id)
            .map_or(0, |slot| slot.load_count.load(Ordering::SeqCst))
    }

    fn get_or_load_engine(&self, model_id: &ModelId) -> ManagerResult<Arc<dyn ManagedEngine>> {
        let slot = self
            .table
            .read()
            .expect("ModelManager table lock poisoned")
            .models
            .get(model_id)
            .cloned()
            .ok_or_else(|| ManagerError::UnknownModel(model_id.clone()))?;

        let mut guard = slot.engine.lock().expect("ModelSlot mutex poisoned");
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }

        let engine = (self.factory)(model_id, &slot.spec).map_err(|source| {
            ManagerError::EngineLoad {
                model_id: model_id.clone(),
                source,
            }
        })?;

        let budget = estimate_model_budget(model_id, &slot.spec);
        if !self.arbiter.ledger().entries.contains_key(model_id) {
            self.arbiter.register(
                model_id.clone(),
                slot.spec.residency,
                budget,
                Arc::new(EvictableAdapter(Arc::clone(&engine))),
            )?;
        }

        *guard = Some(Arc::clone(&engine));
        slot.load_count.fetch_add(1, Ordering::SeqCst);
        Ok(engine)
    }

    /// Returns a typed [`LlmClient`] for `target`.
    ///
    /// Fails fast with [`ManagerError::CapabilityMismatch`] if the resolved model
    /// does not support text generation (e.g., an `stt`, `tts`, or `embed` model),
    /// before loading any physical weights.
    pub fn llm(self: &Arc<Self>, target: Target) -> ManagerResult<LlmClient> {
        let (role_binding, model_id, spec) = self.resolve_target(&target)?;
        let capabilities = spec.effective_capabilities();
        if !capabilities.text {
            return Err(ManagerError::CapabilityMismatch {
                target,
                model_id,
                required: "text",
                available: capabilities,
            });
        }

        let engine = self.get_or_load_engine(&model_id)?;
        Ok(LlmClient::new(
            Arc::clone(self),
            target,
            model_id,
            role_binding,
            capabilities,
            engine,
        ))
    }

    /// Returns a typed [`SttClient`] for `target`.
    ///
    /// Fails fast with [`ManagerError::CapabilityMismatch`] if the resolved model
    /// does not support audio input (`audio_in`), before loading any physical weights.
    pub fn stt(self: &Arc<Self>, target: Target) -> ManagerResult<SttClient> {
        let (role_binding, model_id, spec) = self.resolve_target(&target)?;
        let capabilities = spec.effective_capabilities();
        if !capabilities.audio_in {
            return Err(ManagerError::CapabilityMismatch {
                target,
                model_id,
                required: "audio_in",
                available: capabilities,
            });
        }

        let engine = self.get_or_load_engine(&model_id)?;
        Ok(SttClient::new(
            Arc::clone(self),
            target,
            model_id,
            role_binding,
            capabilities,
            engine,
        ))
    }

    /// Returns a typed [`TtsClient`] for `target`.
    ///
    /// Fails fast with [`ManagerError::CapabilityMismatch`] if the resolved model
    /// does not support audio output (`audio_out`), before loading any physical weights.
    pub fn tts(self: &Arc<Self>, target: Target) -> ManagerResult<TtsClient> {
        let (role_binding, model_id, spec) = self.resolve_target(&target)?;
        let capabilities = spec.effective_capabilities();
        if !capabilities.audio_out {
            return Err(ManagerError::CapabilityMismatch {
                target,
                model_id,
                required: "audio_out",
                available: capabilities,
            });
        }

        let engine = self.get_or_load_engine(&model_id)?;
        Ok(TtsClient::new(
            Arc::clone(self),
            target,
            model_id,
            role_binding,
            capabilities,
            engine,
        ))
    }

    /// Creates an RAII child [`CancelHandle`] linked to [`ModelManager::cancel_all`].
    pub fn child_cancel_flag(&self) -> CancelHandle {
        self.cancel_tree.child_handle()
    }

    /// Cancels all in-flight and queued requests across all 4 priority lanes.
    pub fn cancel_all(&self) {
        self.cancel_tree.cancel_all();
        self.scheduler.cancel_queued();
    }

    pub(crate) fn submit_llm(
        &self,
        model_id: ModelId,
        engine: Arc<dyn ManagedEngine>,
        request: LlmRequest,
        priority: Priority,
        cancel: CancelFlag,
    ) -> ManagerResult<LlmStream> {
        if cancel.is_cancelled() {
            return Err(ManagerError::Cancelled);
        }

        let (tx, rx) = sync_channel(DEFAULT_STREAM_CHANNEL_CAPACITY);
        let terminal = Arc::new(Mutex::new(None));
        let cancel_reg = self.cancel_tree.register_owned(cancel.clone());
        let sender = LlmStreamSender::new(tx, Arc::clone(&terminal), cancel.clone());
        let stream = LlmStream::new(rx, terminal, cancel.clone());

        self.scheduler.enqueue(
            priority,
            ScheduledJob {
                model_id,
                engine,
                payload: JobPayload::Llm { request, sender },
                cancel,
                _cancel_reg: cancel_reg,
            },
        )?;

        Ok(stream)
    }

    pub(crate) fn submit_stt(
        &self,
        model_id: ModelId,
        engine: Arc<dyn ManagedEngine>,
        pcm: Arc<[f32]>,
        priority: Priority,
        cancel: CancelFlag,
    ) -> ManagerResult<SttTranscript> {
        if cancel.is_cancelled() {
            return Err(ManagerError::Cancelled);
        }

        let (reply_tx, reply_rx) = sync_channel(1);
        let cancel_reg = self.cancel_tree.register_owned(cancel.clone());

        self.scheduler.enqueue(
            priority,
            ScheduledJob {
                model_id,
                engine,
                payload: JobPayload::Stt {
                    pcm,
                    reply: reply_tx,
                },
                cancel: cancel.clone(),
                _cancel_reg: cancel_reg,
            },
        )?;

        loop {
            if cancel.is_cancelled() {
                return Err(ManagerError::Cancelled);
            }
            match reply_rx.recv_timeout(Duration::from_millis(2)) {
                Ok(result) => return result,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    return if cancel.is_cancelled() {
                        Err(ManagerError::Cancelled)
                    } else {
                        Err(ManagerError::Scheduler(
                            "STT job reply channel disconnected".into(),
                        ))
                    };
                }
            }
        }
    }

    pub(crate) fn submit_tts(
        &self,
        model_id: ModelId,
        engine: Arc<dyn ManagedEngine>,
        request: TtsRequest,
        priority: Priority,
        cancel: CancelFlag,
    ) -> ManagerResult<AudioPcmStream> {
        if cancel.is_cancelled() {
            return Err(ManagerError::Cancelled);
        }

        let sample_rate_hz = engine.tts_sample_rate_hz();
        let (tx, rx) = sync_channel(DEFAULT_AUDIO_STREAM_CHANNEL_CAPACITY);
        let cancel_reg = self.cancel_tree.register_owned(cancel.clone());
        let sender = AudioStreamSender::new(tx, cancel.clone());
        let stream = AudioPcmStream::from_channel(rx, cancel.clone(), sample_rate_hz);

        self.scheduler.enqueue(
            priority,
            ScheduledJob {
                model_id,
                engine,
                payload: JobPayload::Tts { request, sender },
                cancel,
                _cancel_reg: cancel_reg,
            },
        )?;

        Ok(stream)
    }
}

impl Drop for ModelManager {
    fn drop(&mut self) {
        self.cancel_all();
        self.scheduler.shutdown();
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}
