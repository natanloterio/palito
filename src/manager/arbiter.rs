use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::manager::{ModelId, ResidencyPolicy};
use crate::{Error, Result};

/// Minimum VRAM headroom reserved for the Wayland desktop compositor (768 MiB).
pub const MIN_WAYLAND_RESERVE_BYTES: u64 = 768 * 1024 * 1024;

/// Maximum VRAM headroom reserved for the Wayland desktop compositor (2048 MiB).
pub const MAX_WAYLAND_RESERVE_BYTES: u64 = 2048 * 1024 * 1024;

/// Computes the dynamic Wayland compositor VRAM reserve:
/// `clamp(12% of total_vram, 768 MiB, 2048 MiB)`.
pub fn default_wayland_reserve(total_vram: u64) -> u64 {
    let pct = (total_vram / 100)
        .saturating_mul(12)
        .saturating_add(((total_vram % 100) * 12) / 100);
    pct.clamp(MIN_WAYLAND_RESERVE_BYTES, MAX_WAYLAND_RESERVE_BYTES)
}

/// Probe returning the current driver-reported free VRAM in bytes, or `None`
/// when running without a live GPU driver (e.g., CPU-only tests).
pub type DriverFreeProbe = Arc<dyn Fn() -> Option<u64> + Send + Sync>;

/// Declared VRAM budget and fallback behavior for a managed model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelBudget {
    /// Static weight buffer footprint on GPU.
    pub weights_bytes: u64,
    /// Minimum guaranteed KV-cache floor on GPU.
    pub kv_min_bytes: u64,
    /// Vision encoder buffer footprint on GPU (if any).
    pub vision_bytes: u64,
    /// Dedicated scratch footprint on GPU (0 if using shared scratch arena).
    pub scratch_bytes: u64,
    /// Whether this model may transparently fall back to CPU under VRAM or
    /// Wayland headroom pressure.
    pub cpu_fallback: bool,
}

impl ModelBudget {
    /// Convenience constructor when only total VRAM footprint and fallback flag are needed.
    pub const fn new(total_bytes: u64, cpu_fallback: bool) -> Self {
        Self {
            weights_bytes: total_bytes,
            kv_min_bytes: 0,
            vision_bytes: 0,
            scratch_bytes: 0,
            cpu_fallback,
        }
    }

    /// Total GPU VRAM required to keep this model resident.
    pub const fn total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_min_bytes)
            .saturating_add(self.vision_bytes)
            .saturating_add(self.scratch_bytes)
    }
}

/// Lifecycle hooks invoked by [`VramArbiter`] to evict or reload a model's GPU buffers.
pub trait EvictableModel: Send + Sync {
    /// Evict GPU-resident weights and buffers to reclaim VRAM.
    fn evict_gpu(&self) -> Result<()>;

    /// Reload weights onto the GPU after eviction or initial lazy admission.
    fn reload_gpu(&self) -> Result<()> {
        Ok(())
    }
}

/// Current residency state of a model tracked by [`VramArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyState {
    ResidentGpu,
    EvictedToHost,
    CpuOnly,
}

/// Snapshot of a single model's accounting entry in [`ModelLedger`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLedgerEntry {
    pub model_id: ModelId,
    pub policy: ResidencyPolicy,
    pub budget: ModelBudget,
    pub state: ResidencyState,
    pub active_leases: usize,
    pub last_used_seq: u64,
}

/// Point-in-time snapshot of [`VramArbiter`] VRAM accounting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLedger {
    pub total_vram: u64,
    pub wayland_reserve: u64,
    pub usable_vram: u64,
    pub allocated_vram: u64,
    pub entries: BTreeMap<ModelId, ModelLedgerEntry>,
}

struct RegisteredModel {
    policy: ResidencyPolicy,
    budget: ModelBudget,
    state: ResidencyState,
    active_leases: usize,
    last_used_seq: u64,
    model: Arc<dyn EvictableModel>,
}

struct ArbiterState {
    total_vram: u64,
    wayland_reserve: u64,
    allocated_vram: u64,
    seq: u64,
    entries: BTreeMap<ModelId, RegisteredModel>,
    driver_free_probe: DriverFreeProbe,
}

impl ArbiterState {
    fn usable_vram(&self) -> u64 {
        self.total_vram.saturating_sub(self.wayland_reserve)
    }

    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }
}

/// RAII lease pinning a GPU-resident model against eviction while in use.
pub struct GpuLease {
    model_id: ModelId,
    budget_bytes: u64,
    state: Arc<Mutex<ArbiterState>>,
}

impl GpuLease {
    pub fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }
}

impl std::fmt::Debug for GpuLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuLease")
            .field("model_id", &self.model_id)
            .field("budget_bytes", &self.budget_bytes)
            .finish()
    }
}

impl Drop for GpuLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.lock()
            && let Some(entry) = guard.entries.get_mut(&self.model_id)
        {
            entry.active_leases = entry.active_leases.saturating_sub(1);
        }
    }
}

/// Result of acquiring execution residency from [`VramArbiter::acquire`].
#[derive(Debug)]
pub enum ModelLease {
    /// Model is resident on GPU and pinned against eviction until the lease drops.
    Gpu(GpuLease),
    /// Model was routed to CPU (either `ResidencyPolicy::CpuOnly` or fallback under
    /// VRAM / Wayland headroom pressure).
    CpuFallback,
}

impl ModelLease {
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    pub fn is_cpu_fallback(&self) -> bool {
        matches!(self, Self::CpuFallback)
    }
}

fn default_driver_free_probe() -> DriverFreeProbe {
    #[cfg(feature = "cuda")]
    {
        Arc::new(|| {
            cudarc::driver::result::mem_get_info()
                .ok()
                .map(|(free, _)| free as u64)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        Arc::new(|| None)
    }
}

/// Coordinates GPU VRAM admission, LRU eviction of `EvictableGpu` models,
/// dynamic Wayland compositor headroom protection, and CPU fallback routing.
pub struct VramArbiter {
    state: Arc<Mutex<ArbiterState>>,
}

impl VramArbiter {
    /// Create a new `VramArbiter` for a device with `total_vram` bytes and a
    /// `wayland_reserve` safety headroom in bytes.
    pub fn new(total_vram: u64, wayland_reserve: u64) -> Self {
        Self {
            state: Arc::new(Mutex::new(ArbiterState {
                total_vram,
                wayland_reserve,
                allocated_vram: 0,
                seq: 0,
                entries: BTreeMap::new(),
                driver_free_probe: default_driver_free_probe(),
            })),
        }
    }

    /// Override the driver free-VRAM probe (builder style).
    pub fn with_driver_free_probe(self, probe: DriverFreeProbe) -> Self {
        self.set_driver_free_probe(probe);
        self
    }

    /// Override the driver free-VRAM probe at runtime (e.g., to bind to a specific
    /// `CudaContext` or inject a deterministic test probe).
    pub fn set_driver_free_probe(&self, probe: DriverFreeProbe) {
        let mut guard = self.state.lock().expect("VramArbiter mutex poisoned");
        guard.driver_free_probe = probe;
    }

    pub fn total_vram(&self) -> u64 {
        self.state
            .lock()
            .expect("VramArbiter mutex poisoned")
            .total_vram
    }

    pub fn wayland_reserve(&self) -> u64 {
        self.state
            .lock()
            .expect("VramArbiter mutex poisoned")
            .wayland_reserve
    }

    pub fn usable_vram(&self) -> u64 {
        self.state
            .lock()
            .expect("VramArbiter mutex poisoned")
            .usable_vram()
    }

    /// Register a model with its residency policy, VRAM budget, and eviction hooks.
    ///
    /// - `PinnedGpu` models are immediately accounted as GPU-resident in the ledger.
    /// - `EvictableGpu` models start in `EvictedToHost` and are admitted on demand in `acquire()`.
    /// - `CpuOnly` models start in `CpuOnly` with zero VRAM reservation.
    pub fn register(
        &self,
        model_id: impl Into<ModelId>,
        policy: ResidencyPolicy,
        budget: ModelBudget,
        model: Arc<dyn EvictableModel>,
    ) -> Result<()> {
        let model_id = model_id.into();
        let mut guard = self.state.lock().expect("VramArbiter mutex poisoned");
        if guard.entries.contains_key(&model_id) {
            return Err(Error::Invalid(format!(
                "model '{}' is already registered with VramArbiter",
                model_id
            )));
        }

        let initial_state = match policy {
            ResidencyPolicy::PinnedGpu => {
                let needed = budget.total_bytes();
                let usable = guard.usable_vram();
                if guard.allocated_vram.saturating_add(needed) > usable {
                    return Err(Error::Backend(format!(
                        "pinned model '{}' requires {} bytes, exceeding usable VRAM {} bytes \
                         (already allocated: {} bytes, Wayland reserve: {} bytes)",
                        model_id, needed, usable, guard.allocated_vram, guard.wayland_reserve
                    )));
                }
                guard.allocated_vram = guard.allocated_vram.saturating_add(needed);
                ResidencyState::ResidentGpu
            }
            ResidencyPolicy::EvictableGpu => ResidencyState::EvictedToHost,
            ResidencyPolicy::CpuOnly => ResidencyState::CpuOnly,
        };

        let seq = guard.next_seq();
        guard.entries.insert(
            model_id,
            RegisteredModel {
                policy,
                budget,
                state: initial_state,
                active_leases: 0,
                last_used_seq: seq,
                model,
            },
        );
        Ok(())
    }

    /// Acquire a residency lease for `model_id`.
    ///
    /// Under VRAM pressure, idle `EvictableGpu` models are evicted in LRU order
    /// via `EvictableModel::evict_gpu()`. Before any GPU load/reload, the dynamic
    /// Wayland headroom guard checks `driver_free >= wayland_reserve` (and that
    /// sufficient free headroom remains for the model). If GPU admission is not
    /// possible, returns `ModelLease::CpuFallback` when `cpu_fallback == true`,
    /// or an `Error::Backend` otherwise.
    pub fn acquire(&self, model_id: impl Into<ModelId>) -> Result<ModelLease> {
        let model_id = model_id.into();
        let mut guard = self.state.lock().expect("VramArbiter mutex poisoned");

        let (policy, budget, current_state) = {
            let entry = guard.entries.get(&model_id).ok_or_else(|| {
                Error::Invalid(format!(
                    "model '{}' is not registered with VramArbiter",
                    model_id
                ))
            })?;
            (entry.policy, entry.budget, entry.state)
        };

        if policy == ResidencyPolicy::CpuOnly {
            return Ok(ModelLease::CpuFallback);
        }

        if current_state == ResidencyState::ResidentGpu {
            let seq = guard.next_seq();
            let entry = guard
                .entries
                .get_mut(&model_id)
                .expect("entry checked above");
            entry.last_used_seq = seq;
            entry.active_leases += 1;
            return Ok(ModelLease::Gpu(GpuLease {
                model_id,
                budget_bytes: budget.total_bytes(),
                state: Arc::clone(&self.state),
            }));
        }

        // Model needs GPU admission / reload.
        let needed = budget.total_bytes();
        let usable = guard.usable_vram();
        if needed > usable {
            if budget.cpu_fallback {
                return Ok(ModelLease::CpuFallback);
            }
            return Err(Error::Backend(format!(
                "model '{}' requires {} bytes, exceeding usable VRAM {} bytes \
                 (Wayland reserve: {} bytes)",
                model_id, needed, usable, guard.wayland_reserve
            )));
        }

        let probe = Arc::clone(&guard.driver_free_probe);
        loop {
            let ledger_fits = guard.allocated_vram.saturating_add(needed) <= usable;
            let driver_free = (probe)();
            let driver_fits = match driver_free {
                Some(free) => {
                    free >= guard.wayland_reserve
                        && free.saturating_sub(guard.wayland_reserve) >= needed
                }
                None => true,
            };

            if ledger_fits && driver_fits {
                break;
            }

            // Pick the LRU idle EvictableGpu victim.
            let victim_id = guard
                .entries
                .iter()
                .filter(|(id, e)| {
                    *id != &model_id
                        && e.policy == ResidencyPolicy::EvictableGpu
                        && e.state == ResidencyState::ResidentGpu
                        && e.active_leases == 0
                })
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(id, _)| id.clone());

            let Some(victim_id) = victim_id else {
                if budget.cpu_fallback {
                    return Ok(ModelLease::CpuFallback);
                }
                let reason = match driver_free {
                    Some(free) if free < guard.wayland_reserve => format!(
                        "Wayland headroom guard triggered for model '{}': driver free VRAM {} bytes \
                         is below Wayland reserve {} bytes",
                        model_id, free, guard.wayland_reserve
                    ),
                    Some(free) => format!(
                        "insufficient driver VRAM headroom for model '{}': needs {} bytes, \
                         driver free {} bytes minus Wayland reserve {} bytes",
                        model_id, needed, free, guard.wayland_reserve
                    ),
                    None => format!(
                        "insufficient VRAM budget for model '{}': needs {} bytes, allocated {} / {} usable bytes, \
                         no idle evictable models available",
                        model_id, needed, guard.allocated_vram, usable
                    ),
                };
                return Err(Error::Backend(reason));
            };

            let victim_model = Arc::clone(&guard.entries[&victim_id].model);
            victim_model.evict_gpu()?;
            let freed = guard.entries[&victim_id].budget.total_bytes();
            let victim_entry = guard
                .entries
                .get_mut(&victim_id)
                .expect("victim exists in ledger");
            victim_entry.state = ResidencyState::EvictedToHost;
            guard.allocated_vram = guard.allocated_vram.saturating_sub(freed);
        }

        let target_model = Arc::clone(&guard.entries[&model_id].model);
        target_model.reload_gpu()?;

        let seq = guard.next_seq();
        guard.allocated_vram = guard.allocated_vram.saturating_add(needed);
        let entry = guard
            .entries
            .get_mut(&model_id)
            .expect("target exists in ledger");
        entry.state = ResidencyState::ResidentGpu;
        entry.last_used_seq = seq;
        entry.active_leases += 1;

        Ok(ModelLease::Gpu(GpuLease {
            model_id,
            budget_bytes: needed,
            state: Arc::clone(&self.state),
        }))
    }

    /// Returns a point-in-time snapshot of the arbiter's VRAM ledger.
    pub fn ledger(&self) -> ModelLedger {
        let guard = self.state.lock().expect("VramArbiter mutex poisoned");
        let entries = guard
            .entries
            .iter()
            .map(|(id, e)| {
                (
                    id.clone(),
                    ModelLedgerEntry {
                        model_id: id.clone(),
                        policy: e.policy,
                        budget: e.budget,
                        state: e.state,
                        active_leases: e.active_leases,
                        last_used_seq: e.last_used_seq,
                    },
                )
            })
            .collect();
        ModelLedger {
            total_vram: guard.total_vram,
            wayland_reserve: guard.wayland_reserve,
            usable_vram: guard.usable_vram(),
            allocated_vram: guard.allocated_vram,
            entries,
        }
    }
}

/// Shared CUDA execution runtime owning a single [`cudarc::driver::CudaContext`],
/// per-model `CU_STREAM_NON_BLOCKING` streams, and a coordinated [`VramArbiter`].
#[cfg(feature = "cuda")]
pub struct GpuRuntime {
    device: usize,
    context: Arc<cudarc::driver::CudaContext>,
    arbiter: Arc<VramArbiter>,
    streams: Mutex<BTreeMap<ModelId, Arc<cudarc::driver::CudaStream>>>,
}

#[cfg(feature = "cuda")]
impl GpuRuntime {
    /// Initialize a shared CUDA runtime on `device`.
    ///
    /// Queries total VRAM via `cuMemGetInfo`, computes the dynamic Wayland reserve
    /// (unless overridden), and wires `VramArbiter` to live `cuMemGetInfo` probes
    /// bound to this context.
    pub fn new(device: usize, wayland_reserve_override: Option<u64>) -> Result<Self> {
        let context = cudarc::driver::CudaContext::new(device)
            .map_err(|e| Error::Backend(format!("CUDA: failed to create shared context: {e}")))?;
        context
            .bind_to_thread()
            .map_err(|e| Error::Backend(format!("CUDA: failed to bind shared context: {e}")))?;
        let (_, total) = cudarc::driver::result::mem_get_info()
            .map_err(|e| Error::Backend(format!("CUDA: cuMemGetInfo failed: {e}")))?;
        let total_vram = total as u64;
        let wayland_reserve =
            wayland_reserve_override.unwrap_or_else(|| default_wayland_reserve(total_vram));

        let probe_ctx = Arc::clone(&context);
        let arbiter = Arc::new(VramArbiter::new(total_vram, wayland_reserve).with_driver_free_probe(
            Arc::new(move || {
                probe_ctx.bind_to_thread().ok()?;
                cudarc::driver::result::mem_get_info()
                    .ok()
                    .map(|(free, _)| free as u64)
            }),
        ));

        Ok(Self {
            device,
            context,
            arbiter,
            streams: Mutex::new(BTreeMap::new()),
        })
    }

    /// Construct a `GpuRuntime` from an existing shared `CudaContext` and `VramArbiter`.
    pub fn with_arbiter(
        device: usize,
        context: Arc<cudarc::driver::CudaContext>,
        arbiter: Arc<VramArbiter>,
    ) -> Self {
        Self {
            device,
            context,
            arbiter,
            streams: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn device(&self) -> usize {
        self.device
    }

    pub fn context(&self) -> &Arc<cudarc::driver::CudaContext> {
        &self.context
    }

    pub fn arbiter(&self) -> &Arc<VramArbiter> {
        &self.arbiter
    }

    /// Create a fresh `CU_STREAM_NON_BLOCKING` stream on the shared context.
    pub fn new_non_blocking_stream(&self) -> Result<Arc<cudarc::driver::CudaStream>> {
        self.context
            .new_stream()
            .map_err(|e| Error::Backend(format!("CUDA: failed to create non-blocking stream: {e}")))
    }

    /// Return (or lazily create) the dedicated `CU_STREAM_NON_BLOCKING` stream for `model_id`.
    pub fn stream_for(&self, model_id: impl Into<ModelId>) -> Result<Arc<cudarc::driver::CudaStream>> {
        let model_id = model_id.into();
        let mut streams = self.streams.lock().expect("GpuRuntime streams mutex poisoned");
        if let Some(stream) = streams.get(&model_id) {
            return Ok(Arc::clone(stream));
        }
        let stream = self.new_non_blocking_stream()?;
        streams.insert(model_id, Arc::clone(&stream));
        Ok(stream)
    }
}
