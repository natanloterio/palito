pub mod arbiter;
pub mod manifest;

#[cfg(feature = "cuda")]
pub use arbiter::GpuRuntime;
pub use arbiter::{
    DriverFreeProbe, EvictableModel, GpuLease, MAX_WAYLAND_RESERVE_BYTES,
    MIN_WAYLAND_RESERVE_BYTES, ModelBudget, ModelLease, ModelLedger, ModelLedgerEntry,
    ResidencyState, VramArbiter, default_wayland_reserve,
};
pub use manifest::{
    HardwareProbe, Manifest, ModelCapabilities, ModelId, ModelKind, ModelSpec, ProfileSpec,
    ResidencyPolicy, ResolvedManifest, RoleId, RuntimeConfig,
};
