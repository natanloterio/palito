use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Supported declarative manifest schema version.
pub const SUPPORTED_MANIFEST_VERSION: u32 = 1;

/// Minimum dynamic desktop/Wayland VRAM reserve in MiB.
pub const DEFAULT_DESKTOP_RESERVE_MIN_MB: u64 = 768;
/// Maximum dynamic desktop/Wayland VRAM reserve in MiB.
pub const DEFAULT_DESKTOP_RESERVE_MAX_MB: u64 = 2048;
/// Percentage of total VRAM reserved for the desktop compositor when not overridden.
pub const DEFAULT_DESKTOP_RESERVE_PCT: u64 = 12;
/// Default GPU scratch arena size in MiB when GPU-resident models are active.
pub const DEFAULT_SCRATCH_ARENA_MB: u64 = 512;
/// Minimum comfortable VRAM headroom in MiB before emitting a pre-flight warning.
const LOW_HEADROOM_WARN_MB: u64 = 512;

const GPU_BACKENDS: &[&str] = &["cuda", "vulkan", "metal"];

/// Logical role identifier (e.g. `planner`, `grounder`, `stt`, `tts`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoleId(pub String);

impl RoleId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RoleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for RoleId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for RoleId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for RoleId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Physical model identifier declared under `[models.<id>]`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ModelId(pub String);

impl ModelId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for ModelId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for ModelId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

impl From<String> for ModelId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

/// Primary modality of a managed model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Llm,
    Vlm,
    Stt,
    Tts,
    Embed,
}

impl ModelKind {
    pub fn default_capabilities(self) -> ModelCapabilities {
        match self {
            ModelKind::Llm => ModelCapabilities {
                text: true,
                vision: false,
                tools: true,
                audio_in: false,
                audio_out: false,
                embed: false,
            },
            ModelKind::Vlm => ModelCapabilities {
                text: true,
                vision: true,
                tools: true,
                audio_in: false,
                audio_out: false,
                embed: false,
            },
            ModelKind::Stt => ModelCapabilities {
                text: false,
                vision: false,
                tools: false,
                audio_in: true,
                audio_out: false,
                embed: false,
            },
            ModelKind::Tts => ModelCapabilities {
                text: false,
                vision: false,
                tools: false,
                audio_in: false,
                audio_out: true,
                embed: false,
            },
            ModelKind::Embed => ModelCapabilities {
                text: false,
                vision: false,
                tools: false,
                audio_in: false,
                audio_out: false,
                embed: true,
            },
        }
    }
}

/// Declared or inferred modality capabilities for a model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapabilities {
    #[serde(default)]
    pub text: bool,
    #[serde(default)]
    pub vision: bool,
    #[serde(default)]
    pub tools: bool,
    #[serde(default)]
    pub audio_in: bool,
    #[serde(default)]
    pub audio_out: bool,
    #[serde(default)]
    pub embed: bool,
}

/// GPU/CPU residency policy for a managed model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyPolicy {
    #[default]
    PinnedGpu,
    EvictableGpu,
    CpuOnly,
}

/// Global runtime configuration under `[runtime]`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeConfig {
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub device: Option<usize>,
    #[serde(default)]
    pub desktop_vram_reserve_mb: Option<u64>,
    #[serde(default)]
    pub scratch_arena_mb: Option<u64>,
    #[serde(default)]
    pub default_profile: Option<String>,
}

/// Optional KV cache configuration for a model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSpec {
    #[serde(default)]
    pub context_tokens: Option<u32>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub min_mb: Option<u64>,
}

/// Optional vision encoder configuration for a VLM.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionSpec {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub max_pixels: Option<u32>,
    #[serde(default)]
    pub vram_mb: Option<u64>,
}

/// Optional audio configuration for STT/TTS models.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSpec {
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub voice: Option<String>,
}

/// Model declaration under `[models.<id>]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub kind: ModelKind,
    pub source: String,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default)]
    pub residency: ResidencyPolicy,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub cpu_fallback: bool,
    #[serde(default)]
    pub kv: Option<KvSpec>,
    #[serde(default)]
    pub vision: Option<VisionSpec>,
    #[serde(default)]
    pub audio: Option<AudioSpec>,
    #[serde(default)]
    pub capabilities: Option<ModelCapabilities>,
}

impl ModelSpec {
    /// Returns the effective capabilities of this model, applying any explicit
    /// `capabilities` override or `vision.enabled` flag on top of `kind`.
    pub fn effective_capabilities(&self) -> ModelCapabilities {
        let mut caps = self
            .capabilities
            .clone()
            .unwrap_or_else(|| self.kind.default_capabilities());
        if let Some(vision) = &self.vision
            && let Some(enabled) = vision.enabled
        {
            caps.vision = enabled;
        }
        caps
    }

    fn apply_overlay(&mut self, overlay: &ModelOverlay) {
        if let Some(residency) = overlay.residency {
            self.residency = residency;
        }
        if let Some(backend) = &overlay.backend {
            self.backend = Some(backend.clone());
        }
        if let Some(cpu_fallback) = overlay.cpu_fallback {
            self.cpu_fallback = cpu_fallback;
        }
        if let Some(kv) = &overlay.kv {
            merge_kv(self.kv.get_or_insert_with(KvSpec::default), kv);
        }
        if let Some(vision) = &overlay.vision {
            merge_vision(self.vision.get_or_insert_with(VisionSpec::default), vision);
        }
        if let Some(audio) = &overlay.audio {
            merge_audio(self.audio.get_or_insert_with(AudioSpec::default), audio);
        }
    }
}

/// Per-model overrides inside a `[profiles.<name>]` overlay.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelOverlay {
    #[serde(default)]
    pub residency: Option<ResidencyPolicy>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub cpu_fallback: Option<bool>,
    #[serde(default)]
    pub kv: Option<KvSpec>,
    #[serde(default)]
    pub vision: Option<VisionSpec>,
    #[serde(default)]
    pub audio: Option<AudioSpec>,
}

/// Hardware-conditional profile overlay under `[profiles.<name>]`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSpec {
    #[serde(default)]
    pub min_vram_mb: Option<u64>,
    #[serde(default)]
    pub max_vram_mb: Option<u64>,
    #[serde(default)]
    pub backends: Vec<String>,
    #[serde(default)]
    pub runtime: Option<RuntimeConfig>,
    #[serde(default)]
    pub roles: BTreeMap<RoleId, ModelId>,
    #[serde(default)]
    pub models: BTreeMap<ModelId, ModelOverlay>,
}

impl ProfileSpec {
    fn matches(&self, hw: &HardwareProbe) -> bool {
        if !self.backends.is_empty()
            && !self
                .backends
                .iter()
                .any(|b| b.eq_ignore_ascii_case(&hw.backend))
        {
            return false;
        }
        if let Some(min) = self.min_vram_mb
            && hw.vram_mb < min
        {
            return false;
        }
        if let Some(max) = self.max_vram_mb
            && hw.vram_mb > max
        {
            return false;
        }
        true
    }
}

/// Observed hardware properties used to auto-select a manifest profile.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProbe {
    pub vram_mb: u64,
    pub backend: String,
}

/// Declarative `palito.toml` manifest (`manifest_version = 1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub manifest_version: u32,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub models: BTreeMap<ModelId, ModelSpec>,
    #[serde(default)]
    pub roles: BTreeMap<RoleId, ModelId>,
    #[serde(default)]
    pub profiles: BTreeMap<String, ProfileSpec>,
}

/// Concrete manifest after profile selection, overlay merging, and unused-model pruning.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedManifest {
    pub manifest_version: u32,
    pub profile: Option<String>,
    pub runtime: RuntimeConfig,
    pub roles: BTreeMap<RoleId, ModelId>,
    pub models: BTreeMap<ModelId, ModelSpec>,
}

impl ResolvedManifest {
    /// Returns the physical `ModelId` bound to a logical `RoleId`.
    pub fn model_for_role(&self, role: &RoleId) -> Option<&ModelId> {
        self.roles.get(role)
    }

    /// Returns the `ModelSpec` for an active `ModelId`.
    pub fn model_spec(&self, id: &ModelId) -> Option<&ModelSpec> {
        self.models.get(id)
    }

    /// Returns only the active models referenced by at least one resolved role.
    pub fn active_models(&self) -> &BTreeMap<ModelId, ModelSpec> {
        &self.models
    }
}

const EMBEDDED_DEFAULT_TOML: &str = r#"
manifest_version = 1

[runtime]
backend = "auto"

[models.vlm_4b]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"

[models.planner_14b]
kind = "llm"
source = "registry:qwen3-14b"
residency = "pinned_gpu"

[models.grounder_4b]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"

[models.stt]
kind = "stt"
source = "registry:whisper-small"
residency = "cpu_only"
cpu_fallback = true

[models.tts]
kind = "tts"
source = "registry:kokoro-82m"
residency = "cpu_only"
cpu_fallback = true

[roles]
planner = "vlm_4b"
grounder = "vlm_4b"
stt = "stt"
tts = "tts"

[profiles.compact_8gb]
min_vram_mb = 4096
max_vram_mb = 20479

[profiles.compact_8gb.roles]
planner = "vlm_4b"
grounder = "vlm_4b"
stt = "stt"
tts = "tts"

[profiles.dual_24gb]
min_vram_mb = 20480

[profiles.dual_24gb.roles]
planner = "planner_14b"
grounder = "grounder_4b"
stt = "stt"
tts = "tts"

[profiles.dual_24gb.models.stt]
residency = "evictable_gpu"
cpu_fallback = true

[profiles.dual_24gb.models.tts]
residency = "evictable_gpu"
cpu_fallback = true
"#;

impl Manifest {
    /// Parses and validates a `palito.toml` manifest string.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let manifest: Self = toml::from_str(input)
            .map_err(|e| Error::Invalid(format!("failed to parse palito.toml manifest: {e}")))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Returns the built-in zero-config default manifest with `compact_8gb` and `dual_24gb` profiles.
    pub fn embedded_default() -> Self {
        Self::from_toml_str(EMBEDDED_DEFAULT_TOML)
            .expect("embedded default palito.toml manifest must be valid")
    }

    /// Resolves a hardware profile (explicit or auto-selected via `hw`), applies
    /// its overlays, validates consistency, and prunes unused models.
    pub fn resolve_profile(
        &self,
        hw: &HardwareProbe,
        explicit: Option<&str>,
    ) -> Result<ResolvedManifest> {
        let selected_name: Option<String> = match explicit {
            Some(name) => {
                if !self.profiles.contains_key(name) {
                    return Err(Error::Invalid(format!(
                        "unknown manifest profile '{name}'"
                    )));
                }
                Some(name.to_owned())
            }
            None => self.auto_select_profile(hw),
        };

        let mut runtime = self.runtime.clone();
        let mut roles = self.roles.clone();
        let mut all_models = self.models.clone();

        if let Some(ref name) = selected_name
            && let Some(profile) = self.profiles.get(name)
        {
            if let Some(rt_override) = &profile.runtime {
                merge_runtime(&mut runtime, rt_override);
            }
            for (role, model_id) in &profile.roles {
                roles.insert(role.clone(), model_id.clone());
            }
            for (model_id, overlay) in &profile.models {
                let spec = all_models.get_mut(model_id).ok_or_else(|| {
                    Error::Invalid(format!(
                        "profile '{name}' references unknown model '{model_id}'"
                    ))
                })?;
                spec.apply_overlay(overlay);
            }
        }

        let referenced: BTreeSet<ModelId> = roles.values().cloned().collect();
        let mut active_models = BTreeMap::new();
        for model_id in referenced {
            let spec = all_models.get(&model_id).ok_or_else(|| {
                Error::Invalid(format!(
                    "role references unknown model '{model_id}'"
                ))
            })?;
            validate_model_consistency(&model_id, spec, &runtime, Some(hw))?;
            active_models.insert(model_id, spec.clone());
        }

        Ok(ResolvedManifest {
            manifest_version: self.manifest_version,
            profile: selected_name,
            runtime,
            roles,
            models: active_models,
        })
    }

    fn auto_select_profile(&self, hw: &HardwareProbe) -> Option<String> {
        if self.profiles.is_empty() {
            return None;
        }

        // Prefer the matching profile with the highest `min_vram_mb`, then backend
        // specificity, then deterministic name ordering.
        let best = self
            .profiles
            .iter()
            .filter(|(_, spec)| spec.matches(hw))
            .max_by(|(name_a, a), (name_b, b)| {
                a.min_vram_mb
                    .unwrap_or(0)
                    .cmp(&b.min_vram_mb.unwrap_or(0))
                    .then_with(|| (!a.backends.is_empty()).cmp(&!b.backends.is_empty()))
                    .then_with(|| name_b.cmp(name_a))
            })
            .map(|(name, _)| name.clone());

        if best.is_some() {
            return best;
        }

        if let Some(default_profile) = &self.runtime.default_profile
            && self.profiles.contains_key(default_profile)
        {
            return Some(default_profile.clone());
        }

        None
    }

    fn validate(&self) -> Result<()> {
        if self.manifest_version != SUPPORTED_MANIFEST_VERSION {
            return Err(Error::Invalid(format!(
                "unsupported manifest_version {}: only manifest_version = {} is supported",
                self.manifest_version, SUPPORTED_MANIFEST_VERSION
            )));
        }

        if let Some(backend) = &self.runtime.backend {
            validate_backend_name(backend, "runtime.backend")?;
        }

        if let Some(default_profile) = &self.runtime.default_profile
            && !self.profiles.contains_key(default_profile)
        {
            return Err(Error::Invalid(format!(
                "runtime.default_profile '{default_profile}' does not exist in [profiles]"
            )));
        }

        for (id, spec) in &self.models {
            if spec.source.trim().is_empty() {
                return Err(Error::Invalid(format!(
                    "model '{id}' has an empty source"
                )));
            }
            validate_model_consistency(id, spec, &self.runtime, None)?;
        }

        for (role, model_id) in &self.roles {
            if !self.models.contains_key(model_id) {
                return Err(Error::Invalid(format!(
                    "role '{role}' references unknown model '{model_id}'"
                )));
            }
        }

        for (profile_name, profile) in &self.profiles {
            if let (Some(min), Some(max)) = (profile.min_vram_mb, profile.max_vram_mb)
                && min > max
            {
                return Err(Error::Invalid(format!(
                    "profile '{profile_name}' has min_vram_mb ({min}) > max_vram_mb ({max})"
                )));
            }
            for backend in &profile.backends {
                validate_backend_name(backend, &format!("profiles.{profile_name}.backends"))?;
            }
            if let Some(rt) = &profile.runtime
                && let Some(backend) = &rt.backend
            {
                validate_backend_name(backend, &format!("profiles.{profile_name}.runtime.backend"))?;
            }
            for (role, model_id) in &profile.roles {
                if !self.models.contains_key(model_id) {
                    return Err(Error::Invalid(format!(
                        "profile '{profile_name}' role '{role}' references unknown model '{model_id}'"
                    )));
                }
            }
            for (model_id, overlay) in &profile.models {
                let Some(base) = self.models.get(model_id) else {
                    return Err(Error::Invalid(format!(
                        "profile '{profile_name}' overlay references unknown model '{model_id}'"
                    )));
                };
                let mut merged = base.clone();
                merged.apply_overlay(overlay);
                let mut merged_rt = self.runtime.clone();
                if let Some(rt_override) = &profile.runtime {
                    merge_runtime(&mut merged_rt, rt_override);
                }
                validate_model_consistency(model_id, &merged, &merged_rt, None)?;
            }
        }

        Ok(())
    }
}

fn merge_runtime(base: &mut RuntimeConfig, overlay: &RuntimeConfig) {
    if overlay.backend.is_some() {
        base.backend = overlay.backend.clone();
    }
    if overlay.device.is_some() {
        base.device = overlay.device;
    }
    if overlay.desktop_vram_reserve_mb.is_some() {
        base.desktop_vram_reserve_mb = overlay.desktop_vram_reserve_mb;
    }
    if overlay.scratch_arena_mb.is_some() {
        base.scratch_arena_mb = overlay.scratch_arena_mb;
    }
    if overlay.default_profile.is_some() {
        base.default_profile = overlay.default_profile.clone();
    }
}

fn merge_kv(base: &mut KvSpec, overlay: &KvSpec) {
    if overlay.context_tokens.is_some() {
        base.context_tokens = overlay.context_tokens;
    }
    if overlay.quant.is_some() {
        base.quant = overlay.quant.clone();
    }
    if overlay.min_mb.is_some() {
        base.min_mb = overlay.min_mb;
    }
}

fn merge_vision(base: &mut VisionSpec, overlay: &VisionSpec) {
    if overlay.enabled.is_some() {
        base.enabled = overlay.enabled;
    }
    if overlay.max_pixels.is_some() {
        base.max_pixels = overlay.max_pixels;
    }
    if overlay.vram_mb.is_some() {
        base.vram_mb = overlay.vram_mb;
    }
}

fn merge_audio(base: &mut AudioSpec, overlay: &AudioSpec) {
    if overlay.sample_rate.is_some() {
        base.sample_rate = overlay.sample_rate;
    }
    if overlay.voice.is_some() {
        base.voice = overlay.voice.clone();
    }
}

fn is_gpu_backend(backend: &str) -> bool {
    GPU_BACKENDS
        .iter()
        .any(|b| b.eq_ignore_ascii_case(backend))
}

fn validate_backend_name(backend: &str, field: &str) -> Result<()> {
    let lower = backend.to_ascii_lowercase();
    if matches!(lower.as_str(), "auto" | "cpu" | "cuda" | "vulkan" | "metal") {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "unsupported backend '{backend}' in {field} (expected one of: auto, cpu, cuda, vulkan, metal)"
        )))
    }
}

fn validate_model_consistency(
    id: &ModelId,
    spec: &ModelSpec,
    runtime: &RuntimeConfig,
    hw: Option<&HardwareProbe>,
) -> Result<()> {
    if let Some(backend) = &spec.backend {
        validate_backend_name(backend, &format!("models.{id}.backend"))?;
        match spec.residency {
            ResidencyPolicy::CpuOnly if is_gpu_backend(backend) => {
                return Err(Error::Invalid(format!(
                    "model '{id}' has conflicting residency 'cpu_only' with GPU backend '{backend}'"
                )));
            }
            ResidencyPolicy::PinnedGpu | ResidencyPolicy::EvictableGpu
                if backend.eq_ignore_ascii_case("cpu") =>
            {
                return Err(Error::Invalid(format!(
                    "model '{id}' has conflicting GPU residency '{:?}' with backend 'cpu'",
                    spec.residency
                )));
            }
            _ => {}
        }
    }

    if spec.residency == ResidencyPolicy::PinnedGpu && spec.cpu_fallback {
        return Err(Error::Invalid(format!(
            "model '{id}' has conflicting residency 'pinned_gpu' with cpu_fallback = true"
        )));
    }

    // If runtime explicitly forces CPU backend and model has no GPU backend override,
    // a pinned_gpu model (or evictable_gpu without cpu_fallback) cannot be satisfied.
    let requires_gpu = spec.residency == ResidencyPolicy::PinnedGpu
        || (spec.residency == ResidencyPolicy::EvictableGpu && !spec.cpu_fallback);

    if requires_gpu
        && spec.backend.is_none()
        && runtime
            .backend
            .as_deref()
            .is_some_and(|b| b.eq_ignore_ascii_case("cpu"))
    {
        return Err(Error::Invalid(format!(
            "model '{id}' requires GPU residency '{:?}' (cpu_fallback = {}) but runtime.backend is 'cpu'",
            spec.residency, spec.cpu_fallback
        )));
    }

    if let Some(hw) = hw
        && requires_gpu
        && hw.backend.eq_ignore_ascii_case("cpu")
    {
        return Err(Error::Invalid(format!(
            "model '{id}' requires GPU residency '{:?}' (cpu_fallback = {}) but probed hardware backend is 'cpu'",
            spec.residency, spec.cpu_fallback
        )));
    }

    Ok(())
}

/// Per-model memory footprint estimate (in MiB) without loading weights into GPU memory.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMemoryEstimate {
    pub weights_mb: u64,
    pub kv_mb: u64,
    pub vision_mb: u64,
    pub overhead_mb: u64,
}

impl ModelMemoryEstimate {
    pub fn total_mb(&self) -> u64 {
        self.weights_mb
            .saturating_add(self.kv_mb)
            .saturating_add(self.vision_mb)
            .saturating_add(self.overhead_mb)
    }
}

/// Resolves per-model memory estimates from local file headers, registry metadata,
/// or test mocks without allocating GPU memory.
pub trait MetadataResolver {
    fn estimate_model(&self, id: &ModelId, spec: &ModelSpec) -> Result<ModelMemoryEstimate>;
}

/// Default metadata resolver that inspects local `.gguf`/`.palito` file sizes when
/// present on disk and falls back to model-name/modality heuristics for registry sources.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultMetadataResolver;

impl MetadataResolver for DefaultMetadataResolver {
    fn estimate_model(&self, _id: &ModelId, spec: &ModelSpec) -> Result<ModelMemoryEstimate> {
        let local_path = Path::new(&spec.source);
        let weights_mb = if local_path.is_file() {
            let len = std::fs::metadata(local_path)?.len();
            len.div_ceil(1024 * 1024)
        } else {
            heuristic_weights_mb(spec)
        };

        let kv_mb = spec
            .kv
            .as_ref()
            .and_then(|kv| kv.min_mb)
            .unwrap_or_else(|| heuristic_kv_mb(spec, weights_mb));

        let vision_mb = spec
            .vision
            .as_ref()
            .and_then(|v| v.vram_mb)
            .unwrap_or_else(|| {
                if spec.effective_capabilities().vision {
                    512
                } else {
                    0
                }
            });

        Ok(ModelMemoryEstimate {
            weights_mb,
            kv_mb,
            vision_mb,
            overhead_mb: 0,
        })
    }
}

fn heuristic_weights_mb(spec: &ModelSpec) -> u64 {
    let lower = spec.source.to_ascii_lowercase();
    match spec.kind {
        ModelKind::Stt => {
            if lower.contains("large") {
                1600
            } else if lower.contains("medium") {
                800
            } else if lower.contains("tiny") || lower.contains("base") {
                200
            } else {
                500
            }
        }
        ModelKind::Tts => {
            if lower.contains("kokoro") {
                350
            } else {
                500
            }
        }
        ModelKind::Embed => 300,
        ModelKind::Llm | ModelKind::Vlm => {
            if lower.contains("70b") || lower.contains("72b") {
                42_000
            } else if lower.contains("32b") || lower.contains("30b") {
                19_500
            } else if lower.contains("14b") {
                9000
            } else if lower.contains("8b") || lower.contains("7b") || lower.contains("9b") {
                5200
            } else if lower.contains("4b") || lower.contains("3b") {
                3200
            } else if lower.contains("1.5b") || lower.contains("1b") || lower.contains("2b") {
                1400
            } else {
                4096
            }
        }
    }
}

fn heuristic_kv_mb(spec: &ModelSpec, weights_mb: u64) -> u64 {
    match spec.kind {
        ModelKind::Stt | ModelKind::Tts | ModelKind::Embed => 0,
        ModelKind::Llm | ModelKind::Vlm => {
            let ctx = spec
                .kv
                .as_ref()
                .and_then(|kv| kv.context_tokens)
                .unwrap_or(4096) as u64;
            let base_4k_mb: u64 = if weights_mb >= 16_000 {
                2048
            } else if weights_mb >= 8000 {
                1024
            } else if weights_mb >= 4500 {
                768
            } else {
                900
            };
            let scaled = base_4k_mb.saturating_mul(ctx).div_ceil(4096);
            match spec.kv.as_ref().and_then(|kv| kv.quant.as_deref()) {
                Some(q) if q.eq_ignore_ascii_case("q4_0") || q.eq_ignore_ascii_case("q4") => {
                    scaled.div_ceil(4)
                }
                Some(q) if q.eq_ignore_ascii_case("q8_0") || q.eq_ignore_ascii_case("q8") => {
                    scaled.div_ceil(2)
                }
                _ => scaled,
            }
        }
    }
}

/// Overall outcome of a pre-flight VRAM dry-run check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreflightStatus {
    Pass,
    Warn,
    Fail,
}

impl fmt::Display for PreflightStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PreflightStatus::Pass => f.write_str("PASS"),
            PreflightStatus::Warn => f.write_str("WARN"),
            PreflightStatus::Fail => f.write_str("FAIL"),
        }
    }
}

/// Per-model row in the pre-flight VRAM ledger.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelVramLedgerEntry {
    pub model_id: ModelId,
    pub roles: Vec<RoleId>,
    pub kind: ModelKind,
    pub residency: ResidencyPolicy,
    pub weights_mb: u64,
    pub kv_mb: u64,
    pub vision_mb: u64,
    pub overhead_mb: u64,
    pub total_mb: u64,
    pub on_gpu: bool,
}

/// Full pre-flight VRAM budget report returned by [`estimate_vram`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub status: PreflightStatus,
    pub profile: Option<String>,
    pub backend: String,
    pub total_vram_mb: u64,
    pub desktop_reserve_mb: u64,
    pub usable_vram_mb: u64,
    pub pinned_vram_mb: u64,
    pub max_evictable_vram_mb: u64,
    pub scratch_arena_mb: u64,
    pub required_vram_mb: u64,
    pub headroom_mb: i64,
    pub cpu_ram_mb: u64,
    pub entries: Vec<ModelVramLedgerEntry>,
    pub warnings: Vec<String>,
    pub hints: Vec<String>,
}

/// Computes the Wayland/desktop compositor VRAM reserve:
/// `clamp(12% of total_vram_mb, 768 MiB, 2048 MiB)`, unless explicitly overridden.
pub fn compute_desktop_vram_reserve_mb(total_vram_mb: u64, override_mb: Option<u64>) -> u64 {
    if let Some(mb) = override_mb {
        return mb;
    }
    if total_vram_mb == 0 {
        return 0;
    }
    let pct = total_vram_mb.saturating_mul(DEFAULT_DESKTOP_RESERVE_PCT) / 100;
    pct.clamp(DEFAULT_DESKTOP_RESERVE_MIN_MB, DEFAULT_DESKTOP_RESERVE_MAX_MB)
}

/// Estimates peak VRAM usage for a resolved manifest on the probed hardware without
/// allocating GPU memory.
///
/// Peak GPU VRAM is computed as:
/// `sum(PinnedGpu) + max(EvictableGpu) + ScratchArena`
/// compared against `total_vram_mb - desktop_reserve_mb`.
pub fn estimate_vram(
    resolved: &ResolvedManifest,
    hw: &HardwareProbe,
    resolver: &dyn MetadataResolver,
) -> PreflightReport {
    let mut roles_by_model: BTreeMap<&ModelId, Vec<RoleId>> = BTreeMap::new();
    for (role, model_id) in &resolved.roles {
        roles_by_model
            .entry(model_id)
            .or_default()
            .push(role.clone());
    }

    let mut entries = Vec::with_capacity(resolved.models.len());
    let mut pinned_vram_mb = 0u64;
    let mut max_evictable_vram_mb = 0u64;
    let mut cpu_ram_mb = 0u64;
    let mut has_gpu_models = false;
    let mut warnings = Vec::new();
    let mut hints = Vec::new();
    let mut had_fatal_error = false;

    for (model_id, spec) in resolved.active_models() {
        let on_gpu = spec.residency != ResidencyPolicy::CpuOnly;
        let est = match resolver.estimate_model(model_id, spec) {
            Ok(est) => est,
            Err(err) => {
                warnings.push(format!("failed to estimate model '{model_id}': {err}"));
                if on_gpu {
                    had_fatal_error = true;
                    hints.push(format!(
                        "Verify model '{model_id}' source '{}' exists or is readable before launching.",
                        spec.source
                    ));
                }
                ModelMemoryEstimate::default()
            }
        };

        let total_mb = est.total_mb();
        if on_gpu {
            has_gpu_models = true;
            match spec.residency {
                ResidencyPolicy::PinnedGpu => {
                    pinned_vram_mb = pinned_vram_mb.saturating_add(total_mb);
                }
                ResidencyPolicy::EvictableGpu => {
                    max_evictable_vram_mb = max_evictable_vram_mb.max(total_mb);
                }
                ResidencyPolicy::CpuOnly => {}
            }
        } else {
            cpu_ram_mb = cpu_ram_mb.saturating_add(total_mb);
        }

        let roles = roles_by_model.remove(model_id).unwrap_or_default();
        entries.push(ModelVramLedgerEntry {
            model_id: model_id.clone(),
            roles,
            kind: spec.kind,
            residency: spec.residency,
            weights_mb: est.weights_mb,
            kv_mb: est.kv_mb,
            vision_mb: est.vision_mb,
            overhead_mb: est.overhead_mb,
            total_mb,
            on_gpu,
        });
    }

    let desktop_reserve_mb =
        compute_desktop_vram_reserve_mb(hw.vram_mb, resolved.runtime.desktop_vram_reserve_mb);
    let usable_vram_mb = hw.vram_mb.saturating_sub(desktop_reserve_mb);
    let scratch_arena_mb = if has_gpu_models {
        resolved
            .runtime
            .scratch_arena_mb
            .unwrap_or(DEFAULT_SCRATCH_ARENA_MB)
    } else {
        0
    };
    let required_vram_mb = pinned_vram_mb
        .saturating_add(max_evictable_vram_mb)
        .saturating_add(scratch_arena_mb);
    let headroom_mb = usable_vram_mb as i64 - required_vram_mb as i64;

    let reserve_exhausted = has_gpu_models && desktop_reserve_mb >= hw.vram_mb;
    let oom = required_vram_mb > usable_vram_mb;

    let status = if had_fatal_error || oom || reserve_exhausted {
        if oom {
            let deficit = required_vram_mb - usable_vram_mb;
            hints.push(format!(
                "VRAM budget exceeded by {deficit} MiB (required {required_vram_mb} MiB, usable {usable_vram_mb} MiB after {desktop_reserve_mb} MiB desktop reserve)."
            ));
            if let Some(largest_pinned) = entries
                .iter()
                .filter(|e| e.residency == ResidencyPolicy::PinnedGpu)
                .max_by_key(|e| e.total_mb)
            {
                hints.push(format!(
                    "Model '{}' consumes {} MiB as pinned_gpu: switch to a smaller model/quantization (e.g. --profile compact_8gb), change residency to evictable_gpu/cpu_only, or reduce kv.context_tokens.",
                    largest_pinned.model_id, largest_pinned.total_mb
                ));
            }
            if resolved.runtime.desktop_vram_reserve_mb.is_some() {
                hints.push(format!(
                    "runtime.desktop_vram_reserve_mb is explicitly set to {desktop_reserve_mb} MiB; lowering it frees additional VRAM."
                ));
            }
        } else if reserve_exhausted {
            hints.push(format!(
                "Desktop VRAM reserve ({desktop_reserve_mb} MiB) leaves 0 MiB usable on a {} MiB GPU; lower runtime.desktop_vram_reserve_mb or use cpu_only models.",
                hw.vram_mb
            ));
        }
        PreflightStatus::Fail
    } else if !warnings.is_empty()
        || (has_gpu_models
            && (headroom_mb < LOW_HEADROOM_WARN_MB as i64
                || required_vram_mb.saturating_mul(10) > usable_vram_mb.saturating_mul(9)))
    {
        if has_gpu_models && headroom_mb < LOW_HEADROOM_WARN_MB as i64 {
            warnings.push(format!(
                "Tight VRAM headroom: only {headroom_mb} MiB remaining (recommended >= {LOW_HEADROOM_WARN_MB} MiB)."
            ));
            hints.push(
                "Consider quantized KV cache (q8_0/q4_0) or switching secondary models to evictable_gpu/cpu_only."
                    .into(),
            );
        }
        PreflightStatus::Warn
    } else {
        PreflightStatus::Pass
    };

    PreflightReport {
        status,
        profile: resolved.profile.clone(),
        backend: hw.backend.clone(),
        total_vram_mb: hw.vram_mb,
        desktop_reserve_mb,
        usable_vram_mb,
        pinned_vram_mb,
        max_evictable_vram_mb,
        scratch_arena_mb,
        required_vram_mb,
        headroom_mb,
        cpu_ram_mb,
        entries,
        warnings,
        hints,
    }
}

impl PreflightReport {
    /// Formats a human-readable per-model VRAM ledger table for `palito check --dry-run`.
    pub fn format_table(&self) -> String {
        use std::fmt::Write;

        let mut out = String::new();
        let profile = self.profile.as_deref().unwrap_or("<none>");
        let _ = writeln!(
            out,
            "Pre-Flight VRAM Check [{}]  profile={}  backend={}",
            self.status, profile, self.backend
        );
        let _ = writeln!(
            out,
            "GPU VRAM: {} MiB total | {} MiB desktop reserve | {} MiB usable",
            self.total_vram_mb, self.desktop_reserve_mb, self.usable_vram_mb
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:<18} {:<18} {:<14} {:>8} {:>7} {:>7} {:>8}  {:<4}",
            "MODEL", "ROLES", "RESIDENCY", "WEIGHTS", "KV", "VISION", "TOTAL", "DEV"
        );
        let _ = writeln!(out, "{}", "-".repeat(88));

        for entry in &self.entries {
            let roles = entry
                .roles
                .iter()
                .map(RoleId::as_str)
                .collect::<Vec<_>>()
                .join(",");
            let residency = match entry.residency {
                ResidencyPolicy::PinnedGpu => "pinned_gpu",
                ResidencyPolicy::EvictableGpu => "evictable_gpu",
                ResidencyPolicy::CpuOnly => "cpu_only",
            };
            let dev = if entry.on_gpu { "GPU" } else { "CPU" };
            let _ = writeln!(
                out,
                "{:<18} {:<18} {:<14} {:>6}Mi {:>5}Mi {:>5}Mi {:>6}Mi  {:<4}",
                entry.model_id.as_str(),
                roles,
                residency,
                entry.weights_mb,
                entry.kv_mb,
                entry.vision_mb,
                entry.total_mb,
                dev
            );
        }

        let _ = writeln!(out, "{}", "-".repeat(88));
        let _ = writeln!(
            out,
            "VRAM Breakdown: pinned={} MiB + max_evictable={} MiB + scratch={} MiB = {} MiB required",
            self.pinned_vram_mb,
            self.max_evictable_vram_mb,
            self.scratch_arena_mb,
            self.required_vram_mb
        );
        let _ = writeln!(
            out,
            "Headroom: {:+} MiB   |   CPU-only models RAM: {} MiB   |   Status: {}",
            self.headroom_mb, self.cpu_ram_mb, self.status
        );

        if !self.warnings.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Warnings:");
            for warning in &self.warnings {
                let _ = writeln!(out, "  - {warning}");
            }
        }
        if !self.hints.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "Hints:");
            for hint in &self.hints {
                let _ = writeln!(out, "  - {hint}");
            }
        }

        out
    }
}

impl fmt::Display for PreflightReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_table())
    }
}

impl HardwareProbe {
    /// Detects the active accelerator backend and total VRAM in MiB without loading models.
    pub fn detect(preferred_backend: Option<&str>, device: usize) -> Self {
        let pref = preferred_backend.unwrap_or("auto");
        if pref.eq_ignore_ascii_case("cpu") {
            return Self {
                vram_mb: 0,
                backend: "cpu".into(),
            };
        }

        #[cfg(feature = "cuda")]
        if (pref.eq_ignore_ascii_case("auto") || pref.eq_ignore_ascii_case("cuda"))
            && let Ok(_ctx) = cudarc::driver::CudaContext::new(device)
            && let Ok((_free, total)) = cudarc::driver::result::mem_get_info()
        {
            return Self {
                vram_mb: (total as u64) / (1024 * 1024),
                backend: "cuda".into(),
            };
        }

        if (pref.eq_ignore_ascii_case("auto") || pref.eq_ignore_ascii_case("cuda"))
            && let Some(vram_mb) = probe_nvidia_smi_vram_mb(device)
        {
            return Self {
                vram_mb,
                backend: "cuda".into(),
            };
        }

        Self {
            vram_mb: 0,
            backend: "cpu".into(),
        }
    }
}

fn probe_nvidia_smi_vram_mb(device: usize) -> Option<u64> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    stdout.lines().nth(device)?.trim().parse::<u64>().ok()
}
