use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Supported declarative manifest schema version.
pub const SUPPORTED_MANIFEST_VERSION: u32 = 1;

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
            self.kv = Some(kv.clone());
        }
        if let Some(vision) = &overlay.vision {
            self.vision = Some(vision.clone());
        }
        if let Some(audio) = &overlay.audio {
            self.audio = Some(audio.clone());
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
    // a pinned_gpu model cannot be satisfied.
    if spec.residency == ResidencyPolicy::PinnedGpu
        && spec.backend.is_none()
        && runtime
            .backend
            .as_deref()
            .is_some_and(|b| b.eq_ignore_ascii_case("cpu"))
    {
        return Err(Error::Invalid(format!(
            "model '{id}' requires 'pinned_gpu' residency but runtime.backend is 'cpu'"
        )));
    }

    if let Some(hw) = hw
        && spec.residency == ResidencyPolicy::PinnedGpu
        && hw.backend.eq_ignore_ascii_case("cpu")
    {
        return Err(Error::Invalid(format!(
            "model '{id}' requires 'pinned_gpu' residency but probed hardware backend is 'cpu'"
        )));
    }

    Ok(())
}
