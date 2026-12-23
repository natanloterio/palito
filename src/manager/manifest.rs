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

/// Ambient authentication mechanism required to resolve a [`SourceUri`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactAuthMode {
    /// No cloud credentials required (local file, public registry, Hugging Face, or unauthenticated HTTP).
    None,
    /// Google Cloud Application Default Credentials (`GOOGLE_APPLICATION_CREDENTIALS`,
    /// gcloud ADC file, or GCE/GKE metadata server).
    GcpAdc,
    /// Azure `DefaultAzureCredential` (`AZURE_CLIENT_ID`/`AZURE_TENANT_ID`,
    /// Azure CLI, or Managed Identity).
    AzureDefault,
}

/// Parsed and validated model artifact source URI with optional SHA-256 integrity pin.
///
/// Plaintext credentials (URL userinfo such as `user:pass@host`, Azure SAS tokens,
/// API keys, bearer tokens, etc.) are strictly rejected during parsing; cloud sources
/// (`gcs://`, `az://`) rely exclusively on ambient credentials ([`ArtifactAuthMode`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scheme", rename_all = "snake_case")]
pub enum SourceUri {
    /// Built-in Palito registry alias (`registry:<name>`).
    Registry {
        name: String,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// Hugging Face repository (`hf:<org>/<repo>[:<file>]` or `hf://<org>/<repo>[/<file>]`).
    HuggingFace {
        repo: String,
        #[serde(default)]
        file: Option<String>,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// Local filesystem artifact (`file:///path/to/model` or bare filesystem path).
    File {
        path: String,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// Google Cloud Storage artifact (`gcs://<bucket>/<object>` or `gs://<bucket>/<object>`).
    Gcs {
        bucket: String,
        object: String,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// Azure Blob Storage / AI Foundry artifact (`az://<account>/<container>/<blob>`).
    Azure {
        account: String,
        container: String,
        blob: String,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// HTTP(S) model artifact (`https://...` or `http://...`).
    Http {
        url: String,
        #[serde(default)]
        sha256: Option<String>,
    },
}

const FORBIDDEN_SECRET_QUERY_KEYS: &[&str] = &[
    "sig",
    "sv",
    "se",
    "sp",
    "sr",
    "sas",
    "sastoken",
    "sas_token",
    "accountkey",
    "account_key",
    "sharedaccesssignature",
    "token",
    "access_token",
    "api_key",
    "apikey",
    "key",
    "secret",
    "password",
    "passwd",
    "pwd",
    "auth",
    "authorization",
    "bearer",
    "credential",
    "credentials",
    "private_key",
    "client_secret",
    "x-goog-signature",
    "googleaccessid",
    "signature",
];

fn normalize_sha256_pin(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Invalid(format!(
            "invalid sha256 pin '{raw}': expected 64 hexadecimal characters"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn is_forbidden_secret_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    FORBIDDEN_SECRET_QUERY_KEYS.contains(&lower.as_str())
}

fn parse_params_for_secrets_and_sha256(
    params: &str,
    sha256_out: &mut Option<String>,
    kept_params: Option<&mut Vec<String>>,
) -> Result<()> {
    let mut kept = kept_params;
    for pair in params.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, val) = match pair.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (pair, None),
        };
        if is_forbidden_secret_key(key) {
            return Err(Error::Invalid(format!(
                "source URI must not embed plaintext secrets or credentials (forbidden parameter '{key}')"
            )));
        }
        if key.eq_ignore_ascii_case("sha256") {
            let pin = normalize_sha256_pin(val.unwrap_or(""))?;
            if let Some(existing) = sha256_out.as_ref()
                && existing != &pin
            {
                return Err(Error::Invalid(
                    "source URI specifies conflicting sha256 integrity pins".into(),
                ));
            }
            *sha256_out = Some(pin);
        } else if let Some(ref mut list) = kept {
            list.push(pair.to_owned());
        }
    }
    Ok(())
}

fn reject_userinfo(authority: &str, raw: &str) -> Result<()> {
    if authority.contains('@') {
        return Err(Error::Invalid(format!(
            "source URI '{raw}' must not embed plaintext userinfo/credentials in authority"
        )));
    }
    if authority.is_empty() || authority.chars().any(char::is_whitespace) {
        return Err(Error::Invalid(format!(
            "source URI '{raw}' has an empty or whitespace authority"
        )));
    }
    Ok(())
}

impl SourceUri {
    /// Parses and validates a model source URI, extracting any optional `sha256`
    /// integrity pin (`#sha256=<64-hex>` or `?sha256=<64-hex>`) and rejecting
    /// embedded plaintext secrets or malformed cloud coordinates.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(Error::Invalid("source URI must not be empty".into()));
        }

        let (before_frag, fragment) = match trimmed.split_once('#') {
            Some((left, frag)) => (left, Some(frag)),
            None => (trimmed, None),
        };

        let (base, query) = match before_frag.split_once('?') {
            Some((left, q)) => (left, Some(q)),
            None => (before_frag, None),
        };

        let mut sha256 = None;
        let mut kept_query = Vec::new();
        if let Some(q) = query {
            parse_params_for_secrets_and_sha256(q, &mut sha256, Some(&mut kept_query))?;
        }
        if let Some(frag) = fragment {
            parse_params_for_secrets_and_sha256(frag, &mut sha256, None)?;
        }

        if let Some(rest) = base
            .strip_prefix("registry://")
            .or_else(|| base.strip_prefix("registry:"))
        {
            if rest.is_empty() || rest.contains('@') || rest.chars().any(char::is_whitespace) {
                return Err(Error::Invalid(format!(
                    "invalid registry source URI '{raw}'"
                )));
            }
            return Ok(Self::Registry {
                name: rest.to_owned(),
                sha256,
            });
        }

        if let Some(rest) = base.strip_prefix("hf://") {
            let (org, after_org) = rest.split_once('/').ok_or_else(|| {
                Error::Invalid(format!("invalid hf:// URI '{raw}': expected hf://<org>/<repo>[/<file>]"))
            })?;
            reject_userinfo(org, raw)?;
            let (repo_name, file) = match after_org.split_once('/') {
                Some((r, f)) if !f.is_empty() => (r, Some(f.to_owned())),
                Some((r, _)) => (r, None),
                None => (after_org, None),
            };
            if repo_name.is_empty() || repo_name.chars().any(char::is_whitespace) {
                return Err(Error::Invalid(format!(
                    "invalid hf:// URI '{raw}': missing repository name"
                )));
            }
            return Ok(Self::HuggingFace {
                repo: format!("{org}/{repo_name}"),
                file,
                sha256,
            });
        }

        if let Some(rest) = base.strip_prefix("hf:") {
            let (repo_part, file) = match rest.split_once(':') {
                Some((r, f)) if !f.is_empty() => (r, Some(f.to_owned())),
                Some((r, _)) => (r, None),
                None => (rest, None),
            };
            let (org, repo_name) = repo_part.split_once('/').ok_or_else(|| {
                Error::Invalid(format!(
                    "invalid hf: URI '{raw}': expected hf:<org>/<repo>[:<file>]"
                ))
            })?;
            reject_userinfo(org, raw)?;
            if repo_name.is_empty() || repo_name.chars().any(char::is_whitespace) {
                return Err(Error::Invalid(format!(
                    "invalid hf: URI '{raw}': missing repository name"
                )));
            }
            return Ok(Self::HuggingFace {
                repo: format!("{org}/{repo_name}"),
                file,
                sha256,
            });
        }

        if let Some(rest) = base
            .strip_prefix("gcs://")
            .or_else(|| base.strip_prefix("gs://"))
        {
            let (bucket, object) = rest.split_once('/').ok_or_else(|| {
                Error::Invalid(format!(
                    "invalid GCS URI '{raw}': expected gcs://<bucket>/<object>"
                ))
            })?;
            reject_userinfo(bucket, raw)?;
            if object.is_empty() || object.starts_with('/') {
                return Err(Error::Invalid(format!(
                    "invalid GCS URI '{raw}': object path must not be empty"
                )));
            }
            return Ok(Self::Gcs {
                bucket: bucket.to_owned(),
                object: object.to_owned(),
                sha256,
            });
        }

        if let Some(rest) = base.strip_prefix("az://") {
            let (account, after_account) = rest.split_once('/').ok_or_else(|| {
                Error::Invalid(format!(
                    "invalid Azure URI '{raw}': expected az://<account>/<container>/<blob>"
                ))
            })?;
            reject_userinfo(account, raw)?;
            let (container, blob) = after_account.split_once('/').ok_or_else(|| {
                Error::Invalid(format!(
                    "invalid Azure URI '{raw}': expected az://<account>/<container>/<blob>"
                ))
            })?;
            if container.is_empty()
                || container.chars().any(char::is_whitespace)
                || blob.is_empty()
                || blob.starts_with('/')
            {
                return Err(Error::Invalid(format!(
                    "invalid Azure URI '{raw}': container and blob path must not be empty"
                )));
            }
            return Ok(Self::Azure {
                account: account.to_owned(),
                container: container.to_owned(),
                blob: blob.to_owned(),
                sha256,
            });
        }

        if let Some(rest) = base
            .strip_prefix("https://")
            .or_else(|| base.strip_prefix("http://"))
        {
            let authority = rest.split('/').next().unwrap_or("");
            reject_userinfo(authority, raw)?;
            let mut url = base.to_owned();
            if !kept_query.is_empty() {
                url.push('?');
                url.push_str(&kept_query.join("&"));
            }
            return Ok(Self::Http { url, sha256 });
        }

        if let Some(rest) = base.strip_prefix("file://") {
            let path = rest.strip_prefix("localhost").unwrap_or(rest);
            if path.is_empty() {
                return Err(Error::Invalid(format!(
                    "invalid file:// URI '{raw}': path must not be empty"
                )));
            }
            return Ok(Self::File {
                path: path.to_owned(),
                sha256,
            });
        }

        if let Some((scheme, _)) = base.split_once("://") {
            return Err(Error::Invalid(format!(
                "unsupported source URI scheme '{scheme}' in '{raw}'"
            )));
        }

        Ok(Self::File {
            path: base.to_owned(),
            sha256,
        })
    }

    /// Returns the optional lowercase 64-char hex SHA-256 integrity pin.
    pub fn sha256(&self) -> Option<&str> {
        match self {
            Self::Registry { sha256, .. }
            | Self::HuggingFace { sha256, .. }
            | Self::File { sha256, .. }
            | Self::Gcs { sha256, .. }
            | Self::Azure { sha256, .. }
            | Self::Http { sha256, .. } => sha256.as_deref(),
        }
    }

    /// Returns the ambient authentication mechanism required to fetch this artifact.
    pub fn auth_mode(&self) -> ArtifactAuthMode {
        match self {
            Self::Gcs { .. } => ArtifactAuthMode::GcpAdc,
            Self::Azure { .. } => ArtifactAuthMode::AzureDefault,
            Self::Registry { .. }
            | Self::HuggingFace { .. }
            | Self::File { .. }
            | Self::Http { .. } => ArtifactAuthMode::None,
        }
    }

    /// Resolves the canonical HTTPS download endpoint for cloud/HTTP URIs.
    pub fn https_endpoint(&self) -> Option<String> {
        match self {
            Self::Gcs { bucket, object, .. } => {
                Some(format!("https://storage.googleapis.com/{bucket}/{object}"))
            }
            Self::Azure {
                account,
                container,
                blob,
                ..
            } => Some(format!(
                "https://{account}.blob.core.windows.net/{container}/{blob}"
            )),
            Self::Http { url, .. } => Some(url.clone()),
            Self::Registry { .. } | Self::HuggingFace { .. } | Self::File { .. } => None,
        }
    }
}

/// Computes the lowercase hex SHA-256 digest of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    #[cfg(any(feature = "hub", feature = "cuda"))]
    {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(bytes))
    }
    #[cfg(not(any(feature = "hub", feature = "cuda")))]
    {
        sha256_hex_fallback(bytes)
    }
}

#[cfg(not(any(feature = "hub", feature = "cuda")))]
fn sha256_hex_fallback(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, val) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(val);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(out, "{word:08x}");
    }
    out
}

/// Verifies that `bytes` match `expected_sha256_hex` (case-insensitive 64-char hex).
pub fn verify_sha256_bytes(bytes: &[u8], expected_sha256_hex: &str) -> Result<()> {
    let expected = normalize_sha256_pin(expected_sha256_hex)?;
    let actual = sha256_hex(bytes);
    if actual != expected {
        return Err(Error::Invalid(format!(
            "sha256 integrity check failed: expected {expected}, got {actual}"
        )));
    }
    Ok(())
}

/// Verifies that the file at `path` matches `expected_sha256_hex`.
pub fn verify_file_sha256(path: &Path, expected_sha256_hex: &str) -> Result<()> {
    let bytes = std::fs::read(path)?;
    verify_sha256_bytes(&bytes, expected_sha256_hex)
}

/// Model declaration under `[models.<id>]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub kind: ModelKind,
    pub source: String,
    #[serde(default)]
    pub mmproj: Option<String>,
    #[serde(default)]
    pub vocoder: Option<String>,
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
    /// Parses and validates `self.source` into a typed [`SourceUri`].
    pub fn source_uri(&self) -> Result<SourceUri> {
        SourceUri::parse(&self.source)
    }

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
        if let Some(vocoder) = &overlay.vocoder {
            self.vocoder = Some(vocoder.clone());
        }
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
    pub vocoder: Option<String>,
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

[models.planner_8b]
kind = "llm"
source = "registry:qwen3-8b"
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
source = "registry:outetts-0.3-500m"
vocoder = "registry:wavtokenizer-large-75"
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
planner = "planner_8b"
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
            let source = SourceUri::parse(&spec.source).map_err(|err| {
                Error::Invalid(format!("model '{id}' has invalid source '{}': {err}", spec.source))
            })?;
            reject_unloadable_source(id, "source", &spec.source, &source)?;
            if let Some(vocoder) = &spec.vocoder {
                if vocoder.trim().is_empty() {
                    return Err(Error::Invalid(format!(
                        "model '{id}' has an empty vocoder source"
                    )));
                }
                let vocoder_source = SourceUri::parse(vocoder).map_err(|err| {
                    Error::Invalid(format!(
                        "model '{id}' has invalid vocoder source '{vocoder}': {err}"
                    ))
                })?;
                reject_unloadable_source(id, "vocoder source", vocoder, &vocoder_source)?;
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

/// Rejects source schemes that parse but that the model loader cannot fetch yet
/// (`gcs://`, `gs://`, `az://`, `http(s)://`), so the manifest fails at parse time
/// instead of at model load.
fn reject_unloadable_source(
    id: &ModelId,
    field: &str,
    raw: &str,
    source: &SourceUri,
) -> Result<()> {
    let scheme = match source {
        SourceUri::Gcs { .. } => "gcs:// / gs://",
        SourceUri::Azure { .. } => "az://",
        SourceUri::Http { .. } => "http:// / https://",
        SourceUri::Registry { .. } | SourceUri::HuggingFace { .. } | SourceUri::File { .. } => {
            return Ok(());
        }
    };
    Err(Error::Invalid(format!(
        "model '{id}' {field} '{raw}': {scheme} sources are not supported yet; \
         download the file and use a local path, registry:<name> or hf:<org>/<repo>[:<file>]"
    )))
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
        let local_path_owned = match SourceUri::parse(&spec.source) {
            Ok(SourceUri::File { path, .. }) => Some(path),
            _ => None,
        };
        let local_path = local_path_owned
            .as_deref()
            .map(Path::new)
            .unwrap_or_else(|| Path::new(&spec.source));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_tts_vocoder_field_and_embedded_default() {
        let toml_str = r#"
manifest_version = 1

[models.tts]
kind = "tts"
source = "file:/tmp/outetts.gguf"
vocoder = "file:/tmp/vocoder.gguf"
residency = "cpu_only"
cpu_fallback = true

[roles]
tts = "tts"
"#;
        let parsed = Manifest::from_toml_str(toml_str).expect("parse manifest with vocoder");
        let tts = parsed.models.get(&ModelId::from("tts")).expect("tts model");
        assert_eq!(tts.vocoder.as_deref(), Some("file:/tmp/vocoder.gguf"));

        let embedded = Manifest::embedded_default();
        let default_tts = embedded
            .models
            .get(&ModelId::from("tts"))
            .expect("embedded default tts");
        assert_eq!(default_tts.source, "registry:outetts-0.3-500m");
        assert_eq!(
            default_tts.vocoder.as_deref(),
            Some("registry:wavtokenizer-large-75")
        );
    }
}
