pub(crate) mod adaptive;
pub mod bit1;
pub mod overlay;
pub mod telemetry;
pub mod tuner;

pub use tuner::{
    ResetReport, TunePolicy, TuneReport, reset_model, select_cold_indices, tune_model,
};

use crate::Result;
use serde::Serialize;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

/// Runtime configuration for live telemetry, idle 1-bit auto-tuning, and Vault auto-healing.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AutoTuneConfig {
    pub policy: TunePolicy,
    pub auto_tune_on_idle: bool,
}

/// Live runtime statistics for an active auto-tuning session on `CpuBackend`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct AutoTuneLiveStats {
    pub total_tokens: u64,
    pub cold_dense_blocks: usize,
    pub total_dense_blocks: usize,
    pub cold_moe_experts: usize,
    pub total_moe_experts: usize,
}

impl Default for AutoTuneConfig {
    fn default() -> Self {
        Self {
            policy: TunePolicy::default(),
            auto_tune_on_idle: true,
        }
    }
}

/// Column granularity for 1-bit dense block quantization.
pub const BIT1_BLOCK_COLS: usize = 256;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;
const VAULT_HEADER_HASH_BYTES: usize = 65_536;

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
    }
    hash
}

/// Content fingerprint of a read-only base `.gguf` Vault file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaultFingerprint {
    pub file_bytes: u64,
    pub header_hash: u64,
}

impl VaultFingerprint {
    /// Computes the FNV-1a 64-bit fingerprint over `file_bytes` (little-endian)
    /// followed by up to the first 65,536 bytes of `path`.
    /// Opens `path` strictly read-only.
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_bytes = file.metadata()?.len();
        let mut hash = fnv1a_update(FNV1A_64_OFFSET_BASIS, &file_bytes.to_le_bytes());

        let mut buf = [0u8; 8192];
        let mut remaining = VAULT_HEADER_HASH_BYTES;
        while remaining > 0 {
            let to_read = remaining.min(buf.len());
            let n = file.read(&mut buf[..to_read])?;
            if n == 0 {
                break;
            }
            hash = fnv1a_update(hash, &buf[..n]);
            remaining -= n;
        }

        Ok(Self {
            file_bytes,
            header_hash: hash,
        })
    }
}

/// Paths to the `.autotune.stats` and `.autotune.overlay` sidecar files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SidecarPaths {
    pub stats: PathBuf,
    pub overlay: PathBuf,
}

/// Resolves the sidecar paths for `model_path`, honoring `PALITO_AUTOTUNE_DIR`
/// when set and non-empty.
pub fn sidecar_paths(model_path: &Path) -> Result<SidecarPaths> {
    let override_dir = std::env::var_os("PALITO_AUTOTUNE_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from);
    sidecar_paths_in_dir(model_path, override_dir.as_deref())
}

pub(crate) fn sidecar_paths_in_dir(
    model_path: &Path,
    override_dir: Option<&Path>,
) -> Result<SidecarPaths> {
    if let Some(dir) = override_dir.filter(|d| !d.as_os_str().is_empty()) {
        let hash = if model_path.exists() {
            VaultFingerprint::from_file(model_path)?.header_hash
        } else {
            let canonical =
                fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
            fnv1a_update(
                FNV1A_64_OFFSET_BASIS,
                canonical.as_os_str().as_encoded_bytes(),
            )
        };
        let stem = model_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "model".to_string());
        Ok(SidecarPaths {
            stats: dir.join(format!("{stem}-{hash:016x}.autotune.stats")),
            overlay: dir.join(format!("{stem}-{hash:016x}.autotune.overlay")),
        })
    } else {
        let mut stats = model_path.as_os_str().to_os_string();
        stats.push(".autotune.stats");
        let mut overlay = model_path.as_os_str().to_os_string();
        overlay.push(".autotune.overlay");
        Ok(SidecarPaths {
            stats: PathBuf::from(stats),
            overlay: PathBuf::from(overlay),
        })
    }
}
