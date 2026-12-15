use crate::autotune::VaultFingerprint;
use crate::{Error, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

const TELEMETRY_MAGIC: &[u8; 8] = b"PLTTEL01";
const TELEMETRY_VERSION: u32 = 1;
const DOMAIN_COUNT: usize = 4;

/// Per-layer activation input domain tracked by `TelemetryStore`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum InputDomain {
    AttnNorm = 0,
    AttnOut = 1,
    FfnNorm = 2,
    FfnDown = 3,
}

/// Column widths and MoE expert count for a single transformer layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerTelemetrySpec {
    pub attn_norm_cols: usize,
    pub attn_out_cols: usize,
    pub ffn_norm_cols: usize,
    pub ffn_down_cols: usize,
    pub experts: usize,
}

#[derive(Clone, Debug)]
struct LayerTelemetry {
    domain_energy: [Vec<f64>; DOMAIN_COUNT],
    recent_domain_energy: [Vec<f32>; DOMAIN_COUNT],
    expert_hits: Vec<u64>,
    recent_expert_hits: Vec<u32>,
}

impl LayerTelemetry {
    fn from_spec(spec: &LayerTelemetrySpec) -> Self {
        Self {
            domain_energy: [
                vec![0.0; spec.attn_norm_cols],
                vec![0.0; spec.attn_out_cols],
                vec![0.0; spec.ffn_norm_cols],
                vec![0.0; spec.ffn_down_cols],
            ],
            recent_domain_energy: [
                vec![0.0; spec.attn_norm_cols],
                vec![0.0; spec.attn_out_cols],
                vec![0.0; spec.ffn_norm_cols],
                vec![0.0; spec.ffn_down_cols],
            ],
            expert_hits: vec![0; spec.experts],
            recent_expert_hits: vec![0; spec.experts],
        }
    }
}

/// Persistent and windowed usage telemetry for a model Vault.
#[derive(Clone, Debug)]
pub struct TelemetryStore {
    fingerprint: VaultFingerprint,
    total_tokens: u64,
    recent_tokens: u64,
    heal_window_tokens: u32,
    layers: Vec<LayerTelemetry>,
}

impl TelemetryStore {
    pub fn new(
        fingerprint: VaultFingerprint,
        specs: &[LayerTelemetrySpec],
        heal_window_tokens: u32,
    ) -> Self {
        let layers = specs.iter().map(LayerTelemetry::from_spec).collect();
        Self {
            fingerprint,
            total_tokens: 0,
            recent_tokens: 0,
            heal_window_tokens,
            layers,
        }
    }

    pub fn load_verified(path: &Path, expected: &VaultFingerprint) -> Result<Self> {
        let bytes = fs::read(path)?;
        let mut cursor = BinaryCursor::new(&bytes);

        let magic = cursor.read_exact::<8>()?;
        if &magic != TELEMETRY_MAGIC {
            return Err(Error::Invalid(format!(
                "invalid telemetry sidecar magic in {}",
                path.display()
            )));
        }

        let version = cursor.read_u32()?;
        if version != TELEMETRY_VERSION {
            return Err(Error::Invalid(format!(
                "unsupported telemetry sidecar version {version} (expected {TELEMETRY_VERSION})"
            )));
        }

        let file_bytes = cursor.read_u64()?;
        let header_hash = cursor.read_u64()?;
        let found = VaultFingerprint {
            file_bytes,
            header_hash,
        };
        if found != *expected {
            return Err(Error::Invalid(format!(
                "Vault fingerprint mismatch in {}: expected (bytes={}, hash={:016x}), found (bytes={}, hash={:016x})",
                path.display(),
                expected.file_bytes,
                expected.header_hash,
                found.file_bytes,
                found.header_hash,
            )));
        }

        let total_tokens = cursor.read_u64()?;
        let heal_window_tokens = cursor.read_u32()?;
        let layer_count = cursor.read_u32()? as usize;

        // Each layer header is 5 x u32 = 20 bytes; reject impossible counts before allocating.
        let min_layer_bytes = (layer_count as u64).saturating_mul(20);
        if min_layer_bytes > cursor.remaining() as u64 {
            return Err(Error::Invalid("telemetry sidecar is truncated".into()));
        }

        let mut layers = Vec::with_capacity(layer_count);
        for _ in 0..layer_count {
            let attn_norm_cols = cursor.read_u32()? as usize;
            let attn_out_cols = cursor.read_u32()? as usize;
            let ffn_norm_cols = cursor.read_u32()? as usize;
            let ffn_down_cols = cursor.read_u32()? as usize;
            let experts = cursor.read_u32()? as usize;

            let d0 = cursor.read_f64_vec(attn_norm_cols)?;
            let d1 = cursor.read_f64_vec(attn_out_cols)?;
            let d2 = cursor.read_f64_vec(ffn_norm_cols)?;
            let d3 = cursor.read_f64_vec(ffn_down_cols)?;
            let expert_hits = cursor.read_u64_vec(experts)?;

            layers.push(LayerTelemetry {
                domain_energy: [d0, d1, d2, d3],
                recent_domain_energy: [
                    vec![0.0; attn_norm_cols],
                    vec![0.0; attn_out_cols],
                    vec![0.0; ffn_norm_cols],
                    vec![0.0; ffn_down_cols],
                ],
                expert_hits,
                recent_expert_hits: vec![0; experts],
            });
        }

        if cursor.remaining() != 0 {
            return Err(Error::Invalid(format!(
                "telemetry sidecar has {} trailing bytes",
                cursor.remaining()
            )));
        }

        Ok(Self {
            fingerprint: found,
            total_tokens,
            recent_tokens: 0,
            heal_window_tokens,
            layers,
        })
    }

    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        let bytes = self.serialize()?;

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{}", std::process::id()));
        let tmp_path = PathBuf::from(tmp_os);

        if let Err(err) = fs::write(&tmp_path, &bytes) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok(())
    }

    fn serialize(&self) -> Result<Vec<u8>> {
        let layer_count = u32::try_from(self.layers.len())
            .map_err(|_| Error::Invalid("telemetry layer count exceeds u32::MAX".into()))?;

        let mut capacity = 8 + 4 + 8 + 8 + 8 + 4 + 4;
        for layer in &self.layers {
            capacity += 20;
            for dom in &layer.domain_energy {
                capacity += dom.len() * 8;
            }
            capacity += layer.expert_hits.len() * 8;
        }

        let mut out = Vec::with_capacity(capacity);
        out.extend_from_slice(TELEMETRY_MAGIC);
        out.extend_from_slice(&TELEMETRY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.file_bytes.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.header_hash.to_le_bytes());
        out.extend_from_slice(&self.total_tokens.to_le_bytes());
        out.extend_from_slice(&self.heal_window_tokens.to_le_bytes());
        out.extend_from_slice(&layer_count.to_le_bytes());

        for layer in &self.layers {
            for dom in &layer.domain_energy {
                let len = u32::try_from(dom.len())
                    .map_err(|_| Error::Invalid("telemetry domain length exceeds u32::MAX".into()))?;
                out.extend_from_slice(&len.to_le_bytes());
            }
            let experts = u32::try_from(layer.expert_hits.len())
                .map_err(|_| Error::Invalid("telemetry expert count exceeds u32::MAX".into()))?;
            out.extend_from_slice(&experts.to_le_bytes());

            for dom in &layer.domain_energy {
                for &v in dom {
                    if !v.is_finite() {
                        return Err(Error::Invalid(
                            "cannot serialize non-finite telemetry energy value".into(),
                        ));
                    }
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            for &hits in &layer.expert_hits {
                out.extend_from_slice(&hits.to_le_bytes());
            }
        }

        Ok(out)
    }

    pub fn record_domain_batch(
        &mut self,
        layer: usize,
        domain: InputDomain,
        activations: &[f32],
        cols: usize,
        tokens: usize,
    ) {
        if tokens == 0 || cols == 0 {
            return;
        }
        let Some(layer_data) = self.layers.get_mut(layer) else {
            return;
        };
        let idx = domain as usize;
        let total = &mut layer_data.domain_energy[idx];
        let recent = &mut layer_data.recent_domain_energy[idx];
        if total.len() != cols || recent.len() != cols {
            return;
        }
        let Some(needed) = tokens.checked_mul(cols) else {
            return;
        };
        if activations.len() < needed {
            return;
        }

        for row in activations[..needed].chunks_exact(cols) {
            for ((acc, rec), &v) in total.iter_mut().zip(recent.iter_mut()).zip(row.iter()) {
                let sq = v * v;
                if sq.is_finite() {
                    *acc += sq as f64;
                    *rec += sq;
                }
            }
        }
    }

    pub fn record_moe_hits(&mut self, layer: usize, routed_experts: &[usize]) {
        let Some(layer_data) = self.layers.get_mut(layer) else {
            return;
        };
        for &expert in routed_experts {
            if expert < layer_data.expert_hits.len() {
                layer_data.expert_hits[expert] = layer_data.expert_hits[expert].saturating_add(1);
                layer_data.recent_expert_hits[expert] =
                    layer_data.recent_expert_hits[expert].saturating_add(1);
            }
        }
    }

    pub fn finish_tokens(&mut self, tokens: usize) -> bool {
        let n = tokens as u64;
        self.total_tokens = self.total_tokens.saturating_add(n);
        self.recent_tokens = self.recent_tokens.saturating_add(n);
        self.heal_window_tokens > 0 && self.recent_tokens >= self.heal_window_tokens as u64
    }

    pub fn reset_recent_window(&mut self) {
        self.recent_tokens = 0;
        for layer in &mut self.layers {
            for dom in &mut layer.recent_domain_energy {
                dom.fill(0.0);
            }
            layer.recent_expert_hits.fill(0);
        }
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub fn fingerprint(&self) -> VaultFingerprint {
        self.fingerprint
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn heal_window_tokens(&self) -> u32 {
        self.heal_window_tokens
    }

    pub fn set_heal_window_tokens(&mut self, heal_window_tokens: u32) {
        self.heal_window_tokens = heal_window_tokens;
    }

    pub fn domain_energy(&self, layer: usize, domain: InputDomain) -> &[f64] {
        &self.layers[layer].domain_energy[domain as usize]
    }

    pub fn recent_domain_energy(&self, layer: usize, domain: InputDomain) -> &[f32] {
        &self.layers[layer].recent_domain_energy[domain as usize]
    }

    pub fn expert_hits(&self, layer: usize) -> &[u64] {
        &self.layers[layer].expert_hits
    }

    pub fn recent_expert_hits(&self, layer: usize) -> &[u32] {
        &self.layers[layer].recent_expert_hits
    }
}

enum SinkMessage {
    Snapshot(TelemetryStore),
    Flush(TelemetryStore, mpsc::SyncSender<Result<()>>),
}

/// Non-blocking background writer for `.autotune.stats` snapshots.
pub struct AsyncTelemetrySink {
    path: PathBuf,
    tx: Option<mpsc::SyncSender<SinkMessage>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl AsyncTelemetrySink {
    pub fn spawn(path: PathBuf) -> Self {
        let (tx, rx) = mpsc::sync_channel::<SinkMessage>(1);
        let worker_path = path.clone();
        let handle = thread::Builder::new()
            .name("palito-telemetry".into())
            .spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        SinkMessage::Snapshot(snapshot) => {
                            let _ = snapshot.save_atomic(&worker_path);
                        }
                        SinkMessage::Flush(snapshot, reply) => {
                            let res = snapshot.save_atomic(&worker_path);
                            let _ = reply.send(res);
                        }
                    }
                }
            })
            .ok();

        let tx = handle.as_ref().map(|_| tx);
        Self { path, tx, handle }
    }

    /// Submits a snapshot for asynchronous persistence without blocking inference.
    pub fn submit_snapshot(&self, store: &TelemetryStore) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(SinkMessage::Snapshot(store.clone()));
        }
    }

    /// Persists `store` synchronously, serialized with any in-flight background write.
    pub fn flush_sync(&self, store: &TelemetryStore) -> Result<()> {
        if let Some(tx) = &self.tx {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            if tx.send(SinkMessage::Flush(store.clone(), reply_tx)).is_ok()
                && let Ok(res) = reply_rx.recv()
            {
                return res;
            }
        }
        store.save_atomic(&self.path)
    }
}

impl Drop for AsyncTelemetrySink {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct BinaryCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinaryCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N]> {
        if self.remaining() < N {
            return Err(Error::Invalid("telemetry sidecar is truncated".into()));
        }
        let mut arr = [0u8; N];
        arr.copy_from_slice(&self.bytes[self.pos..self.pos + N]);
        self.pos += N;
        Ok(arr)
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_f64_vec(&mut self, len: usize) -> Result<Vec<f64>> {
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| Error::Invalid("telemetry sidecar is truncated".into()))?;
        if self.remaining() < byte_len {
            return Err(Error::Invalid("telemetry sidecar is truncated".into()));
        }
        let mut out = Vec::with_capacity(len);
        for chunk in self.bytes[self.pos..self.pos + byte_len].chunks_exact(8) {
            let val = f64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            if !val.is_finite() {
                return Err(Error::Invalid(
                    "telemetry sidecar contains non-finite energy value".into(),
                ));
            }
            out.push(val);
        }
        self.pos += byte_len;
        Ok(out)
    }

    fn read_u64_vec(&mut self, len: usize) -> Result<Vec<u64>> {
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| Error::Invalid("telemetry sidecar is truncated".into()))?;
        if self.remaining() < byte_len {
            return Err(Error::Invalid("telemetry sidecar is truncated".into()));
        }
        let mut out = Vec::with_capacity(len);
        for chunk in self.bytes[self.pos..self.pos + byte_len].chunks_exact(8) {
            out.push(u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")));
        }
        self.pos += byte_len;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::{VaultFingerprint, sidecar_paths_in_dir};
    use std::fs;

    fn temp_file(name: &str, contents: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("palito-tel-{}-{name}", std::process::id()));
        fs::write(&p, contents).unwrap();
        p
    }

    #[test]
    fn accumulates_domain_energy_moe_hits_and_roundtrips_atomically() {
        let vault = temp_file("vault_ok.gguf", &[42u8; 1024]);
        let stats_path = vault.with_extension("gguf.autotune.stats");
        let fp = VaultFingerprint::from_file(&vault).unwrap();
        let specs = [LayerTelemetrySpec {
            attn_norm_cols: 4,
            attn_out_cols: 4,
            ffn_norm_cols: 4,
            ffn_down_cols: 8,
            experts: 4,
        }];
        let mut store = TelemetryStore::new(fp, &specs, 4);
        // 2 tokens, 4 cols: token 0 = [1, 2, 0, -1], token 1 = [3, 0, 1, 2]
        store.record_domain_batch(
            0,
            InputDomain::AttnNorm,
            &[1.0, 2.0, 0.0, -1.0, 3.0, 0.0, 1.0, 2.0],
            4,
            2,
        );
        store.record_moe_hits(0, &[1, 3, 1]);
        assert!(!store.finish_tokens(2));
        assert!(store.finish_tokens(2));
        assert_eq!(store.total_tokens(), 4);
        assert_eq!(store.domain_energy(0, InputDomain::AttnNorm), &[10.0, 4.0, 1.0, 5.0]);
        assert_eq!(store.recent_domain_energy(0, InputDomain::AttnNorm), &[10.0, 4.0, 1.0, 5.0]);
        assert_eq!(store.expert_hits(0), &[0, 2, 0, 1]);
        assert_eq!(store.recent_expert_hits(0), &[0, 2, 0, 1]);

        store.save_atomic(&stats_path).unwrap();
        let loaded = TelemetryStore::load_verified(&stats_path, &fp).unwrap();
        assert_eq!(loaded.total_tokens(), 4);
        assert_eq!(loaded.domain_energy(0, InputDomain::AttnNorm), &[10.0, 4.0, 1.0, 5.0]);
        assert_eq!(loaded.expert_hits(0), &[0, 2, 0, 1]);

        store.reset_recent_window();
        assert_eq!(store.recent_expert_hits(0), &[0, 0, 0, 0]);
        assert_eq!(store.expert_hits(0), &[0, 2, 0, 1]);

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_file(&stats_path);
    }

    #[test]
    fn rejects_mismatched_vault_fingerprint() {
        let vault = temp_file("vault_fp.gguf", b"GGUF-original-weights");
        let stats_path = vault.with_extension("gguf.autotune.stats");
        let fp1 = VaultFingerprint::from_file(&vault).unwrap();
        let store = TelemetryStore::new(
            fp1,
            &[LayerTelemetrySpec {
                attn_norm_cols: 4,
                attn_out_cols: 4,
                ffn_norm_cols: 4,
                ffn_down_cols: 4,
                experts: 0,
            }],
            128,
        );
        store.save_atomic(&stats_path).unwrap();

        fs::write(&vault, b"GGUF-replaced-weights-different").unwrap();
        let fp2 = VaultFingerprint::from_file(&vault).unwrap();
        assert_ne!(fp1, fp2);
        let err = TelemetryStore::load_verified(&stats_path, &fp2).unwrap_err();
        assert!(err.to_string().contains("Vault fingerprint mismatch"), "{err}");

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_file(&stats_path);
    }

    #[test]
    fn redirects_sidecars_via_env_and_rejects_truncated_stats() {
        let vault = temp_file("readonly_model.gguf", b"GGUF-readonly");
        let custom_dir = std::env::temp_dir().join(format!("palito-ro-dir-{}", std::process::id()));
        fs::create_dir_all(&custom_dir).unwrap();
        let fp = VaultFingerprint::from_file(&vault).unwrap();
        let paths = sidecar_paths_in_dir(&vault, Some(&custom_dir)).unwrap();
        assert!(paths.stats.starts_with(&custom_dir));
        assert!(paths.overlay.starts_with(&custom_dir));

        fs::write(&paths.stats, b"PLTTEL01\x01").unwrap();
        let err = TelemetryStore::load_verified(&paths.stats, &fp).unwrap_err();
        assert!(err.to_string().contains("truncated"), "{err}");

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_dir_all(&custom_dir);
    }

    #[test]
    fn rejects_non_finite_energy_and_trailing_bytes() {
        let vault = temp_file("vault_corrupt.gguf", b"GGUF-corrupt-test");
        let stats_path = vault.with_extension("gguf.autotune.stats");
        let fp = VaultFingerprint::from_file(&vault).unwrap();
        let store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 2,
                attn_out_cols: 0,
                ffn_norm_cols: 0,
                ffn_down_cols: 0,
                experts: 0,
            }],
            16,
        );
        store.save_atomic(&stats_path).unwrap();

        // Append a trailing byte and verify rejection.
        let mut bytes = fs::read(&stats_path).unwrap();
        let valid_len = bytes.len();
        bytes.push(0xAA);
        fs::write(&stats_path, &bytes).unwrap();
        let err = TelemetryStore::load_verified(&stats_path, &fp).unwrap_err();
        assert!(err.to_string().contains("trailing"), "{err}");

        // Overwrite first f64 energy value with NaN and verify rejection.
        bytes.truncate(valid_len);
        let first_f64_offset = 8 + 4 + 8 + 8 + 8 + 4 + 4 + 20;
        bytes[first_f64_offset..first_f64_offset + 8].copy_from_slice(&f64::NAN.to_le_bytes());
        fs::write(&stats_path, &bytes).unwrap();
        let err = TelemetryStore::load_verified(&stats_path, &fp).unwrap_err();
        assert!(err.to_string().contains("non-finite"), "{err}");

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_file(&stats_path);
    }

    #[test]
    fn async_sink_submits_and_flushes_synchronously() {
        let vault = temp_file("vault_sink.gguf", b"GGUF-async-sink");
        let stats_path = vault.with_extension("gguf.autotune.stats");
        let fp = VaultFingerprint::from_file(&vault).unwrap();
        let mut store = TelemetryStore::new(
            fp,
            &[LayerTelemetrySpec {
                attn_norm_cols: 2,
                attn_out_cols: 0,
                ffn_norm_cols: 0,
                ffn_down_cols: 0,
                experts: 2,
            }],
            8,
        );
        let sink = AsyncTelemetrySink::spawn(stats_path.clone());
        store.record_domain_batch(0, InputDomain::AttnNorm, &[2.0, 3.0], 2, 1);
        store.finish_tokens(1);
        sink.submit_snapshot(&store);

        store.record_moe_hits(0, &[1]);
        store.finish_tokens(3);
        sink.flush_sync(&store).unwrap();

        let loaded = TelemetryStore::load_verified(&stats_path, &fp).unwrap();
        assert_eq!(loaded.total_tokens(), 4);
        assert_eq!(loaded.domain_energy(0, InputDomain::AttnNorm), &[4.0, 9.0]);
        assert_eq!(loaded.expert_hits(0), &[0, 1]);

        let _ = fs::remove_file(&vault);
        let _ = fs::remove_file(&stats_path);
    }

    #[test]
    fn sidecar_paths_default_and_missing_model_override() {
        let missing = std::env::temp_dir().join(format!(
            "palito-tel-missing-{}.gguf",
            std::process::id()
        ));
        let default_paths = sidecar_paths_in_dir(&missing, None).unwrap();
        assert!(
            default_paths
                .stats
                .to_string_lossy()
                .ends_with(".gguf.autotune.stats")
        );
        assert!(
            default_paths
                .overlay
                .to_string_lossy()
                .ends_with(".gguf.autotune.overlay")
        );

        let override_dir = std::env::temp_dir().join(format!(
            "palito-override-missing-{}",
            std::process::id()
        ));
        let redirected = sidecar_paths_in_dir(&missing, Some(&override_dir)).unwrap();
        assert!(redirected.stats.starts_with(&override_dir));
        assert!(redirected.overlay.starts_with(&override_dir));
        assert!(
            redirected
                .stats
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".autotune.stats")
        );
    }
}
