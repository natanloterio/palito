//! 5-Phase Living Model Auto-Tune Memory Lifecycle Benchmark & Chart Generator.
//!
//! Runs a deterministic 5-phase lifecycle on either a real GGUF model or a
//! `--synthetic` 2-layer F32 fixture:
//!   - Phase 1: Domain A Warmup (4 turns)
//!   - Phase 2: Progressive Idle Auto-Tune (`25%` -> turn -> `50%` cold -> 1-bit)
//!   - Phase 3: 1-Bit Steady State (3 turns)
//!   - Phase 4: Domain Shift & Auto-Heal (4 Domain B turns)
//!   - Phase 5: Full Vault Reset & Logit Verification
//!
//! Emits `<output-dir>/<prefix>.svg`, `<output-dir>/<prefix>.json`, and a
//! stdout ASCII timeline chart + aligned phase table.
//!
//! Run with:
//!     cargo run --release --example autotune-memory-trace -- --synthetic

use clap::{Parser, ValueEnum};
use palito::{
    Config, Error, Result,
    autotune::{AutoTuneConfig, AutoTuneLiveStats, TunePolicy},
    backend::Backend,
    cpu::{CpuBackend, CpuOptions},
    model_context_tokens,
};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_MODEL_CANDIDATES: &[&str] = &[
    "models/compat-qwen3/Qwen3-0.6B-f16.gguf",
    "models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf",
];

const DOMAIN_A_PROMPTS: &[&str] = &[
    "fn matmul_avx2(a: &[f32], b: &[f32]) -> Vec<f32> {",
    "impl Iterator for TokenStream { type Item = u32;",
    "pub struct ArenaAllocator { chunks: Vec<NonNull<u8>> }",
    "unsafe fn simd_dot_product(x: *const f32, y: *const f32, n: usize)",
];

const SOAK_DOMAIN_A_PROMPTS: &[&str] = &[
    "fn matmul_avx2(a: &[f32], b: &[f32], cols: usize) -> Vec<f32> {",
    "impl Iterator for TokenStream { type Item = Result<u32, Error>; fn next(&mut self)",
    "pub struct ArenaAllocator { chunks: Vec<std::ptr::NonNull<u8>>, offset: usize }",
    "unsafe fn simd_dot_product(x: *const f32, y: *const f32, n: usize) -> f32 {",
    "pub async fn handle_http_request(stream: tokio::net::TcpStream) -> io::Result<()> {",
    "pub fn parse_gguf_header(reader: &mut impl Read) -> Result<(u32, u64, u64)> {",
    "impl<T: Send + Sync> LockFreeRing<T> { pub fn push(&self, item: T) -> Result<(), T>",
    "pub fn quantize_row_q4_k(src: &[f32], dst: &mut [u8]) { assert_eq!(src.len(), 256);",
    "use rayon::prelude::*; pub fn parallel_rmsnorm(x: &mut [f32], weight: &[f32], eps: f32)",
    "#[derive(Debug, Clone, PartialEq)] pub enum SchedulerEvent { Admit(u64), Evict(u64) }",
    "pub fn binary_search_cdf(probs: &[f32], u: f32) -> usize { probs.partition_point(|&p| p < u)",
    "impl Drop for MappedFile { fn drop(&mut self) { unsafe { libc::munmap(self.ptr, self.len); } } }",
];

const DOMAIN_B_PROMPTS: &[&str] = &[
    "Era uma vez nas montanhas douradas de Minas Gerais onde o vento cantava suaves melodias...",
    "Sous le pont Mirabeau coule la Seine et nos amours faut-il qu'il m'en souvienne...",
    "La receta tradicional mediterránea combina aceite de oliva virgen extra, albahaca fresca y tomates maduros...",
    "When autumn leaves descend across quiet Kyoto temple gardens beneath crimson maples...",
];

const SYNTHETIC_DOMAIN_A_TOKENS: &[i32] = &[1, 2, 1, 2, 1, 2, 1, 2];
const SYNTHETIC_DOMAIN_B_TOKENS: &[i32] = &[3, 4, 3, 4, 3, 4, 3, 4];

const MIB: f64 = 1024.0 * 1024.0;

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum TraceBackendKind {
    Cpu,
    Cuda,
}

impl TraceBackendKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

trait TraceBackend: Backend {
    fn backend_kind(&self) -> TraceBackendKind;
    fn autotune_stats(&self) -> Option<AutoTuneLiveStats>;
    fn tune_now_split(&mut self, dense_pct: u8, moe_pct: u8) -> Result<usize>;
    fn reset_to_vault_in_place(&mut self) -> Result<usize>;
}

impl TraceBackend for CpuBackend {
    fn backend_kind(&self) -> TraceBackendKind {
        TraceBackendKind::Cpu
    }

    fn autotune_stats(&self) -> Option<AutoTuneLiveStats> {
        CpuBackend::autotune_stats(self)
    }

    fn tune_now_split(&mut self, dense_pct: u8, moe_pct: u8) -> Result<usize> {
        CpuBackend::tune_now_split(self, dense_pct, moe_pct)
    }

    fn reset_to_vault_in_place(&mut self) -> Result<usize> {
        CpuBackend::reset_to_vault_in_place(self)
    }
}

#[cfg(feature = "cuda")]
impl TraceBackend for palito::cuda::CudaBackend {
    fn backend_kind(&self) -> TraceBackendKind {
        TraceBackendKind::Cuda
    }

    fn autotune_stats(&self) -> Option<AutoTuneLiveStats> {
        palito::cuda::CudaBackend::autotune_stats(self)
    }

    fn tune_now_split(&mut self, dense_pct: u8, moe_pct: u8) -> Result<usize> {
        palito::cuda::CudaBackend::tune_now_split(self, dense_pct, moe_pct)
    }

    fn reset_to_vault_in_place(&mut self) -> Result<usize> {
        palito::cuda::CudaBackend::reset_to_vault_in_place(self)
    }
}

fn default_backend_label() -> String {
    "cpu".to_string()
}

fn effective_split_percentiles(
    step_pct: u8,
    dense_cap: Option<u8>,
    moe_cap: Option<u8>,
) -> (u8, u8) {
    let dense = match dense_cap {
        Some(0) => 0,
        Some(cap) => step_pct.min(cap),
        None => step_pct,
    };
    let moe = match moe_cap {
        Some(0) => 0,
        Some(cap) => step_pct.min(cap),
        None => step_pct,
    };
    (dense, moe)
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "autotune-memory-trace",
    about = "Trace live model weight RAM/VRAM and OS VmRSS across the 5-phase auto-tune lifecycle"
)]
struct Args {
    /// Execution backend (`cpu` or `cuda`; `cuda` requires compiling with `--features cuda`).
    #[arg(long, value_enum, default_value = "cpu")]
    backend: TraceBackendKind,

    /// Path to a GGUF model file (auto-detects local Qwen3-0.6B or falls back to --synthetic).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Generate and trace a deterministic 2-layer synthetic F32 GGUF fixture (~80 MiB).
    #[arg(long, default_value_t = false)]
    synthetic: bool,

    /// Directory where the SVG and JSON outputs are written.
    #[arg(long, default_value = "results")]
    output_dir: PathBuf,

    /// Filename prefix for `<output-dir>/<prefix>.svg` and `<output-dir>/<prefix>.json`.
    #[arg(long, default_value = "autotune_memory_timeline")]
    output_prefix: String,

    /// Number of greedy decode tokens generated per turn.
    #[arg(long, default_value_t = 16)]
    tokens: usize,

    /// Number of CPU worker threads.
    #[arg(long, default_value_t = 8)]
    threads: u32,

    /// Optional decoupled cap for dense projection 1-bit compression (0..=90; 0 skips dense).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=90))]
    dense_percentile: Option<u8>,

    /// Optional decoupled cap for MoE expert 1-bit compression (0..=90; 0 skips MoE).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=90))]
    moe_percentile: Option<u8>,

    /// Keep sidecar files beside the model instead of isolating them in a temporary directory.
    #[arg(long, default_value_t = false)]
    keep_sidecars: bool,

    /// Optional continuous soak duration in seconds (e.g. 300 for a 5-minute optimization search
    /// stepping through 15%..90% cold percentiles with live Auto-Heal equilibrium & cosine canary).
    #[arg(long)]
    soak_secs: Option<u64>,

    /// Optional existing JSON trace file to re-render into `<output-dir>/<output-prefix>.svg`.
    #[arg(long)]
    render_json: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSample {
    pub step: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<f64>,
    pub phase: u8,
    pub phase_name: String,
    pub label: String,
    pub weights_bytes: u64,
    pub weights_mib: f64,
    pub vm_rss_bytes: Option<u64>,
    pub vm_rss_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_vram_mib: Option<f64>,
    pub cold_dense_blocks: usize,
    pub total_dense_blocks: usize,
    pub cold_moe_experts: usize,
    pub total_moe_experts: usize,
    pub cold_pct: f64,
    pub total_tokens: u64,
    pub decode_tok_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logit_cosine: Option<f64>,
    pub note: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceReport {
    pub model: String,
    pub architecture: String,
    #[serde(default = "default_backend_label")]
    pub backend: String,
    pub synthetic: bool,
    pub tokens_per_turn: usize,
    pub threads: u32,
    pub initial_weights_mib: f64,
    pub min_weights_mib: f64,
    pub max_savings_pct: f64,
    pub reset_logit_max_abs_diff: f32,
    pub samples: Vec<TraceSample>,
}

/// RAII guard that removes temporary files/directories and restores `PALITO_AUTOTUNE_DIR`.
struct CleanupGuard {
    temp_files: Vec<PathBuf>,
    temp_dirs: Vec<PathBuf>,
    prev_autotune_dir: Option<Option<std::ffi::OsString>>,
}

impl CleanupGuard {
    fn new() -> Self {
        Self {
            temp_files: Vec::new(),
            temp_dirs: Vec::new(),
            prev_autotune_dir: None,
        }
    }

    fn isolate_sidecars(&mut self, dir: PathBuf) -> Result<()> {
        fs::create_dir_all(&dir)?;
        let prev = std::env::var_os("PALITO_AUTOTUNE_DIR");
        // SAFETY: Called once during single-threaded CLI setup before spawning backend workers.
        unsafe {
            std::env::set_var("PALITO_AUTOTUNE_DIR", &dir);
        }
        self.prev_autotune_dir = Some(prev);
        self.temp_dirs.push(dir);
        Ok(())
    }

    fn track_file(&mut self, path: PathBuf) {
        self.temp_files.push(path);
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.prev_autotune_dir.take() {
            // SAFETY: Restoring environment variable at end of run after backend is dropped.
            unsafe {
                match prev {
                    Some(v) => std::env::set_var("PALITO_AUTOTUNE_DIR", v),
                    None => std::env::remove_var("PALITO_AUTOTUNE_DIR"),
                }
            }
        }
        for file in &self.temp_files {
            let _ = fs::remove_file(file);
        }
        for dir in &self.temp_dirs {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// Parses `VmRSS:` from Linux `/proc/self/status` content into bytes.
pub fn parse_vm_rss_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        let Some(rest) = line.strip_prefix("VmRSS:") else {
            continue;
        };
        let mut parts = rest.split_whitespace();
        let value: u64 = parts.next()?.parse().ok()?;
        let unit = parts.next().unwrap_or("kB");
        let multiplier = match unit {
            "B" | "b" => 1u64,
            "kB" | "KB" | "KiB" => 1024u64,
            "mB" | "MB" | "MiB" => 1024u64 * 1024u64,
            "gB" | "GB" | "GiB" => 1024u64 * 1024u64 * 1024u64,
            _ => 1024u64,
        };
        return value.checked_mul(multiplier);
    }
    None
}

/// Reads the current process `VmRSS` in bytes on Linux, or `None` on other platforms.
pub fn read_vm_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = fs::read_to_string("/proc/self/status").ok()?;
        parse_vm_rss_bytes(&status)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Reads physical CUDA device used VRAM in bytes when running on `--backend cuda`.
fn read_cuda_vram_bytes(backend_kind: TraceBackendKind) -> Option<u64> {
    match backend_kind {
        TraceBackendKind::Cpu => None,
        TraceBackendKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                cudarc::driver::result::mem_get_info()
                    .ok()
                    .map(|(free, total)| total.saturating_sub(free) as u64)
            }
            #[cfg(not(feature = "cuda"))]
            {
                None
            }
        }
    }
}

/// Writes a 2-layer `width=1024, hidden=2048` F32 `llama` GGUF fixture (~80 MiB)
/// where Domain A tokens (`1, 2`) activate columns `0..512` (and FFN hidden `0..1024`)
/// and Domain B tokens (`3, 4`) activate columns `512..1024` (and FFN hidden `1024..2048`).
fn write_synthetic_fixture(path: &Path, context_length: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    const WIDTH: u64 = 1024;
    const HIDDEN: u64 = 2048;
    const LAYERS: usize = 2;
    const VOCAB: u64 = 8;

    let ints = [
        ("llama.embedding_length", WIDTH as u32),
        ("llama.attention.head_count", 8u32),
        ("llama.attention.head_count_kv", 8u32),
        ("llama.block_count", LAYERS as u32),
        ("llama.feed_forward_length", HIDDEN as u32),
        ("llama.context_length", context_length),
        ("llama.rope.dimension_count", 128u32),
        ("tokenizer.ggml.eos_token_id", 7u32),
    ];

    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![WIDTH, VOCAB]),
        ("output_norm.weight".into(), vec![WIDTH]),
        ("output.weight".into(), vec![WIDTH, VOCAB]),
    ];
    for l in 0..LAYERS {
        tensors.push((format!("blk.{l}.attn_norm.weight"), vec![WIDTH]));
        tensors.push((format!("blk.{l}.attn_q.weight"), vec![WIDTH, WIDTH]));
        tensors.push((format!("blk.{l}.attn_k.weight"), vec![WIDTH, WIDTH]));
        tensors.push((format!("blk.{l}.attn_v.weight"), vec![WIDTH, WIDTH]));
        tensors.push((format!("blk.{l}.attn_output.weight"), vec![WIDTH, WIDTH]));
        tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![WIDTH]));
        tensors.push((format!("blk.{l}.ffn_gate.weight"), vec![WIDTH, HIDDEN]));
        tensors.push((format!("blk.{l}.ffn_up.weight"), vec![WIDTH, HIDDEN]));
        tensors.push((format!("blk.{l}.ffn_down.weight"), vec![HIDDEN, WIDTH]));
    }

    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(4 + ints.len() as u64 + 2).to_le_bytes());

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    push_str(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "llama");

    push_str(&mut bytes, "tokenizer.ggml.model");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "gpt2");

    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&VOCAB.to_le_bytes());
    for tok in ["a", "b", "c", "d", "e", "f", "g", "<eos>"] {
        push_str(&mut bytes, tok);
    }

    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&VOCAB.to_le_bytes());
    for _ in 0..VOCAB {
        bytes.extend_from_slice(&1u32.to_le_bytes());
    }

    for (k, v) in ints {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [
        ("llama.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("llama.rope.freq_base", 10000.0f32),
    ] {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }

    let total_data_bytes: usize = tensors
        .iter()
        .map(|(_, dims)| dims.iter().map(|&d| d as usize).product::<usize>() * 4 + 32)
        .sum();
    let mut data = Vec::with_capacity(total_data_bytes);

    for (name, dims) in &tensors {
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        push_str(&mut bytes, name);
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());

        let elems: usize = dims.iter().map(|&d| d as usize).product();
        let cols = dims[0] as usize;
        for idx in 0..elems {
            let v: f32 = if dims.len() == 1 {
                1.0
            } else if name == "token_embd.weight" {
                let tok = idx / cols;
                let col = idx % cols;
                if (tok == 1 || tok == 2) && col < 512 {
                    2.0
                } else if (tok == 3 || tok == 4) && col >= 512 {
                    2.0
                } else {
                    0.001
                }
            } else if name == "output.weight" {
                let tok = idx / cols;
                let col = idx % cols;
                // Keep greedy decoding inside the active domain and away from EOS (7).
                match tok {
                    1 => if col < 512 { 0.02 } else { -0.02 },
                    3 => if col >= 512 { 0.02 } else { -0.02 },
                    7 => -1.0,
                    _ => 0.0,
                }
            } else if name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") {
                let row = idx / cols;
                let col = idx % cols;
                let same_half = (row < 1024 && col < 512) || (row >= 1024 && col >= 512);
                if same_half {
                    (((idx * 7 + 3) % 29) as f32 - 14.0) * 0.015 + 0.02
                } else {
                    0.0001
                }
            } else if name.ends_with(".ffn_down.weight") {
                let row = idx / cols;
                let col = idx % cols;
                let same_half = (row < 512 && col < 1024) || (row >= 512 && col >= 1024);
                if same_half {
                    (((idx * 11 + 5) % 29) as f32 - 14.0) * 0.005
                } else {
                    0.0001
                }
            } else if name.ends_with(".attn_output.weight") {
                // Keep residual perturbation small so domain half stays strongly separated across layers.
                (((idx * 5 + 1) % 17) as f32 - 8.0) * 0.0005
            } else {
                (((idx * 7 + 3) % 29) as f32 - 14.0) * 0.005
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
    }

    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&data);
    fs::write(path, &bytes)?;
    Ok(())
}

fn resolve_model(args: &Args) -> (Option<PathBuf>, bool) {
    if args.synthetic {
        return (None, true);
    }
    if let Some(path) = &args.model {
        return (Some(path.clone()), false);
    }
    for candidate in DEFAULT_MODEL_CANDIDATES {
        let p = Path::new(candidate);
        if p.exists() {
            return (Some(p.to_path_buf()), false);
        }
    }
    (None, true)
}

fn cold_percentage(stats: AutoTuneLiveStats) -> f64 {
    let total = stats.total_dense_blocks + stats.total_moe_experts;
    if total == 0 {
        return 0.0;
    }
    let cold = stats.cold_dense_blocks + stats.cold_moe_experts;
    100.0 * (cold as f64) / (total as f64)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom > 0.0 && denom.is_finite() {
        Some((dot / denom).clamp(-1.0, 1.0))
    } else {
        None
    }
}

fn eval_canary_cosine(
    backend: &mut dyn TraceBackend,
    config: &Config,
    canary_prompt: &[i32],
    baseline_logits: &[f32],
) -> Result<(Option<f64>, bool)> {
    backend.reset()?;
    let chunk = config.prefill_chunk.max(1) as usize;
    let mut pos: u32 = 0;
    for part in canary_prompt.chunks(chunk) {
        backend.evaluate(part, pos)?;
        pos += part.len() as u32;
    }
    let logits = backend.logits()?;
    let cos = cosine_similarity(baseline_logits, logits);
    let top1_base = baseline_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    let top1_cur = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    Ok((cos, top1_base.is_some() && top1_base == top1_cur))
}

#[allow(clippy::too_many_arguments)]
fn record_sample_ext(
    samples: &mut Vec<TraceSample>,
    backend: &dyn TraceBackend,
    elapsed_secs: Option<f64>,
    phase: u8,
    phase_name: &str,
    label: &str,
    decode_tok_s: Option<f64>,
    logit_cosine: Option<f64>,
    note: Option<String>,
) {
    let weights_bytes = backend
        .memory_usage()
        .map(|m| m.weights_allocated_bytes)
        .unwrap_or(0);
    let vm_rss_bytes = read_vm_rss_bytes();
    let cuda_vram_mib = read_cuda_vram_bytes(backend.backend_kind()).map(|b| b as f64 / MIB);
    let stats = backend.autotune_stats().unwrap_or_default();
    let step = samples.len();
    samples.push(TraceSample {
        step,
        elapsed_secs,
        phase,
        phase_name: phase_name.to_string(),
        label: label.to_string(),
        weights_bytes,
        weights_mib: weights_bytes as f64 / MIB,
        vm_rss_bytes,
        vm_rss_mib: vm_rss_bytes.map(|b| b as f64 / MIB),
        cuda_vram_mib,
        cold_dense_blocks: stats.cold_dense_blocks,
        total_dense_blocks: stats.total_dense_blocks,
        cold_moe_experts: stats.cold_moe_experts,
        total_moe_experts: stats.total_moe_experts,
        cold_pct: cold_percentage(stats),
        total_tokens: stats.total_tokens,
        decode_tok_s,
        logit_cosine,
        note,
    });
}

fn record_sample(
    samples: &mut Vec<TraceSample>,
    backend: &dyn TraceBackend,
    phase: u8,
    phase_name: &str,
    label: &str,
    decode_tok_s: Option<f64>,
    note: Option<String>,
) {
    record_sample_ext(
        samples,
        backend,
        None,
        phase,
        phase_name,
        label,
        decode_tok_s,
        None,
        note,
    );
}

fn run_turn(
    backend: &mut dyn TraceBackend,
    config: &Config,
    prompt_tokens: &[i32],
    decode_tokens: usize,
    capture_prefill_logits: bool,
) -> Result<(Option<f64>, Option<Vec<f32>>)> {
    backend.reset()?;
    let chunk = config.prefill_chunk.max(1) as usize;
    let mut pos: u32 = 0;
    for part in prompt_tokens.chunks(chunk) {
        backend.evaluate(part, pos)?;
        pos += part.len() as u32;
    }

    let saved_logits = if capture_prefill_logits {
        Some(backend.logits()?.to_vec())
    } else {
        None
    };

    let mut generated = 0usize;
    let t0 = Instant::now();
    for _ in 0..decode_tokens {
        let next = backend.sample_greedy()?;
        if pos >= config.context_tokens {
            break;
        }
        backend.evaluate(&[next], pos)?;
        pos += 1;
        generated += 1;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let tok_s = if generated > 0 && elapsed > 0.0 {
        Some(generated as f64 / elapsed)
    } else {
        None
    };

    backend.on_request_complete()?;
    Ok((tok_s, saved_logits))
}

fn tokenize_prompts(backend: &dyn TraceBackend, prompts: &[&str]) -> Result<Vec<Vec<i32>>> {
    let mut out = Vec::with_capacity(prompts.len());
    for &prompt in prompts {
        let tokens = backend.tokenize(prompt)?;
        if tokens.is_empty() {
            return Err(Error::Invalid(format!(
                "prompt tokenized to empty sequence: {prompt:?}"
            )));
        }
        out.push(tokens);
    }
    Ok(out)
}

fn verify_logit_diff(baseline: &[f32], verified: &[f32]) -> Result<f32> {
    if baseline.len() != verified.len() {
        return Err(Error::Backend(format!(
            "logit length mismatch after reset: {} vs {}",
            baseline.len(),
            verified.len()
        )));
    }
    let max_abs_diff = baseline
        .iter()
        .zip(verified.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_abs_diff >= 1e-5 {
        return Err(Error::Backend(format!(
            "post-reset logits diverged from Vault baseline: max_abs_diff={max_abs_diff:.3e} >= 1e-5"
        )));
    }
    Ok(max_abs_diff)
}

fn run_standard_phases(
    backend: &mut dyn TraceBackend,
    config: &Config,
    domain_a_prompts: &[Vec<i32>],
    domain_b_prompts: &[Vec<i32>],
    decode_tokens: usize,
    dense_cap: Option<u8>,
    moe_cap: Option<u8>,
) -> Result<(Vec<TraceSample>, f32)> {
    let mut samples = Vec::with_capacity(17);
    record_sample(&mut samples, backend, 0, "Init", "Initial Load", None, None);

    let mut turn1_logits: Option<Vec<f32>> = None;
    for (i, prompt) in domain_a_prompts.iter().enumerate() {
        let (tok_s, logits) = run_turn(backend, config, prompt, decode_tokens, i == 0)?;
        if i == 0 {
            turn1_logits = logits;
        }
        record_sample(
            &mut samples,
            backend,
            1,
            "Domain A Warmup",
            &format!("Warmup {}", i + 1),
            tok_s,
            None,
        );
    }

    let (d25, m25) = effective_split_percentiles(25, dense_cap, moe_cap);
    let demoted_25 = backend.tune_now_split(d25, m25)?;
    record_sample(
        &mut samples,
        backend,
        2,
        "Progressive Tune",
        "Tune 25% Cold -> 1-bit",
        None,
        Some(format!("demoted={demoted_25}")),
    );

    let (tok_s, _) = run_turn(backend, config, &domain_a_prompts[0], decode_tokens, false)?;
    record_sample(
        &mut samples,
        backend,
        2,
        "Progressive Tune",
        "Post-25% Turn",
        tok_s,
        None,
    );

    let (d50, m50) = effective_split_percentiles(50, dense_cap, moe_cap);
    let demoted_50 = backend.tune_now_split(d50, m50)?;
    record_sample(
        &mut samples,
        backend,
        2,
        "Progressive Tune",
        "Tune 50% Cold -> 1-bit",
        None,
        Some(format!("demoted={demoted_50}")),
    );

    for i in 0..3 {
        let prompt = &domain_a_prompts[(i + 1) % domain_a_prompts.len()];
        let (tok_s, _) = run_turn(backend, config, prompt, decode_tokens, false)?;
        record_sample(
            &mut samples,
            backend,
            3,
            "1-Bit Steady State",
            &format!("Steady {}", i + 1),
            tok_s,
            None,
        );
    }

    for (i, prompt) in domain_b_prompts.iter().enumerate() {
        let (tok_s, _) = run_turn(backend, config, prompt, decode_tokens, false)?;
        record_sample(
            &mut samples,
            backend,
            4,
            "Domain Shift & Heal",
            &format!("Shift {}", i + 1),
            tok_s,
            None,
        );
    }

    let restored = backend.reset_to_vault_in_place()?;
    record_sample(
        &mut samples,
        backend,
        5,
        "Vault Reset",
        "Vault Reset (100%)",
        None,
        Some(format!("restored={restored}")),
    );

    let (tok_s, verify_logits) =
        run_turn(backend, config, &domain_a_prompts[0], decode_tokens, true)?;
    let baseline = turn1_logits
        .as_ref()
        .ok_or_else(|| Error::Backend("missing Phase 1 Turn 1 reference logits".into()))?;
    let verified = verify_logits
        .as_ref()
        .ok_or_else(|| Error::Backend("missing Phase 5 verification logits".into()))?;
    let max_abs_diff = verify_logit_diff(baseline, verified)?;
    record_sample(
        &mut samples,
        backend,
        5,
        "Vault Reset",
        "Post-Reset Verify",
        tok_s,
        Some(format!("max_abs_diff={max_abs_diff:.2e}")),
    );

    Ok((samples, max_abs_diff))
}

fn run_soak_phases(
    backend: &mut dyn TraceBackend,
    config: &Config,
    domain_a_prompts: &[Vec<i32>],
    domain_b_prompts: &[Vec<i32>],
    decode_tokens: usize,
    total_secs: f64,
    dense_cap: Option<u8>,
    moe_cap: Option<u8>,
) -> Result<(Vec<TraceSample>, f32)> {
    const TIERS: &[u8] = &[15, 25, 35, 45, 55, 65, 75, 85, 90];
    let start = Instant::now();
    let sample_interval = (total_secs / 60.0).max(1.5);
    let mut samples = Vec::with_capacity(96);

    record_sample_ext(
        &mut samples,
        backend,
        Some(0.0),
        0,
        "Init",
        "t=0s Initial",
        None,
        Some(1.0),
        None,
    );

    // Phase 1 (0%..10% of total_secs): Domain A Warmup
    let warmup_end = total_secs * 0.10;
    let search_end = total_secs * 0.72;
    let steady_end = total_secs * 0.90;
    let shift_end = total_secs * 0.98;

    let (_, first_logits) = run_turn(backend, config, &domain_a_prompts[0], decode_tokens, true)?;
    let baseline_logits = first_logits
        .ok_or_else(|| Error::Backend("missing canary baseline logits".into()))?;
    let mut turn_idx = 1usize;
    let mut last_sample_t = 0.0f64;

    while start.elapsed().as_secs_f64() < warmup_end {
        let p = &domain_a_prompts[turn_idx % domain_a_prompts.len()];
        let (tok_s, _) = run_turn(backend, config, p, decode_tokens, false)?;
        turn_idx += 1;
        let t = start.elapsed().as_secs_f64();
        if t - last_sample_t >= sample_interval || t >= warmup_end {
            record_sample_ext(
                &mut samples,
                backend,
                Some(t),
                1,
                "Domain A Warmup",
                &format!("t={t:.0}s Warmup"),
                tok_s,
                Some(1.0),
                None,
            );
            last_sample_t = t;
        }
    }

    // Phase 2 (10%..72% of total_secs): Progressive 15% -> 90% Frontier Search with Auto-Heal
    let slice_secs = (search_end - warmup_end) / (TIERS.len() as f64);
    for (tier_idx, &pct) in TIERS.iter().enumerate() {
        let tier_deadline = warmup_end + slice_secs * ((tier_idx + 1) as f64);
        let (dense_pct, moe_pct) = effective_split_percentiles(pct, dense_cap, moe_cap);
        let demoted = backend.tune_now_split(dense_pct, moe_pct)?;
        let (cos, top1_eq) =
            eval_canary_cosine(backend, config, &domain_a_prompts[0], &baseline_logits)?;
        let t = start.elapsed().as_secs_f64();
        let note = format!(
            "demoted={demoted}, cos={:.4}, top1={}",
            cos.unwrap_or(0.0),
            if top1_eq { "ok" } else { "shift" }
        );
        record_sample_ext(
            &mut samples,
            backend,
            Some(t),
            2,
            "Progressive Search",
            &format!("t={t:.0}s Tune {pct}%"),
            None,
            cos,
            Some(note.clone()),
        );
        last_sample_t = t;
        if let Some(last) = samples.last() {
            eprintln!(
                "[{t:5.1}s] Tune {pct:2}% -> weights={:.1} MiB, rss={:.1} MiB, cold={:.1}%, {note}",
                last.weights_mib,
                last.vm_rss_mib.unwrap_or(0.0),
                last.cold_pct
            );
        }

        while start.elapsed().as_secs_f64() < tier_deadline {
            let p = &domain_a_prompts[turn_idx % domain_a_prompts.len()];
            let prev_cold = backend.autotune_stats().unwrap_or_default();
            let (tok_s, _) = run_turn(backend, config, p, decode_tokens, false)?;
            let cur_cold = backend.autotune_stats().unwrap_or_default();
            turn_idx += 1;
            let t = start.elapsed().as_secs_f64();
            let healed_any = (cur_cold.cold_dense_blocks + cur_cold.cold_moe_experts)
                < (prev_cold.cold_dense_blocks + prev_cold.cold_moe_experts);
            if healed_any || t - last_sample_t >= sample_interval {
                let note_turn = healed_any.then(|| {
                    let h = (prev_cold.cold_dense_blocks + prev_cold.cold_moe_experts)
                        .saturating_sub(cur_cold.cold_dense_blocks + cur_cold.cold_moe_experts);
                    format!("auto_healed={h}")
                });
                record_sample_ext(
                    &mut samples,
                    backend,
                    Some(t),
                    2,
                    "Progressive Search",
                    &format!("t={t:.0}s @{pct}%"),
                    tok_s,
                    None,
                    note_turn,
                );
                last_sample_t = t;
            }
        }
    }

    // Phase 3 (72%..90% of total_secs): Natural Equilibrium Soak (no forced tune_now)
    while start.elapsed().as_secs_f64() < steady_end {
        let p = &domain_a_prompts[turn_idx % domain_a_prompts.len()];
        let (tok_s, _) = run_turn(backend, config, p, decode_tokens, false)?;
        turn_idx += 1;
        let t = start.elapsed().as_secs_f64();
        if t - last_sample_t >= sample_interval || t >= steady_end {
            let (cos, top1_eq) = if t >= steady_end {
                eval_canary_cosine(backend, config, &domain_a_prompts[0], &baseline_logits)?
            } else {
                (None, false)
            };
            let note = cos.map(|c| {
                format!(
                    "eq_cos={c:.4}, top1={}",
                    if top1_eq { "ok" } else { "shift" }
                )
            });
            record_sample_ext(
                &mut samples,
                backend,
                Some(t),
                3,
                "Equilibrium Soak",
                &format!("t={t:.0}s Equil"),
                tok_s,
                cos,
                note,
            );
            last_sample_t = t;
        }
    }
    if let Some(last) = samples.last() {
        eprintln!(
            "[{:5.1}s] Equilibrium -> weights={:.1} MiB, rss={:.1} MiB, cold={:.1}%",
            last.elapsed_secs.unwrap_or(0.0),
            last.weights_mib,
            last.vm_rss_mib.unwrap_or(0.0),
            last.cold_pct
        );
    }

    // Phase 4 (90%..98% of total_secs): Multilingual Domain Shift & Auto-Heal
    let mut b_idx = 0usize;
    while start.elapsed().as_secs_f64() < shift_end {
        let p = &domain_b_prompts[b_idx % domain_b_prompts.len()];
        let (tok_s, _) = run_turn(backend, config, p, decode_tokens, false)?;
        b_idx += 1;
        let t = start.elapsed().as_secs_f64();
        if t - last_sample_t >= sample_interval * 0.5 || t >= shift_end {
            record_sample_ext(
                &mut samples,
                backend,
                Some(t),
                4,
                "Domain Shift & Heal",
                &format!("t={t:.0}s Shift {b_idx}"),
                tok_s,
                None,
                None,
            );
            last_sample_t = t;
        }
    }

    // Pad remaining seconds (if < total_secs) with final steady/shift turn so soak hits target window
    while start.elapsed().as_secs_f64() < total_secs {
        let p = &domain_b_prompts[b_idx % domain_b_prompts.len()];
        let _ = run_turn(backend, config, p, decode_tokens.min(4).max(1), false)?;
        b_idx += 1;
    }

    // Phase 5 (100%): Full Vault Reset & Exact Logit Verification
    let restored = backend.reset_to_vault_in_place()?;
    let t_rst = start.elapsed().as_secs_f64();
    record_sample_ext(
        &mut samples,
        backend,
        Some(t_rst),
        5,
        "Vault Reset",
        "Vault Reset (100%)",
        None,
        Some(1.0),
        Some(format!("restored={restored}")),
    );
    let (tok_s, verify_logits) =
        run_turn(backend, config, &domain_a_prompts[0], decode_tokens, true)?;
    let verified = verify_logits
        .as_ref()
        .ok_or_else(|| Error::Backend("missing Phase 5 verification logits".into()))?;
    let max_abs_diff = verify_logit_diff(&baseline_logits, verified)?;
    let t_end = start.elapsed().as_secs_f64();
    record_sample_ext(
        &mut samples,
        backend,
        Some(t_end),
        5,
        "Vault Reset",
        &format!("t={t_end:.0}s Verify"),
        tok_s,
        Some(1.0),
        Some(format!("max_abs_diff={max_abs_diff:.2e}")),
    );

    Ok((samples, max_abs_diff))
}

fn run_trace(args: &Args) -> Result<TraceReport> {
    static NEXT_RUN_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let mut guard = CleanupGuard::new();
    let pid = std::process::id();
    let run_id = NEXT_RUN_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let (resolved_path, is_synthetic) = resolve_model(args);
    let model_path = if let Some(p) = resolved_path {
        p
    } else {
        let synth_path =
            std::env::temp_dir().join(format!("autotune-synthetic-{pid}-{run_id}.gguf"));
        let synth_ctx = ((args.tokens as u32).saturating_add(128)).max(256);
        write_synthetic_fixture(&synth_path, synth_ctx)?;
        guard.track_file(synth_path.clone());
        synth_path
    };

    if !args.keep_sidecars {
        let sidecar_dir =
            std::env::temp_dir().join(format!("autotune-trace-sidecars-{pid}-{run_id}"));
        guard.isolate_sidecars(sidecar_dir)?;
    }

    let trained_ctx = model_context_tokens(&model_path).unwrap_or(512);
    let needed_ctx = (args.tokens as u32).saturating_add(128);
    let context_tokens = needed_ctx.min(trained_ctx).max(16);
    let batch_tokens = context_tokens.min(256).max(16);
    let config = Config {
        context_tokens,
        batch_tokens,
        prefill_chunk: batch_tokens,
        threads: args.threads.max(1),
    };
    config.validate()?;

    let policy = TunePolicy {
        bottom_percentile: 25,
        dense_bottom_percentile: args.dense_percentile,
        moe_bottom_percentile: args.moe_percentile,
        min_tokens: 16,
        heal_spike_ratio: 2.0,
        heal_window_tokens: 8,
        ..TunePolicy::default()
    };
    policy.validate()?;

    let autotune_cfg = AutoTuneConfig {
        policy,
        auto_tune_on_idle: false,
    };

    let mut backend: Box<dyn TraceBackend> = match args.backend {
        TraceBackendKind::Cpu => {
            let options = CpuOptions {
                auto_tune: Some(autotune_cfg),
                ..CpuOptions::default()
            };
            Box::new(CpuBackend::open_with_options(&model_path, &config, options)?)
        }
        TraceBackendKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let options = palito::cuda::CudaOptions {
                    auto_tune: Some(autotune_cfg),
                    ..palito::cuda::CudaOptions::default()
                };
                Box::new(palito::cuda::CudaBackend::open(&model_path, &config, options)?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(Error::Invalid(
                    "CUDA backend requires compiling with --features cuda".into(),
                ));
            }
        }
    };
    let architecture = backend.info().architecture.clone();
    let model_display = if is_synthetic {
        "synthetic-llama-2L-1024x2048-F32".to_string()
    } else {
        model_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| model_path.display().to_string())
    };

    let domain_a_prompts: Vec<Vec<i32>> = if is_synthetic {
        vec![SYNTHETIC_DOMAIN_A_TOKENS.to_vec(); 4]
    } else if args.soak_secs.is_some() {
        tokenize_prompts(backend.as_ref(), SOAK_DOMAIN_A_PROMPTS)?
    } else {
        tokenize_prompts(backend.as_ref(), DOMAIN_A_PROMPTS)?
    };
    let domain_b_prompts: Vec<Vec<i32>> = if is_synthetic {
        vec![SYNTHETIC_DOMAIN_B_TOKENS.to_vec(); 4]
    } else {
        tokenize_prompts(backend.as_ref(), DOMAIN_B_PROMPTS)?
    };

    let (samples, max_abs_diff) = if let Some(total_secs) = args.soak_secs.filter(|&s| s > 0) {
        run_soak_phases(
            backend.as_mut(),
            &config,
            &domain_a_prompts,
            &domain_b_prompts,
            args.tokens,
            total_secs as f64,
            args.dense_percentile,
            args.moe_percentile,
        )?
    } else {
        run_standard_phases(
            backend.as_mut(),
            &config,
            &domain_a_prompts,
            &domain_b_prompts,
            args.tokens,
            args.dense_percentile,
            args.moe_percentile,
        )?
    };

    let initial_weights_mib = samples.first().map(|s| s.weights_mib).unwrap_or(0.0);
    let min_weights_mib = samples
        .iter()
        .map(|s| s.weights_mib)
        .fold(f64::INFINITY, f64::min);
    let min_weights_mib = if min_weights_mib.is_finite() {
        min_weights_mib
    } else {
        0.0
    };
    let max_savings_pct = if initial_weights_mib > 0.0 {
        100.0 * (initial_weights_mib - min_weights_mib) / initial_weights_mib
    } else {
        0.0
    };

    drop(backend);
    drop(guard);

    let report = TraceReport {
        model: model_display,
        architecture,
        backend: args.backend.as_str().to_string(),
        synthetic: is_synthetic,
        tokens_per_turn: args.tokens,
        threads: config.threads,
        initial_weights_mib,
        min_weights_mib,
        max_savings_pct,
        reset_logit_max_abs_diff: max_abs_diff,
        samples,
    };

    fs::create_dir_all(&args.output_dir)?;
    let svg_path = args.output_dir.join(format!("{}.svg", args.output_prefix));
    let json_path = args.output_dir.join(format!("{}.json", args.output_prefix));

    let title = format!(
        "Living Model Auto-Tune Memory Lifecycle — {} ({}, {})",
        report.model, report.architecture, report.backend
    );
    let svg = render_memory_timeline_svg(&report.samples, &title);
    fs::write(&svg_path, svg)?;
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;

    Ok(report)
}

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn safe_span(ymin: f64, ymax: f64) -> (f64, f64) {
    if !ymin.is_finite() || !ymax.is_finite() {
        return (0.0, 1.0);
    }
    if (ymax - ymin).abs() < 1e-9 {
        let pad = (ymax.abs() * 0.1).max(1.0);
        ((ymin - pad).max(0.0), ymax + pad)
    } else {
        (ymin, ymax)
    }
}

fn phase_fill(phase: u8) -> &'static str {
    match phase {
        1 => "rgba(100,116,139,0.08)",
        2 => "rgba(232,118,43,0.10)",
        3 => "rgba(16,185,129,0.09)",
        4 => "rgba(37,99,235,0.09)",
        5 => "rgba(139,92,246,0.09)",
        _ => "rgba(100,116,139,0.04)",
    }
}

/// Renders a self-contained GitHub light/dark SVG chart with:
/// - Main panel: Model Weight RAM (MiB) in `#E8762B` orange + Process VmRSS (MiB) in `#2563EB` blue
///   with shaded vertical phase bands and milestone value callouts.
/// - Bottom sub-panel: Cold 1-Bit % bars + Decode tok/s overlay.
pub fn render_memory_timeline_svg(samples: &[TraceSample], title: &str) -> String {
    const WIDTH: f64 = 960.0;
    const HEIGHT: f64 = 560.0;
    const PAD_L: f64 = 78.0;
    const PAD_R: f64 = 74.0;
    const PLOT_W: f64 = WIDTH - PAD_L - PAD_R;

    const MAIN_TOP: f64 = 84.0;
    const MAIN_H: f64 = 250.0;
    const MAIN_BOT: f64 = MAIN_TOP + MAIN_H;

    const SUB_TOP: f64 = 386.0;
    const SUB_H: f64 = 110.0;
    const SUB_BOT: f64 = SUB_TOP + SUB_H;

    const ORANGE: &str = "#E8762B";
    const BLUE: &str = "#2563EB";
    const TEAL: &str = "#0D9488";
    const PURPLE: &str = "#7C3AED";

    let style = r#"<style>
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#1F2328}
.muted{fill:#59636E}.grid{stroke:#D1D9E0}.axis{stroke:#8C959F}
@media (prefers-color-scheme:dark){text{fill:#F0F6FC}.muted{fill:#9198A1}.grid{stroke:#3D444D}.axis{stroke:#6E7681}}
</style>"#;

    let mut svg = String::with_capacity(8192);
    let _ = write!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">{style}"#
    );
    let _ = write!(
        svg,
        r#"<text x="20" y="28" font-size="16" font-weight="700">{}</text>"#,
        escape_xml(title)
    );

    if samples.is_empty() {
        let _ = write!(
            svg,
            r#"<text x="{}" y="{}" text-anchor="middle" font-size="14" class="muted">No trace samples recorded</text></svg>"#,
            WIDTH / 2.0,
            HEIGHT / 2.0
        );
        return svg;
    }

    let n = samples.len();
    let x_for = |idx: usize| -> f64 {
        if n <= 1 {
            PAD_L + PLOT_W * 0.5
        } else {
            PAD_L + PLOT_W * (idx as f64) / ((n - 1) as f64)
        }
    };

    let has_rss = samples.iter().any(|s| s.vm_rss_mib.is_some());
    let has_tok_s = samples.iter().any(|s| s.decode_tok_s.is_some());

    // Legend row
    let mut lx = PAD_L;
    let ly = 50.0;
    let _ = write!(
        svg,
        r#"<line x1="{lx}" y1="{ly}" x2="{}" y2="{ly}" stroke="{ORANGE}" stroke-width="2.6"/><circle cx="{}" cy="{ly}" r="3.5" fill="{ORANGE}"/><text x="{}" y="{}" font-size="12" font-weight="600">Model Weight RAM (MiB)</text>"#,
        lx + 20.0,
        lx + 10.0,
        lx + 26.0,
        ly + 4.0
    );
    lx += 190.0;
    if has_rss {
        let _ = write!(
            svg,
            r#"<line x1="{lx}" y1="{ly}" x2="{}" y2="{ly}" stroke="{BLUE}" stroke-width="2" stroke-dasharray="6,4"/><circle cx="{}" cy="{ly}" r="3" fill="{BLUE}"/><text x="{}" y="{}" font-size="12">Process VmRSS (MiB)</text>"#,
            lx + 20.0,
            lx + 10.0,
            lx + 26.0,
            ly + 4.0
        );
        lx += 172.0;
    }
    let _ = write!(
        svg,
        r#"<rect x="{lx}" y="{}" width="12" height="10" rx="2" fill="{TEAL}" fill-opacity="0.45"/><text x="{}" y="{}" font-size="12">Cold 1-Bit (%)</text>"#,
        ly - 5.0,
        lx + 18.0,
        ly + 4.0
    );
    lx += 126.0;
    if has_tok_s {
        let _ = write!(
            svg,
            r#"<line x1="{lx}" y1="{ly}" x2="{}" y2="{ly}" stroke="{PURPLE}" stroke-width="2"/><circle cx="{}" cy="{ly}" r="3" fill="{PURPLE}"/><text x="{}" y="{}" font-size="12">Decode tok/s</text>"#,
            lx + 18.0,
            lx + 9.0,
            lx + 24.0,
            ly + 4.0
        );
    }

    // Shaded vertical phase regions (Phases 1..=5)
    let half_step = if n > 1 {
        PLOT_W / ((n - 1) as f64) * 0.5
    } else {
        PLOT_W * 0.5
    };
    let mut start = 0usize;
    while start < n {
        let phase = samples[start].phase;
        let mut end = start;
        while end + 1 < n && samples[end + 1].phase == phase {
            end += 1;
        }
        if phase >= 1 {
            let x0 = (x_for(start) - half_step).max(PAD_L);
            let x1 = (x_for(end) + half_step).min(PAD_L + PLOT_W);
            let w = (x1 - x0).max(1.0);
            let fill = phase_fill(phase);
            let _ = write!(
                svg,
                r#"<rect x="{x0:.1}" y="{MAIN_TOP:.1}" width="{w:.1}" height="{MAIN_H:.1}" fill="{fill}"/>"#
            );
            let _ = write!(
                svg,
                r#"<rect x="{x0:.1}" y="{SUB_TOP:.1}" width="{w:.1}" height="{SUB_H:.1}" fill="{fill}"/>"#
            );
            let label = format!("P{phase}: {}", samples[start].phase_name);
            let _ = write!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="10.5" font-weight="600" class="muted">{}</text>"#,
                (x0 + x1) * 0.5,
                MAIN_TOP - 8.0,
                escape_xml(&label)
            );
        }
        start = end + 1;
    }

    // Main panel Y range (covering both weights_mib and vm_rss_mib when present)
    let mut raw_min = f64::INFINITY;
    let mut raw_max = f64::NEG_INFINITY;
    for s in samples {
        raw_min = raw_min.min(s.weights_mib);
        raw_max = raw_max.max(s.weights_mib);
        if let Some(rss) = s.vm_rss_mib {
            raw_min = raw_min.min(rss);
            raw_max = raw_max.max(rss);
        }
    }
    let (y_min_base, y_max_base) = safe_span(raw_min, raw_max);
    let margin = (y_max_base - y_min_base) * 0.12;
    let y_min = (y_min_base - margin).max(0.0);
    let y_max = y_max_base + margin;
    let (y_min, y_max) = safe_span(y_min, y_max);

    let y_main = |val: f64| -> f64 {
        MAIN_BOT - MAIN_H * ((val - y_min) / (y_max - y_min))
    };

    // Main panel horizontal grid lines & Y-axis ticks
    const TICKS: usize = 5;
    for i in 0..=TICKS {
        let frac = (i as f64) / (TICKS as f64);
        let val = y_min + (y_max - y_min) * frac;
        let y = y_main(val);
        let _ = write!(
            svg,
            r#"<line x1="{PAD_L:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" class="grid" stroke-width="1"/>"#,
            PAD_L + PLOT_W
        );
        let _ = write!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="11" class="muted">{val:.1}</text>"#,
            PAD_L - 8.0,
            y + 4.0
        );
    }
    let _ = write!(
        svg,
        r#"<text x="18" y="{:.1}" transform="rotate(-90 18 {:.1})" text-anchor="middle" font-size="11.5" font-weight="600" class="muted">Memory (MiB)</text>"#,
        MAIN_TOP + MAIN_H * 0.5,
        MAIN_TOP + MAIN_H * 0.5
    );

    // Subtle area under Weight RAM line
    let mut area_d = String::new();
    let mut weight_d = String::new();
    for (i, s) in samples.iter().enumerate() {
        let x = x_for(i);
        let y = y_main(s.weights_mib);
        if i == 0 {
            let _ = write!(weight_d, "M{x:.1},{y:.1}");
            let _ = write!(area_d, "M{x:.1},{MAIN_BOT:.1} L{x:.1},{y:.1}");
        } else {
            let _ = write!(weight_d, " L{x:.1},{y:.1}");
            let _ = write!(area_d, " L{x:.1},{y:.1}");
        }
    }
    let _ = write!(area_d, " L{:.1},{MAIN_BOT:.1} Z", x_for(n - 1));
    let _ = write!(
        svg,
        r#"<path d="{area_d}" fill="{ORANGE}" fill-opacity="0.12"/>"#
    );

    // Process VmRSS line (dashed blue)
    if has_rss {
        let mut rss_d = String::new();
        let mut started = false;
        for (i, s) in samples.iter().enumerate() {
            if let Some(rss) = s.vm_rss_mib {
                let x = x_for(i);
                let y = y_main(rss);
                if !started {
                    let _ = write!(rss_d, "M{x:.1},{y:.1}");
                    started = true;
                } else {
                    let _ = write!(rss_d, " L{x:.1},{y:.1}");
                }
            }
        }
        let _ = write!(
            svg,
            r#"<path d="{rss_d}" fill="none" stroke="{BLUE}" stroke-width="2" stroke-dasharray="6,4"/>"#
        );
        for (i, s) in samples.iter().enumerate() {
            if let Some(rss) = s.vm_rss_mib {
                let x = x_for(i);
                let y = y_main(rss);
                let _ = write!(
                    svg,
                    r#"<circle cx="{x:.1}" cy="{y:.1}" r="3.2" fill="{BLUE}"/>"#
                );
            }
        }
    }

    // Weight RAM line & circles
    let _ = write!(
        svg,
        r#"<path d="{weight_d}" fill="none" stroke="{ORANGE}" stroke-width="2.6"/>"#
    );
    let dot_r = if n > 28 { 2.4 } else { 4.0 };
    for (i, s) in samples.iter().enumerate() {
        let x = x_for(i);
        let y = y_main(s.weights_mib);
        let _ = write!(
            svg,
            r##"<circle cx="{x:.1}" cy="{y:.1}" r="{dot_r:.1}" fill="{ORANGE}" stroke="#FFFFFF" stroke-width="1.0"/>"##
        );
    }

    // Milestone callouts: Initial, 25% Tune, 50% Tune, Global Min, Equilibrium, Auto-Heal peak, Vault Reset
    let mut callout_indices: Vec<(usize, String)> = Vec::new();
    callout_indices.push((0, format!("Init {:.1} MiB", samples[0].weights_mib)));
    if let Some((idx, s)) = samples
        .iter()
        .enumerate()
        .find(|(_, s)| s.label.contains("25%"))
    {
        callout_indices.push((idx, format!("25% {:.1}", s.weights_mib)));
    }
    if let Some((idx, s)) = samples
        .iter()
        .enumerate()
        .find(|(_, s)| s.label.contains("50%"))
    {
        callout_indices.push((idx, format!("50% {:.1}", s.weights_mib)));
    }
    if let Some((min_idx, min_s)) = samples.iter().enumerate().min_by(|a, b| {
        a.1.weights_mib
            .partial_cmp(&b.1.weights_mib)
            .unwrap_or(std::cmp::Ordering::Equal)
    }) && !callout_indices.iter().any(|(i, _)| *i == min_idx)
    {
        callout_indices.push((
            min_idx,
            format!("Min {:.1} ({:.0}%)", min_s.weights_mib, min_s.cold_pct),
        ));
    }
    if let Some((eq_idx, eq_s)) = samples
        .iter()
        .enumerate()
        .rfind(|(_, s)| s.phase == 3)
        && n > 20
    {
        callout_indices.push((
            eq_idx,
            format!("Equil {:.1} ({:.0}%)", eq_s.weights_mib, eq_s.cold_pct),
        ));
    }
    if let Some((idx, s)) = samples
        .iter()
        .enumerate()
        .filter(|(_, s)| s.phase == 4)
        .max_by(|a, b| {
            a.1.weights_mib
                .partial_cmp(&b.1.weights_mib)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    {
        callout_indices.push((idx, format!("Heal {:.1}", s.weights_mib)));
    }
    if let Some((idx, s)) = samples.iter().enumerate().find(|(_, s)| s.phase == 5) {
        callout_indices.push((idx, format!("Reset {:.1}", s.weights_mib)));
    }
    callout_indices.sort_by_key(|(idx, _)| *idx);
    callout_indices.dedup_by_key(|(idx, _)| *idx);

    for (k, (idx, text)) in callout_indices.iter().enumerate() {
        let x = x_for(*idx);
        let y = y_main(samples[*idx].weights_mib);
        let place_below = y < MAIN_TOP + 28.0 || k % 2 == 1;
        let ty = if place_below {
            (y + 18.0).min(MAIN_BOT - 6.0)
        } else {
            (y - 10.0).max(MAIN_TOP + 12.0)
        };
        let anchor = if *idx == 0 {
            "start"
        } else if *idx + 1 == n {
            "end"
        } else {
            "middle"
        };
        let _ = write!(
            svg,
            r#"<text x="{x:.1}" y="{ty:.1}" text-anchor="{anchor}" font-size="10.5" font-weight="700" fill="{ORANGE}" style="fill:{ORANGE}">{}</text>"#,
            escape_xml(text)
        );
    }

    // Main panel border axes
    let _ = write!(
        svg,
        r#"<line x1="{PAD_L:.1}" y1="{MAIN_TOP:.1}" x2="{PAD_L:.1}" y2="{MAIN_BOT:.1}" class="axis" stroke-width="1"/>"#
    );
    let _ = write!(
        svg,
        r#"<line x1="{PAD_L:.1}" y1="{MAIN_BOT:.1}" x2="{:.1}" y2="{MAIN_BOT:.1}" class="axis" stroke-width="1"/>"#,
        PAD_L + PLOT_W
    );

    // Bottom sub-panel: Cold 1-Bit % bars (left axis 0..100%) + Decode tok/s (right axis)
    let _ = write!(
        svg,
        r#"<text x="{PAD_L:.1}" y="{:.1}" font-size="11.5" font-weight="600" class="muted">Cold 1-Bit Fraction (%) &amp; Decode Throughput (tok/s)</text>"#,
        SUB_TOP - 10.0
    );
    for pct in [0.0f64, 50.0, 100.0] {
        let y = SUB_BOT - SUB_H * (pct / 100.0);
        let _ = write!(
            svg,
            r#"<line x1="{PAD_L:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" class="grid" stroke-width="1"/>"#,
            PAD_L + PLOT_W
        );
        let _ = write!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10.5" class="muted">{pct:.0}%</text>"#,
            PAD_L - 8.0,
            y + 3.5
        );
    }

    let bar_w = if n > 1 {
        (PLOT_W / (n as f64) * 0.65).clamp(2.5, 28.0)
    } else {
        24.0
    };
    for (i, s) in samples.iter().enumerate() {
        let x = x_for(i) - bar_w * 0.5;
        let pct = s.cold_pct.clamp(0.0, 100.0);
        let h = SUB_H * (pct / 100.0);
        let y = SUB_BOT - h;
        let _ = write!(
            svg,
            r#"<rect x="{x:.1}" y="{y:.1}" width="{bar_w:.1}" height="{h:.1}" rx="2" fill="{TEAL}" fill-opacity="0.48"/>"#
        );
    }

    if has_tok_s {
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for s in samples {
            if let Some(v) = s.decode_tok_s {
                t_min = t_min.min(v);
                t_max = t_max.max(v);
            }
        }
        let (_, t_hi) = safe_span(0.0, t_max.max(t_min));
        let t_hi = t_hi * 1.15;
        let y_tok = |v: f64| -> f64 { SUB_BOT - SUB_H * (v / t_hi).clamp(0.0, 1.0) };

        for frac in [0.0f64, 0.5, 1.0] {
            let val = t_hi * frac;
            let y = SUB_BOT - SUB_H * frac;
            let _ = write!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" text-anchor="start" font-size="10.5" fill="{PURPLE}" style="fill:{PURPLE}">{val:.0}</text>"#,
                PAD_L + PLOT_W + 8.0,
                y + 3.5
            );
        }
        let _ = write!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" transform="rotate(90 {:.1} {:.1})" text-anchor="middle" font-size="10.5" fill="{PURPLE}" style="fill:{PURPLE}">tok/s</text>"#,
            WIDTH - 14.0,
            SUB_TOP + SUB_H * 0.5,
            WIDTH - 14.0,
            SUB_TOP + SUB_H * 0.5
        );

        let mut tok_d = String::new();
        let mut started = false;
        for (i, s) in samples.iter().enumerate() {
            if let Some(v) = s.decode_tok_s {
                let x = x_for(i);
                let y = y_tok(v);
                if !started {
                    let _ = write!(tok_d, "M{x:.1},{y:.1}");
                    started = true;
                } else {
                    let _ = write!(tok_d, " L{x:.1},{y:.1}");
                }
            }
        }
        let _ = write!(
            svg,
            r#"<path d="{tok_d}" fill="none" stroke="{PURPLE}" stroke-width="2"/>"#
        );
        for (i, s) in samples.iter().enumerate() {
            if let Some(v) = s.decode_tok_s {
                let x = x_for(i);
                let y = y_tok(v);
                let _ = write!(
                    svg,
                    r#"<circle cx="{x:.1}" cy="{y:.1}" r="3.2" fill="{PURPLE}"/>"#
                );
            }
        }
    }

    // Sub-panel axes & X step labels
    let _ = write!(
        svg,
        r#"<line x1="{PAD_L:.1}" y1="{SUB_TOP:.1}" x2="{PAD_L:.1}" y2="{SUB_BOT:.1}" class="axis" stroke-width="1"/>"#
    );
    let _ = write!(
        svg,
        r#"<line x1="{PAD_L:.1}" y1="{SUB_BOT:.1}" x2="{:.1}" y2="{SUB_BOT:.1}" class="axis" stroke-width="1"/>"#,
        PAD_L + PLOT_W
    );
    let label_stride = (n / 18).max(1);
    for (i, s) in samples.iter().enumerate() {
        if i % label_stride != 0 && i + 1 != n {
            continue;
        }
        let x = x_for(i);
        let short = if s.label.chars().count() > 15 {
            format!("{}..", s.label.chars().take(14).collect::<String>())
        } else {
            s.label.clone()
        };
        let _ = write!(
            svg,
            r#"<text x="{x:.1}" y="{:.1}" transform="rotate(-28 {x:.1} {:.1})" text-anchor="end" font-size="9.5" class="muted">{}</text>"#,
            SUB_BOT + 14.0,
            SUB_BOT + 14.0,
            escape_xml(&short)
        );
    }

    svg.push_str("</svg>\n");
    svg
}

fn render_ascii_summary(report: &TraceReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n=== Auto-Tune Memory Lifecycle: {} ({}, {}) ===",
        report.model, report.architecture, report.backend
    );
    let _ = writeln!(
        out,
        "Initial Weights: {:.2} MiB | Min Weights: {:.2} MiB | Max Savings: {:.1}% | Reset max_abs_diff: {:.2e}\n",
        report.initial_weights_mib,
        report.min_weights_mib,
        report.max_savings_pct,
        report.reset_logit_max_abs_diff
    );

    // Compact ASCII chart of Weight RAM (MiB) (downsampled to <= 24 columns on long soaks)
    if !report.samples.is_empty() {
        const ROWS: usize = 10;
        let stride = report.samples.len().div_ceil(22).max(1);
        let plotted: Vec<&TraceSample> = report
            .samples
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                (i % stride == 0 || i + 1 == report.samples.len()).then_some(s)
            })
            .collect();
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for s in &report.samples {
            ymin = ymin.min(s.weights_mib);
            ymax = ymax.max(s.weights_mib);
        }
        let (ymin, ymax) = safe_span(ymin, ymax);

        let _ = writeln!(out, "Weight RAM (MiB) Timeline (# = Weight MiB):");
        for r in (0..ROWS).rev() {
            let threshold = ymin + (ymax - ymin) * (r as f64) / ((ROWS - 1) as f64);
            let _ = write!(out, "{threshold:7.1} |");
            for s in &plotted {
                let norm = ((s.weights_mib - ymin) / (ymax - ymin) * ((ROWS - 1) as f64)).round()
                    as usize;
                if norm == r {
                    out.push_str("  # ");
                } else if norm > r {
                    out.push_str("  : ");
                } else {
                    out.push_str("    ");
                }
            }
            out.push('\n');
        }
        let _ = write!(out, "        +");
        for _ in &plotted {
            out.push_str("----");
        }
        out.push('\n');
        let _ = write!(out, "         ");
        for s in &plotted {
            let _ = write!(out, "{:3} ", s.step);
        }
        out.push_str("\n\n");
    }

    // Aligned step table
    let has_vram = report.samples.iter().any(|s| s.cuda_vram_mib.is_some());
    if has_vram {
        let _ = writeln!(
            out,
            "{:>4} | {:<19} | {:<23} | {:>11} | {:>11} | {:>10} | {:>9} | {:>9} | {}",
            "Step",
            "Phase",
            "Label",
            "Weights MiB",
            "VmRSS MiB",
            "VRAM MiB",
            "Cold 1-Bit",
            "tok/s",
            "Note"
        );
        let _ = writeln!(out, "{}", "-".repeat(127));
    } else {
        let _ = writeln!(
            out,
            "{:>4} | {:<19} | {:<23} | {:>11} | {:>11} | {:>9} | {:>9} | {}",
            "Step", "Phase", "Label", "Weights MiB", "VmRSS MiB", "Cold 1-Bit", "tok/s", "Note"
        );
        let _ = writeln!(out, "{}", "-".repeat(114));
    }
    for s in &report.samples {
        let rss = s
            .vm_rss_mib
            .map(|v| format!("{v:11.2}"))
            .unwrap_or_else(|| format!("{:>11}", "n/a"));
        let tok_s = s
            .decode_tok_s
            .map(|v| format!("{v:9.1}"))
            .unwrap_or_else(|| format!("{:>9}", "-"));
        let note = s.note.as_deref().unwrap_or("");
        if has_vram {
            let vram = s
                .cuda_vram_mib
                .map(|v| format!("{v:10.1}"))
                .unwrap_or_else(|| format!("{:>10}", "n/a"));
            let _ = writeln!(
                out,
                "{:>4} | {:<19} | {:<23} | {:>11.2} | {} | {} | {:>8.1}% | {} | {}",
                s.step, s.phase_name, s.label, s.weights_mib, rss, vram, s.cold_pct, tok_s, note
            );
        } else {
            let _ = writeln!(
                out,
                "{:>4} | {:<19} | {:<23} | {:>11.2} | {} | {:>8.1}% | {} | {}",
                s.step, s.phase_name, s.label, s.weights_mib, rss, s.cold_pct, tok_s, note
            );
        }
    }

    out
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(json_in) = &args.render_json {
        let report: TraceReport = serde_json::from_slice(&fs::read(json_in)?)?;
        fs::create_dir_all(&args.output_dir)?;
        let svg_path = args.output_dir.join(format!("{}.svg", args.output_prefix));
        let title = format!(
            "Living Model Auto-Tune Memory Lifecycle — {} ({})",
            report.model, report.architecture
        );
        let svg = render_memory_timeline_svg(&report.samples, &title);
        fs::write(&svg_path, svg)?;
        println!("Wrote:\n  {}", svg_path.display());
        return Ok(());
    }
    let report = run_trace(&args)?;
    print!("{}", render_ascii_summary(&report));
    println!(
        "\nWrote:\n  {}\n  {}",
        args.output_dir
            .join(format!("{}.svg", args.output_prefix))
            .display(),
        args.output_dir
            .join(format!("{}.json", args.output_prefix))
            .display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TRACE_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn sample(step: usize, phase: u8, label: &str, weights: f64, rss: Option<f64>, cold_pct: f64, tok_s: Option<f64>) -> TraceSample {
        TraceSample {
            step,
            elapsed_secs: None,
            phase,
            phase_name: format!("Phase {phase}"),
            label: label.to_string(),
            weights_bytes: (weights * MIB) as u64,
            weights_mib: weights,
            vm_rss_bytes: rss.map(|v| (v * MIB) as u64),
            vm_rss_mib: rss,
            cuda_vram_mib: None,
            cold_dense_blocks: (cold_pct as usize) / 10,
            total_dense_blocks: 10,
            cold_moe_experts: 0,
            total_moe_experts: 0,
            cold_pct,
            total_tokens: (step as u64) * 16,
            decode_tok_s: tok_s,
            logit_cosine: None,
            note: None,
        }
    }

    #[test]
    fn parse_vm_rss_bytes_extracts_kib_and_handles_missing() {
        let status = "Name:\tpalito\nVmSize:\t  500000 kB\nVmRSS:\t  123456 kB\nThreads:\t8\n";
        assert_eq!(parse_vm_rss_bytes(status), Some(123_456 * 1024));
        assert_eq!(parse_vm_rss_bytes("Name:\tpalito\nThreads:\t1\n"), None);
        assert_eq!(parse_vm_rss_bytes("VmRSS:\tnot-a-number kB\n"), None);
    }

    #[test]
    fn render_svg_escapes_xml_and_renders_dual_series() {
        let samples = vec![
            sample(0, 0, "Initial <Load> & \"Base\"", 100.0, Some(150.0), 0.0, None),
            sample(1, 1, "Domínio A → 1-bit — teste", 100.0, Some(152.0), 0.0, Some(42.5)),
            sample(2, 2, "Tune 25% Cold -> 1-bit", 78.0, Some(130.0), 25.0, None),
            sample(3, 2, "Tune 50% Cold -> 1-bit", 56.0, Some(108.0), 50.0, None),
            sample(4, 4, "Shift & Heal", 72.0, Some(124.0), 30.0, Some(39.0)),
            sample(5, 5, "Vault Reset (100%)", 100.0, Some(151.0), 0.0, Some(41.0)),
        ];
        let svg = render_memory_timeline_svg(&samples, "Model <A&B> \"Test\"");
        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("Model &lt;A&amp;B&gt; &quot;Test&quot;"));
        assert!(svg.contains("Domínio A → 1-.."));
        assert!(!svg.contains("<Load>"));
        assert!(svg.contains("#E8762B"));
        assert!(svg.contains("#2563EB"));
        assert!(svg.contains("Process VmRSS (MiB)"));
        assert!(svg.contains("Cold 1-Bit (%)"));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn render_svg_handles_flat_series_without_nan() {
        let samples = vec![
            sample(0, 0, "Initial Load", 64.0, Some(64.0), 0.0, Some(50.0)),
            sample(1, 1, "Warmup 1", 64.0, Some(64.0), 0.0, Some(50.0)),
            sample(2, 5, "Vault Reset", 64.0, Some(64.0), 0.0, Some(50.0)),
        ];
        let svg = render_memory_timeline_svg(&samples, "Flat Series");
        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(!svg.contains("NaN"));
        assert!(!svg.contains("inf"));
    }

    #[test]
    fn render_svg_handles_missing_vm_rss_and_empty_samples() {
        let samples = vec![
            sample(0, 0, "Init", 80.0, None, 0.0, None),
            sample(1, 2, "Tune 50%", 45.0, None, 50.0, None),
        ];
        let svg = render_memory_timeline_svg(&samples, "No RSS");
        assert!(svg.contains("#E8762B"));
        assert!(!svg.contains("Process VmRSS (MiB)"));
        assert!(!svg.contains("NaN"));

        let empty_svg = render_memory_timeline_svg(&[], "Empty");
        assert!(empty_svg.starts_with("<svg "));
        assert!(empty_svg.trim_end().ends_with("</svg>"));
    }

    #[test]
    fn synthetic_five_phase_trace_runs_end_to_end() {
        let _lock = TRACE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let out_dir = std::env::temp_dir().join(format!(
            "autotune-trace-unit-{}",
            std::process::id()
        ));
        let args = Args {
            backend: TraceBackendKind::Cpu,
            model: None,
            synthetic: true,
            output_dir: out_dir.clone(),
            output_prefix: "unit_trace".to_string(),
            tokens: 4,
            threads: 2,
            dense_percentile: None,
            moe_percentile: None,
            keep_sidecars: false,
            soak_secs: None,
            render_json: None,
        };
        let report = run_trace(&args).expect("synthetic 5-phase trace should succeed");
        assert!(report.synthetic);
        assert_eq!(report.backend, "cpu");
        assert_eq!(report.samples.len(), 17);
        assert!(report.reset_logit_max_abs_diff < 1e-5);

        let w_init = report.samples[0].weights_mib;
        let w_25 = report
            .samples
            .iter()
            .find(|s| s.label == "Tune 25% Cold -> 1-bit")
            .expect("missing 25% tune sample")
            .weights_mib;
        let w_50 = report
            .samples
            .iter()
            .find(|s| s.label == "Tune 50% Cold -> 1-bit")
            .expect("missing 50% tune sample")
            .weights_mib;
        let w_heal = report
            .samples
            .iter()
            .filter(|s| s.phase_name == "Domain Shift & Heal")
            .map(|s| s.weights_mib)
            .fold(f64::NEG_INFINITY, f64::max);
        let w_reset = report
            .samples
            .iter()
            .find(|s| s.label == "Vault Reset (100%)")
            .expect("missing Vault Reset sample")
            .weights_mib;

        assert!(
            w_25 < w_init,
            "expected 25% tune weight RAM ({w_25:.2} MiB) < initial ({w_init:.2} MiB)"
        );
        assert!(
            w_50 < w_25,
            "expected 50% tune weight RAM ({w_50:.2} MiB) < 25% tune ({w_25:.2} MiB)"
        );
        assert!(
            w_heal > w_50,
            "expected auto-heal peak weight RAM ({w_heal:.2} MiB) > 50% tune ({w_50:.2} MiB)"
        );
        assert!(
            (w_reset - w_init).abs() < 1e-3,
            "expected Vault Reset weight RAM ({w_reset:.2} MiB) == initial ({w_init:.2} MiB)"
        );

        assert!(out_dir.join("unit_trace.svg").exists());
        assert!(out_dir.join("unit_trace.json").exists());
        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn effective_split_percentiles_respects_decoupled_caps() {
        assert_eq!(effective_split_percentiles(25, None, None), (25, 25));
        assert_eq!(effective_split_percentiles(50, Some(0), Some(75)), (0, 50));
        assert_eq!(effective_split_percentiles(90, Some(0), Some(75)), (0, 75));
        assert_eq!(effective_split_percentiles(50, Some(20), None), (20, 50));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn synthetic_five_phase_trace_runs_end_to_end_cuda() {
        if !palito::cuda::is_available(0) {
            return;
        }
        let _lock = TRACE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let out_dir = std::env::temp_dir().join(format!(
            "autotune-trace-unit-cuda-{}",
            std::process::id()
        ));
        let args = Args {
            backend: TraceBackendKind::Cuda,
            model: None,
            synthetic: true,
            output_dir: out_dir.clone(),
            output_prefix: "unit_trace_cuda".to_string(),
            tokens: 4,
            threads: 2,
            dense_percentile: None,
            moe_percentile: None,
            keep_sidecars: false,
            soak_secs: None,
            render_json: None,
        };
        let report = run_trace(&args).expect("synthetic CUDA 5-phase trace should succeed");
        assert!(report.synthetic);
        assert_eq!(report.backend, "cuda");
        assert_eq!(report.samples.len(), 17);
        assert!(report.reset_logit_max_abs_diff < 1e-5);

        let w_init = report.samples[0].weights_mib;
        let w_25 = report
            .samples
            .iter()
            .find(|s| s.label == "Tune 25% Cold -> 1-bit")
            .expect("missing 25% tune sample")
            .weights_mib;
        let w_50 = report
            .samples
            .iter()
            .find(|s| s.label == "Tune 50% Cold -> 1-bit")
            .expect("missing 50% tune sample")
            .weights_mib;
        let w_reset = report
            .samples
            .iter()
            .find(|s| s.label == "Vault Reset (100%)")
            .expect("missing Vault Reset sample")
            .weights_mib;

        assert!(w_25 < w_init, "CUDA 25% ({w_25:.2}) should be < init ({w_init:.2})");
        assert!(w_50 < w_25, "CUDA 50% ({w_50:.2}) should be < 25% ({w_25:.2})");
        assert!(
            (w_reset - w_init).abs() < 1e-3,
            "CUDA reset ({w_reset:.2}) should equal init ({w_init:.2})"
        );
        assert!(
            report.samples[0].cuda_vram_mib.is_some_and(|v| v > 0.0),
            "CUDA trace should record real device VRAM in cuda_vram_mib"
        );
        let _ = fs::remove_dir_all(&out_dir);
    }
}
