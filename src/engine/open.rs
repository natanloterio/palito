//! Opening a backend with `palito chat`'s defaults and CUDA profile fallbacks.

use super::{Device, EngineOptions};
use crate::{
    Config, Error, Result,
    backend::Backend,
    cpu::{CpuBackend, CpuOptions},
    slots::SlotBackend,
};
#[cfg(feature = "cuda")]
use crate::slots::{PROMPT_TURN_TOKENS, slot_context};
use std::path::Path;

pub(super) const CPU_BATCH_TOKENS: u32 = 512;
pub(super) const CPU_PREFILL_CHUNK: u32 = 512;
#[allow(dead_code)]
const PORTABLE_BATCH_TOKENS: u32 = 128;
#[allow(dead_code)]
const PORTABLE_PREFILL_CHUNK: u32 = 64;

pub(super) struct Opened<B: Backend + ?Sized = dyn Backend> {
    pub backend: Box<B>,
    pub config: Config,
    pub profile: &'static str,
    /// Fallbacks and context shrinking worth telling the user about.
    pub notices: Vec<String>,
}

pub(super) fn open(path: &Path, options: &EngineOptions) -> Result<Opened> {
    if options.threads == 0 {
        return Err(Error::Invalid("threads must be positive".into()));
    }
    if options.auto_tune.is_some() {
        let supported_device = match options.device {
            Device::Cpu => true,
            Device::Cuda => cfg!(feature = "cuda"),
            Device::Vulkan | Device::Metal => false,
        };
        if !supported_device
            || crate::plt1::is_plt1_file(path)
            || crate::plt1::is_plt2_file(path)
        {
            return Err(Error::Invalid(
                "--auto-tune currently supports GGUF models on --backend cpu or --backend cuda"
                    .into(),
            ));
        }
    }
    if options.device != Device::Cuda {
        let backend = match options.device {
            Device::Cpu => "cpu",
            Device::Vulkan => "vulkan",
            Device::Metal => "metal",
            Device::Cuda => unreachable!(),
        };
        crate::plt1::reject_plt2_for_backend(path, backend)?;
    }
    let trained = crate::model_context_tokens(path)?;
    match options.device {
        Device::Cpu => open_cpu(path, options, trained),
        Device::Cuda => open_cuda(path, options, trained),
        Device::Vulkan => open_vulkan(path, options, trained),
        Device::Metal => open_metal(path, options, trained),
    }
}

/// Opens a backend holding `slots` sequences. Only CUDA supports it.
pub(super) fn open_slots(
    path: &Path,
    options: &EngineOptions,
    slots: u32,
) -> Result<Opened<dyn SlotBackend>> {
    if options.auto_tune.is_some() {
        return Err(Error::Invalid(
            "--auto-tune currently requires --parallel 1".into(),
        ));
    }
    if options.device != Device::Cuda {
        return Err(Error::Invalid("--parallel above 1 requires the CUDA backend".into()));
    }
    if options.threads == 0 {
        return Err(Error::Invalid("threads must be positive".into()));
    }
    open_cuda_slots(path, options, crate::model_context_tokens(path)?, slots)
}

#[cfg(not(feature = "cuda"))]
fn open_cuda_slots(
    _: &Path,
    _: &EngineOptions,
    _: u32,
    _: u32,
) -> Result<Opened<dyn SlotBackend>> {
    Err(Error::Invalid("--parallel above 1 requires the CUDA backend".into()))
}

#[cfg(feature = "cuda")]
fn open_cuda_slots(
    path: &Path,
    options: &EngineOptions,
    trained: u32,
    slots: u32,
) -> Result<Opened<dyn SlotBackend>> {
    const CONTEXT_MAX: u32 = 65535;
    if slots == 0 || slots > crate::slots::MAX_SLOTS {
        return Err(Error::Invalid(format!(
            "--parallel must be between 1 and {}",
            crate::slots::MAX_SLOTS
        )));
    }
    let (context, fit) = match options.context_tokens {
        Some(total) => (slot_context(total, slots)?, false),
        None => (trained.min(CONTEXT_MAX), true),
    };
    open_cuda_profiles(path, options, context, fit, slots, crate::cuda::open_slot_backend)
}

fn open_cpu(path: &Path, options: &EngineOptions, trained: u32) -> Result<Opened> {
    let non_causal = crate::gguf::Gguf::read_scalar_metadata(path)
        .ok()
        .is_some_and(|m| {
        matches!(
            m.get("qwen35.attention.causal"),
            Some(crate::gguf::Value::Bool(false))
        ) || matches!(
            m.get("general.architecture"),
            Some(crate::gguf::Value::Text(arch))
                if matches!(arch.as_str(), "gemma-embedding2" | "bert" | "nomic-bert")
        )
    });
    let context = options.context_tokens.unwrap_or(trained);
    let default_batch = if non_causal { 4096 } else { CPU_BATCH_TOKENS };
    let default_chunk = if non_causal { 4096 } else { CPU_PREFILL_CHUNK };
    let batch = options.batch_tokens.unwrap_or(default_batch.min(context));
    let config = Config {
        context_tokens: context,
        batch_tokens: batch,
        prefill_chunk: options.prefill_chunk.unwrap_or(default_chunk.min(batch)),
        threads: options.threads,
    };
    let backend: Box<dyn Backend> = if crate::cpu::has_fast_path(path)? {
        Box::new(CpuBackend::open_with_options(
            path,
            &config,
            CpuOptions {
                int8_kernels: true,
                auto_tune: options.auto_tune.clone(),
                ..CpuOptions::default()
            },
        )?)
    } else {
        if options.auto_tune.is_some() {
            return Err(Error::Invalid(
                "--auto-tune is not supported for this model architecture".into(),
            ));
        }
        Box::new(crate::reference::ReferenceBackend::open(path, &config)?)
    };
    Ok(Opened {
        backend,
        config,
        profile: "cpu",
        notices: Vec::new(),
    })
}

#[cfg(not(feature = "cuda"))]
fn open_cuda(_: &Path, _: &EngineOptions, _: u32) -> Result<Opened> {
    Err(Error::Invalid(
        "this build has no CUDA support; use the CPU device".into(),
    ))
}

#[cfg(feature = "cuda")]
fn open_cuda(path: &Path, options: &EngineOptions, trained: u32) -> Result<Opened> {
    const CONTEXT_MAX: u32 = 65535;
    let (context, fit) = match options.context_tokens {
        Some(context) => (context, false),
        None => (trained.min(CONTEXT_MAX), true),
    };
    open_cuda_profiles(path, options, context, fit, 1, crate::cuda::open_backend)
}

/// Tries each CUDA profile until `open_backend` succeeds.
#[cfg(feature = "cuda")]
fn open_cuda_profiles<B: Backend + ?Sized>(
    path: &Path,
    options: &EngineOptions,
    context: u32,
    fit: bool,
    slots: u32,
    open_backend: impl Fn(&Path, &Config, crate::cuda::CudaOptions) -> Result<Box<B>>,
) -> Result<Opened<B>> {
    use crate::cuda::{CudaMatmul, CudaOptions};
    let is_direct_f32_arch = matches!(
        crate::gguf::Gguf::read_scalar_metadata(path)
            .ok()
            .and_then(|mut m| m.remove("general.architecture")),
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "hypersphere_resolvent" | "deepseek41")
    );
    let attempts = if options.cuda_matmul.is_none() && crate::plt1::is_plt2_file(path) {
        vec![(CudaMatmul::Int8Fast, true)]
    } else if options.cuda_matmul.is_none() && is_direct_f32_arch {
        vec![(CudaMatmul::F32, false)]
    } else if options.cuda_matmul.is_none() && crate::plt1::is_plt1_file(path) {
        vec![
            (CudaMatmul::Int8Fast, true),
            (CudaMatmul::F32Tiled, true),
            (CudaMatmul::F32, false),
        ]
    } else {
        cuda_attempts(options)
    };
    let mut notices = Vec::new();
    let mut first_error = None;
    for (index, &(matmul, graph)) in attempts.iter().enumerate() {
        let config = cuda_config(options, context, matmul, slots);
        let cuda = CudaOptions {
            device: options.gpu_device,
            memory_limit_bytes: options.gpu_memory_limit_bytes.unwrap_or(u64::MAX),
            kernel_cache_dir: options
                .kernel_cache_dir
                .clone()
                .or_else(default_kernel_cache),
            matmul,
            kv_cache: options.kv_cache,
            sparse_kv_tokens: options.sparse_kv_tokens,
            decode_graph: graph && options.auto_tune.is_none(),
            fit_context: fit,
            prefix_cache: options.prefix_cache,
            slots,
            draft: options.draft,
            paged_kv: options.paged_kv,
            kv_pool_fraction: options.kv_pool_fraction,
            gpu_layers: options.gpu_layers.or_else(|| {
                std::env::var("PALITO_GPU_LAYERS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
            }),
            auto_tune: options.auto_tune.clone(),
            ram_limit_bytes: options
                .ram_limit_bytes
                .or_else(crate::offload::default_expert_ram_limit),
            ..CudaOptions::default()
        };
        let error = match open_backend(path, &config, cuda) {
            Ok(backend) => {
                let opened = backend.info().context_tokens;
                if opened < context {
                    notices.push(format!(
                        "context {opened} tokens: {context} do not fit in device memory"
                    ));
                }
                let config = Config {
                    context_tokens: opened,
                    batch_tokens: config.batch_tokens.min(opened),
                    prefill_chunk: config.prefill_chunk.min(opened),
                    ..config
                };
                return Ok(Opened {
                    backend,
                    config,
                    profile: profile_name(matmul),
                    notices,
                });
            }
            // Files and memory budgets fail the same way for every profile.
            Err(error @ Error::Io(_)) => return Err(error),
            Err(error) => error,
        };
        if let Some(&(next, _)) = attempts.get(index + 1) {
            if next != matmul {
                let using = if next == CudaMatmul::F32 {
                    "the f32 profile".to_owned()
                } else {
                    profile_name(next).to_owned()
                };
                notices.push(format!(
                    "{} unavailable: {error}; using {using}",
                    profile_name(matmul)
                ));
            } else if options.cuda_matmul.is_some() {
                notices.push(format!(
                    "decode graph unavailable: {error}; continuing without it"
                ));
            }
        }
        first_error.get_or_insert(error);
    }
    Err(first_error.expect("at least one CUDA profile was tried"))
}

/// (profile, decode graph) pairs in the order tried. Without an explicit
/// profile: int8-fast, f32-tiled, then f32 (which every quantization supports;
/// Q5_K needs it without the decode graph). An implicit decode graph is
/// dropped before the profile is.
#[cfg(feature = "cuda")]
fn cuda_attempts(options: &EngineOptions) -> Vec<(crate::cuda::CudaMatmul, bool)> {
    use crate::cuda::CudaMatmul;
    let graphs = |matmul: CudaMatmul| -> Vec<bool> {
        if options.auto_tune.is_some() {
            return vec![false];
        }
        match options.decode_graph {
            Some(graph) => vec![graph],
            None if fast_decode(matmul) => vec![true, false],
            None => vec![false],
        }
    };
    let profiles = match options.cuda_matmul {
        Some(matmul) => vec![(matmul, graphs(matmul))],
        // int8-fast falls straight to f32-tiled: without its graph it is not
        // faster than f32-tiled with one.
        None => vec![
            (CudaMatmul::Int8Fast, graphs(CudaMatmul::Int8Fast)[..1].to_vec()),
            (CudaMatmul::F32Tiled, graphs(CudaMatmul::F32Tiled)),
            (CudaMatmul::F32, graphs(CudaMatmul::F32)),
        ],
    };
    profiles
        .into_iter()
        .flat_map(|(matmul, graphs)| graphs.into_iter().map(move |graph| (matmul, graph)))
        .collect()
}

/// Profiles with f32-tiled decode: decode graph and large prefill chunks pay off.
#[cfg(feature = "cuda")]
fn fast_decode(matmul: crate::cuda::CudaMatmul) -> bool {
    use crate::cuda::CudaMatmul;
    matches!(
        matmul,
        CudaMatmul::F32Tiled | CudaMatmul::Int8Prefill | CudaMatmul::Int8Fast
    )
}

/// Prefill batch/chunk: 4096 tokens with the tiled kernels (one chunk covers a
/// 4k prompt), else 128/64.
#[cfg(feature = "cuda")]
fn cuda_config(
    options: &EngineOptions,
    context: u32,
    matmul: crate::cuda::CudaMatmul,
    slots: u32,
) -> Config {
    const FAST_PREFILL_TOKENS: u32 = 4096;
    let fast = fast_decode(matmul);
    let batch = options.batch_tokens.unwrap_or(if fast {
        FAST_PREFILL_TOKENS.min(context)
    } else {
        PORTABLE_BATCH_TOKENS.min(context)
    });
    let chunk = options.prefill_chunk.unwrap_or(if fast {
        FAST_PREFILL_TOKENS.min(batch)
    } else {
        PORTABLE_PREFILL_CHUNK.min(batch)
    });
    // Slots evaluate prompts in turns, so a larger batch would only cost memory.
    let limit = if slots > 1 { PROMPT_TURN_TOKENS } else { u32::MAX };
    Config {
        context_tokens: context,
        batch_tokens: batch.min(limit),
        prefill_chunk: chunk.min(limit),
        threads: options.threads,
    }
}

#[cfg(feature = "cuda")]
fn profile_name(matmul: crate::cuda::CudaMatmul) -> &'static str {
    use crate::cuda::CudaMatmul;
    use clap::ValueEnum;
    match matmul {
        CudaMatmul::F32 => "f32",
        CudaMatmul::F32Tiled => "f32-tiled",
        CudaMatmul::Int8Prefill => "int8-prefill",
        CudaMatmul::Int8Fast => "int8-fast",
        // Research profiles: named once per open, so leaking is bounded.
        other => other
            .to_possible_value()
            .map_or("cuda", |value| Box::leak(value.get_name().to_owned().into_boxed_str())),
    }
}

/// Default NVRTC kernel cache directory: `$PALITO_CUDA_KERNEL_CACHE`, else
/// `$XDG_CACHE_HOME/palito/kernels`, else `$HOME/.cache/palito/kernels`.
/// Shared by every CLI path (`run`, `chat`, `serve`, `generate`) so kernels
/// compile once per machine instead of once per process.
#[cfg(feature = "cuda")]
pub fn default_kernel_cache() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    let from_env = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty());
    if let Some(dir) = from_env("PALITO_CUDA_KERNEL_CACHE") {
        return Some(PathBuf::from(dir));
    }
    let base = from_env("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| from_env("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
    Some(base.join("palito").join("kernels"))
}

#[cfg(not(feature = "vulkan"))]
fn open_vulkan(_: &Path, _: &EngineOptions, _: u32) -> Result<Opened> {
    Err(Error::Invalid(
        "built without the vulkan feature (rebuild with --features vulkan)".into(),
    ))
}

#[cfg(feature = "vulkan")]
fn open_vulkan(path: &Path, options: &EngineOptions, trained: u32) -> Result<Opened> {
    const CONTEXT_MAX: u32 = 65535;
    let context = options.context_tokens.unwrap_or(trained.min(CONTEXT_MAX));
    let batch = options.batch_tokens.unwrap_or(PORTABLE_BATCH_TOKENS).min(context);
    let chunk = options.prefill_chunk.unwrap_or(PORTABLE_PREFILL_CHUNK).min(batch);
    let config = Config {
        context_tokens: context,
        batch_tokens: batch,
        prefill_chunk: chunk,
        threads: options.threads,
    };
    let vk = crate::vulkan::VulkanOptions {
        device: options.gpu_device,
        memory_limit_bytes: options.gpu_memory_limit_bytes.unwrap_or(u64::MAX),
    };
    let backend = crate::vulkan::open_backend(path, &config, vk)?;
    Ok(Opened {
        backend,
        config,
        profile: "vulkan",
        notices: Vec::new(),
    })
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn open_metal(_: &Path, _: &EngineOptions, _: u32) -> Result<Opened> {
    Err(Error::Invalid(
        "Metal backend requires macOS and building with --features metal".into(),
    ))
}

#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
pub(crate) fn metal_auto_context_tokens(
    trained: u32,
    working_set_bytes: u64,
    weights_bytes: u64,
    kv_bytes_per_token: u64,
    workspace_and_logits_bytes: u64,
) -> u32 {
    const CONTEXT_MAX: u32 = 65535;
    const MIN_CONTEXT: u32 = 256;
    let cap = trained.min(CONTEXT_MAX);
    if kv_bytes_per_token == 0 || working_set_bytes == 0 {
        return cap;
    }
    let headroom = (working_set_bytes / 8).max(512 * 1024 * 1024);
    let available_for_kv = working_set_bytes
        .saturating_sub(headroom)
        .saturating_sub(weights_bytes)
        .saturating_sub(workspace_and_logits_bytes);
    let max_tokens = (available_for_kv / kv_bytes_per_token).min(u64::from(cap)) as u32;
    max_tokens.clamp(MIN_CONTEXT.min(cap), cap)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn open_metal(path: &Path, options: &EngineOptions, trained: u32) -> Result<Opened> {
    const CONTEXT_MAX: u32 = 65535;
    let context = options.context_tokens.unwrap_or(trained.min(CONTEXT_MAX));
    let batch = options.batch_tokens.unwrap_or(PORTABLE_BATCH_TOKENS).min(context);
    let chunk = options.prefill_chunk.unwrap_or(PORTABLE_PREFILL_CHUNK).min(batch);
    let mut config = Config {
        context_tokens: context,
        batch_tokens: batch,
        prefill_chunk: chunk,
        threads: options.threads,
    };
    let mtl = crate::metal::MetalOptions {
        device: options.gpu_device,
        memory_limit_bytes: options.gpu_memory_limit_bytes.unwrap_or(u64::MAX),
        auto_context: options.context_tokens.is_none(),
    };
    let backend = crate::metal::open_backend(path, &config, mtl)?;
    let actual_ctx = backend.info().context_tokens;
    config.context_tokens = actual_ctx;
    config.batch_tokens = config.batch_tokens.min(actual_ctx);
    config.prefill_chunk = config.prefill_chunk.min(config.batch_tokens);
    Ok(Opened {
        backend,
        config,
        profile: "metal",
        notices: Vec::new(),
    })
}

#[cfg(test)]
mod metal_context_tests {
    use super::metal_auto_context_tokens;

    #[test]
    fn metal_auto_context_caps_qwen8b_plt1_on_8gb_mac() {
        let working_set = 5_726_623_061u64; // ~5.33 GiB on 8 GB Mac
        let weights = 3_972_844_748u64; // ~3.7 GiB PLT1 Qwen 8B
        let kv_per_tok = 36u64 * 2 * 8 * 128 * 2; // FP16 KV: 147,456 B/tok
        let workspace = 64u64 * 1024 * 1024;
        let ctx = metal_auto_context_tokens(32768, working_set, weights, kv_per_tok, workspace);
        assert!(ctx >= 4096 && ctx <= 8192, "expected 4k..=8k context, got {ctx}");
    }

    #[test]
    fn metal_auto_context_preserves_full_trained_on_large_mac() {
        let working_set = 24_000_000_000u64;
        let weights = 4_000_000_000u64;
        let kv_per_tok = 147_456u64;
        let workspace = 64u64 * 1024 * 1024;
        assert_eq!(
            metal_auto_context_tokens(32768, working_set, weights, kv_per_tok, workspace),
            32768
        );
    }

    #[test]
    fn metal_auto_context_clamps_without_underflow_when_tight() {
        let ctx = metal_auto_context_tokens(32768, 4_000_000_000, 5_000_000_000, 147_456, 64_000_000);
        assert_eq!(ctx, 256);
    }
}
