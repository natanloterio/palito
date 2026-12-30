//! `palito serve`: an OpenAI- and Anthropic-compatible HTTP server.
//!
//! Routes: POST /v1/chat/completions, POST /v1/completions, POST /v1/messages,
//! POST /v1/messages/count_tokens, GET /v1/models and GET /health.
//! The model is opened once on a worker thread. It serves `--parallel` requests
//! at a time, taking turns on the device; others wait in a bounded queue (503
//! when full).

mod anthropic;
mod audit;
mod embeddings;
pub(crate) mod facade;
mod openai;
mod reasoning;
mod responses;
mod sampling;
mod slot_worker;
mod stream;
mod worker;

use crate::chat_repl::SamplingArgs;
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::{Args, ValueEnum, ValueHint};
use openai::{ChatRequest, CompletionRequest, Usage, error_body};
use palito::{
    chat::{Message, ToolFormat},
    engine::{Completion, Device, EngineOptions, GenerationOptions},
    sampling::Sampling,
    tools::{ToolMode, ToolSpec},
};
use serde_json::{Value, json};
use std::{net::IpAddr, path::PathBuf, sync::Arc, time::Instant};
use stream::Kind;
use worker::{Event, ModelReport, Prompt, Reply, ReplyCall, SubmitError, Worker};

/// Request bodies above this are refused (64 MiB allows base64-encoded screenshots).
const BODY_LIMIT_BYTES: usize = 64 * 1024 * 1024;

/// Only the backends this binary was built with.
#[derive(Clone, Copy, ValueEnum)]
enum ServeBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "vulkan")]
    Vulkan,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal,
}

#[derive(Args)]
#[command(group(clap::ArgGroup::new("model_source").required(true).args(["model", "config"])))]
pub(crate) struct ServeArgs {
    /// Model: a .palito/.gguf file or a downloaded model name (see 'palito list').
    #[arg(short, long, env = "PALITO_MODEL", value_name = "MODEL", value_hint = ValueHint::FilePath)]
    model: Option<PathBuf>,
    /// Multi-model palito.toml manifest routed through ModelManager roles.
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, conflicts_with = "model")]
    config: Option<PathBuf>,
    /// Override hardware profile when using --config (e.g. compact_8gb).
    #[arg(long, value_name = "NAME", requires = "config")]
    profile: Option<String>,
    /// Multimodal vision projector GGUF (`mmproj-*.gguf`) for image_url / image inputs.
    #[arg(long, env = "PALITO_MMPROJ", value_name = "FILE", value_hint = ValueHint::FilePath)]
    mmproj: Option<PathBuf>,
    /// Download the model first if it is a name that is not downloaded yet, without asking.
    #[arg(long)]
    pull: bool,
    /// Address to listen on. Use 0.0.0.0 to accept other machines (set --api-key).
    #[arg(long, default_value = "127.0.0.1", help_heading = "Network")]
    host: IpAddr,
    /// TCP port to listen on.
    #[arg(long, default_value_t = 8080, help_heading = "Network")]
    port: u16,
    /// Optional Unix domain socket path to listen on alongside TCP.
    #[arg(long, value_name = "PATH", value_hint = ValueHint::FilePath, help_heading = "Network")]
    uds: Option<PathBuf>,
    /// Execution backend [default: cuda when built with CUDA, else cpu].
    #[arg(long, env = "PALITO_BACKEND", value_enum, help_heading = "Backend")]
    backend: Option<ServeBackend>,
    /// Total context tokens, split between the --parallel slots [default: the
    /// model's trained context, fitted to GPU memory].
    #[arg(long, value_name = "N")]
    context: Option<u32>,
    /// CPU threads for host-side work.
    #[arg(long, default_value_t = 4, value_name = "N", help_heading = "Backend")]
    threads: u32,
    /// Usage-driven 1-bit auto-tuning, telemetry, and auto-healing (CPU/CUDA GGUF, --parallel 1).
    #[arg(long, help_heading = "Backend")]
    auto_tune: bool,
    /// GPU index to run on.
    #[arg(
        long,
        alias = "cuda-device",
        default_value_t = 0,
        value_name = "INDEX",
        help_heading = "Backend"
    )]
    gpu_device: usize,
    /// Device-buffer limit (e.g. 20GiB); excludes driver/JIT overhead.
    #[arg(long, alias = "gpu-memory-limit", value_name = "SIZE",
        value_parser = crate::cli_ui::parse_size, help_heading = "Backend")]
    gpu_memory_limit_bytes: Option<u64>,
    /// RAM for the experts of a Qwen4 MoE model that do not fit in VRAM (e.g. 24GiB); the
    /// rest is read from SSD as needed (Linux) [default: free RAM minus 4 GiB].
    #[cfg(feature = "cuda")]
    #[arg(long = "ram-limit", value_name = "SIZE",
        value_parser = crate::cli_ui::parse_size, help_heading = "Backend")]
    ram_limit_bytes: Option<u64>,
    /// Directory for the persistent CUDA kernel cache [default: ~/.cache/palito/kernels].
    #[arg(long, env = "PALITO_CUDA_KERNEL_CACHE", value_name = "DIR",
        value_hint = ValueHint::DirPath, help_heading = "Backend", hide_short_help = true)]
    cuda_kernel_cache: Option<PathBuf>,
    /// CUDA KV cache precision: auto, f16, q8_0, q4_0, or f32 [default: auto].
    #[cfg(feature = "cuda")]
    #[arg(
        long,
        visible_alias = "ctk",
        value_enum,
        env = "PALITO_KV_CACHE",
        help_heading = "Backend"
    )]
    kv_cache: Option<palito::cuda::KvCacheType>,
    /// Sparse KV page budget in tokens (>= 256, e.g. 2048) [default: dense].
    #[cfg(feature = "cuda")]
    #[arg(
        long,
        value_name = "TOKENS",
        env = "PALITO_SPARSE_KV",
        help_heading = "Backend"
    )]
    sparse_kv: Option<u32>,
    #[cfg(feature = "cuda")]
    #[command(flatten)]
    draft: crate::runtime_args::DraftArgs,
    /// Force number of resident GPU layers for dense layer-by-layer offloading
    #[cfg(feature = "cuda")]
    #[arg(
        long,
        value_name = "LAYERS",
        env = "PALITO_GPU_LAYERS",
        help_heading = "Backend"
    )]
    gpu_layers: Option<usize>,
    /// Enable shared 16-token paged FP16 KV arena + zero-copy radix prefix sharing
    /// across --parallel > 1 slots (CUDA).
    #[cfg(feature = "cuda")]
    #[arg(long, env = "PALITO_PAGED_KV", help_heading = "Backend")]
    paged_kv: bool,
    /// Fraction of available VRAM (0.1..0.9) to reserve for the shared paged KV pool
    /// (implicitly enables --paged-kv; default sizes the pool from --context).
    #[cfg(feature = "cuda")]
    #[arg(
        long,
        value_name = "FRACTION",
        env = "PALITO_KV_POOL_FRACTION",
        help_heading = "Backend"
    )]
    kv_pool_fraction: Option<f32>,
    /// Require `Authorization: Bearer <key>` or `x-api-key: <key>` on /v1 routes.
    #[arg(long, env = "PALITO_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// Re-evaluate every prompt in full instead of reusing the previous
    /// request's KV cache for a shared prompt start (CUDA).
    #[arg(long)]
    no_prefix_cache: bool,
    /// Requests allowed to wait while every slot is busy; more get 503.
    #[arg(long, default_value_t = 16)]
    queue: usize,
    /// Requests served at the same time (`-np`). The context is split between them.
    #[arg(
        long,
        env = "PALITO_PARALLEL",
        default_value_t = 1,
        value_parser = clap::value_parser!(u32).range(1..=i64::from(palito::slots::MAX_SLOTS))
    )]
    parallel: u32,
    /// Model id reported by /v1/models [default: the GGUF file name without extension].
    #[arg(long)]
    model_name: Option<String>,
    /// Append JSONL API request/response logs to this file (including SSE streams).
    #[arg(long, env = "PALITO_LOG_FILE", value_name = "PATH", value_hint = ValueHint::FilePath)]
    log_file: Option<PathBuf>,
    /// Defaults for requests that omit a sampling field (temperature, top_p,
    /// top_k, min_p, the penalties or seed).
    #[command(flatten)]
    sampling: SamplingArgs,
}

#[derive(Clone)]
struct AppState {
    worker: Worker,
    model: Arc<str>,
    report: Arc<ModelReport>,
    api_key: Option<Arc<str>>,
    api_log: Option<audit::ApiLogger>,
    created: u64,
    sampling: Sampling,
}

pub(crate) fn run(mut args: ServeArgs) -> palito::Result<()> {
    let sampling = args.sampling.sampling(&Sampling::GREEDY);
    sampling.validate()?;

    if let Some(config_path) = args.config.clone() {
        return run_config(args, config_path, sampling);
    }

    let mut model_path = args.model.take().ok_or_else(|| {
        palito::Error::Invalid("specify either --model <MODEL> or --config <PATH>".into())
    })?;

    let options = EngineOptions {
        device: match args.backend {
            Some(ServeBackend::Cpu) => Device::Cpu,
            #[cfg(feature = "cuda")]
            Some(ServeBackend::Cuda) => Device::Cuda,
            #[cfg(feature = "vulkan")]
            Some(ServeBackend::Vulkan) => Device::Vulkan,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Some(ServeBackend::Metal) => Device::Metal,
            None if args.auto_tune => {
                #[cfg(feature = "cuda")]
                {
                    Device::Cuda
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Device::Cpu
                }
            }
            None => EngineOptions::default().device,
        },
        context_tokens: args.context,
        threads: args.threads,
        gpu_device: args.gpu_device,
        gpu_memory_limit_bytes: args.gpu_memory_limit_bytes,
        #[cfg(feature = "cuda")]
        ram_limit_bytes: args.ram_limit_bytes,
        kernel_cache_dir: args.cuda_kernel_cache.clone(),
        #[cfg(feature = "cuda")]
        kv_cache: args.kv_cache.unwrap_or_default(),
        #[cfg(feature = "cuda")]
        sparse_kv_tokens: args.sparse_kv,
        #[cfg(feature = "cuda")]
        gpu_layers: args.gpu_layers,
        #[cfg(feature = "cuda")]
        paged_kv: args.paged_kv || args.kv_pool_fraction.is_some(),
        #[cfg(feature = "cuda")]
        kv_pool_fraction: args
            .kv_pool_fraction
            .map(palito::cuda::paged_kv::validate_kv_pool_fraction)
            .transpose()?,
        mmproj: args.mmproj.clone(),
        prefix_cache: !args.no_prefix_cache,
        #[cfg(feature = "cuda")]
        draft: args.draft.options(),
        auto_tune: args.auto_tune.then(palito::autotune::AutoTuneConfig::default),
        ..EngineOptions::default()
    };
    if options.auto_tune.is_some() {
        let supported_device = match options.device {
            Device::Cpu => true,
            Device::Cuda => cfg!(feature = "cuda"),
            Device::Vulkan | Device::Metal => false,
        };
        if !supported_device {
            return Err(palito::Error::Invalid(
                "--auto-tune currently supports GGUF models on --backend cpu or --backend cuda"
                    .into(),
            ));
        }
        if args.parallel > 1 {
            return Err(palito::Error::Invalid(
                "--auto-tune currently requires --parallel 1".into(),
            ));
        }
    }
    let sampling = args.sampling.sampling(&Sampling::GREEDY);
    sampling.validate()?;
    if args.parallel > 1 && (options.device != Device::Cuda || !cfg!(feature = "cuda")) {
        return Err(palito::Error::Invalid(
            "--parallel above 1 requires the CUDA backend".into(),
        ));
    }
    // A local file is checked before binding, as before; a model name or local
    // Hugging Face safetensors directory is resolved/assembled after binding so
    // a busy port fails first.
    let local = model_path.is_file();
    if local {
        crate::cli_ui::check_model(&model_path)?;
    }
    // Bind before loading: a busy port should fail in milliseconds, not after
    // loading a 30B model.
    let listener = bind(args.host, args.port)?;
    if !local {
        let name = model_path.clone();
        crate::hub::commands::resolve_model(&mut model_path, args.pull)?;
        crate::cli_ui::check_model(&model_path)?;
        if args.model_name.is_none() && model_path != name {
            args.model_name = name.to_str().map(str::to_owned);
        }
    }
    let model = args.model_name.clone().unwrap_or_else(|| {
        model_path
            .file_stem()
            .map_or("model".into(), |stem| stem.to_string_lossy().into_owned())
    });
    crate::banner::print();
    if std::io::IsTerminal::is_terminal(&std::io::stderr()) {
        let size = std::fs::metadata(&model_path).map_or(0, |m| m.len());
        eprintln!(
            "Loading {} ({})...",
            model_path.display(),
            crate::cli_ui::human_size(size)
        );
    }
    let start = Instant::now();
    let (worker, report) = Worker::start(
        model_path,
        options,
        args.queue.max(1),
        args.parallel,
    )?;
    eprintln!(
        "Loaded {model} in {:.1}s ({}, {} slot(s), context {} tokens per slot).",
        start.elapsed().as_secs_f64(),
        report.profile,
        report.slots,
        report.context_tokens
    );
    let api_key = args.api_key.filter(|key| !key.is_empty());
    if !args.host.is_loopback() && api_key.is_none() {
        eprintln!(
            "warning: listening on {} without --api-key; anyone who can reach this port can use the model",
            args.host
        );
    }
    let api_log = args
        .log_file
        .as_deref()
        .map(audit::ApiLogger::open)
        .transpose()?;
    if let Some(path) = &args.log_file {
        eprintln!("Logging API requests to {}.", path.display());
    }
    let state = AppState {
        worker,
        model: model.into(),
        report: Arc::new(report),
        api_key: api_key.map(Into::into),
        api_log,
        created: openai::unix_seconds(),
        sampling,
    };
    let http_threads = std::thread::available_parallelism()
        .map_or(2, |n| n.get().clamp(2, 4));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(http_threads)
        .enable_all()
        .build()?;
    runtime.block_on(serve(state, listener, args.uds))
}

fn run_config(args: ServeArgs, config_path: PathBuf, sampling: Sampling) -> palito::Result<()> {
    use palito::manager::{HardwareProbe, Manifest, ModelManager};

    let manifest_text = std::fs::read_to_string(&config_path)?;
    let manifest = Manifest::from_toml_str(&manifest_text)?;
    let device = manifest.runtime.device.unwrap_or(args.gpu_device);
    let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), device);
    let resolved = manifest.resolve_profile(&hw, args.profile.as_deref())?;

    // Bind TCP before initializing ModelManager so busy ports fail immediately.
    let listener = bind(args.host, args.port)?;
    let profile_name = resolved
        .profile
        .clone()
        .unwrap_or_else(|| "default".into());
    let model_count = resolved.models.len();
    let role_count = resolved.roles.len();

    let manager = ModelManager::from_manifest(resolved)
        .map_err(|err| palito::Error::Invalid(err.to_string()))?;

    crate::banner::print();
    eprintln!(
        "Loaded manifest {} (profile '{}', {} model(s), {} role(s)).",
        config_path.display(),
        profile_name,
        model_count,
        role_count,
    );

    let api_key = args.api_key.filter(|key| !key.is_empty());
    if !args.host.is_loopback() && api_key.is_none() {
        eprintln!(
            "warning: listening on {} without --api-key; anyone who can reach this port can use the model",
            args.host
        );
    }

    let state = facade::FacadeState::with_options(manager, api_key.map(Into::into), sampling);
    let app = facade::build_router(state);

    let http_threads = std::thread::available_parallelism()
        .map_or(2, |n| n.get().clamp(2, 4));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(http_threads)
        .enable_all()
        .build()?;
    runtime.block_on(facade::serve_tcp_and_uds(app, listener, args.uds))
}

fn bind(host: IpAddr, port: u16) -> palito::Result<std::net::TcpListener> {
    let listener = std::net::TcpListener::bind((host, port)).map_err(|error| {
        let hint = match error.kind() {
            std::io::ErrorKind::AddrInUse => format!(
                "port {port} is already in use\n  hint: stop the other server or pick another port, e.g. --port {}",
                port.wrapping_add(1).max(1)
            ),
            std::io::ErrorKind::PermissionDenied => format!(
                "no permission to listen on {host}:{port}\n  hint: ports below 1024 need privileges; try --port 8080"
            ),
            _ => format!("cannot listen on {host}:{port}: {error}"),
        };
        palito::Error::Invalid(hint)
    })?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

async fn serve(
    state: AppState,
    listener: std::net::TcpListener,
    uds_path: Option<PathBuf>,
) -> palito::Result<()> {
    let v1 = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(openai_responses))
        .route("/v1/embeddings", post(openai_embeddings))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/models", get(models))
        .route_layer(middleware::from_fn_with_state(state.clone(), audit::middleware))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_key));
    let app = Router::new()
        .route("/health", get(health))
        .merge(v1)
        .layer(DefaultBodyLimit::max(BODY_LIMIT_BYTES))
        .with_state(state);
    facade::serve_tcp_and_uds(app, listener, uds_path).await
}

async fn require_key(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let Some(key) = &state.api_key else {
        return next.run(request).await;
    };
    let is_anthropic = request.uri().path().starts_with("/v1/messages");
    let bearer = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    let x_api_key = request
        .headers()
        .get("x-api-key")
        .and_then(|value| value.to_str().ok());
    let valid = bearer.is_some_and(|given| same_secret(given.as_bytes(), key.as_bytes()))
        || x_api_key.is_some_and(|given| same_secret(given.as_bytes(), key.as_bytes()));
    if valid {
        next.run(request).await
    } else if is_anthropic {
        anthropic::error_response(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            "authentication_error",
        )
    } else {
        failure(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            "authentication_error",
        )
    }
}

/// Comparison whose time does not depend on where the inputs differ.
fn same_secret(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": &*state.model,
        "profile": state.report.profile,
        "context_tokens": state.report.context_tokens,
        "slots": state.report.slots,
        "vision": state.report.has_vision,
        "vision_arch": state.report.vision_arch,
    }))
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": &*state.model,
            "object": "model",
            "created": state.created,
            "owned_by": "palito",
            "context_length": state.report.context_tokens,
            "vision": state.report.has_vision,
        }],
    }))
}

async fn chat_completions(State(state): State<AppState>, body: Bytes) -> Response {
    let request: ChatRequest = match parse(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    if !state.report.has_chat_template {
        return invalid("this model has no chat template; use /v1/completions");
    }
    let parsed = request.check_supported().and_then(|()| {
        let json_schema = request.json_schema()?;
        let format = state.report.tool_format.as_ref();
        let (messages, tools) = chat_route(&request, format, json_schema.is_some())?;
        Ok((
            messages,
            tools,
            request
                .sampling
                .resolve(&state.sampling, state.report.vocab_tokens)?,
            request.stop()?,
            json_schema,
        ))
    });
    let (messages, tools, sampling, stop, json_schema) = match parsed {
        Ok(parsed) => parsed,
        Err(message) => return invalid(&message),
    };
    if messages.iter().any(|m| !m.images.is_empty()) && !state.report.has_vision {
        return invalid("this model has no vision projector loaded; pass --mmproj <path>");
    }
    let prompt = match tools {
        Some(spec) => Prompt::ChatTools(messages, spec),
        None => Prompt::Chat(messages),
    };
    let options = GenerationOptions {
        max_tokens: request.max_tokens(),
        enable_thinking: request.enable_thinking(),
        sampling,
        stop,
        json_schema,
    };
    let reply = Respond {
        kind: Kind::Chat,
        stream: request.stream,
        include_usage: request
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage),
        split_reasoning: request.split_reasoning(),
    };
    respond(state, reply, prompt, options).await
}

/// The messages, and the tool spec when generation must go through the gate.
/// `tool_choice: "none"` with JSON output needs no gate: the grammar already
/// excludes a call.
fn chat_route(
    request: &ChatRequest,
    format: Option<&ToolFormat>,
    json_output: bool,
) -> Result<(Vec<Message>, Option<ToolSpec>), String> {
    let Some(spec) = request.tool_spec()? else {
        return Ok((request.messages()?, None));
    };
    let forbidden = spec.mode == ToolMode::Forbidden;
    let Some(format) = format else {
        if forbidden && !request.has_tool_history() {
            return Ok((request.messages()?, None));
        }
        return Err("this model's chat template has no supported tool call format".into());
    };
    let messages = request.messages_for(format.string_arguments)?;
    Ok((messages, (!(forbidden && json_output)).then_some(spec)))
}

async fn completions(State(state): State<AppState>, body: Bytes) -> Response {
    let request: CompletionRequest = match parse(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    let parsed = request.check_supported().and_then(|()| {
        Ok((
            request.prompt()?,
            request
                .sampling
                .resolve(&state.sampling, state.report.vocab_tokens)?,
            request.stop()?,
            request.json_schema()?,
        ))
    });
    let (prompt, sampling, stop, json_schema) = match parsed {
        Ok(parsed) => parsed,
        Err(message) => return invalid(&message),
    };
    let options = GenerationOptions {
        max_tokens: Some(
            request
                .max_tokens
                .unwrap_or(openai::COMPLETION_DEFAULT_MAX_TOKENS),
        ),
        enable_thinking: true,
        sampling,
        stop,
        json_schema,
    };
    let reply = Respond {
        kind: Kind::Text,
        stream: request.stream,
        include_usage: request
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage),
        split_reasoning: false,
    };
    respond(state, reply, Prompt::Text(prompt), options).await
}

async fn openai_embeddings(State(state): State<AppState>, body: Bytes) -> Response {
    let request: embeddings::EmbeddingsRequest = match parse(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    let prepared = match request.prepare(&state.model, &state.report) {
        Ok(prepared) => prepared,
        Err(message) => return invalid(&message),
    };
    let rx = match state.worker.submit_embed(prepared.inputs.clone()) {
        Ok(rx) => rx,
        Err(SubmitError::Busy) => {
            let mut response = failure(
                StatusCode::SERVICE_UNAVAILABLE,
                "server busy: too many queued requests",
                "server_error",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
            return response;
        }
        Err(SubmitError::Stopped) => {
            return failure(
                StatusCode::INTERNAL_SERVER_ERROR,
                "engine stopped",
                "server_error",
            );
        }
    };
    let started = Instant::now();
    let result = match rx.await {
        Ok(res) => res,
        Err(_) => Err("engine stopped".into()),
    };
    match result {
        Ok(vectors) => match embeddings::build_response(&prepared, vectors) {
            Ok(json_body) => {
                eprintln!(
                    "embeddings: {} item(s), {} prompt tokens in {:.1} ms",
                    prepared.inputs.len(),
                    prepared.prompt_tokens,
                    started.elapsed().as_secs_f64() * 1e3
                );
                Json(json_body).into_response()
            }
            Err(message) => invalid(&message),
        },
        Err(message) => invalid(&message),
    }
}

async fn openai_responses(State(state): State<AppState>, body: Bytes) -> Response {
    let request: responses::ResponsesRequest = match parse(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    let prepared = match request.prepare(&state.model, &state.report, &state.sampling) {
        Ok(prepared) => prepared,
        Err(message) => return invalid(&message),
    };
    let split_reasoning = prepared.options.enable_thinking;
    let mut events = match state
        .worker
        .submit(prepared.prompt, prepared.options, split_reasoning)
    {
        Ok(events) => events,
        Err(SubmitError::Busy) => {
            let mut response = failure(
                StatusCode::SERVICE_UNAVAILABLE,
                "server busy: too many queued requests",
                "server_error",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
            return response;
        }
        Err(SubmitError::Stopped) => {
            return failure(
                StatusCode::INTERNAL_SERVER_ERROR,
                "engine stopped",
                "server_error",
            );
        }
    };
    let id = responses::prefixed_id("resp");
    if prepared.stream {
        return responses::sse(id, prepared.model, events);
    }
    let created_at = openai::unix_seconds();
    let reply = loop {
        match events.recv().await {
            Some(Event::Done(result)) => break result,
            Some(_) => continue,
            None => break Err("engine stopped".into()),
        }
    };
    match reply {
        Ok(reply) => {
            eprintln!(
                "response: {} prompt + {} generated tokens, first token {:.0} ms, {:.1} tok/s, {:?}",
                reply.completion.prompt_tokens,
                reply.completion.generated_tokens,
                reply.completion.ttft_ns as f64 / 1e6,
                reply.completion.tokens_per_second,
                reply.completion.finish_reason
            );
            Json(responses::final_response(
                &id,
                created_at,
                &prepared.model,
                &reply,
            ))
            .into_response()
        }
        Err(message) => invalid(&message),
    }
}

async fn anthropic_count_tokens(State(state): State<AppState>, body: Bytes) -> Response {
    let request: anthropic::CountTokensRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => return anthropic::invalid_request(&format!("invalid JSON body: {error}")),
    };
    match request.count(&state.report) {
        Ok(input_tokens) => Json(json!({"input_tokens": input_tokens})).into_response(),
        Err(message) => anthropic::invalid_request(&message),
    }
}

async fn anthropic_messages(State(state): State<AppState>, body: Bytes) -> Response {
    let request: anthropic::MessagesRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => return anthropic::invalid_request(&format!("invalid JSON body: {error}")),
    };
    let prepared = match request.prepare(&state.model, &state.report, &state.sampling) {
        Ok(prepared) => prepared,
        Err(message) => return anthropic::invalid_request(&message),
    };
    let mut events = match state.worker.submit(prepared.prompt, prepared.options, true) {
        Ok(events) => events,
        Err(SubmitError::Busy) => {
            let mut response = anthropic::error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server busy: too many queued requests",
                "overloaded_error",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
            return response;
        }
        Err(SubmitError::Stopped) => {
            return anthropic::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "engine stopped",
                "api_error",
            );
        }
    };
    let id = anthropic::anthropic_id("msg");
    if prepared.stream {
        return anthropic::sse(id, prepared.model, prepared.input_tokens, events);
    }
    let reply = loop {
        match events.recv().await {
            Some(Event::Done(result)) => break result,
            Some(_) => continue,
            None => break Err("engine stopped".into()),
        }
    };
    match reply {
        Ok(reply) => {
            eprintln!(
                "anthropic.message: {} prompt + {} generated tokens, first token {:.0} ms, {:.1} tok/s, {:?}",
                reply.completion.prompt_tokens,
                reply.completion.generated_tokens,
                reply.completion.ttft_ns as f64 / 1e6,
                reply.completion.tokens_per_second,
                reply.completion.finish_reason
            );
            Json(anthropic::final_message(&id, &prepared.model, &reply)).into_response()
        }
        Err(message) => anthropic::invalid_request(&message),
    }
}

/// How to answer a request.
struct Respond {
    kind: Kind,
    stream: bool,
    include_usage: bool,
    split_reasoning: bool,
}

async fn respond(
    state: AppState,
    reply: Respond,
    prompt: Prompt,
    options: GenerationOptions,
) -> Response {
    let Respond {
        kind,
        stream,
        include_usage,
        split_reasoning,
    } = reply;
    let mut events = match state.worker.submit(prompt, options, split_reasoning) {
        Ok(events) => events,
        Err(SubmitError::Busy) => {
            let mut response = failure(
                StatusCode::SERVICE_UNAVAILABLE,
                "server busy: too many queued requests",
                "server_error",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
            return response;
        }
        Err(SubmitError::Stopped) => {
            return failure(
                StatusCode::INTERNAL_SERVER_ERROR,
                "engine stopped",
                "server_error",
            );
        }
    };
    let id = openai::response_id(kind.id_prefix());
    if stream {
        return stream::sse(kind, id, state.model.clone(), events, include_usage);
    }
    let reply = loop {
        match events.recv().await {
            Some(Event::Done(result)) => break result,
            Some(_) => continue,
            None => break Err("engine stopped".into()),
        }
    };
    match reply {
        Ok(reply) => {
            log(kind, &reply.completion);
            Json(final_body(kind, &id, &state.model, &reply)).into_response()
        }
        Err(message) => invalid(&message),
    }
}

fn final_body(kind: Kind, id: &str, model: &str, reply: &Reply) -> Value {
    let completion = &reply.completion;
    let finish = openai::finish_reason_with_calls(completion.finish_reason, &reply.tool_calls);
    let choice = match kind {
        Kind::Chat => {
            let has_calls = !reply.tool_calls.is_empty();
            let content = (!has_calls || !reply.content.is_empty()).then_some(&reply.content);
            let mut message = json!({"role": "assistant", "content": content});
            if let Some(reasoning) = &reply.reasoning {
                message["reasoning_content"] = json!(reasoning);
            }
            if has_calls {
                message["tool_calls"] = reply.tool_calls.iter().map(call_json).collect();
            }
            json!({
                "index": 0,
                "message": message,
                "finish_reason": finish,
                "logprobs": null,
            })
        }
        Kind::Text => json!({
            "index": 0,
            "text": reply.content,
            "finish_reason": finish,
            "logprobs": null,
        }),
    };
    json!({
        "id": id,
        "object": kind.object(),
        "created": openai::unix_seconds(),
        "model": model,
        "choices": [choice],
        "usage": Usage::new(
            completion.prompt_tokens,
            completion.generated_tokens,
            completion.cached_tokens,
        ),
        "timings": timings(completion),
    })
}

fn call_json(call: &ReplyCall) -> Value {
    json!({
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    })
}

fn timings(completion: &Completion) -> Value {
    json!({
        "ttft_ms": completion.ttft_ns as f64 / 1e6,
        "tokens_per_second": completion.tokens_per_second,
    })
}

fn log(kind: Kind, completion: &Completion) {
    eprintln!(
        "{}: {} prompt + {} generated tokens, first token {:.0} ms, {:.1} tok/s, {:?}",
        kind.object(),
        completion.prompt_tokens,
        completion.generated_tokens,
        completion.ttft_ns as f64 / 1e6,
        completion.tokens_per_second,
        completion.finish_reason
    );
}

fn parse<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Response> {
    serde_json::from_slice(body).map_err(|error| invalid(&format!("invalid JSON body: {error}")))
}

fn invalid(message: &str) -> Response {
    failure(StatusCode::BAD_REQUEST, message, "invalid_request_error")
}

fn failure(status: StatusCode, message: &str, kind: &str) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    (status, headers, error_body(message, kind).to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use palito::engine::FinishReason;

    fn reply_with_call(content: &str) -> Reply {
        Reply {
            completion: Completion {
                text: content.to_owned(),
                finish_reason: FinishReason::Stop,
                stop_sequence: None,
                prompt_tokens: 1,
                cached_tokens: 0,
                generated_tokens: 1,
                ttft_ns: 0,
                tokens_per_second: 0.0,
            },
            reasoning: None,
            content: content.to_owned(),
            tool_calls: vec![ReplyCall {
                id: "call_1".into(),
                name: "weather".into(),
                arguments: "{\"city\": \"Rio\"}".into(),
                complete: true,
            }],
        }
    }

    #[test]
    fn final_body_has_null_content_and_string_arguments() {
        let body = final_body(Kind::Chat, "id", "m", &reply_with_call(""));
        let message = &body["choices"][0]["message"];
        assert!(message["content"].is_null());
        assert_eq!(message["tool_calls"][0]["type"], "function");
        assert!(message["tool_calls"][0]["function"]["arguments"].is_string());
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn final_body_keeps_text_next_to_a_call() {
        let body = final_body(Kind::Chat, "id", "m", &reply_with_call("Vou ver."));
        assert_eq!(body["choices"][0]["message"]["content"], "Vou ver.");
    }
}
