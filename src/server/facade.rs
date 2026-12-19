//! Thin HTTP/UDS server facade over `Arc<ModelManager>`.
//!
//! Routes OpenAI (`/v1/chat/completions`, `/v1/completions`,
//! `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/models`) and
//! Anthropic (`/v1/messages`) requests through `ModelManager`'s role/model
//! resolver (`role:<name>` -> `RoleId` -> `ModelId`) and 4-lane priority
//! scheduler, with optional Unix domain socket (UDS) serving on Unix platforms.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response,
        sse::{Event as SseEvent, KeepAlive, Sse},
    },
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use futures_util::stream;
use palito::{
    audio::TtsRequest,
    chat::Message,
    engine::FinishReason,
    grammar::JsonSchema,
    manager::{
        LlmFinish, LlmRequest, LlmStreamEvent, ManagerError, ModelId, ModelKind, ModelManager,
        ModelSpec, Priority, ResidencyPolicy, ResolvedManifest, RoleId, RuntimeConfig, Target,
        manifest::{KvSpec, VisionSpec},
    },
    sampling::Sampling,
    vision::{ImageInput, image_placeholder},
};
use serde::Deserialize;
use serde_json::{Value, json};

/// 64 MiB request body limit (accommodates base64-encoded screenshots).
pub const FACADE_BODY_LIMIT_BYTES: usize = 64 * 1024 * 1024;

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

/// Shared state for the `ModelManager`-backed HTTP/UDS facade.
#[derive(Clone)]
pub struct FacadeState {
    pub manager: Arc<ModelManager>,
    pub api_key: Option<Arc<str>>,
    pub created: u64,
    pub default_sampling: Sampling,
}

impl FacadeState {
    pub fn new(manager: Arc<ModelManager>) -> Self {
        Self::with_options(manager, None, Sampling::GREEDY)
    }

    pub fn with_options(
        manager: Arc<ModelManager>,
        api_key: Option<Arc<str>>,
        default_sampling: Sampling,
    ) -> Self {
        Self {
            manager,
            api_key,
            created: unix_seconds(),
            default_sampling,
        }
    }
}

/// Synthesizes a 1-model [`ResolvedManifest`] for single-model CLI invocation
/// (`palito serve --model <path>`).
pub fn synthesize_single_model_manifest(
    model_id: impl Into<String>,
    model_path: &Path,
    has_vision: bool,
    backend: Option<&str>,
    context_tokens: Option<u32>,
    gpu_device: usize,
) -> ResolvedManifest {
    let id = ModelId::from(model_id.into());
    let kind = if has_vision {
        ModelKind::Vlm
    } else {
        ModelKind::Llm
    };
    let residency = if backend.is_some_and(|b| b.eq_ignore_ascii_case("cpu")) {
        ResidencyPolicy::CpuOnly
    } else {
        ResidencyPolicy::PinnedGpu
    };
    let kv = context_tokens.map(|ctx| KvSpec {
        context_tokens: Some(ctx),
        quant: None,
        min_mb: None,
    });
    let vision = has_vision.then_some(VisionSpec {
        enabled: Some(true),
        max_pixels: None,
        vram_mb: None,
    });

    let mut models = BTreeMap::new();
    models.insert(
        id.clone(),
        ModelSpec {
            kind,
            source: model_path.to_string_lossy().into_owned(),
            mmproj: None,
            vocoder: None,
            format: None,
            residency,
            backend: backend.map(str::to_owned),
            cpu_fallback: residency == ResidencyPolicy::CpuOnly,
            kv,
            vision,
            audio: None,
            capabilities: None,
        },
    );

    let mut roles = BTreeMap::new();
    roles.insert(RoleId::from("default"), id);

    ResolvedManifest {
        manifest_version: 1,
        profile: Some("single_model".into()),
        runtime: RuntimeConfig {
            backend: backend.map(str::to_owned),
            device: Some(gpu_device),
            desktop_vram_reserve_mb: None,
            scratch_arena_mb: None,
            default_profile: Some("single_model".into()),
        },
        models,
        roles,
    }
}

/// Builds the Axum [`Router`] exposing OpenAI & Anthropic routes over `Arc<ModelManager>`.
pub fn build_router(state: FacadeState) -> Router {
    let v1 = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/models", get(models))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_key));

    Router::new()
        .route("/health", get(health))
        .merge(v1)
        .layer(DefaultBodyLimit::max(FACADE_BODY_LIMIT_BYTES))
        .with_state(state)
}

/// Serves `app` on a Unix domain socket until `shutdown` resolves.
#[cfg(unix)]
pub async fn serve_uds(
    app: Router,
    listener: tokio::net::UnixListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
}

/// Serves `app` on `tcp` and, when `uds_path` is provided on Unix, concurrently
/// on the Unix domain socket, shutting down gracefully on Ctrl-C.
pub async fn serve_tcp_and_uds(
    app: Router,
    tcp: std::net::TcpListener,
    uds_path: Option<PathBuf>,
) -> palito::Result<()> {
    let tcp_listener = tokio::net::TcpListener::from_std(tcp)?;
    let tcp_addr = tcp_listener.local_addr()?;

    #[cfg(unix)]
    if let Some(path) = uds_path {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let uds_listener = tokio::net::UnixListener::bind(&path)?;
        eprintln!(
            "Serving OpenAI & Anthropic APIs at http://{tcp_addr}/v1 and unix://{} (Ctrl-C stops).",
            path.display()
        );

        let (shutdown_tx, _) = tokio::sync::broadcast::channel::<()>(1);
        let mut tcp_rx = shutdown_tx.subscribe();
        let mut uds_rx = shutdown_tx.subscribe();

        let ctrl_c_tx = shutdown_tx.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            let _ = ctrl_c_tx.send(());
        });

        let tcp_fut = axum::serve(tcp_listener, app.clone()).with_graceful_shutdown(async move {
            let _ = tcp_rx.recv().await;
        });
        let uds_fut = axum::serve(uds_listener, app).with_graceful_shutdown(async move {
            let _ = uds_rx.recv().await;
        });

        let result = tokio::try_join!(tcp_fut, uds_fut);
        let _ = std::fs::remove_file(&path);
        result?;
        return Ok(());
    }

    #[cfg(not(unix))]
    if uds_path.is_some() {
        return Err(palito::Error::Invalid(
            "--uds is only supported on Unix platforms".into(),
        ));
    }

    eprintln!("Serving OpenAI & Anthropic APIs at http://{tcp_addr}/v1 (Ctrl-C stops).");
    axum::serve(tcp_listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Auth middleware
// ---------------------------------------------------------------------------

async fn require_key(State(state): State<FacadeState>, request: Request, next: Next) -> Response {
    let Some(key) = &state.api_key else {
        return next.run(request).await;
    };
    let is_anthropic = request.uri().path().starts_with("/v1/messages");
    let bearer = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let x_api_key = request
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok());
    let valid = bearer.is_some_and(|g| same_secret(g.as_bytes(), key.as_bytes()))
        || x_api_key.is_some_and(|g| same_secret(g.as_bytes(), key.as_bytes()));
    if valid {
        next.run(request).await
    } else if is_anthropic {
        anthropic_error(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            "authentication_error",
        )
    } else {
        openai_error(
            StatusCode::UNAUTHORIZED,
            "invalid or missing API key",
            "authentication_error",
        )
    }
}

fn same_secret(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

// ---------------------------------------------------------------------------
// Health & enriched /v1/models
// ---------------------------------------------------------------------------

async fn health(State(state): State<FacadeState>) -> Json<Value> {
    let manifest = state.manager.manifest();
    let models: Vec<&str> = manifest.models.keys().map(ModelId::as_str).collect();
    let roles: BTreeMap<&str, &str> = manifest
        .roles
        .iter()
        .map(|(r, m)| (r.as_str(), m.as_str()))
        .collect();
    Json(json!({
        "status": "ok",
        "profile": manifest.profile,
        "models": models,
        "roles": roles,
    }))
}

async fn models(State(state): State<FacadeState>) -> Json<Value> {
    let manifest = state.manager.manifest();

    // Reverse index: physical model_id -> bound role names.
    let mut roles_by_model: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (role_id, model_id) in &manifest.roles {
        roles_by_model
            .entry(model_id.as_str())
            .or_default()
            .push(role_id.as_str());
    }

    let mut data = Vec::with_capacity(manifest.models.len() + manifest.roles.len());

    for (model_id, spec) in &manifest.models {
        let caps = spec.effective_capabilities();
        let bound_roles = roles_by_model
            .get(model_id.as_str())
            .cloned()
            .unwrap_or_default();
        data.push(json!({
            "id": model_id.as_str(),
            "object": "model",
            "created": state.created,
            "owned_by": "palito",
            "entry_type": "model",
            "kind": spec.kind,
            "residency": spec.residency,
            "capabilities": caps,
            "vision": caps.vision,
            "roles": bound_roles,
        }));
    }

    for (role_id, model_id) in &manifest.roles {
        let spec = manifest.models.get(model_id);
        let caps = spec.map(ModelSpec::effective_capabilities);
        data.push(json!({
            "id": format!("role:{}", role_id.as_str()),
            "object": "model",
            "created": state.created,
            "owned_by": "palito",
            "entry_type": "role",
            "role": role_id.as_str(),
            "target_model": model_id.as_str(),
            "kind": spec.map(|s| s.kind),
            "capabilities": caps,
            "vision": caps.as_ref().is_some_and(|c| c.vision),
        }));
    }

    let roles_map: BTreeMap<&str, &str> = manifest
        .roles
        .iter()
        .map(|(r, m)| (r.as_str(), m.as_str()))
        .collect();

    Json(json!({
        "object": "list",
        "data": data,
        "roles": roles_map,
    }))
}

// ---------------------------------------------------------------------------
// Target resolution & error mapping
// ---------------------------------------------------------------------------

enum TargetResolutionError {
    BadRequest(String),
    Manager(ManagerError),
}

fn resolve_target_name(
    manager: &ModelManager,
    requested: Option<&str>,
) -> Result<Target, TargetResolutionError> {
    match requested.map(str::trim) {
        Some("") => Err(TargetResolutionError::BadRequest(
            "model must not be empty".into(),
        )),
        Some(name) => manager
            .resolve_model_name(name)
            .map_err(TargetResolutionError::Manager),
        None => {
            let manifest = manager.manifest();
            if manifest.models.len() == 1
                && let Some(only_model) = manifest.models.keys().next()
            {
                return Ok(Target::Model(only_model.clone()));
            }
            let default_role = RoleId::from("default");
            if manifest.roles.contains_key(&default_role) {
                return Ok(Target::Role(default_role));
            }
            Err(TargetResolutionError::BadRequest(
                "model field is required when multiple models are configured".into(),
            ))
        }
    }
}

fn parse_priority_header(headers: &HeaderMap) -> Option<Priority> {
    let raw = headers
        .get("x-palito-priority")
        .and_then(|v| v.to_str().ok())?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "realtime" | "realtime_audio" | "audio" => Some(Priority::RealtimeAudio),
        "interactive" | "high" => Some(Priority::Interactive),
        "standard" | "normal" => Some(Priority::Standard),
        "background" | "low" => Some(Priority::Background),
        _ => None,
    }
}

fn map_manager_error_openai(err: ManagerError) -> Response {
    match err {
        ManagerError::UnknownRole(_) | ManagerError::UnknownModel(_) => {
            openai_error(StatusCode::NOT_FOUND, &err.to_string(), "not_found_error")
        }
        ManagerError::CapabilityMismatch { .. } => openai_error_with_code(
            StatusCode::BAD_REQUEST,
            &err.to_string(),
            "invalid_request_error",
            Some("capability_mismatch"),
        ),
        ManagerError::Core(palito::Error::Invalid(msg)) => {
            openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error")
        }
        ManagerError::Cancelled => openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "request cancelled",
            "server_error",
        ),
        other => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &other.to_string(),
            "server_error",
        ),
    }
}

fn map_manager_error_anthropic(err: ManagerError) -> Response {
    match err {
        ManagerError::UnknownRole(_) | ManagerError::UnknownModel(_) => {
            anthropic_error(StatusCode::NOT_FOUND, &err.to_string(), "not_found_error")
        }
        ManagerError::CapabilityMismatch { .. } => anthropic_error(
            StatusCode::BAD_REQUEST,
            &err.to_string(),
            "invalid_request_error",
        ),
        ManagerError::Core(palito::Error::Invalid(msg)) => {
            anthropic_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error")
        }
        ManagerError::Cancelled => anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "request cancelled",
            "overloaded_error",
        ),
        other => anthropic_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &other.to_string(),
            "api_error",
        ),
    }
}

fn openai_error(status: StatusCode, message: &str, kind: &str) -> Response {
    openai_error_with_code(status, message, kind, None)
}

fn openai_error_with_code(
    status: StatusCode,
    message: &str,
    kind: &str,
    code: Option<&str>,
) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let mut err_obj = json!({
        "message": message,
        "type": kind,
    });
    if let Some(code) = code {
        err_obj["code"] = json!(code);
    }
    let body = json!({ "error": err_obj });
    (status, headers, body.to_string()).into_response()
}

fn anthropic_error(status: StatusCode, message: &str, kind: &str) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let body = json!({
        "type": "error",
        "error": {
            "type": kind,
            "message": message,
        }
    });
    (status, headers, body.to_string()).into_response()
}

fn attach_model_header(mut response: Response, model_id: &ModelId) -> Response {
    if let Ok(val) = HeaderValue::from_str(model_id.as_str()) {
        response.headers_mut().insert("x-palito-model-id", val);
    }
    response
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OpenAiChatRequest {
    model: Option<String>,
    messages: Vec<OpenAiMessage>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    stop: Option<Value>,
    response_format: Option<Value>,
    chat_template_kwargs: Option<TemplateKwargs>,
}

#[derive(Deserialize)]
struct TemplateKwargs {
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct OpenAiMessage {
    role: String,
    content: Option<Value>,
}

async fn chat_completions(
    State(state): State<FacadeState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: OpenAiChatRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &format!("invalid JSON body: {err}"),
                "invalid_request_error",
            );
        }
    };

    if req.messages.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "messages must be a non-empty array",
            "invalid_request_error",
        );
    }

    let target = match resolve_target_name(&state.manager, req.model.as_deref()) {
        Ok(target) => target,
        Err(TargetResolutionError::BadRequest(msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
        Err(TargetResolutionError::Manager(err)) => return map_manager_error_openai(err),
    };

    let client = match state.manager.llm(target) {
        Ok(client) => client,
        Err(err) => return map_manager_error_openai(err),
    };

    let messages = match parse_openai_messages(&req.messages) {
        Ok(msgs) => msgs,
        Err(msg) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let stop = match parse_stop(req.stop.as_ref()) {
        Ok(stop) => stop,
        Err(msg) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let json_schema = match parse_response_format(req.response_format.as_ref()) {
        Ok(schema) => schema,
        Err(msg) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let sampling = resolve_optional_sampling(
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        &state.default_sampling,
    );

    let mut llm_req = LlmRequest::from_messages(messages);
    llm_req.max_tokens = req.max_completion_tokens.or(req.max_tokens);
    llm_req.sampling = sampling;
    llm_req.stop = stop;
    llm_req.json_schema = json_schema;
    llm_req.enable_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking)
        .unwrap_or(false);
    llm_req.priority = parse_priority_header(&headers);

    let cancel = palito::slots::CancelFlag::new();
    let stream = match client.generate_stream(llm_req, cancel) {
        Ok(stream) => stream,
        Err(err) => return map_manager_error_openai(err),
    };

    let model_id = client.model_id().clone();
    let response_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(model_id.as_str())
        .to_owned();
    let req_id = format!("chatcmpl-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));

    if req.stream {
        return attach_model_header(
            openai_sse_response(req_id, response_model, true, stream),
            &model_id,
        );
    }

    let collected = tokio::task::spawn_blocking(move || stream.collect_text()).await;
    match collected {
        Ok(Ok((text, finish))) => {
            let body = openai_chat_body(&req_id, &response_model, &text, finish.as_ref());
            attach_model_header(Json(body).into_response(), &model_id)
        }
        Ok(Err(err)) => map_manager_error_openai(err),
        Err(join_err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("inference task failed: {join_err}"),
            "server_error",
        ),
    }
}

// ---------------------------------------------------------------------------
// POST /v1/completions
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OpenAiCompletionRequest {
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    stop: Option<Value>,
    response_format: Option<Value>,
}

async fn completions(
    State(state): State<FacadeState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: OpenAiCompletionRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &format!("invalid JSON body: {err}"),
                "invalid_request_error",
            );
        }
    };

    let prompt = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(items) if items.len() == 1 => match items[0].as_str() {
            Some(s) => s.to_owned(),
            None => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "prompt must be a string",
                    "invalid_request_error",
                );
            }
        },
        _ => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "prompt must be a string or single-element string array",
                "invalid_request_error",
            );
        }
    };

    let target = match resolve_target_name(&state.manager, req.model.as_deref()) {
        Ok(target) => target,
        Err(TargetResolutionError::BadRequest(msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
        Err(TargetResolutionError::Manager(err)) => return map_manager_error_openai(err),
    };

    let client = match state.manager.llm(target) {
        Ok(client) => client,
        Err(err) => return map_manager_error_openai(err),
    };

    let stop = match parse_stop(req.stop.as_ref()) {
        Ok(stop) => stop,
        Err(msg) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let json_schema = match parse_response_format(req.response_format.as_ref()) {
        Ok(schema) => schema,
        Err(msg) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let mut llm_req = LlmRequest::from_prompt(prompt);
    llm_req.max_tokens = req.max_tokens.or(Some(16));
    llm_req.sampling = resolve_optional_sampling(
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        &state.default_sampling,
    );
    llm_req.stop = stop;
    llm_req.json_schema = json_schema;
    llm_req.priority = parse_priority_header(&headers);

    let cancel = palito::slots::CancelFlag::new();
    let stream = match client.generate_stream(llm_req, cancel) {
        Ok(stream) => stream,
        Err(err) => return map_manager_error_openai(err),
    };

    let model_id = client.model_id().clone();
    let response_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(model_id.as_str())
        .to_owned();
    let req_id = format!("cmpl-{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));

    if req.stream {
        return attach_model_header(
            openai_sse_response(req_id, response_model, false, stream),
            &model_id,
        );
    }

    let collected = tokio::task::spawn_blocking(move || stream.collect_text()).await;
    match collected {
        Ok(Ok((text, finish))) => {
            let body = openai_completion_body(&req_id, &response_model, &text, finish.as_ref());
            attach_model_header(Json(body).into_response(), &model_id)
        }
        Ok(Err(err)) => map_manager_error_openai(err),
        Err(join_err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("inference task failed: {join_err}"),
            "server_error",
        ),
    }
}

// ---------------------------------------------------------------------------
// POST /v1/audio/transcriptions
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OpenAiTranscriptionJsonRequest {
    model: Option<String>,
    audio: Option<String>,
    file: Option<String>,
    pcm: Option<Vec<f32>>,
    response_format: Option<String>,
}

struct ParsedTranscriptionRequest {
    model: Option<String>,
    audio_bytes: Option<Vec<u8>>,
    pcm: Option<Vec<f32>>,
    response_format: String,
}

async fn audio_transcriptions(
    State(state): State<FacadeState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let parsed = match parse_transcription_request(&headers, &body) {
        Ok(parsed) => parsed,
        Err(msg) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let target = match resolve_target_name(&state.manager, parsed.model.as_deref()) {
        Ok(target) => target,
        Err(TargetResolutionError::BadRequest(msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
        Err(TargetResolutionError::Manager(err)) => return map_manager_error_openai(err),
    };

    let client = match state.manager.stt(target) {
        Ok(client) => client,
        Err(err) => return map_manager_error_openai(err),
    };

    let pcm = match (parsed.pcm, parsed.audio_bytes) {
        (Some(pcm), _) => pcm,
        (None, Some(bytes)) => match decode_audio_to_pcm_f32(&bytes) {
            Ok(pcm) => pcm,
            Err(msg) => {
                return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
            }
        },
        (None, None) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "audio file or pcm samples are required",
                "invalid_request_error",
            );
        }
    };

    if pcm.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "audio payload must contain at least one sample",
            "invalid_request_error",
        );
    }

    let priority = parse_priority_header(&headers).unwrap_or_else(|| client.effective_priority());
    let model_id = client.model_id().clone();
    let response_format = parsed.response_format;
    let cancel = palito::slots::CancelFlag::new();

    let result = tokio::task::spawn_blocking(move || {
        client.transcribe_with_priority(&pcm, priority, cancel)
    })
    .await;

    match result {
        Ok(Ok(transcript)) => {
            let response = match response_format.as_str() {
                "text" => {
                    let mut resp_headers = HeaderMap::new();
                    resp_headers.insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/plain; charset=utf-8"),
                    );
                    (StatusCode::OK, resp_headers, transcript.text).into_response()
                }
                "verbose_json" => Json(json!({
                    "text": transcript.text,
                    "token_ids": transcript.token_ids,
                    "encoder_frames": transcript.encoder_frames,
                }))
                .into_response(),
                _ => Json(json!({ "text": transcript.text })).into_response(),
            };
            attach_model_header(response, &model_id)
        }
        Ok(Err(err)) => map_manager_error_openai(err),
        Err(join_err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("transcription task failed: {join_err}"),
            "server_error",
        ),
    }
}

// ---------------------------------------------------------------------------
// POST /v1/audio/speech
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OpenAiSpeechRequest {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    response_format: Option<String>,
    speed: Option<f32>,
}

async fn audio_speech(
    State(state): State<FacadeState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: OpenAiSpeechRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                &format!("invalid JSON body: {err}"),
                "invalid_request_error",
            );
        }
    };

    if req.input.trim().is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "input must not be empty",
            "invalid_request_error",
        );
    }

    let speed = req.speed.unwrap_or(1.0);
    if !speed.is_finite() || speed <= 0.0 {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "speed must be a positive finite number",
            "invalid_request_error",
        );
    }

    let response_format = req
        .response_format
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "wav".to_owned());

    if !matches!(response_format.as_str(), "wav" | "pcm" | "pcm_f32") {
        return openai_error(
            StatusCode::BAD_REQUEST,
            &format!(
                "unsupported response_format '{response_format}'; supported formats: wav, pcm, pcm_f32"
            ),
            "invalid_request_error",
        );
    }

    let target = match resolve_target_name(&state.manager, req.model.as_deref()) {
        Ok(target) => target,
        Err(TargetResolutionError::BadRequest(msg)) => {
            return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
        Err(TargetResolutionError::Manager(err)) => return map_manager_error_openai(err),
    };

    let client = match state.manager.tts(target) {
        Ok(client) => client,
        Err(err) => return map_manager_error_openai(err),
    };

    let priority = parse_priority_header(&headers).unwrap_or_else(|| client.effective_priority());
    let sample_rate_hz = client.sample_rate_hz();
    let model_id = client.model_id().clone();
    let tts_req = TtsRequest {
        text: req.input,
        voice: req.voice,
        speed,
    };
    let cancel = palito::slots::CancelFlag::new();

    let stream = match client.synthesize_stream_with_priority(tts_req, priority, cancel) {
        Ok(stream) => stream,
        Err(err) => return map_manager_error_openai(err),
    };

    let collected = tokio::task::spawn_blocking(move || stream.collect_pcm()).await;
    match collected {
        Ok(Ok(pcm)) => {
            let (content_type, bytes) = match response_format.as_str() {
                "pcm" => ("audio/pcm", encode_pcm16_le(&pcm)),
                "pcm_f32" => ("audio/pcm", encode_pcm_f32_le(&pcm)),
                _ => ("audio/wav", encode_wav_pcm16(&pcm, sample_rate_hz)),
            };
            let mut resp_headers = HeaderMap::new();
            resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
            if let Ok(sr) = HeaderValue::from_str(&sample_rate_hz.to_string()) {
                resp_headers.insert("x-palito-sample-rate", sr);
            }
            attach_model_header((StatusCode::OK, resp_headers, bytes).into_response(), &model_id)
        }
        Ok(Err(palito::Error::Cancelled)) => map_manager_error_openai(ManagerError::Cancelled),
        Ok(Err(err)) => map_manager_error_openai(ManagerError::Core(err)),
        Err(join_err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("speech synthesis task failed: {join_err}"),
            "server_error",
        ),
    }
}

fn parse_transcription_request(
    headers: &HeaderMap,
    body: &[u8],
) -> Result<ParsedTranscriptionRequest, String> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    if content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        let boundary = extract_multipart_boundary(content_type)
            .ok_or_else(|| "multipart/form-data request missing boundary parameter".to_owned())?;
        let parts = parse_multipart_parts(body, &boundary)?;
        let mut model = None;
        let mut audio_bytes = None;
        let mut response_format = "json".to_owned();

        for (name, data) in parts {
            match name.as_str() {
                "model" => {
                    let s = String::from_utf8(data)
                        .map_err(|_| "multipart field 'model' must be valid UTF-8".to_owned())?;
                    model = Some(s.trim().to_owned());
                }
                "file" => {
                    audio_bytes = Some(data);
                }
                "response_format" => {
                    let s = String::from_utf8(data).map_err(|_| {
                        "multipart field 'response_format' must be valid UTF-8".to_owned()
                    })?;
                    let trimmed = s.trim().to_ascii_lowercase();
                    if !trimmed.is_empty() {
                        response_format = trimmed;
                    }
                }
                _ => {}
            }
        }

        if !matches!(response_format.as_str(), "json" | "text" | "verbose_json") {
            return Err(format!(
                "unsupported response_format '{response_format}'; supported formats: json, text, verbose_json"
            ));
        }

        if audio_bytes.as_ref().is_none_or(Vec::is_empty) {
            return Err("multipart field 'file' is required".into());
        }

        return Ok(ParsedTranscriptionRequest {
            model,
            audio_bytes,
            pcm: None,
            response_format,
        });
    }

    // Fallback: JSON payload (`{"model": ..., "audio": "<base64>", "pcm": [...]}`).
    let req: OpenAiTranscriptionJsonRequest =
        serde_json::from_slice(body).map_err(|err| format!("invalid JSON body: {err}"))?;
    let response_format = req
        .response_format
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "json".to_owned());

    if !matches!(response_format.as_str(), "json" | "text" | "verbose_json") {
        return Err(format!(
            "unsupported response_format '{response_format}'; supported formats: json, text, verbose_json"
        ));
    }

    let audio_bytes = match req.audio.or(req.file) {
        Some(encoded) => {
            let trimmed = encoded.trim();
            let raw = trimmed
                .split_once(";base64,")
                .map_or(trimmed, |(_, b64)| b64);
            Some(
                BASE64_STANDARD
                    .decode(raw)
                    .map_err(|err| format!("invalid base64 audio payload: {err}"))?,
            )
        }
        None => None,
    };

    if req.pcm.is_none() && audio_bytes.as_ref().is_none_or(Vec::is_empty) {
        return Err("either 'audio'/'file' (base64) or 'pcm' (f32 array) is required".into());
    }

    Ok(ParsedTranscriptionRequest {
        model: req.model,
        audio_bytes,
        pcm: req.pcm,
        response_format,
    })
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    for param in content_type.split(';').skip(1) {
        let trimmed = param.trim();
        if let Some((key, value)) = trimmed.split_once('=')
            && key.trim().eq_ignore_ascii_case("boundary")
        {
            let unquoted = value.trim().trim_matches('"');
            if !unquoted.is_empty() {
                return Some(unquoted.to_owned());
            }
        }
    }
    None
}

fn parse_multipart_parts(body: &[u8], boundary: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
    let delimiter = format!("--{boundary}");
    let delim_bytes = delimiter.as_bytes();
    let mut parts = Vec::new();

    let mut pos = find_subslice(body, delim_bytes)
        .ok_or_else(|| "multipart boundary not found in body".to_owned())?;

    loop {
        pos += delim_bytes.len();
        if body.get(pos..pos + 2) == Some(b"--") {
            break;
        }
        if body.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        } else if body.get(pos) == Some(&b'\n') {
            pos += 1;
        } else {
            return Err("malformed multipart boundary terminator".into());
        }

        let next_rel = find_subslice(&body[pos..], delim_bytes)
            .ok_or_else(|| "unterminated multipart part".to_owned())?;
        let mut part_end = pos + next_rel;
        if part_end >= pos + 2 && &body[part_end - 2..part_end] == b"\r\n" {
            part_end -= 2;
        } else if part_end >= pos + 1 && body[part_end - 1] == b'\n' {
            part_end -= 1;
        }

        let part = &body[pos..part_end];
        let (header_bytes, payload) = if let Some(sep) = find_subslice(part, b"\r\n\r\n") {
            (&part[..sep], &part[sep + 4..])
        } else if let Some(sep) = find_subslice(part, b"\n\n") {
            (&part[..sep], &part[sep + 2..])
        } else {
            return Err("malformed multipart part missing header separator".into());
        };

        let header_str = std::str::from_utf8(header_bytes)
            .map_err(|_| "multipart part headers must be valid UTF-8".to_owned())?;
        if let Some(name) = extract_disposition_name(header_str) {
            parts.push((name, payload.to_vec()));
        }

        pos += next_rel;
    }

    Ok(parts)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_disposition_name(headers: &str) -> Option<String> {
    for line in headers.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if !key.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for param in value.split(';').skip(1) {
            if let Some((pk, pv)) = param.trim().split_once('=')
                && pk.trim().eq_ignore_ascii_case("name")
            {
                let name = pv.trim().trim_matches('"');
                if !name.is_empty() {
                    return Some(name.to_owned());
                }
            }
        }
    }
    None
}

fn decode_audio_to_pcm_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.is_empty() {
        return Err("audio payload is empty".into());
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav_to_mono_f32(bytes);
    }
    if bytes.len() % 2 == 0 {
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            out.push((f32::from(sample) / 32768.0).clamp(-1.0, 1.0));
        }
        return Ok(out);
    }
    Err("unsupported audio format; expected RIFF/WAVE or 16-bit little-endian PCM".into())
}

fn decode_wav_to_mono_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        if offset + chunk_size > bytes.len() {
            return Err("truncated WAV chunk".into());
        }
        let chunk_data = &bytes[offset..offset + chunk_size];
        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err("WAV fmt chunk too short".into());
            }
            audio_format = Some(u16::from_le_bytes([chunk_data[0], chunk_data[1]]));
            channels = Some(u16::from_le_bytes([chunk_data[2], chunk_data[3]]));
            bits_per_sample = Some(u16::from_le_bytes([chunk_data[14], chunk_data[15]]));
        } else if chunk_id == b"data" {
            data_slice = Some(chunk_data);
        }
        offset += chunk_size + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| "WAV missing fmt chunk".to_owned())?;
    let ch = channels.ok_or_else(|| "WAV missing channel count".to_owned())? as usize;
    let bps = bits_per_sample.ok_or_else(|| "WAV missing bits_per_sample".to_owned())?;
    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_owned())?;

    if ch == 0 {
        return Err("WAV channel count must be non-zero".into());
    }

    let bytes_per_sample = (bps as usize) / 8;
    if bytes_per_sample == 0 || !bps.is_multiple_of(8) {
        return Err(format!("unsupported WAV bits_per_sample: {bps}"));
    }
    let frame_bytes = bytes_per_sample * ch;
    if data.len() < frame_bytes {
        return Ok(Vec::new());
    }

    let n_frames = data.len() / frame_bytes;
    let mut out = Vec::with_capacity(n_frames);
    let inv_ch = 1.0 / (ch as f32);

    for frame in data[..n_frames * frame_bytes].chunks_exact(frame_bytes) {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let s = &frame[c * bytes_per_sample..(c + 1) * bytes_per_sample];
            let val = match (fmt, bps) {
                (1, 8) => (f32::from(s[0]) - 128.0) / 128.0,
                (1, 16) => f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0,
                (1, 24) => {
                    let sign = if s[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    let raw = i32::from_le_bytes([s[0], s[1], s[2], sign]);
                    (raw as f32) / 8_388_608.0
                }
                (1, 32) => {
                    let raw = i32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                    (raw as f32) / 2_147_483_648.0
                }
                (3, 32) => {
                    let raw = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                    if raw.is_finite() { raw } else { 0.0 }
                }
                _ => {
                    return Err(format!(
                        "unsupported WAV encoding: format={fmt}, bits_per_sample={bps}"
                    ));
                }
            };
            acc += val;
        }
        out.push((acc * inv_ch).clamp(-1.0, 1.0));
    }

    Ok(out)
}

fn encode_pcm16_le(pcm: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pcm.len() * 2);
    for &sample in pcm {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn encode_pcm_f32_le(pcm: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pcm.len() * 4);
    for &sample in pcm {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

fn encode_wav_pcm16(pcm: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    let sample_rate = sample_rate_hz.max(1);
    let data_bytes = (pcm.len().saturating_mul(2)).min(u32::MAX as usize) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    out.extend_from_slice(&encode_pcm16_le(pcm));
    out
}

// ---------------------------------------------------------------------------
// POST /v1/messages (Anthropic Messages API)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct AnthropicMessagesRequest {
    model: Option<String>,
    max_tokens: Option<u32>,
    system: Option<Value>,
    messages: Option<Vec<AnthropicMessage>>,
    #[serde(default)]
    stream: bool,
    stop_sequences: Option<Vec<String>>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    thinking: Option<Value>,
}

#[derive(Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Value,
}

async fn anthropic_messages(
    State(state): State<FacadeState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: AnthropicMessagesRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                &format!("invalid JSON body: {err}"),
                "invalid_request_error",
            );
        }
    };

    let max_tokens = match req.max_tokens {
        Some(0) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "max_tokens must be greater than 0",
                "invalid_request_error",
            );
        }
        Some(n) => n,
        None => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "max_tokens is required",
                "invalid_request_error",
            );
        }
    };

    let raw_messages = match req.messages.as_deref() {
        Some(msgs) if !msgs.is_empty() => msgs,
        _ => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "messages must be a non-empty array",
                "invalid_request_error",
            );
        }
    };

    let target = match resolve_target_name(&state.manager, req.model.as_deref()) {
        Ok(target) => target,
        Err(TargetResolutionError::BadRequest(msg)) => {
            return anthropic_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
        Err(TargetResolutionError::Manager(err)) => return map_manager_error_anthropic(err),
    };

    let client = match state.manager.llm(target) {
        Ok(client) => client,
        Err(err) => return map_manager_error_anthropic(err),
    };

    let messages = match parse_anthropic_messages(req.system.as_ref(), raw_messages) {
        Ok(msgs) => msgs,
        Err(msg) => {
            return anthropic_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
        }
    };

    let mut llm_req = LlmRequest::from_messages(messages);
    llm_req.max_tokens = Some(max_tokens);
    llm_req.sampling = resolve_optional_sampling(
        req.temperature,
        req.top_p,
        req.top_k,
        None,
        &state.default_sampling,
    );
    llm_req.stop = req.stop_sequences.unwrap_or_default();
    llm_req.enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| t == "enabled");
    llm_req.priority = parse_priority_header(&headers);

    let cancel = palito::slots::CancelFlag::new();
    let stream = match client.generate_stream(llm_req, cancel) {
        Ok(stream) => stream,
        Err(err) => return map_manager_error_anthropic(err),
    };

    let model_id = client.model_id().clone();
    let response_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(model_id.as_str())
        .to_owned();
    let msg_id = format!("msg_{}", NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed));

    if req.stream {
        return attach_model_header(
            anthropic_sse_response(msg_id, response_model, stream),
            &model_id,
        );
    }

    let collected = tokio::task::spawn_blocking(move || stream.collect_text()).await;
    match collected {
        Ok(Ok((text, finish))) => {
            let body = anthropic_message_body(&msg_id, &response_model, &text, finish.as_ref());
            attach_model_header(Json(body).into_response(), &model_id)
        }
        Ok(Err(err)) => map_manager_error_anthropic(err),
        Err(join_err) => anthropic_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("inference task failed: {join_err}"),
            "api_error",
        ),
    }
}

// ---------------------------------------------------------------------------
// Parsing & formatting helpers
// ---------------------------------------------------------------------------

fn parse_openai_messages(raw: &[OpenAiMessage]) -> Result<Vec<Message>, String> {
    let mut out = Vec::with_capacity(raw.len());
    let mut next_image = 0usize;
    for msg in raw {
        let (text, images) = parse_openai_content(msg.content.as_ref(), &mut next_image)?;
        let mut built = Message::new(&msg.role, text);
        built.images = images;
        out.push(built);
    }
    Ok(out)
}

fn parse_openai_content(
    content: Option<&Value>,
    next_image: &mut usize,
) -> Result<(String, Vec<ImageInput>), String> {
    match content {
        None | Some(Value::Null) => Ok((String::new(), Vec::new())),
        Some(Value::String(s)) => Ok((s.clone(), Vec::new())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    Some("image_url") => {
                        let url = part
                            .get("image_url")
                            .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                            .ok_or("image_url part requires url")?;
                        let img = ImageInput::from_url(url)
                            .map_err(|e| format!("invalid image_url: {e}"))?;
                        text.push_str(&image_placeholder(*next_image));
                        *next_image += 1;
                        images.push(img);
                    }
                    _ => {}
                }
            }
            Ok((text, images))
        }
        _ => Err("message content must be a string or array of content parts".into()),
    }
}

fn parse_anthropic_messages(
    system: Option<&Value>,
    raw: &[AnthropicMessage],
) -> Result<Vec<Message>, String> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        match sys {
            Value::String(s) if !s.is_empty() => out.push(Message::system(s.clone())),
            Value::Array(blocks) => {
                let mut combined = String::new();
                for block in blocks {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        if !combined.is_empty() {
                            combined.push('\n');
                        }
                        combined.push_str(t);
                    }
                }
                if !combined.is_empty() {
                    out.push(Message::system(combined));
                }
            }
            _ => {}
        }
    }

    let mut next_image = 0usize;
    for msg in raw {
        let mut text = String::new();
        let mut images = Vec::new();
        match &msg.content {
            Value::String(s) => text.push_str(s),
            Value::Array(blocks) => {
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                text.push_str(t);
                            }
                        }
                        Some("image") => {
                            let source = block
                                .get("source")
                                .ok_or("image block requires source object")?;
                            let media_type = source
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("image/png");
                            let data = source
                                .get("data")
                                .and_then(Value::as_str)
                                .ok_or("image source requires base64 data")?;
                            let data_url = format!("data:{media_type};base64,{data}");
                            let img = ImageInput::from_url(&data_url)
                                .map_err(|e| format!("invalid image block: {e}"))?;
                            text.push_str(&image_placeholder(next_image));
                            next_image += 1;
                            images.push(img);
                        }
                        _ => {}
                    }
                }
            }
            _ => return Err("anthropic message content must be string or array".into()),
        }
        let mut built = Message::new(&msg.role, text);
        built.images = images;
        out.push(built);
    }
    Ok(out)
}

fn parse_stop(stop: Option<&Value>) -> Result<Vec<String>, String> {
    match stop {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| "stop array entries must be strings".into())
            })
            .collect(),
        _ => Err("stop must be a string or array of strings".into()),
    }
}

fn parse_response_format(fmt: Option<&Value>) -> Result<Option<JsonSchema>, String> {
    let Some(fmt) = fmt else {
        return Ok(None);
    };
    match fmt.get("type").and_then(Value::as_str) {
        Some("text") | None => Ok(None),
        Some("json_object") => Ok(Some(JsonSchema::any_object())),
        Some("json_schema") => {
            let schema_val = fmt
                .get("json_schema")
                .and_then(|v| v.get("schema"))
                .ok_or("response_format.json_schema.schema is required")?;
            JsonSchema::new(schema_val.clone())
                .map(Some)
                .map_err(|e| e.to_string())
        }
        Some(other) => Err(format!("unsupported response_format type '{other}'")),
    }
}

fn resolve_optional_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    base: &Sampling,
) -> Option<Sampling> {
    if temperature.is_none() && top_p.is_none() && top_k.is_none() && min_p.is_none() {
        return None;
    }
    let mut s = base.clone();
    if let Some(t) = temperature {
        s.temperature = t;
    }
    if let Some(p) = top_p {
        s.top_p = p;
    }
    if let Some(k) = top_k {
        s.top_k = k;
    }
    if let Some(m) = min_p {
        s.min_p = m;
    }
    Some(s)
}

fn finish_reason_openai(reason: Option<FinishReason>) -> &'static str {
    match reason {
        Some(FinishReason::Length) => "length",
        _ => "stop",
    }
}

fn finish_reason_anthropic(reason: Option<FinishReason>) -> &'static str {
    match reason {
        Some(FinishReason::Length) => "max_tokens",
        _ => "end_turn",
    }
}

fn openai_chat_body(id: &str, model: &str, text: &str, finish: Option<&LlmFinish>) -> Value {
    let prompt_tokens = finish.map_or(0, |f| f.prompt_tokens);
    let completion_tokens = finish.map_or(0, |f| f.generated_tokens);
    json!({
        "id": id,
        "object": "chat.completion",
        "created": unix_seconds(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": text,
            },
            "finish_reason": finish_reason_openai(finish.map(|f| f.finish_reason)),
            "logprobs": null,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    })
}

fn openai_completion_body(id: &str, model: &str, text: &str, finish: Option<&LlmFinish>) -> Value {
    let prompt_tokens = finish.map_or(0, |f| f.prompt_tokens);
    let completion_tokens = finish.map_or(0, |f| f.generated_tokens);
    json!({
        "id": id,
        "object": "text_completion",
        "created": unix_seconds(),
        "model": model,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": finish_reason_openai(finish.map(|f| f.finish_reason)),
            "logprobs": null,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    })
}

fn anthropic_message_body(id: &str, model: &str, text: &str, finish: Option<&LlmFinish>) -> Value {
    let input_tokens = finish.map_or(0, |f| f.prompt_tokens);
    let output_tokens = finish.map_or(0, |f| f.generated_tokens);
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{
            "type": "text",
            "text": text,
        }],
        "stop_reason": finish_reason_anthropic(finish.map(|f| f.finish_reason)),
        "stop_sequence": null,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
    })
}

fn openai_sse_response(
    id: String,
    model: String,
    is_chat: bool,
    mut llm_stream: palito::manager::LlmStream,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(32);
    tokio::task::spawn_blocking(move || {
        let created = unix_seconds();
        let object = if is_chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        while let Some(ev) = llm_stream.next_event() {
            match ev {
                LlmStreamEvent::Chunk(chunk) => {
                    let payload = if is_chat {
                        json!({
                            "id": id,
                            "object": object,
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": chunk.text },
                                "finish_reason": null,
                            }]
                        })
                    } else {
                        json!({
                            "id": id,
                            "object": object,
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "text": chunk.text,
                                "finish_reason": null,
                            }]
                        })
                    };
                    if tx
                        .blocking_send(Ok(SseEvent::default().data(payload.to_string())))
                        .is_err()
                    {
                        llm_stream.cancel();
                        return;
                    }
                }
                LlmStreamEvent::Finished(finish) => {
                    let payload = json!({
                        "id": id,
                        "object": object,
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason_openai(Some(finish.finish_reason)),
                        }]
                    });
                    let _ = tx.blocking_send(Ok(SseEvent::default().data(payload.to_string())));
                    let _ = tx.blocking_send(Ok(SseEvent::default().data("[DONE]")));
                    return;
                }
                LlmStreamEvent::Error(err) => {
                    let payload = json!({
                        "error": { "message": err.to_string(), "type": "server_error" }
                    });
                    let _ = tx.blocking_send(Ok(SseEvent::default().data(payload.to_string())));
                    return;
                }
            }
        }
    });

    let body = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn anthropic_sse_response(
    id: String,
    model: String,
    mut llm_stream: palito::manager::LlmStream,
) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(32);
    tokio::task::spawn_blocking(move || {
        let start = json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": { "input_tokens": 0, "output_tokens": 0 },
            }
        });
        if tx
            .blocking_send(Ok(SseEvent::default()
                .event("message_start")
                .data(start.to_string())))
            .is_err()
        {
            llm_stream.cancel();
            return;
        }
        let block_start = json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "" }
        });
        let _ = tx.blocking_send(Ok(SseEvent::default()
            .event("content_block_start")
            .data(block_start.to_string())));

        while let Some(ev) = llm_stream.next_event() {
            match ev {
                LlmStreamEvent::Chunk(chunk) => {
                    let delta = json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": { "type": "text_delta", "text": chunk.text }
                    });
                    if tx
                        .blocking_send(Ok(SseEvent::default()
                            .event("content_block_delta")
                            .data(delta.to_string())))
                        .is_err()
                    {
                        llm_stream.cancel();
                        return;
                    }
                }
                LlmStreamEvent::Finished(finish) => {
                    let block_stop = json!({ "type": "content_block_stop", "index": 0 });
                    let _ = tx.blocking_send(Ok(SseEvent::default()
                        .event("content_block_stop")
                        .data(block_stop.to_string())));
                    let msg_delta = json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": finish_reason_anthropic(Some(finish.finish_reason)),
                            "stop_sequence": null,
                        },
                        "usage": { "output_tokens": finish.generated_tokens }
                    });
                    let _ = tx.blocking_send(Ok(SseEvent::default()
                        .event("message_delta")
                        .data(msg_delta.to_string())));
                    let msg_stop = json!({ "type": "message_stop" });
                    let _ = tx.blocking_send(Ok(SseEvent::default()
                        .event("message_stop")
                        .data(msg_stop.to_string())));
                    return;
                }
                LlmStreamEvent::Error(err) => {
                    let err_ev = json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": err.to_string() }
                    });
                    let _ = tx.blocking_send(Ok(SseEvent::default()
                        .event("error")
                        .data(err_ev.to_string())));
                    return;
                }
            }
        }
    });

    let body = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
