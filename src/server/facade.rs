//! Thin HTTP/UDS server facade over `Arc<ModelManager>`.
//!
//! Routes OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and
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
use futures_util::stream;
use palito::{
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
        ManagerError::CapabilityMismatch { .. } => openai_error(
            StatusCode::BAD_REQUEST,
            &err.to_string(),
            "invalid_request_error",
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
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let body = json!({
        "error": {
            "message": message,
            "type": kind,
        }
    });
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
