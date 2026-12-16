#[path = "../src/server/facade.rs"]
mod facade;

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use palito::audio::{AudioFrame, SttTranscript, TtsRequest};
use palito::engine::FinishReason;
use palito::manager::{
    AudioStreamSender, EngineFactory, EvictableModel, LlmChunk, LlmFinish, LlmRequest,
    LlmStreamSender, ManagedEngine, ModelCapabilities, ModelId, ModelKind, ModelManager,
    ModelSpec, ResidencyPolicy, ResolvedManifest, RoleId, RuntimeConfig, VramArbiter,
};
use palito::slots::CancelFlag;
use serde_json::{Value, json};

struct MockEngine {
    model_id: ModelId,
    kind: ModelKind,
    capabilities: ModelCapabilities,
    calls: Arc<Mutex<Vec<(String, String)>>>,
}

impl EvictableModel for MockEngine {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for MockEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        self.kind
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    fn generate_llm_stream(
        &self,
        request: LlmRequest,
        cancel: CancelFlag,
        tx: &LlmStreamSender,
    ) -> palito::Result<LlmFinish> {
        if cancel.is_cancelled() {
            return Err(palito::Error::Cancelled);
        }
        let summary = if !request.messages.is_empty() {
            request
                .messages
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default()
        } else {
            request.prompt.clone()
        };
        self.calls
            .lock()
            .unwrap()
            .push((self.model_id.as_str().to_owned(), summary.clone()));

        tx.send_chunk(LlmChunk {
            text: format!("ok:{}:{summary}", self.model_id.as_str()),
            token_id: Some(1),
        })?;

        Ok(LlmFinish {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 4,
            cached_tokens: 0,
            generated_tokens: 2,
            ttft_ns: 1_000,
            tokens_per_second: 500.0,
        })
    }

    fn transcribe_stt(
        &self,
        pcm: &[f32],
        _use_cpu: bool,
        cancel: CancelFlag,
    ) -> palito::Result<SttTranscript> {
        if cancel.is_cancelled() {
            return Err(palito::Error::Cancelled);
        }
        self.calls
            .lock()
            .unwrap()
            .push((self.model_id.as_str().to_owned(), format!("stt:{}", pcm.len())));
        Ok(SttTranscript {
            text: format!("transcribed:{}:{}", self.model_id.as_str(), pcm.len()),
            token_ids: vec![1, 2, 3],
            encoder_frames: 4,
        })
    }

    fn synthesize_tts_stream(
        &self,
        request: TtsRequest,
        _use_cpu: bool,
        cancel: CancelFlag,
        tx: &AudioStreamSender,
    ) -> palito::Result<()> {
        if cancel.is_cancelled() {
            return Err(palito::Error::Cancelled);
        }
        self.calls
            .lock()
            .unwrap()
            .push((self.model_id.as_str().to_owned(), format!("tts:{}", request.text)));
        let samples: Vec<f32> = (0..160)
            .map(|i| ((i as f32) * 0.1).sin() * 0.5)
            .collect();
        tx.send_frame(AudioFrame::new(24_000, samples))?;
        Ok(())
    }

    fn tts_sample_rate_hz(&self) -> u32 {
        24_000
    }
}

fn multi_role_manifest() -> ResolvedManifest {
    let mut models = BTreeMap::new();
    models.insert(
        ModelId::from("vlm_4b"),
        ModelSpec {
            kind: ModelKind::Vlm,
            source: "file:///tmp/vlm_4b.gguf".into(),
            format: None,
            mmproj: None,
            vocoder: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("text_only"),
        ModelSpec {
            kind: ModelKind::Llm,
            source: "file:///tmp/text_only.gguf".into(),
            format: None,
            mmproj: None,
            vocoder: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("stt_small"),
        ModelSpec {
            kind: ModelKind::Stt,
            source: "file:///tmp/stt_small.bin".into(),
            format: None,
            mmproj: None,
            vocoder: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("tts_small"),
        ModelSpec {
            kind: ModelKind::Tts,
            source: "file:///tmp/tts_small.bin".into(),
            format: None,
            mmproj: None,
            vocoder: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );

    let mut roles = BTreeMap::new();
    roles.insert(RoleId::from("grounder"), ModelId::from("vlm_4b"));
    roles.insert(RoleId::from("planner"), ModelId::from("vlm_4b"));
    roles.insert(RoleId::from("assistant"), ModelId::from("text_only"));
    roles.insert(RoleId::from("stt"), ModelId::from("stt_small"));
    roles.insert(RoleId::from("tts"), ModelId::from("tts_small"));

    ResolvedManifest {
        manifest_version: 1,
        profile: Some("test_profile".into()),
        runtime: RuntimeConfig::default(),
        models,
        roles,
    }
}

fn mock_factory(calls: Arc<Mutex<Vec<(String, String)>>>) -> EngineFactory {
    Arc::new(move |id, spec| {
        Ok(Arc::new(MockEngine {
            model_id: id.clone(),
            kind: spec.kind,
            capabilities: spec.effective_capabilities(),
            calls: Arc::clone(&calls),
        }))
    })
}

fn build_test_manager() -> (Arc<ModelManager>, Arc<Mutex<Vec<(String, String)>>>) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let arbiter = Arc::new(VramArbiter::new(0, 0));
    let manager = ModelManager::from_manifest_with_factory(
        multi_role_manifest(),
        arbiter,
        mock_factory(Arc::clone(&calls)),
    )
    .expect("manager creation should succeed");
    (manager, calls)
}

fn spawn_tcp_server(manager: Arc<ModelManager>) -> (u16, tokio::sync::oneshot::Sender<()>, std::thread::JoinHandle<()>) {
    let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    std_listener.set_nonblocking(true).unwrap();
    let port = std_listener.local_addr().unwrap().port();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();

    let handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let app = facade::build_router(facade::FacadeState::new(manager));
            let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await
                .unwrap();
        });
    });

    (port, tx, handle)
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (u16, String, Value) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let body_str = body.map(|b| b.to_string()).unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_str}",
        body_str.len()
    )
    .unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body_part) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head[9..12].parse().expect("valid status code");
    let parsed: Value = serde_json::from_str(body_part).expect("valid JSON body");
    (status, head.to_owned(), parsed)
}

#[test]
fn test_http_model_field_resolves_role_and_model_id() {
    let (manager, calls) = build_test_manager();
    let (port, shutdown, handle) = spawn_tcp_server(Arc::clone(&manager));

    // 1. Bare role name: "model": "grounder" -> routes to vlm_4b
    let (status, head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "grounder",
            "messages": [{"role": "user", "content": "locate button"}]
        })),
    );
    assert_eq!(status, 200, "body={body}");
    assert!(
        head.to_ascii_lowercase().contains("x-palito-model-id: vlm_4b"),
        "expected x-palito-model-id header, got:\n{head}"
    );
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "ok:vlm_4b:locate button"
    );

    // 2. Explicit role prefix: "model": "role:grounder" -> routes to vlm_4b
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "role:grounder",
            "messages": [{"role": "user", "content": "locate icon"}]
        })),
    );
    assert_eq!(status, 200, "body={body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "ok:vlm_4b:locate icon"
    );

    // 3. Direct ModelId: "model": "vlm_4b" -> routes to vlm_4b
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "vlm_4b",
            "messages": [{"role": "user", "content": "direct call"}]
        })),
    );
    assert_eq!(status, 200, "body={body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "ok:vlm_4b:direct call"
    );

    // Deduplication check: vlm_4b was loaded physically only once across all 3 aliases.
    assert_eq!(manager.physical_load_count(&ModelId::from("vlm_4b")), 1);

    // 4. Anthropic /v1/messages also resolves "role:grounder"
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "role:grounder",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "anthropic ping"}]
        })),
    );
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["text"], "ok:vlm_4b:anthropic ping");

    // 5. Unknown model -> 404 Not Found
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "does_not_exist",
            "messages": [{"role": "user", "content": "hello"}]
        })),
    );
    assert_eq!(status, 404, "expected 404 for unknown model, got body={body}");
    assert_eq!(body["error"]["type"], "not_found_error");

    // 6. Unknown role -> 404 Not Found
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "role:no_such_role",
            "messages": [{"role": "user", "content": "hello"}]
        })),
    );
    assert_eq!(status, 404, "expected 404 for unknown role, got body={body}");
    assert_eq!(body["error"]["type"], "not_found_error");

    // 7. Anthropic unknown model -> 404 Not Found
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "missing_model",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hello"}]
        })),
    );
    assert_eq!(status, 404, "expected 404 on /v1/messages, got body={body}");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "not_found_error");

    // 8. Capability mismatch: non-text STT model on /v1/chat/completions -> 400 Bad Request
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "stt",
            "messages": [{"role": "user", "content": "hello"}]
        })),
    );
    assert_eq!(
        status, 400,
        "expected 400 for text capability mismatch, got body={body}"
    );
    assert_eq!(body["error"]["type"], "invalid_request_error");

    // 9. Capability mismatch: vision input sent to text-only model -> 400 Bad Request
    // 1x1 transparent PNG in base64
    let png_1x1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "assistant",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_1x1}")}}
                ]
            }]
        })),
    );
    assert_eq!(
        status, 400,
        "expected 400 for vision capability mismatch, got body={body}"
    );
    assert_eq!(body["error"]["type"], "invalid_request_error");

    // Verify all 4 successful calls hit vlm_4b.
    let recorded = calls.lock().unwrap();
    assert_eq!(recorded.len(), 4);
    assert!(recorded.iter().all(|(m, _)| m == "vlm_4b"));

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_v1_models_lists_roles_and_models() {
    let (manager, _calls) = build_test_manager();
    let (port, shutdown, handle) = spawn_tcp_server(manager);

    let (status, _head, body) = http_request(port, "GET", "/v1/models", None);
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["object"], "list");

    let data = body["data"].as_array().expect("data must be array");
    let ids: Vec<&str> = data
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .collect();

    // Physical models present
    assert!(ids.contains(&"vlm_4b"), "ids={ids:?}");
    assert!(ids.contains(&"text_only"), "ids={ids:?}");
    assert!(ids.contains(&"stt_small"), "ids={ids:?}");

    // Role entries present
    assert!(ids.contains(&"role:grounder"), "ids={ids:?}");
    assert!(ids.contains(&"role:planner"), "ids={ids:?}");
    assert!(ids.contains(&"role:assistant"), "ids={ids:?}");
    assert!(ids.contains(&"role:stt"), "ids={ids:?}");

    // Role entry metadata points to bound physical model
    let grounder_entry = data
        .iter()
        .find(|e| e["id"] == "role:grounder")
        .expect("role:grounder entry");
    assert_eq!(grounder_entry["entry_type"], "role");
    assert_eq!(grounder_entry["role"], "grounder");
    assert_eq!(grounder_entry["target_model"], "vlm_4b");
    assert_eq!(grounder_entry["capabilities"]["vision"], true);

    // Top-level roles map
    assert_eq!(body["roles"]["grounder"], "vlm_4b");
    assert_eq!(body["roles"]["assistant"], "text_only");
    assert_eq!(body["roles"]["stt"], "stt_small");

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[cfg(unix)]
#[test]
fn test_uds_listener_serves_role_routed_requests() {
    use std::os::unix::net::UnixStream;

    let (manager, _calls) = build_test_manager();
    let sock_dir = std::path::PathBuf::from("/tmp/opencode");
    let _ = std::fs::create_dir_all(&sock_dir);
    let sock_path = sock_dir.join(format!("palito-uds-test-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);

    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
    let sock_clone = sock_path.clone();

    let handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let app = facade::build_router(facade::FacadeState::new(manager));
            let listener = tokio::net::UnixListener::bind(&sock_clone).unwrap();
            let _ = ready_tx.send(());
            facade::serve_uds(app, listener, async {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });
    });

    ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();

    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let body_str = json!({
        "model": "role:grounder",
        "messages": [{"role": "user", "content": "via uds"}]
    })
    .to_string();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_str}",
        body_str.len()
    )
    .unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body_part) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head[9..12].parse().unwrap();
    let parsed: Value = serde_json::from_str(body_part).unwrap();

    assert_eq!(status, 200, "body={parsed}");
    assert_eq!(
        parsed["choices"][0]["message"]["content"],
        "ok:vlm_4b:via uds"
    );

    let _ = tx.send(());
    handle.join().unwrap();
    let _ = std::fs::remove_file(&sock_path);
}

#[test]
fn test_single_model_manifest_synthesis_allows_omitted_model_field() {
    let manifest = facade::synthesize_single_model_manifest(
        "qwen3-8b",
        std::path::Path::new("/tmp/qwen3-8b.gguf"),
        false,
        Some("cpu"),
        Some(4096),
        0,
    );
    let calls = Arc::new(Mutex::new(Vec::new()));
    let arbiter = Arc::new(VramArbiter::new(0, 0));
    let manager = ModelManager::from_manifest_with_factory(
        manifest,
        arbiter,
        mock_factory(Arc::clone(&calls)),
    )
    .unwrap();

    let (port, shutdown, handle) = spawn_tcp_server(manager);
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "messages": [{"role": "user", "content": "no model field"}]
        })),
    );
    assert_eq!(status, 200, "body={body}");
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "ok:qwen3-8b:no model field"
    );

    let _ = shutdown.send(());
    handle.join().unwrap();
}

fn http_request_raw(
    port: u16,
    method: &str,
    path: &str,
    content_type: &str,
    body: &[u8],
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let header = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).unwrap();
    stream.write_all(body).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("valid HTTP response");
    let head = String::from_utf8_lossy(&raw[..sep]).into_owned();
    let body_bytes = raw[sep + 4..].to_vec();
    let status: u16 = head[9..12].parse().expect("valid status code");
    (status, head, body_bytes)
}

fn build_test_wav_pcm16(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn build_multipart_transcription(boundary: &str, model: &str, wav: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"model\"\r\n\r\n",
    );
    body.extend_from_slice(model.as_bytes());
    body.extend_from_slice(b"\r\n");
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

#[test]
fn test_audio_transcriptions_resolves_role_and_returns_text() {
    let (manager, calls) = build_test_manager();
    let (port, shutdown, handle) = spawn_tcp_server(Arc::clone(&manager));

    let wav = build_test_wav_pcm16(16_000, &[0, 1000, -1000, 2000, -2000, 500]);
    let boundary = "palito-test-boundary-123";
    let multipart_body = build_multipart_transcription(boundary, "role:stt", &wav);
    let content_type = format!("multipart/form-data; boundary={boundary}");

    // 1. Explicit role prefix: "role:stt" -> stt_small
    let (status, head, raw_body) = http_request_raw(
        port,
        "POST",
        "/v1/audio/transcriptions",
        &content_type,
        &multipart_body,
    );
    let body: Value = serde_json::from_slice(&raw_body)
        .unwrap_or_else(|e| panic!("invalid JSON ({e}): {}", String::from_utf8_lossy(&raw_body)));
    assert_eq!(status, 200, "body={body}");
    assert!(
        head.to_ascii_lowercase()
            .contains("x-palito-model-id: stt_small"),
        "expected x-palito-model-id header, got:\n{head}"
    );
    assert_eq!(body["text"], "transcribed:stt_small:6");

    // 2. Bare role name: "stt" -> stt_small
    let multipart_bare = build_multipart_transcription(boundary, "stt", &wav);
    let (status, _head, raw_body) = http_request_raw(
        port,
        "POST",
        "/v1/audio/transcriptions",
        &content_type,
        &multipart_bare,
    );
    let body: Value = serde_json::from_slice(&raw_body).unwrap();
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["text"], "transcribed:stt_small:6");

    // Physical model deduplication check
    assert_eq!(manager.physical_load_count(&ModelId::from("stt_small")), 1);
    let recorded = calls.lock().unwrap();
    assert_eq!(recorded.len(), 2);
    assert!(recorded.iter().all(|(m, _)| m == "stt_small"));

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_audio_speech_resolves_role_and_returns_wav_and_pcm() {
    let (manager, calls) = build_test_manager();
    let (port, shutdown, handle) = spawn_tcp_server(Arc::clone(&manager));

    // 1. WAV response via "role:tts"
    let payload = json!({
        "model": "role:tts",
        "input": "hello from palito",
        "voice": "af_heart",
        "response_format": "wav",
        "speed": 1.0
    })
    .to_string();
    let (status, head, wav_bytes) = http_request_raw(
        port,
        "POST",
        "/v1/audio/speech",
        "application/json",
        payload.as_bytes(),
    );
    assert_eq!(
        status,
        200,
        "body={}",
        String::from_utf8_lossy(&wav_bytes)
    );
    assert!(
        head.to_ascii_lowercase()
            .contains("x-palito-model-id: tts_small"),
        "expected x-palito-model-id header, got:\n{head}"
    );
    assert!(
        head.to_ascii_lowercase().contains("content-type: audio/wav"),
        "expected audio/wav content-type, got:\n{head}"
    );
    assert_eq!(wav_bytes.len(), 44 + 160 * 2);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    // 2. Raw PCM response via bare role "tts"
    let payload_pcm = json!({
        "model": "tts",
        "input": "raw pcm output",
        "response_format": "pcm"
    })
    .to_string();
    let (status, head, pcm_bytes) = http_request_raw(
        port,
        "POST",
        "/v1/audio/speech",
        "application/json",
        payload_pcm.as_bytes(),
    );
    assert_eq!(status, 200);
    assert!(
        head.to_ascii_lowercase().contains("content-type: audio/pcm"),
        "expected audio/pcm content-type, got:\n{head}"
    );
    assert_eq!(pcm_bytes.len(), 160 * 2);

    assert_eq!(manager.physical_load_count(&ModelId::from("tts_small")), 1);
    let recorded = calls.lock().unwrap();
    assert_eq!(recorded.len(), 2);
    assert!(recorded.iter().all(|(m, _)| m == "tts_small"));

    let _ = shutdown.send(());
    handle.join().unwrap();
}

#[test]
fn test_audio_endpoints_reject_incompatible_role_with_400_capability_mismatch() {
    let (manager, _calls) = build_test_manager();
    let (port, shutdown, handle) = spawn_tcp_server(manager);

    // 1. LLM/VLM role "planner" sent to /v1/audio/speech -> 400 capability_mismatch
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": "planner",
            "input": "should fail"
        })),
    );
    assert_eq!(status, 400, "body={body}");
    assert_eq!(body["error"]["code"], "capability_mismatch");

    // 2. STT role "role:stt" sent to /v1/audio/speech -> 400 capability_mismatch
    let (status, _head, body) = http_request(
        port,
        "POST",
        "/v1/audio/speech",
        Some(json!({
            "model": "role:stt",
            "input": "should fail"
        })),
    );
    assert_eq!(status, 400, "body={body}");
    assert_eq!(body["error"]["code"], "capability_mismatch");

    // 3. LLM/VLM role "planner" sent to /v1/audio/transcriptions -> 400 capability_mismatch
    let wav = build_test_wav_pcm16(16_000, &[0, 500, -500, 1000]);
    let boundary = "palito-mismatch-boundary";
    let multipart_planner = build_multipart_transcription(boundary, "planner", &wav);
    let content_type = format!("multipart/form-data; boundary={boundary}");
    let (status, _head, raw_body) = http_request_raw(
        port,
        "POST",
        "/v1/audio/transcriptions",
        &content_type,
        &multipart_planner,
    );
    let body: Value = serde_json::from_slice(&raw_body).unwrap();
    assert_eq!(status, 400, "body={body}");
    assert_eq!(body["error"]["code"], "capability_mismatch");

    // 4. TTS role "role:tts" sent to /v1/audio/transcriptions -> 400 capability_mismatch
    let multipart_tts = build_multipart_transcription(boundary, "role:tts", &wav);
    let (status, _head, raw_body) = http_request_raw(
        port,
        "POST",
        "/v1/audio/transcriptions",
        &content_type,
        &multipart_tts,
    );
    let body: Value = serde_json::from_slice(&raw_body).unwrap();
    assert_eq!(status, 400, "body={body}");
    assert_eq!(body["error"]["code"], "capability_mismatch");

    let _ = shutdown.send(());
    handle.join().unwrap();
}
