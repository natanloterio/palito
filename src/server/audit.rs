//! Optional JSONL API audit middleware (`--log-file <PATH>` / `PALITO_LOG_FILE`).
//!
//! Records every `/v1/*` request and response as one JSON line, including
//! streaming SSE replies (passed through with zero buffering latency and
//! flushed on completion or client abort). Authorization headers are never
//! logged.

use super::{BODY_LIMIT_BYTES, AppState};
use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::header,
    middleware::Next,
    response::Response,
};
use futures_util::Stream;
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// Cap raw SSE bytes retained per stream so runaway generations cannot blow RAM.
const MAX_SSE_CAPTURE_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct ApiLogger {
    writer: Arc<Mutex<BufWriter<File>>>,
}

impl ApiLogger {
    pub(super) fn open(path: &Path) -> palito::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            writer: Arc::new(Mutex::new(BufWriter::new(file))),
        })
    }

    fn write_record(&self, record: &Value) {
        if let Ok(mut guard) = self.writer.lock() {
            let _ = serde_json::to_writer(&mut *guard, record);
            let _ = guard.write_all(b"\n");
            let _ = guard.flush();
        }
    }
}

fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn decode_body(bytes: &[u8]) -> Value {
    if bytes.is_empty() {
        return Value::Null;
    }
    serde_json::from_slice(bytes)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(bytes).into_owned()))
}

pub(super) async fn middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let Some(logger) = state.api_log.clone() else {
        return next.run(request).await;
    };
    let started = Instant::now();
    let ts_unix_ms = unix_millis();
    let method = request.method().to_string();
    let path = request.uri().path().to_owned();

    let (parts, body) = request.into_parts();
    let req_bytes = match axum::body::to_bytes(body, BODY_LIMIT_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => Bytes::new(),
    };
    let req_value = decode_body(&req_bytes);
    let request = Request::from_parts(parts, Body::from(req_bytes));

    let response = next.run(request).await;
    let status = response.status().as_u16();
    let is_sse = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));

    let (res_parts, res_body) = response.into_parts();
    if is_sse {
        let inner = Box::pin(res_body.into_data_stream());
        let tap = SseTapStream {
            inner,
            logger,
            meta: Some(StreamMeta {
                ts_unix_ms,
                started,
                method,
                path,
                status,
                request: req_value,
            }),
            buf: Vec::new(),
            truncated: false,
            completed: false,
        };
        return Response::from_parts(res_parts, Body::from_stream(tap));
    }

    let res_bytes = match axum::body::to_bytes(res_body, BODY_LIMIT_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => Bytes::new(),
    };
    let res_value = decode_body(&res_bytes);
    logger.write_record(&json!({
        "ts_unix_ms": ts_unix_ms,
        "method": method,
        "path": path,
        "status": status,
        "stream": false,
        "completed": true,
        "duration_ms": started.elapsed().as_millis() as u64,
        "request": req_value,
        "response": res_value,
    }));
    Response::from_parts(res_parts, Body::from(res_bytes))
}

struct StreamMeta {
    ts_unix_ms: u64,
    started: Instant,
    method: String,
    path: String,
    status: u16,
    request: Value,
}

struct SseTapStream {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, axum::Error>> + Send>>,
    logger: ApiLogger,
    meta: Option<StreamMeta>,
    buf: Vec<u8>,
    truncated: bool,
    completed: bool,
}

impl SseTapStream {
    fn flush_log(&mut self) {
        let Some(meta) = self.meta.take() else {
            return;
        };
        let summary = summarize_sse(&self.buf, self.truncated);
        self.logger.write_record(&json!({
            "ts_unix_ms": meta.ts_unix_ms,
            "method": meta.method,
            "path": meta.path,
            "status": meta.status,
            "stream": true,
            "completed": self.completed,
            "duration_ms": meta.started.elapsed().as_millis() as u64,
            "request": meta.request,
            "response": summary,
        }));
    }
}

impl Stream for SseTapStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                if this.buf.len() < MAX_SSE_CAPTURE_BYTES {
                    let take = (MAX_SSE_CAPTURE_BYTES - this.buf.len()).min(chunk.len());
                    this.buf.extend_from_slice(&chunk[..take]);
                    if take < chunk.len() {
                        this.truncated = true;
                    }
                } else {
                    this.truncated = true;
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                this.flush_log();
                Poll::Ready(Some(Err(err)))
            }
            Poll::Ready(None) => {
                this.completed = true;
                this.flush_log();
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for SseTapStream {
    fn drop(&mut self) {
        self.flush_log();
    }
}

/// Reassembles OpenAI SSE `data: {...}` chunks into a compact summary for review.
fn summarize_sse(raw: &[u8], truncated: bool) -> Value {
    let text = String::from_utf8_lossy(raw);
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Value> = None;
    let mut tool_calls: Vec<(String, String, String)> = Vec::new();
    let mut chunks = 0u64;

    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let Ok(obj) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        chunks += 1;
        if let Some(u) = obj.get("usage")
            && !u.is_null()
        {
            usage = Some(u.clone());
        }
        let Some(choice) = obj.get("choices").and_then(Value::as_array).and_then(|a| a.first()) else {
            continue;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            finish_reason = Some(fr.to_owned());
        }
        if let Some(t) = choice.get("text").and_then(Value::as_str) {
            content.push_str(t);
        }
        let Some(delta) = choice.get("delta") else {
            continue;
        };
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            content.push_str(c);
        }
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(r);
        }
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                while tool_calls.len() <= idx {
                    tool_calls.push((String::new(), String::new(), String::new()));
                }
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    tool_calls[idx].0 = id.to_owned();
                }
                if let Some(func) = call.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        tool_calls[idx].1.push_str(name);
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        tool_calls[idx].2.push_str(args);
                    }
                }
            }
        }
    }

    let calls_json: Vec<Value> = tool_calls
        .into_iter()
        .map(|(id, name, arguments)| {
            json!({
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            })
        })
        .collect();

    let mut out = json!({
        "chunks": chunks,
        "finish_reason": finish_reason,
        "content": content,
        "truncated": truncated,
    });
    if !reasoning.is_empty() {
        out["reasoning_content"] = json!(reasoning);
    }
    if !calls_json.is_empty() {
        out["tool_calls"] = json!(calls_json);
    }
    if let Some(u) = usage {
        out["usage"] = u;
    }
    out
}
