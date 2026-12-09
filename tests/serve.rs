//! `palito serve` end to end on the CPU backend (needs
//! models/SmolLM2-135M-Instruct-Q4_K_M.gguf from scripts/download_model.py).

use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    process::{Child, Command, Stdio},
    time::Duration,
};

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

const SMOL_MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/SmolLM2-135M-Instruct-Q4_K_M.gguf");

fn start(port: u16, extra: &[&str]) -> Server {
    launch(port, &["--backend", "cpu", "--context", "512", "--model", SMOL_MODEL], extra)
}

fn launch(port: u16, model_args: &[&str], extra: &[&str]) -> Server {
    let mut child = Command::new(env!("CARGO_BIN_EXE_palito"))
        .arg("serve")
        .args(model_args)
        .args(["--port", &port.to_string()])
        .args(extra)
        .env_remove("PALITO_API_KEY")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    loop {
        let line = lines.next().expect("server exited").unwrap();
        if line.starts_with("Serving") {
            break;
        }
    }
    // Keep draining stderr so the server never blocks on a full pipe.
    std::thread::spawn(move || lines.for_each(drop));
    Server { child, port }
}

/// Minimal HTTP/1.1 request; returns (status, body).
fn request(server: &Server, method: &str, path: &str, body: Option<Value>, key: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status = response[9..12].parse().unwrap();
    let body = response.split_once("\r\n\r\n").map_or("", |(_, b)| b).to_owned();
    (status, body)
}

/// Leaves a tool call stream after its first call delta; the next request
/// must still be answered.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU and PALITO_TOOL_MODEL (a Qwen3 GGUF)"]
fn client_disconnect_during_a_call_frees_the_engine() {
    let model = std::env::var("PALITO_TOOL_MODEL").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf").into()
    });
    let server = launch(18471, &["--backend", "cuda", "--context", "4096", "--model", &model], &[]);
    let tool = json!({"type": "function", "function": {"name": "weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}});
    let body = json!({
        "messages": [{"role": "user", "content": "Tempo no Rio?"}],
        "tools": [tool], "tool_choice": "required", "max_tokens": 2000, "stream": true,
        "chat_template_kwargs": {"enable_thinking": false},
    })
    .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    while !line.contains("tool_calls") {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0, "stream ended without a call");
    }
    drop(reader);
    let next = json!({"messages": [{"role": "user", "content": "Oi"}], "max_tokens": 4});
    let started = std::time::Instant::now();
    let (status, _) = request(&server, "POST", "/v1/chat/completions", Some(next), None);
    assert_eq!(status, 200);
    assert!(started.elapsed() < Duration::from_secs(30));
}

#[test]
fn parallel_on_cpu_fails_at_startup() {
    let output = Command::new(env!("CARGO_BIN_EXE_palito"))
        .args(["serve", "--backend", "cpu", "--model", SMOL_MODEL, "--parallel", "2"])
        .env_remove("PALITO_API_KEY")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("requires the CUDA backend"), "{message}");
}

#[cfg(feature = "cuda")]
fn slot_server(port: u16, context: &str, extra: &[&str]) -> Server {
    let model = std::env::var("PALITO_SLOT_MODEL").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf").into()
    });
    launch(port, &["--backend", "cuda", "--context", context, "--model", &model], extra)
}

/// Sends a request and returns the open connection without reading the reply.
#[cfg(feature = "cuda")]
fn send_only(server: &Server, body: &Value) -> TcpStream {
    let body = body.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        stream,
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    stream
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn health_reports_slots_and_slot_context() {
    let server = slot_server(18472, "4096", &["--parallel", "4"]);
    let (_, body) = request(&server, "GET", "/health", None, None);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["slots"], 4);
    assert_eq!(health["context_tokens"], 1024);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn queue_limit_is_exact_with_all_slots_busy() {
    let server = slot_server(18473, "8192", &["--parallel", "2", "--queue", "1"]);
    let counting: String = (1..40).map(|n| format!("{n}, ")).collect();
    let long = json!({"prompt": counting, "max_tokens": 3000, "stream": true});
    let mut accepted = Vec::new();
    for _ in 0..3 {
        accepted.push(send_only(&server, &long));
        std::thread::sleep(Duration::from_millis(150));
    }
    let mut refused = send_only(&server, &long);
    let mut response = String::new();
    refused.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 503"), "{response}");
    assert!(response.to_lowercase().contains("retry-after"));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn burst_up_to_slots_plus_queue_all_succeed() {
    let server = slot_server(18474, "4096", &["--parallel", "8", "--queue", "1"]);
    let port = server.port;
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(9));
    let body = json!({"prompt": "The capital of France is", "max_tokens": 4}).to_string();
    let handles: Vec<_> = (0..9)
        .map(|_| {
            let barrier = barrier.clone();
            let body = body.clone();
            std::thread::spawn(move || {
                let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
                barrier.wait();
                write!(
                    stream,
                    "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                let mut response = String::new();
                stream.read_to_string(&mut response).unwrap();
                let status: u16 = response[9..12].parse().unwrap();
                (status, response)
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let statuses: Vec<u16> = results.iter().map(|(s, _)| *s).collect();
    assert!(
        statuses.iter().all(|&s| s == 200),
        "expected all 9 burst requests to return 200, got {statuses:?}"
    );
}

fn chunked_body(raw: &str) -> String {
    // Decode HTTP chunked transfer encoding.
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size, tail)) = rest.split_once("\r\n") {
        let size = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
        if size == 0 {
            break;
        }
        out.push_str(&tail[..size]);
        rest = &tail[size + 2..];
    }
    out
}

#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn serves_openai_chat_streaming_and_completions() {
    let server = start(18093, &[]);
    let (status, body) = request(&server, "GET", "/v1/models", None, None);
    assert_eq!(status, 200);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "SmolLM2-135M-Instruct-Q4_K_M");

    let chat = json!({"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16});
    let (status, body) = request(&server, "POST", "/v1/chat/completions", Some(chat.clone()), None);
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let text = reply["choices"][0]["message"]["content"].as_str().unwrap().to_owned();
    assert!(!text.is_empty());
    assert!(reply["usage"]["completion_tokens"].as_u64().unwrap() <= 16);

    let mut streaming = chat.clone();
    streaming["stream"] = json!(true);
    streaming["stream_options"] = json!({"include_usage": true});
    let (status, raw) = request(&server, "POST", "/v1/chat/completions", Some(streaming), None);
    assert_eq!(status, 200);
    let events: Vec<String> = chunked_body(&raw)
        .lines()
        .filter_map(|line| line.strip_prefix("data: ").map(str::to_owned))
        .collect();
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let streamed: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(streamed, text, "streamed and non-streamed replies differ");
    assert!(chunks.iter().any(|c| c["choices"][0]["finish_reason"].is_string()));
    assert!(chunks.last().unwrap()["usage"]["total_tokens"].as_u64().unwrap() > 0);

    let completion = json!({"prompt": "The capital of France is", "max_tokens": 6});
    let (status, body) = request(&server, "POST", "/v1/completions", Some(completion), None);
    assert_eq!(status, 200);
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert!(reply["choices"][0]["text"].as_str().unwrap().contains("Paris"));
    assert_eq!(reply["choices"][0]["finish_reason"], "length");

    let (status, body) = request(&server, "POST", "/v1/chat/completions", Some(json!({"messages": []})), None);
    assert_eq!(status, 400);
    assert!(body.contains("invalid_request_error"));
}

#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn api_key_guards_v1_but_not_health() {
    let server = start(18094, &["--api-key", "s3cret"]);
    assert_eq!(request(&server, "GET", "/v1/models", None, None).0, 401);
    assert_eq!(request(&server, "GET", "/v1/models", None, Some("nope")).0, 401);
    assert_eq!(request(&server, "GET", "/v1/models", None, Some("s3cret")).0, 200);
    assert_eq!(request(&server, "GET", "/health", None, None).0, 200);
}

#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn stop_sequences_and_seeded_sampling() {
    let server = start(18095, &["--temperature", "0.9", "--top-k", "40", "--min-p", "0.05",
        "--repeat-penalty", "1.1", "--repeat-last-n", "32"]);
    let text = |body: Value| {
        let (status, body) = request(&server, "POST", "/v1/completions", Some(body), None);
        assert_eq!(status, 200, "{body}");
        let reply: Value = serde_json::from_str(&body).unwrap();
        let choice = &reply["choices"][0];
        (choice["text"].as_str().unwrap().to_owned(), choice["finish_reason"].clone())
    };
    let greedy = json!({"prompt": "1, 2, 3, 4,", "max_tokens": 20, "temperature": 0,
        "repeat_penalty": 1, "stop": [" 7"]});
    let (cut, finish) = text(greedy);
    assert!(!cut.contains(" 7") && cut.contains('6'), "{cut:?}");
    assert_eq!(finish, "stop");
    // Server defaults (temperature 0.9) with a request seed: reproducible.
    let seeded = json!({"prompt": "Once upon a time", "max_tokens": 20, "seed": 42});
    assert_eq!(text(seeded.clone()).0, text(seeded).0);
    // Request penalties: the prompt's repeated " 1" is avoided under greedy.
    let ones = |extra: Value| {
        let mut body = json!({"prompt": "1, 1, 1, 1, 1, 1,", "max_tokens": 4, "temperature": 0});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        text(body).0
    };
    assert!(ones(json!({"repeat_penalty": 1.0})).starts_with(" 1"));
    let penalized = ones(json!({"frequency_penalty": 2.0, "presence_penalty": 0.5}));
    assert!(!penalized.starts_with(" 1"), "{penalized:?}");
    for bad in [json!({"top_p": 2}), json!({"min_p": -1}), json!({"repeat_penalty": 0}),
        json!({"logit_bias": {"99999999": 1}}), json!({"logit_bias": {"x": 1}})] {
        let mut body = json!({"prompt": "x"});
        body.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
        let (status, reply) = request(&server, "POST", "/v1/completions", Some(body), None);
        assert_eq!(status, 400, "{bad}: {reply}");
    }
    let streamed = json!({"prompt": "x", "stream": true, "logit_bias": {"99999999": 1}});
    assert_eq!(request(&server, "POST", "/v1/completions", Some(streamed), None).0, 400);
}

/// Bounded schemas: a small model always finishes them within the token cap.
fn json_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 20},
                "age": {"type": "integer", "minimum": 0, "maximum": 150}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        }),
        json!({
            "type": "array",
            "items": {"type": "string", "maxLength": 12},
            "minItems": 1,
            "maxItems": 3
        }),
        json!({"enum": ["red", "green", "blue"]}),
        json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "score": {"type": "number", "minimum": 0, "maximum": 10},
                "note": {"type": ["string", "null"], "maxLength": 16}
            },
            "required": ["ok", "score", "note"],
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "properties": {
                "city": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "maxLength": 16}},
                    "required": ["name"],
                    "additionalProperties": false
                },
                "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2}
            },
            "required": ["city", "tags"],
            "additionalProperties": false
        }),
    ]
}

fn json_chat(schema: &Value, extra: Value) -> Value {
    let mut body = json!({
        "messages": [{"role": "user", "content": "Describe a person as JSON."}],
        "max_tokens": 200,
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn response_format_constrains_replies_to_the_schema() {
    let server = start(18096, &[]);
    for schema in json_schemas() {
        let validator = jsonschema::validator_for(&schema).unwrap();
        for extra in [json!({}), json!({"temperature": 1.0, "seed": 3})] {
            let (status, body) =
                request(&server, "POST", "/v1/chat/completions", Some(json_chat(&schema, extra)), None);
            assert_eq!(status, 200, "{body}");
            let reply: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(reply["choices"][0]["finish_reason"], "stop", "{body}");
            let content = reply["choices"][0]["message"]["content"].as_str().unwrap();
            let value: Value = serde_json::from_str(content)
                .unwrap_or_else(|e| panic!("{content:?} is not JSON: {e}"));
            assert!(validator.is_valid(&value), "{content} violates {schema}");
        }
    }

    // json_object, streamed: the chunks concatenate to one JSON object.
    let body = json!({
        "messages": [{"role": "user", "content": "Reply with a JSON object with one key, \"ok\"."}],
        "max_tokens": 400,
        "stream": true,
        "response_format": {"type": "json_object"}
    });
    let (status, raw) = request(&server, "POST", "/v1/chat/completions", Some(body), None);
    assert_eq!(status, 200);
    let streamed: String = chunked_body(&raw)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| {
            let chunk: Value = serde_json::from_str(data).unwrap();
            chunk["choices"][0]["delta"]["content"].as_str().map(str::to_owned)
        })
        .collect();
    let value: Value = serde_json::from_str(&streamed)
        .unwrap_or_else(|e| panic!("{streamed:?} is not JSON: {e}"));
    assert!(value.is_object(), "{streamed}");

    // Unsupported keywords and formats are refused before generation, streamed or not.
    let unsupported = json!({"type": "array", "uniqueItems": true});
    for stream in [false, true] {
        let body = json_chat(&unsupported, json!({"stream": stream}));
        let (status, body) = request(&server, "POST", "/v1/chat/completions", Some(body), None);
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("uniqueItems"), "{body}");
    }
    let bad = json!({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "xml"}});
    let (status, _) = request(&server, "POST", "/v1/chat/completions", Some(bad), None);
    assert_eq!(status, 400);
}

#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn api_log_file_records_non_streaming_and_sse() {
    let log_path = std::env::temp_dir().join(format!("palito-api-log-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&log_path);
    let log_str = log_path.to_str().unwrap().to_owned();
    let server = start(18109, &["--api-key", "topsecret", "--log-file", &log_str]);

    let chat = json!({"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8});
    assert_eq!(
        request(&server, "POST", "/v1/chat/completions", Some(chat.clone()), Some("topsecret")).0,
        200
    );
    let mut streaming = chat;
    streaming["stream"] = json!(true);
    streaming["stream_options"] = json!({"include_usage": true});
    assert_eq!(
        request(&server, "POST", "/v1/chat/completions", Some(streaming), Some("topsecret")).0,
        200
    );
    // Give the SSE stream drop a moment to flush the final JSONL line.
    std::thread::sleep(Duration::from_millis(100));
    let raw = std::fs::read_to_string(&log_path).unwrap();
    let _ = std::fs::remove_file(&log_path);
    assert!(!raw.contains("topsecret"), "API key must never appear in audit log");

    let lines: Vec<Value> = raw
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2, "expected 2 JSONL entries, got {lines:?}");
    assert_eq!(lines[0]["stream"], false);
    assert_eq!(lines[0]["status"], 200);
    assert_eq!(lines[0]["path"], "/v1/chat/completions");
    assert!(lines[0]["response"]["choices"][0]["message"]["content"].is_string());

    assert_eq!(lines[1]["stream"], true);
    assert_eq!(lines[1]["completed"], true);
    assert_eq!(lines[1]["status"], 200);
    assert!(!lines[1]["response"]["content"].as_str().unwrap().is_empty());
    assert!(lines[1]["response"]["usage"]["total_tokens"].as_u64().unwrap() > 0);
}

#[test]
#[ignore = "requires models/SmolLM2-135M-Instruct-Q4_K_M.gguf"]
fn serves_universal_openai_tool_calls_sse_and_roundtrip_on_cpu() {
    let server = start(18097, &[]);
    let tool = json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "unit": {"enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        }
    }});

    // Turn 1 (non-streaming, required):
    let req1 = json!({
        "messages": [{"role": "user", "content": "What is the weather in Tokyo in celsius?"}],
        "tools": [tool],
        "tool_choice": "required",
        "max_tokens": 80
    });
    let (status, body) = request(&server, "POST", "/v1/chat/completions", Some(req1.clone()), None);
    assert_eq!(status, 200, "{body}");
    let reply1: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply1["choices"][0]["finish_reason"], "tool_calls", "{body}");
    let tc = &reply1["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(args["city"].is_string() && args["unit"].is_string(), "{args}");

    // Turn 1 (SSE streaming, named tool_choice):
    let mut stream_req = req1.clone();
    stream_req["stream"] = json!(true);
    stream_req["tool_choice"] = json!({"type": "function", "function": {"name": "get_weather"}});
    let (status, raw) = request(&server, "POST", "/v1/chat/completions", Some(stream_req), None);
    assert_eq!(status, 200);
    let events: Vec<Value> = chunked_body(&raw)
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let streamed_args: String = events
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .collect();
    assert_eq!(streamed_args, tc["function"]["arguments"].as_str().unwrap());
    assert!(events.iter().any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));

    // Turn 2 (multi-turn role: "tool" roundtrip with tool_choice: "none"):
    let req2 = json!({
        "messages": [
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": "What is the weather in Tokyo in celsius?"},
            reply1["choices"][0]["message"],
            {"role": "tool", "tool_call_id": tc["id"], "content": "{\"temperature\": 18, \"unit\": \"celsius\"}"}
        ],
        "tools": [tool],
        "tool_choice": "none",
        "max_tokens": 32
    });
    let (status, body2) = request(&server, "POST", "/v1/chat/completions", Some(req2), None);
    assert_eq!(status, 200, "{body2}");
    let reply2: Value = serde_json::from_str(&body2).unwrap();
    let final_text = reply2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!final_text.is_empty() && !final_text.contains("<tool_call>"), "{final_text}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU and models/compat-llama31-8b/llama-3.1-8b.palito"]
fn llama31_palito_serves_tools_sse_roundtrip_and_parallel_slots() {
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-llama31-8b/llama-3.1-8b.palito");
    if !std::path::Path::new(model).exists() {
        return;
    }
    let server = launch(18479, &["--backend", "cuda", "--context", "8192", "--model", model], &["--parallel", "2"]);
    let tool = json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather in a given city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        }
    }});

    // Turn 1 in auto mode on -np 2 SlotEngine:
    let req1 = json!({
        "messages": [{"role": "user", "content": "What is the weather in Tokyo in celsius?"}],
        "tools": [tool],
        "tool_choice": "auto",
        "max_tokens": 96
    });
    let (status, body) = request(&server, "POST", "/v1/chat/completions", Some(req1.clone()), None);
    assert_eq!(status, 200, "{body}");
    let reply1: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply1["choices"][0]["finish_reason"], "tool_calls", "{body}");
    let tc = &reply1["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Tokyo");
    assert_eq!(args["unit"], "celsius");

    // SSE stream parity on Llama 3.1 .palito:
    let mut sse_req = req1.clone();
    sse_req["stream"] = json!(true);
    let (status, raw) = request(&server, "POST", "/v1/chat/completions", Some(sse_req), None);
    assert_eq!(status, 200);
    let events: Vec<Value> = chunked_body(&raw)
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let streamed_args: String = events
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .collect();
    assert_eq!(streamed_args, tc["function"]["arguments"].as_str().unwrap());
    assert!(events.iter().any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));

    // Turn 2 with role: "tool" result -> natural language answer:
    let req2 = json!({
        "messages": [
            {"role": "user", "content": "What is the weather in Tokyo in celsius?"},
            reply1["choices"][0]["message"],
            {"role": "tool", "tool_call_id": tc["id"], "content": "{\"temperature\": 18, \"unit\": \"celsius\", \"condition\": \"sunny\"}"}
        ],
        "tools": [tool],
        "tool_choice": "auto",
        "max_tokens": 96
    });
    let (status, body2) = request(&server, "POST", "/v1/chat/completions", Some(req2), None);
    assert_eq!(status, 200, "{body2}");
    let reply2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(reply2["choices"][0]["finish_reason"], "stop", "{body2}");
    let answer = reply2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(answer.contains("18") && answer.to_lowercase().contains("tokyo"), "{answer}");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU and models/compat-gemma3/gemma-3-270m-it-Q8_0.gguf"]
fn gemma3_serves_tools_sse_and_roundtrip() {
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-gemma3/gemma-3-270m-it-Q8_0.gguf");
    if !std::path::Path::new(model).exists() {
        return;
    }
    let server = launch(18480, &["--backend", "cuda", "--context", "2048", "--model", model], &[]);
    let tool = json!({"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "unit": {"enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        }
    }});

    let req1 = json!({
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is the weather in Tokyo in celsius?"}
        ],
        "tools": [tool],
        "tool_choice": "required",
        "max_tokens": 80
    });
    let (status, body) = request(&server, "POST", "/v1/chat/completions", Some(req1.clone()), None);
    assert_eq!(status, 200, "{body}");
    let reply1: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply1["choices"][0]["finish_reason"], "tool_calls", "{body}");
    let tc = &reply1["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(args["city"].is_string() && args["unit"].is_string(), "{args}");

    let mut sse_req = req1.clone();
    sse_req["stream"] = json!(true);
    let (status, raw) = request(&server, "POST", "/v1/chat/completions", Some(sse_req), None);
    assert_eq!(status, 200);
    let events: Vec<Value> = chunked_body(&raw)
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let streamed_args: String = events
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str())
        .collect();
    assert_eq!(streamed_args, tc["function"]["arguments"].as_str().unwrap());
    assert!(events.iter().any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));

    let req2 = json!({
        "messages": [
            {"role": "system", "content": "Summarize the weather result in one sentence."},
            {"role": "user", "content": "What is the weather in Tokyo in celsius?"},
            reply1["choices"][0]["message"],
            {"role": "tool", "tool_call_id": tc["id"], "content": "The weather in Tokyo is 18 degrees celsius and sunny."}
        ],
        "tools": [tool],
        "tool_choice": "auto",
        "max_tokens": 48
    });
    let (status, body2) = request(&server, "POST", "/v1/chat/completions", Some(req2), None);
    assert_eq!(status, 200, "{body2}");
    let reply2: Value = serde_json::from_str(&body2).unwrap();
    let answer = reply2["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!answer.is_empty() && !answer.contains("<tool_call>"), "{answer}");
}

fn request_headers(
    server: &Server,
    method: &str,
    path: &str,
    body: Option<Value>,
    headers: &[(&str, &str)],
) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    let mut extra = String::new();
    for (k, v) in headers {
        extra.push_str(&format!("{k}: {v}\r\n"));
    }
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status = response[9..12].parse().unwrap();
    let body = response.split_once("\r\n\r\n").map_or("", |(_, b)| b).to_owned();
    (status, body)
}

fn parse_anthropic_sse(raw_http_body: &str) -> Vec<(String, Value)> {
    let decoded = if raw_http_body.starts_with("event:") {
        raw_http_body.to_owned()
    } else {
        chunked_body(raw_http_body)
    };
    let mut events = Vec::new();
    let mut current_event = String::new();
    for line in decoded.lines() {
        if let Some(ev) = line.strip_prefix("event:") {
            current_event = ev.trim().to_owned();
        } else if let Some(data) = line.strip_prefix("data:") {
            let val: Value = serde_json::from_str(data.trim())
                .unwrap_or_else(|e| panic!("bad SSE data {data:?}: {e}"));
            events.push((std::mem::take(&mut current_event), val));
        }
    }
    events
}

#[test]
#[cfg_attr(debug_assertions, ignore = "full CPU model inference; run with --release")]
fn anthropic_messages_auth_count_tokens_sse_and_tool_roundtrip_on_cpu() {
    if !std::path::Path::new(SMOL_MODEL).exists() {
        return;
    }
    let server = start(18101, &["--api-key", "anthro-secret"]);

    // 1. Auth: missing -> 401 Anthropic error envelope; x-api-key and Bearer both succeed.
    let count_req = json!({
        "model": "claude-sonnet-4-20250514",
        "system": [{"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Say hi."}]
    });
    let (s_no_key, b_no_key) =
        request_headers(&server, "POST", "/v1/messages/count_tokens", Some(count_req.clone()), &[]);
    assert_eq!(s_no_key, 401, "{b_no_key}");
    let err_no_key: Value = serde_json::from_str(&b_no_key).unwrap();
    assert_eq!(err_no_key["type"], "error");
    assert_eq!(err_no_key["error"]["type"], "authentication_error");

    let (s_bad_key, _) = request_headers(
        &server,
        "POST",
        "/v1/messages/count_tokens",
        Some(count_req.clone()),
        &[("x-api-key", "wrong")],
    );
    assert_eq!(s_bad_key, 401);

    let x_headers = [("x-api-key", "anthro-secret"), ("anthropic-version", "2023-06-01")];
    let (s_cnt, b_cnt) = request_headers(
        &server,
        "POST",
        "/v1/messages/count_tokens",
        Some(count_req.clone()),
        &x_headers,
    );
    assert_eq!(s_cnt, 200, "{b_cnt}");
    let counted_tokens = serde_json::from_str::<Value>(&b_cnt).unwrap()["input_tokens"]
        .as_u64()
        .unwrap();
    assert!(counted_tokens > 5);

    // Bearer auth also works on /v1/messages/count_tokens.
    let (s_bearer, _) = request_headers(
        &server,
        "POST",
        "/v1/messages/count_tokens",
        Some(count_req),
        &[("Authorization", "Bearer anthro-secret")],
    );
    assert_eq!(s_bearer, 200);

    // 2. Invalid request (missing max_tokens) returns 400 Anthropic error envelope.
    let (s_bad_req, b_bad_req) = request_headers(
        &server,
        "POST",
        "/v1/messages",
        Some(json!({"model": "smol", "messages": [{"role": "user", "content": "Hi"}]})),
        &x_headers,
    );
    assert_eq!(s_bad_req, 400, "{b_bad_req}");
    let err_bad: Value = serde_json::from_str(&b_bad_req).unwrap();
    assert_eq!(err_bad["type"], "error");
    assert_eq!(err_bad["error"]["type"], "invalid_request_error");

    // 3. Non-streaming + SSE streaming text parity and exact input_tokens match.
    let msg_req = json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 16,
        "system": [{"type": "text", "text": "Be concise."}],
        "messages": [{"role": "user", "content": "Say hi."}]
    });
    let (status, body) = request_headers(&server, "POST", "/v1/messages", Some(msg_req.clone()), &x_headers);
    assert_eq!(status, 200, "{body}");
    let msg: Value = serde_json::from_str(&body).unwrap();
    assert!(msg["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(msg["type"], "message");
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["usage"]["input_tokens"].as_u64().unwrap(), counted_tokens);
    let non_stream_text = msg["content"][0]["text"].as_str().unwrap().to_owned();
    assert!(!non_stream_text.is_empty());

    let mut stream_req = msg_req;
    stream_req["stream"] = json!(true);
    let (status, raw_sse) = request_headers(&server, "POST", "/v1/messages", Some(stream_req), &x_headers);
    assert_eq!(status, 200);
    let sse = parse_anthropic_sse(&raw_sse);
    assert_eq!(sse.first().map(|(e, _)| e.as_str()), Some("message_start"));
    assert_eq!(sse.last().map(|(e, _)| e.as_str()), Some("message_stop"));
    assert_eq!(
        sse[0].1["message"]["usage"]["input_tokens"].as_u64().unwrap(),
        counted_tokens
    );
    let streamed_text: String = sse
        .iter()
        .filter(|(ev, d)| ev == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .filter_map(|(_, d)| d["delta"]["text"].as_str())
        .collect();
    assert_eq!(streamed_text, non_stream_text);
    assert!(sse.iter().any(|(ev, _)| ev == "content_block_stop"));
    assert!(sse.iter().any(|(ev, d)| ev == "message_delta" && d["usage"]["output_tokens"].as_u64().unwrap() > 0));

    // 4. Anthropic tool_use (non-streaming + input_json_delta SSE) -> Turn 2 tool_result roundtrip.
    let tool = json!({
        "name": "get_weather",
        "description": "Get weather for a city",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "unit": {"enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        }
    });
    let tool_req = json!({
        "model": "smol",
        "max_tokens": 80,
        "messages": [{"role": "user", "content": "Weather in Tokyo in celsius?"}],
        "tools": [tool],
        "tool_choice": {"type": "any", "disable_parallel_tool_use": true}
    });
    let (status, body) = request_headers(&server, "POST", "/v1/messages", Some(tool_req.clone()), &x_headers);
    assert_eq!(status, 200, "{body}");
    let tool_msg: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(tool_msg["stop_reason"], "tool_use", "{body}");
    let tool_block = tool_msg["content"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["type"] == "tool_use")
        .expect("tool_use block");
    let tool_id = tool_block["id"].as_str().unwrap();
    assert!(tool_id.starts_with("toolu_"), "{tool_id}");
    assert_eq!(tool_block["name"], "get_weather");
    assert!(tool_block["input"]["city"].is_string() && tool_block["input"]["unit"].is_string());

    // Streamed tool_use with input_json_delta:
    let mut stream_tool_req = tool_req;
    stream_tool_req["stream"] = json!(true);
    stream_tool_req["tool_choice"] = json!({"type": "tool", "name": "get_weather"});
    let (status, raw_tool_sse) =
        request_headers(&server, "POST", "/v1/messages", Some(stream_tool_req), &x_headers);
    assert_eq!(status, 200);
    let tool_sse = parse_anthropic_sse(&raw_tool_sse);
    assert!(tool_sse.iter().any(|(ev, d)| ev == "content_block_start" && d["content_block"]["type"] == "tool_use"));
    let partial_json: String = tool_sse
        .iter()
        .filter(|(ev, d)| ev == "content_block_delta" && d["delta"]["type"] == "input_json_delta")
        .filter_map(|(_, d)| d["delta"]["partial_json"].as_str())
        .collect();
    let parsed_stream_input: Value = serde_json::from_str(&partial_json).unwrap();
    assert_eq!(parsed_stream_input, tool_block["input"]);
    assert!(tool_sse.iter().any(|(ev, d)| ev == "message_delta" && d["delta"]["stop_reason"] == "tool_use"));

    // Turn 2: tool_result + accompanying user text block -> assistant final text!
    let turn2 = json!({
        "model": "smol",
        "max_tokens": 32,
        "system": "Answer briefly.",
        "messages": [
            {"role": "user", "content": "Weather in Tokyo in celsius?"},
            {"role": "assistant", "content": tool_msg["content"]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tool_id, "content": [{"type": "text", "text": "{\"temperature\": 18, \"unit\": \"celsius\"}"}]},
                {"type": "text", "text": "Give a one-sentence summary."}
            ]}
        ],
        "tools": [tool],
        "tool_choice": {"type": "none"}
    });
    let (status, body2) = request_headers(&server, "POST", "/v1/messages", Some(turn2), &x_headers);
    assert_eq!(status, 200, "{body2}");
    let reply2: Value = serde_json::from_str(&body2).unwrap();
    let text2 = reply2["content"][0]["text"].as_str().unwrap();
    assert!(!text2.is_empty() && !text2.contains("<tool_call>"), "{text2}");
}

#[cfg(feature = "cuda")]
#[test]
#[cfg_attr(debug_assertions, ignore = "GPU server test; run with --release")]
fn cuda_serves_cached_tokens_and_anthropic_thinking_deltas() {
    let qwen = concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf");
    if !std::path::Path::new(qwen).exists() {
        return;
    }
    // --parallel 2 uses 512-token prompt turns, so a >512-token shared system prefix
    // exercises chunk-aligned KV prefix reuse (`cached_tokens == 512`) on Turn 2!
    let server = launch(
        18485,
        &["--backend", "cuda", "--context", "4096", "--model", qwen],
        &["--parallel", "2"],
    );

    // 1. OpenAI prompt_tokens_details.cached_tokens: 0 on Turn 1 -> >=512 on Turn 2 (sync & SSE).
    let sys = "Reference manual section: ".to_owned() + &"CUDA tensor-core FlashAttention tile scheduling. ".repeat(80);
    let turn1 = json!({
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "What is 2 + 2?"}
        ],
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, body1) = request(&server, "POST", "/v1/chat/completions", Some(turn1), None);
    assert_eq!(status, 200, "{body1}");
    let rep1: Value = serde_json::from_str(&body1).unwrap();
    assert_eq!(rep1["usage"]["prompt_tokens_details"]["cached_tokens"], 0, "{body1}");

    let turn2 = json!({
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "What is 2 + 2?"},
            rep1["choices"][0]["message"],
            {"role": "user", "content": "And 3 + 3?"}
        ],
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (status, body2) = request(&server, "POST", "/v1/chat/completions", Some(turn2.clone()), None);
    assert_eq!(status, 200, "{body2}");
    let rep2: Value = serde_json::from_str(&body2).unwrap();
    let cached2 = rep2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached2 >= 512, "expected >=512 cached_tokens on Turn 2, got: {body2}");

    let mut turn2_sse = turn2;
    turn2_sse["stream"] = json!(true);
    turn2_sse["stream_options"] = json!({"include_usage": true});
    let (status, raw_oai_sse) = request(&server, "POST", "/v1/chat/completions", Some(turn2_sse), None);
    assert_eq!(status, 200);
    let oai_chunks: Vec<Value> = chunked_body(&raw_oai_sse)
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert!(
        oai_chunks.last().unwrap()["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            >= 512
    );

    // 2. Anthropic /v1/messages with thinking enabled: emits thinking_delta + text_delta over SSE
    // and reports cache_read_input_tokens on shared-prefix follow-up!
    let think_req = json!({
        "model": "qwen3-0.6b",
        "max_tokens": 160,
        "system": sys,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "messages": [{"role": "user", "content": "Reply with the word OK."}],
        "stream": true
    });
    let (status, raw_think_sse) =
        request_headers(&server, "POST", "/v1/messages", Some(think_req), &[]);
    assert_eq!(status, 200);
    let think_events = parse_anthropic_sse(&raw_think_sse);
    let thinking_text: String = think_events
        .iter()
        .filter(|(ev, d)| ev == "content_block_delta" && d["delta"]["type"] == "thinking_delta")
        .filter_map(|(_, d)| d["delta"]["thinking"].as_str())
        .collect();
    let final_text: String = think_events
        .iter()
        .filter(|(ev, d)| ev == "content_block_delta" && d["delta"]["type"] == "text_delta")
        .filter_map(|(_, d)| d["delta"]["text"].as_str())
        .collect();
    assert!(!thinking_text.is_empty(), "expected non-empty thinking_delta on Qwen3");
    assert!(!final_text.is_empty(), "expected non-empty text_delta after thinking");
    assert!(
        think_events
            .iter()
            .any(|(ev, d)| ev == "message_delta" && d["usage"]["cache_read_input_tokens"].as_u64().unwrap() >= 512),
        "expected cache_read_input_tokens >= 512 on shared system prefix"
    );
}

#[cfg(all(feature = "cuda", feature = "qtip-research"))]
#[test]
#[ignore = "requires GPU and llama-3.1-8b.palito + qwen3-8b.palito"]
fn plt1_8b_models_serve_anthropic_sse_tool_roundtrip_and_count_tokens() {
    let models = [
        (18488u16, concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-llama31-8b/llama-3.1-8b.palito")),
        (18489u16, concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-qwen3-8b/qwen3-8b.palito")),
    ];
    let tool = json!({
        "name": "get_weather",
        "description": "Get the current weather in a given city",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        }
    });

    for (port, model_path) in models {
        if !std::path::Path::new(model_path).exists() {
            continue;
        }
        let server = launch(
            port,
            &["--backend", "cuda", "--context", "8192", "--model", model_path],
            &["--parallel", "2", "--api-key", "claude-code-key"],
        );
        let headers = [
            ("x-api-key", "claude-code-key"),
            ("anthropic-version", "2023-06-01"),
        ];

        // 1. /v1/messages/count_tokens:
        let count_body = json!({
            "model": "claude-sonnet-4-20250514",
            "system": "Be concise and accurate.",
            "messages": [{"role": "user", "content": "What is the weather in Tokyo in celsius?"}],
            "tools": [tool],
            "thinking": {"type": "disabled"}
        });
        let (sc, bc) = request_headers(&server, "POST", "/v1/messages/count_tokens", Some(count_body), &headers);
        assert_eq!(sc, 200, "{model_path}: {bc}");
        let counted = serde_json::from_str::<Value>(&bc).unwrap()["input_tokens"].as_u64().unwrap();
        assert!(counted > 20, "{model_path}: counted={counted}");

        // 2. Turn 1 SSE tool_use:
        let turn1 = json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 96,
            "system": "Be concise and accurate.",
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "What is the weather in Tokyo in celsius?"}],
            "tools": [tool],
            "tool_choice": {"type": "any", "disable_parallel_tool_use": true},
            "stream": true
        });
        let (s1, raw1) = request_headers(&server, "POST", "/v1/messages", Some(turn1), &headers);
        assert_eq!(s1, 200, "{model_path}: {raw1}");
        let sse1 = parse_anthropic_sse(&raw1);
        assert_eq!(sse1[0].1["message"]["usage"]["input_tokens"].as_u64().unwrap(), counted);
        let start_block = sse1
            .iter()
            .find(|(ev, d)| ev == "content_block_start" && d["content_block"]["type"] == "tool_use")
            .unwrap_or_else(|| panic!("{model_path}: missing tool_use start in {sse1:?}"));
        let tool_id = start_block.1["content_block"]["id"].as_str().unwrap().to_owned();
        assert!(tool_id.starts_with("toolu_"));
        assert_eq!(start_block.1["content_block"]["name"], "get_weather");
        let input_json: String = sse1
            .iter()
            .filter(|(ev, d)| ev == "content_block_delta" && d["delta"]["type"] == "input_json_delta")
            .filter_map(|(_, d)| d["delta"]["partial_json"].as_str())
            .collect();
        let parsed_args: Value = serde_json::from_str(&input_json)
            .unwrap_or_else(|e| panic!("{model_path}: invalid input_json {input_json:?}: {e}"));
        assert!(parsed_args["city"].as_str().unwrap().to_lowercase().contains("tokyo"), "{parsed_args}");
        assert_eq!(parsed_args["unit"], "celsius");
        assert!(sse1.iter().any(|(ev, d)| ev == "message_delta" && d["delta"]["stop_reason"] == "tool_use"));

        // 3. Turn 2 tool_result -> natural language response over SSE:
        let turn2 = json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 96,
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "user", "content": "What is the weather in Tokyo in celsius?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": tool_id, "name": "get_weather", "input": parsed_args}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": tool_id, "content": "{\"temperature\": 18, \"unit\": \"celsius\", \"condition\": \"sunny\"}"}
                ]}
            ],
            "tools": [tool],
            "tool_choice": {"type": "auto"},
            "stream": true
        });
        let (s2, raw2) = request_headers(&server, "POST", "/v1/messages", Some(turn2), &headers);
        assert_eq!(s2, 200, "{model_path}: {raw2}");
        let sse2 = parse_anthropic_sse(&raw2);
        let answer: String = sse2
            .iter()
            .filter(|(ev, d)| ev == "content_block_delta" && d["delta"]["type"] == "text_delta")
            .filter_map(|(_, d)| d["delta"]["text"].as_str())
            .collect();
        assert!(
            answer.contains("18") && answer.to_lowercase().contains("tokyo"),
            "{model_path}: unexpected Turn 2 answer {answer:?}"
        );
        assert!(sse2.iter().any(|(ev, d)| ev == "message_delta" && d["delta"]["stop_reason"] == "end_turn"));
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
    let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn decode_b64_f32_le(s: &str) -> Vec<f32> {
    let val = |b: u8| -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("unexpected base64 char {b}"),
        }
    };
    let mut raw = Vec::new();
    for chunk in s.as_bytes().chunks_exact(4) {
        let (c0, c1) = (val(chunk[0]), val(chunk[1]));
        raw.push((c0 << 2) | (c1 >> 4));
        if chunk[2] != b'=' {
            let c2 = val(chunk[2]);
            raw.push((c1 << 4) | (c2 >> 2));
            if chunk[3] != b'=' {
                let c3 = val(chunk[3]);
                raw.push((c2 << 6) | c3);
            }
        }
    }
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
#[cfg_attr(debug_assertions, ignore = "full CPU model inference; run with --release")]
fn embeddings_and_responses_endpoints_work_end_to_end_on_cpu() {
    if !std::path::Path::new(SMOL_MODEL).exists() {
        return;
    }
    let server = start(18105, &["--api-key", "resp-secret"]);
    let bearer = [("Authorization", "Bearer resp-secret")];
    let xkey = [("x-api-key", "resp-secret")];

    // 1. Auth guards /v1/embeddings and /v1/responses; Bearer and x-api-key both work.
    assert_eq!(
        request_headers(&server, "POST", "/v1/embeddings", Some(json!({"input": "hi"})), &[]).0,
        401
    );
    assert_eq!(
        request_headers(&server, "POST", "/v1/responses", Some(json!({"input": "hi"})), &[]).0,
        401
    );

    // 2. /v1/embeddings error validation:
    for bad in [
        json!({"input": ""}),
        json!({"input": []}),
        json!({"input": ["ok", ""]}),
        json!({"input": "hello", "dimensions": 0}),
        json!({"input": "hello", "dimensions": 99999}),
        json!({"input": "hello", "encoding_format": "hex"}),
    ] {
        let (st, err_body) = request_headers(&server, "POST", "/v1/embeddings", Some(bad.clone()), &bearer);
        assert_eq!(st, 400, "{bad}: {err_body}");
        let parsed_err: Value = serde_json::from_str(&err_body).unwrap();
        assert_eq!(parsed_err["error"]["type"], "invalid_request_error");
    }

    // 3. /v1/embeddings batch strings + semantic cosine ranking + L2 norm == 1.0:
    let emb_req = json!({
        "model": "smol-embed",
        "input": [
            "The cat slept on the warm rug",
            "A kitten napped on a cozy mat",
            "SQL database B-tree page split algorithm"
        ]
    });
    let (st, emb_body) = request_headers(&server, "POST", "/v1/embeddings", Some(emb_req), &xkey);
    assert_eq!(st, 200, "{emb_body}");
    let emb_json: Value = serde_json::from_str(&emb_body).unwrap();
    assert_eq!(emb_json["object"], "list");
    assert_eq!(emb_json["model"], "smol-embed");
    let vecs: Vec<Vec<f32>> = emb_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            item["embedding"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    assert_eq!(vecs.len(), 3);
    for v in &vecs {
        let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    }
    let sim_related = cosine(&vecs[0], &vecs[1]);
    let sim_unrelated = cosine(&vecs[0], &vecs[2]);
    assert!(
        sim_related > sim_unrelated,
        "expected semantic cosine(cat, kitten)={sim_related:.4} > cosine(cat, btree)={sim_unrelated:.4}"
    );

    // 4. Base64 roundtrip + Matryoshka dimensions + token-array batch:
    let (st, b64_body) = request_headers(
        &server,
        "POST",
        "/v1/embeddings",
        Some(json!({"input": "The cat slept on the warm rug", "encoding_format": "base64"})),
        &bearer,
    );
    assert_eq!(st, 200, "{b64_body}");
    let b64_json: Value = serde_json::from_str(&b64_body).unwrap();
    let decoded = decode_b64_f32_le(b64_json["data"][0]["embedding"].as_str().unwrap());
    assert_eq!(decoded.len(), vecs[0].len());
    for (a, b) in decoded.iter().zip(&vecs[0]) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    let (st, mat_body) = request_headers(
        &server,
        "POST",
        "/v1/embeddings",
        Some(json!({"input": [[1, 2, 3], [4, 5]], "dimensions": 64})),
        &bearer,
    );
    assert_eq!(st, 200, "{mat_body}");
    let mat_json: Value = serde_json::from_str(&mat_body).unwrap();
    assert_eq!(mat_json["usage"]["prompt_tokens"], 5);
    assert_eq!(mat_json["usage"]["total_tokens"], 5);
    let trunc: Vec<f32> = mat_json["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(trunc.len(), 64);
    let trunc_norm: f64 = trunc.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    assert!((trunc_norm - 1.0).abs() < 1e-5, "trunc_norm={trunc_norm}");

    // 5. /v1/responses sync + SSE parity + developer role + instructions:
    let resp_req = json!({
        "model": "gpt-4.1-mini",
        "instructions": "Be concise.",
        "input": [
            {"role": "developer", "content": "Reply in English."},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hi."}]}
        ],
        "max_output_tokens": 12
    });
    let (st, resp_body) = request_headers(&server, "POST", "/v1/responses", Some(resp_req.clone()), &bearer);
    assert_eq!(st, 200, "{resp_body}");
    let resp_json: Value = serde_json::from_str(&resp_body).unwrap();
    assert!(resp_json["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(resp_json["object"], "response");
    let sync_text = resp_json["output_text"].as_str().unwrap().to_owned();
    assert!(!sync_text.is_empty());
    assert!(resp_json["usage"]["input_tokens"].as_u64().unwrap() > 5);

    let mut resp_sse_req = resp_req;
    resp_sse_req["stream"] = json!(true);
    let (st, raw_sse) = request_headers(&server, "POST", "/v1/responses", Some(resp_sse_req), &xkey);
    assert_eq!(st, 200);
    let sse = parse_anthropic_sse(&raw_sse);
    let names: Vec<&str> = sse.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(names.first().copied(), Some("response.created"));
    assert_eq!(names.get(1).copied(), Some("response.in_progress"));
    assert!(names.contains(&"response.output_item.added"));
    assert!(names.contains(&"response.output_text.delta"));
    assert!(names.contains(&"response.output_text.done"));
    assert!(names.contains(&"response.output_item.done"));
    assert_eq!(names.last().copied(), Some("response.completed"));
    let delta_text: String = sse
        .iter()
        .filter(|(ev, _)| ev == "response.output_text.delta")
        .filter_map(|(_, d)| d["delta"].as_str())
        .collect();
    assert_eq!(delta_text.trim(), sync_text.trim());

    // 6. /v1/responses text.format json_schema:
    let schema = json!({
        "type": "object",
        "properties": {"ok": {"const": true}, "tag": {"enum": ["alpha", "beta"]}},
        "required": ["ok", "tag"],
        "additionalProperties": false
    });
    let schema_req = json!({
        "input": "Emit status JSON.",
        "max_output_tokens": 64,
        "text": {"format": {"type": "json_schema", "name": "status_obj", "schema": schema}}
    });
    let (st, schema_body) = request_headers(&server, "POST", "/v1/responses", Some(schema_req), &bearer);
    assert_eq!(st, 200, "{schema_body}");
    let schema_resp: Value = serde_json::from_str(&schema_body).unwrap();
    let parsed_out: Value = serde_json::from_str(schema_resp["output_text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed_out["ok"], true);
    assert!(parsed_out["tag"] == "alpha" || parsed_out["tag"] == "beta");

    // 7. /v1/responses 2-turn flat function_call (sync + SSE) -> function_call_output roundtrip:
    let flat_tool = json!({
        "type": "function",
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "maxLength": 20},
                "unit": {"enum": ["celsius", "fahrenheit"]}
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        },
        "strict": true
    });
    let turn1_req = json!({
        "input": "What is the weather in Tokyo in celsius?",
        "tools": [flat_tool],
        "tool_choice": {"type": "function", "name": "get_weather"},
        "max_output_tokens": 80,
        "stream": true
    });
    let (st, raw_fc_sse) = request_headers(&server, "POST", "/v1/responses", Some(turn1_req), &bearer);
    assert_eq!(st, 200, "{raw_fc_sse}");
    let fc_sse = parse_anthropic_sse(&raw_fc_sse);
    assert!(fc_sse.iter().any(|(ev, _)| ev == "response.function_call_arguments.delta"));
    assert!(fc_sse.iter().any(|(ev, _)| ev == "response.function_call_arguments.done"));
    let completed = &fc_sse.last().unwrap().1["response"];
    let fc_item = completed["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "function_call")
        .expect("function_call item");
    assert!(fc_item["id"].as_str().unwrap().starts_with("fc_"));
    let call_id = fc_item["call_id"].as_str().unwrap();
    assert!(call_id.starts_with("call_"));
    assert_eq!(fc_item["name"], "get_weather");
    let fc_args: Value = serde_json::from_str(fc_item["arguments"].as_str().unwrap()).unwrap();
    assert!(fc_args["city"].is_string() && fc_args["unit"].is_string());

    let turn2_req = json!({
        "instructions": "Answer concisely.",
        "input": [
            {"role": "user", "content": "What is the weather in Tokyo in celsius?"},
            fc_item,
            {"type": "function_call_output", "call_id": call_id, "output": {"temperature": 18, "unit": "celsius"}}
        ],
        "tools": [flat_tool],
        "tool_choice": "none",
        "max_output_tokens": 32
    });
    let (st, turn2_body) = request_headers(&server, "POST", "/v1/responses", Some(turn2_req), &bearer);
    assert_eq!(st, 200, "{turn2_body}");
    let turn2_resp: Value = serde_json::from_str(&turn2_body).unwrap();
    let final_answer = turn2_resp["output_text"].as_str().unwrap();
    assert!(!final_answer.is_empty() && !final_answer.contains("<tool_call>"), "{final_answer}");
}

#[cfg(feature = "cuda")]
#[test]
#[cfg_attr(debug_assertions, ignore = "GPU server test; run with --release")]
fn cuda_parallel_slots_serve_embeddings_and_responses() {
    let qwen = concat!(env!("CARGO_MANIFEST_DIR"), "/models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf");
    if !std::path::Path::new(qwen).exists() {
        return;
    }
    // Verify CpuBackend::embed vs CudaBackend::embed parity first:
    {
        use palito::backend::Backend;
        let cfg = palito::Config {
            context_tokens: 128,
            batch_tokens: 64,
            prefill_chunk: 64,
            threads: 4,
        };
        let path = std::path::Path::new(qwen);
        let mut cpu = palito::cpu::CpuBackend::open(path, &cfg).unwrap();
        let mut gpu = palito::cuda::open_backend(
            path,
            &cfg,
            palito::cuda::CudaOptions {
                matmul: palito::cuda::CudaMatmul::Int8Fast,
                decode_graph: true,
                ..palito::cuda::CudaOptions::default()
            },
        )
        .unwrap();
        let toks = cpu.tokenize("The cat slept on the warm rug").unwrap();
        let v_cpu = cpu.embed(&toks).unwrap();
        let v_gpu = gpu.embed(&toks).unwrap();
        let parity = cosine(&v_cpu, &v_gpu);
        assert!(parity > 0.999, "CPU vs CUDA embed cosine={parity}");
    }

    let server = launch(
        18486,
        &["--backend", "cuda", "--context", "4096", "--model", qwen],
        &["--parallel", "2"],
    );
    let (st, emb_body) = request(
        &server,
        "POST",
        "/v1/embeddings",
        Some(json!({
            "input": [
                "The cat slept on the warm rug",
                "A kitten napped on a cozy mat",
                "SQL database B-tree page split algorithm"
            ]
        })),
        None,
    );
    assert_eq!(st, 200, "{emb_body}");
    let emb_json: Value = serde_json::from_str(&emb_body).unwrap();
    let v0: Vec<f32> = emb_json["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let v1: Vec<f32> = emb_json["data"][1]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let v2: Vec<f32> = emb_json["data"][2]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert!(cosine(&v0, &v1) > cosine(&v0, &v2));

    // /v1/responses with Qwen3 thinking SSE (response.reasoning_summary_text.delta):
    let (st, raw_sse) = request(
        &server,
        "POST",
        "/v1/responses",
        Some(json!({
            "input": "Reply with OK.",
            "max_output_tokens": 128,
            "stream": true
        })),
        None,
    );
    assert_eq!(st, 200);
    let sse = parse_anthropic_sse(&raw_sse);
    assert!(
        sse.iter().any(|(ev, _)| ev == "response.reasoning_summary_text.delta"),
        "expected reasoning summary delta on Qwen3"
    );
    assert_eq!(sse.last().map(|(ev, _)| ev.as_str()), Some("response.completed"));

    // /v1/responses with reasoning.effort == "none" disables thinking:
    let (st, no_think_body) = request(
        &server,
        "POST",
        "/v1/responses",
        Some(json!({
            "input": "Reply with OK.",
            "reasoning": {"effort": "none"},
            "max_output_tokens": 16
        })),
        None,
    );
    assert_eq!(st, 200, "{no_think_body}");
    let no_think: Value = serde_json::from_str(&no_think_body).unwrap();
    assert!(
        !no_think["output"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["type"] == "reasoning")
    );
}
