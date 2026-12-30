//! `palito` command-line behavior: error messages, exit codes, help and
//! stdin inputs. Tests that run a model need
//! models/SmolLM2-135M-Instruct-Q4_K_M.gguf from scripts/download_model.py.

use std::{
    io::Write,
    process::{Command, Output, Stdio},
    time::{Duration, Instant},
};

const SMOL_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
);

fn palito(args: &[&str], stdin: Option<&str>) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_palito"))
        .args(args)
        .env_remove("PALITO_MODEL")
        .env_remove("PALITO_BACKEND")
        .env_remove("PALITO_API_KEY")
        .env_remove("PALITO_SPARSE_KV")
        .env_remove("PALITO_KV_CACHE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    if let Some(text) = stdin {
        input.write_all(text.as_bytes()).unwrap();
    }
    drop(input);
    child.wait_with_output().unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn missing_model_names_the_path_and_hints() {
    let output = palito(&["chat", "--model", "/nope/x.gguf"], None);
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(
        message.starts_with("error: model file not found: /nope/x.gguf"),
        "{message}"
    );
    assert!(message.contains("hint:"), "{message}");
}

#[test]
fn a_non_model_file_is_rejected_by_name() {
    let readme = concat!(env!("CARGO_MANIFEST_DIR"), "/README.md");
    let output = palito(&["generate", "--model", readme, "--prompt", "hi"], None);
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(
        message.contains("README.md is not a GGUF or .palito model"),
        "{message}"
    );
}

#[test]
fn errors_have_no_library_prefix() {
    let output = palito(&["chat", "--model", SMOL_MODEL, "--top-p", "2"], Some(""));
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(message.starts_with("error: "), "{message}");
    assert!(
        !message.contains("invalid request or configuration"),
        "{message}"
    );
}

#[test]
fn bad_token_file_names_the_file() {
    let output = palito(
        &[
            "detokenize",
            "--model",
            SMOL_MODEL,
            "--input-tokens-file",
            "-",
        ],
        Some("not json"),
    );
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(
        message.contains("expected a JSON array of token IDs"),
        "{message}"
    );
}

#[test]
fn tokenize_reads_stdin_and_detokenize_takes_inline_ids() {
    let output = palito(
        &["tokenize", "--model", SMOL_MODEL, "--prompt-file", "-"],
        Some("Hello"),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let ids: Vec<String> = json["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.to_string())
        .collect();
    let output = palito(
        &[
            "detokenize",
            "--model",
            SMOL_MODEL,
            "--tokens",
            &ids.join(","),
        ],
        None,
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["text"], "Hello");
}

#[test]
fn piped_chat_handles_commands_without_the_model() {
    let output = palito(
        &[
            "chat",
            "--model",
            SMOL_MODEL,
            "--backend",
            "cpu",
            "--context",
            "512",
        ],
        Some("/help\n/exti\n/exit\n"),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let message = stderr(&output);
    assert!(message.contains("/reset"), "{message}");
    assert!(message.contains("did you mean /exit?"), "{message}");
    assert!(output.stdout.is_empty(), "nothing reaches the model");
}

#[test]
fn piped_chat_fails_with_the_reply_error() {
    let output = palito(
        &[
            "chat",
            "--model",
            SMOL_MODEL,
            "--backend",
            "cpu",
            "--context",
            "64",
            "--tokens",
            "8",
        ],
        Some(&format!("{}\n", "word ".repeat(200))),
    );
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
}

#[test]
fn busy_port_fails_before_loading_the_model() {
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().port().to_string();
    let started = Instant::now();
    let output = palito(
        &[
            "serve",
            "--backend",
            "cpu",
            "--model",
            SMOL_MODEL,
            "--port",
            &port,
        ],
        None,
    );
    assert_eq!(output.status.code(), Some(1));
    let message = stderr(&output);
    assert!(
        message.contains(&format!("port {port} is already in use")),
        "{message}"
    );
    assert!(!message.contains("Loaded"), "{message}");
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn convert_refuses_to_overwrite_without_force() {
    let dir = std::env::temp_dir().join(format!("palito-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output_path = dir.join("existing.palito");
    std::fs::write(&output_path, b"keep me").unwrap();
    let output = palito(
        &[
            "convert",
            "-i",
            SMOL_MODEL,
            "-o",
            output_path.to_str().unwrap(),
        ],
        None,
    );
    let message = stderr(&output);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(output.status.code(), Some(1));
    // Builds without qtip-research refuse convert before looking at the output.
    if !message.contains("requires a build with") {
        assert!(message.contains("already exists"), "{message}");
        assert!(message.contains("--force"), "{message}");
    }
}

#[test]
fn short_help_hides_validation_flags_and_shows_examples() {
    let output = palito(&["chat", "-h"], None);
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.contains("Examples:"), "{help}");
    assert!(!help.contains("--f32-weights"), "{help}");
    assert!(!help.contains("residual-int8-research"), "{help}");
    let long = palito(&["chat", "--help"], None);
    assert!(String::from_utf8_lossy(&long.stdout).contains("--f32-weights"));
}

#[test]
fn help_fits_80_columns() {
    for args in [
        &["--help"][..],
        &["-h"][..],
        &["run", "--help"][..],
        &["run", "-h"][..],
        &["serve", "--help"][..],
        &["serve", "-h"][..],
        &["tune", "--help"][..],
        &["tune", "-h"][..],
        &["reset", "--help"][..],
        &["reset", "-h"][..],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_palito"))
            .args(args)
            .env("COLUMNS", "80")
            .output()
            .unwrap();
        assert!(output.status.success());
        let help = String::from_utf8_lossy(&output.stdout);
        for (idx, line) in help.lines().enumerate() {
            let width = line.chars().count();
            assert!(
                width <= 80,
                "palito {} line {} is {width} cols (>80): {line:?}",
                args.join(" "),
                idx + 1
            );
        }
    }
    for command in ["chat", "generate", "bench", "convert"] {
        let output = Command::new(env!("CARGO_BIN_EXE_palito"))
            .args([command, "--help"])
            .env("COLUMNS", "80")
            .output()
            .unwrap();
        let help = String::from_utf8_lossy(&output.stdout);
        let widest = help
            .lines()
            .map(|line| line.chars().count())
            .max()
            .unwrap_or(0);
        // Examples are verbatim and may run a little past the wrap width.
        assert!(widest <= 100, "{command} --help has a {widest}-column line");
    }
}

#[test]
fn version_lists_backends() {
    let output = palito(&["--version"], None);
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("backends: cpu"), "{text}");
}

#[cfg(feature = "cuda")]
#[test]
fn sparse_kv_validates_backend_and_budget() {
    let cpu_err = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            SMOL_MODEL,
            "--prompt",
            "hi",
            "--sparse-kv",
            "2048",
        ],
        None,
    );
    assert_eq!(cpu_err.status.code(), Some(1));
    assert!(stderr(&cpu_err).contains("CUDA options require --backend cuda"));

    let q4_cpu_err = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            SMOL_MODEL,
            "--prompt",
            "hi",
            "--ctk",
            "q4",
        ],
        None,
    );
    assert_eq!(q4_cpu_err.status.code(), Some(1));
    assert!(stderr(&q4_cpu_err).contains("CUDA options require --backend cuda"));
}

#[test]
fn completions_are_generated() {
    let output = palito(&["completions", "bash"], None);
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("palito"));
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full CPU model inference; run with --release"
)]
fn generate_json_schema_splices_forced_tokens_and_validates() {
    if !std::path::Path::new(SMOL_MODEL).exists() {
        return;
    }
    let bad = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            SMOL_MODEL,
            "--prompt",
            "x",
            "--json-schema",
            "{bad",
        ],
        None,
    );
    assert_eq!(bad.status.code(), Some(1));
    assert!(stderr(&bad).contains("not valid JSON"));

    let schema = r#"{"type":"object","properties":{"service_identifier":{"const":"palito-anthropic-router"},"healthy":{"const":true}},"required":["service_identifier","healthy"],"additionalProperties":false}"#;
    let out = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--context",
            "256",
            "--tokens",
            "64",
            "--model",
            SMOL_MODEL,
            "--prompt",
            "Service status JSON:",
            "--json-schema",
            schema,
        ],
        None,
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let payload: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let generated_text = payload["text"].as_str().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(generated_text).unwrap();
    assert_eq!(parsed["service_identifier"], "palito-anthropic-router");
    assert_eq!(parsed["healthy"], true);
    let forced = payload["sample"]["forced_tokens"].as_u64().unwrap();
    let passes = payload["sample"]["decode_passes"].as_u64().unwrap();
    let steps = payload["sample"]["decode_steps"].as_u64().unwrap();
    assert!(
        forced >= 5 && passes < steps,
        "expected jump-forward splicing (forced={forced}, passes={passes}, steps={steps})"
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full CPU model inference; run with --release"
)]
fn run_subcommand_executes_one_shot_and_piped_repl() {
    if !std::path::Path::new(SMOL_MODEL).exists() {
        return;
    }
    // Empty whitespace prompt is rejected cleanly.
    let bad = palito(&["run", SMOL_MODEL, "--backend", "cpu", "   "], None);
    assert_eq!(bad.status.code(), Some(1));
    assert!(stderr(&bad).contains("prompt must not be empty"));

    // One-shot streamed reply:
    let streamed = palito(
        &[
            "run",
            SMOL_MODEL,
            "--backend",
            "cpu",
            "--context",
            "256",
            "--tokens",
            "8",
            "--temperature",
            "0",
            "Say hello",
        ],
        None,
    );
    assert!(streamed.status.success(), "{}", stderr(&streamed));
    let text1 = String::from_utf8_lossy(&streamed.stdout).trim().to_owned();
    assert!(!text1.is_empty());

    // Multi-word trailing prompt + --no-stream matches greedy streamed text:
    let unstreamed = palito(
        &[
            "run",
            SMOL_MODEL,
            "--backend",
            "cpu",
            "--context",
            "256",
            "--tokens",
            "8",
            "--temperature",
            "0",
            "--no-stream",
            "Say",
            "hello",
        ],
        None,
    );
    assert!(unstreamed.status.success(), "{}", stderr(&unstreamed));
    let text2 = String::from_utf8_lossy(&unstreamed.stdout).trim().to_owned();
    assert_eq!(text1, text2);

    // No trailing prompt opens REPL mode (handles /help and /exit on stdin):
    let repl = palito(
        &["run", SMOL_MODEL, "--backend", "cpu", "--context", "256"],
        Some("/help\n/exit\n"),
    );
    assert!(repl.status.success(), "{}", stderr(&repl));
    assert!(stderr(&repl).contains("/reset"));
}

fn write_cli_tunable_gguf(path: &std::path::Path) {
    let ints = [
        ("llama.embedding_length", 512u32),
        ("llama.attention.head_count", 4),
        ("llama.attention.head_count_kv", 4),
        ("llama.block_count", 1),
        ("llama.feed_forward_length", 512),
        ("llama.context_length", 512),
        ("llama.rope.dimension_count", 128),
        ("tokenizer.ggml.eos_token_id", 7),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&12u64.to_le_bytes()); // 12 tensors
    bytes.extend_from_slice(&16u64.to_le_bytes()); // 16 metadata entries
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
    push_str(&mut bytes, "tokenizer.ggml.pre");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "gpt-2");
    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for tok in ["a", "b", "\u{0120}", "c", "d", "e", "f", "<eos>"] {
        push_str(&mut bytes, tok);
    }
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for kind in [1u32, 1, 1, 1, 1, 1, 1, 3] {
        bytes.extend_from_slice(&kind.to_le_bytes());
    }
    push_str(&mut bytes, "tokenizer.ggml.merges");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    for (k, v) in ints {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [
        ("llama.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("llama.rope.freq_base", 10000.0),
    ] {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let tensors: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[512, 8]),
        ("output_norm.weight", &[512]),
        ("output.weight", &[512, 8]),
        ("blk.0.attn_norm.weight", &[512]),
        ("blk.0.attn_q.weight", &[512, 512]),
        ("blk.0.attn_k.weight", &[512, 512]),
        ("blk.0.attn_v.weight", &[512, 512]),
        ("blk.0.attn_output.weight", &[512, 512]),
        ("blk.0.ffn_norm.weight", &[512]),
        ("blk.0.ffn_gate.weight", &[512, 512]),
        ("blk.0.ffn_up.weight", &[512, 512]),
        ("blk.0.ffn_down.weight", &[512, 512]),
    ];
    let mut data = Vec::new();
    for &(name, dims) in tensors {
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        push_str(&mut bytes, name);
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            bytes.extend_from_slice(&d.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        for idx in 0..elems {
            let v = if dims.len() == 1 {
                1.0
            } else if name == "token_embd.weight" {
                let col = idx % 512;
                if col < 256 { 2.0 } else { 0.001 }
            } else {
                (((idx * 7 + 3) % 29) as f32 - 14.0) * 0.01
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
    }
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&data);
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn tune_and_reset_cli_roundtrip_on_synthetic_model() {
    let model = std::env::temp_dir().join(format!("palito-cli-tune-{}.gguf", std::process::id()));
    write_cli_tunable_gguf(&model);
    let _ = palito::autotune::reset_model(&model, false);

    // 1. Running `palito tune` before telemetry exists fails with a clear hint
    let early = palito(&["tune", model.to_str().unwrap(), "--min-tokens", "4"], None);
    assert_eq!(early.status.code(), Some(1));
    let early_err = stderr(&early);
    assert!(early_err.contains("error:"), "{early_err}");
    assert!(early_err.contains("hint:"), "{early_err}");

    // 2. Run `palito generate --auto-tune` to collect telemetry
    let gen1 = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b a b",
            "--tokens",
            "4",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen1.status.success(), "{}", stderr(&gen1));
    let j1: serde_json::Value = serde_json::from_slice(&gen1.stdout).unwrap();
    let baseline_bytes = j1["memory"]["weights_allocated_bytes"].as_u64().unwrap();

    // 3. Explicit `palito tune <model> --min-tokens 2 --percentile 50 --json`
    let tuned = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--min-tokens",
            "2",
            "--percentile",
            "50",
            "--json",
        ],
        None,
    );
    assert!(tuned.status.success(), "{}", stderr(&tuned));
    let tj: serde_json::Value = serde_json::from_slice(&tuned.stdout).unwrap();
    assert!(tj["cold_dense_blocks"].as_u64().unwrap() > 0);

    // 4. Subsequent `palito generate --auto-tune` uses lower weight memory
    let gen2 = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b",
            "--tokens",
            "2",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen2.status.success(), "{}", stderr(&gen2));
    let j2: serde_json::Value = serde_json::from_slice(&gen2.stdout).unwrap();
    assert!(j2["memory"]["weights_allocated_bytes"].as_u64().unwrap() < baseline_bytes);

    // 5. `palito reset <model> --json` restores baseline
    let rst = palito(&["reset", model.to_str().unwrap(), "--json"], None);
    assert!(rst.status.success(), "{}", stderr(&rst));
    let rj: serde_json::Value = serde_json::from_slice(&rst.stdout).unwrap();
    assert_eq!(rj["removed_overlay"], true);
    assert_eq!(rj["removed_stats"], true);

    let _ = std::fs::remove_file(&model);
}

#[test]
fn auto_tune_rejects_plt1_invalid_percentile_parallel_and_unsupported_backends() {
    let dir = std::env::temp_dir().join(format!("palito-cli-reject-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("tiny.gguf");
    write_cli_tunable_gguf(&gguf);
    let plt1 = dir.join("fake.palito");
    std::fs::write(&plt1, b"PALITO1\0\0\0\0\0\0\0\0\0").unwrap();

    // Invalid percentiles rejected by clap
    let bad_zero = palito(&["tune", gguf.to_str().unwrap(), "--percentile", "0"], None);
    assert_eq!(bad_zero.status.code(), Some(2));
    let bad_high = palito(&["tune", gguf.to_str().unwrap(), "--percentile", "95"], None);
    assert_eq!(bad_high.status.code(), Some(2));

    // .palito file rejected for `generate --auto-tune`
    let plt1_gen = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            plt1.to_str().unwrap(),
            "--prompt",
            "a",
            "--auto-tune",
        ],
        None,
    );
    assert_eq!(plt1_gen.status.code(), Some(1));
    assert!(
        stderr(&plt1_gen).contains("--auto-tune currently supports GGUF models"),
        "{}",
        stderr(&plt1_gen)
    );

    // .palito file rejected for `run --auto-tune`
    let plt1_run = palito(
        &["run", plt1.to_str().unwrap(), "--auto-tune", "a"],
        None,
    );
    assert_eq!(plt1_run.status.code(), Some(1));
    assert!(
        stderr(&plt1_run).contains("--auto-tune currently supports GGUF models"),
        "{}",
        stderr(&plt1_run)
    );

    // `serve --parallel 2 --auto-tune` rejected cleanly
    let parallel_serve = palito(
        &[
            "serve",
            "--model",
            gguf.to_str().unwrap(),
            "--parallel",
            "2",
            "--auto-tune",
        ],
        None,
    );
    assert_eq!(parallel_serve.status.code(), Some(1));
    assert!(
        stderr(&parallel_serve).contains("error:"),
        "{}",
        stderr(&parallel_serve)
    );

    // Unsupported backends rejected when compiled in
    #[cfg(feature = "cuda")]
    {
        let out = palito(
            &[
                "generate",
                "--backend",
                "reference",
                "--model",
                gguf.to_str().unwrap(),
                "--prompt",
                "a",
                "--auto-tune",
            ],
            None,
        );
        assert_eq!(out.status.code(), Some(1));
        assert!(stderr(&out).contains("error:"), "{}", stderr(&out));
    }

    #[cfg(feature = "vulkan")]
    {
        let out = palito(
            &[
                "generate",
                "--backend",
                "vulkan",
                "--model",
                gguf.to_str().unwrap(),
                "--prompt",
                "a",
                "--auto-tune",
            ],
            None,
        );
        assert_eq!(out.status.code(), Some(1));
        assert!(stderr(&out).contains("error:"), "{}", stderr(&out));
    }

    let _ = palito::autotune::reset_model(&gguf, false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "cuda")]
#[test]
fn tune_and_reset_cli_roundtrip_on_cuda_synthetic_model() {
    if !palito::cuda::is_available(0) {
        return;
    }
    let model = std::env::temp_dir().join(format!(
        "palito-cli-tune-cuda-{}.gguf",
        std::process::id()
    ));
    write_cli_tunable_gguf(&model);
    let _ = palito::autotune::reset_model(&model, false);

    // 1. Run `palito generate --backend cuda --auto-tune` to collect GPU telemetry
    let gen1 = palito(
        &[
            "generate",
            "--backend",
            "cuda",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b a b",
            "--tokens",
            "4",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen1.status.success(), "{}", stderr(&gen1));
    let j1: serde_json::Value = serde_json::from_slice(&gen1.stdout).unwrap();
    assert_eq!(j1["memory"]["allocation_domain"].as_str(), Some("cuda"));
    let baseline_bytes = j1["memory"]["weights_allocated_bytes"].as_u64().unwrap();

    // 2. Explicit `palito tune <model> --min-tokens 2 --percentile 50 --json`
    let tuned = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--min-tokens",
            "2",
            "--percentile",
            "50",
            "--json",
        ],
        None,
    );
    assert!(tuned.status.success(), "{}", stderr(&tuned));
    let tj: serde_json::Value = serde_json::from_slice(&tuned.stdout).unwrap();
    assert!(tj["cold_dense_blocks"].as_u64().unwrap() > 0);

    // 3. Subsequent `palito generate --backend cuda --auto-tune` loads overlay with lower VRAM
    let gen2 = palito(
        &[
            "generate",
            "--backend",
            "cuda",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b",
            "--tokens",
            "2",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen2.status.success(), "{}", stderr(&gen2));
    let j2: serde_json::Value = serde_json::from_slice(&gen2.stdout).unwrap();
    assert_eq!(j2["memory"]["allocation_domain"].as_str(), Some("cuda"));
    let tuned_bytes = j2["memory"]["weights_allocated_bytes"].as_u64().unwrap();
    assert!(
        tuned_bytes < baseline_bytes,
        "expected CUDA weights_allocated_bytes ({tuned_bytes}) < baseline ({baseline_bytes})"
    );

    // 4. `palito reset <model> --json` restores baseline
    let rst = palito(&["reset", model.to_str().unwrap(), "--json"], None);
    assert!(rst.status.success(), "{}", stderr(&rst));

    let _ = std::fs::remove_file(&model);
}

#[test]
fn tune_cli_supports_decoupled_dense_and_moe_percentiles() {
    let model = std::env::temp_dir().join(format!(
        "palito-cli-tune-decoupled-{}.gguf",
        std::process::id()
    ));
    write_cli_tunable_gguf(&model);
    let _ = palito::autotune::reset_model(&model, false);

    // Collect telemetry first
    let gen1 = palito(
        &[
            "generate",
            "--backend",
            "cpu",
            "--model",
            model.to_str().unwrap(),
            "--prompt",
            "a b a b",
            "--tokens",
            "4",
            "--auto-tune",
            "--json",
        ],
        None,
    );
    assert!(gen1.status.success(), "{}", stderr(&gen1));

    // Decoupled: dense=0, moe=50 succeeds and leaves cold_dense_blocks == 0 while counting total_dense_blocks > 0
    let tuned = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--dense-percentile",
            "0",
            "--moe-percentile",
            "50",
            "--min-tokens",
            "2",
            "--json",
        ],
        None,
    );
    assert!(tuned.status.success(), "{}", stderr(&tuned));
    let tj: serde_json::Value = serde_json::from_slice(&tuned.stdout).unwrap();
    assert_eq!(tj["cold_dense_blocks"].as_u64().unwrap(), 0);
    assert!(tj["total_dense_blocks"].as_u64().unwrap() > 0);

    // Both 0 fails policy validation with exit code 1
    let both_zero = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--dense-percentile",
            "0",
            "--moe-percentile",
            "0",
            "--min-tokens",
            "2",
        ],
        None,
    );
    assert_eq!(both_zero.status.code(), Some(1), "{}", stderr(&both_zero));

    // > 90 rejected by clap with exit code 2
    let bad_dense = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--dense-percentile",
            "91",
        ],
        None,
    );
    assert_eq!(bad_dense.status.code(), Some(2));
    let bad_moe = palito(
        &[
            "tune",
            model.to_str().unwrap(),
            "--moe-percentile",
            "91",
        ],
        None,
    );
    assert_eq!(bad_moe.status.code(), Some(2));

    let _ = palito::autotune::reset_model(&model, false);
    let _ = std::fs::remove_file(&model);
}


#[cfg(feature = "cuda")]
#[test]
fn ram_limit_parses() {
    for command in ["run", "chat", "serve"] {
        let help = palito(&[command, "--help"], None);
        assert!(
            String::from_utf8_lossy(&help.stdout).contains("--ram-limit"),
            "{command} --help lacks --ram-limit"
        );
        // A good size gets past argument parsing (exit code 2) to the missing model.
        for (size, parses) in [("24GiB", true), ("lots", false)] {
            let model = ["--model", "/nonexistent.gguf", "--ram-limit", size];
            let args: Vec<&str> = match command {
                "run" => vec![command, "/nonexistent.gguf", "--ram-limit", size, "hi"],
                _ => std::iter::once(command).chain(model).collect(),
            };
            let out = palito(&args, None);
            assert!(!out.status.success());
            assert_eq!(
                stderr(&out).contains("--ram-limit"),
                !parses,
                "{command} {size}: {}",
                stderr(&out)
            );
        }
    }
}
