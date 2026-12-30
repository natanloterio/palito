#![cfg(feature = "cuda")]
use palito::{
    Config, Executor, GenerationMode,
    backend::Backend,
    cuda::{CudaBackend, CudaMatmul, CudaOptions, reference::ReferenceBackend},
};
use std::{fs, path::PathBuf};

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn tiny_moe(used: u32) -> Vec<u8> {
    tiny_moe_weights(used, false)
}

fn tiny_moe_weights(used: u32, overflow_first_token: bool) -> Vec<u8> {
    tiny_weights(used, overflow_first_token, false)
}

fn tiny_weights(used: u32, overflow_first_token: bool, dense: bool) -> Vec<u8> {
    let layers = if dense && !overflow_first_token { 2 } else { 1 };
    tiny_weights_shape(
        used,
        overflow_first_token,
        dense,
        layers,
        if dense { 160 } else { 8 },
    )
}

fn tiny_weights_shape(
    used: u32,
    overflow_first_token: bool,
    dense: bool,
    layers: u32,
    context: u32,
) -> Vec<u8> {
    tiny_weights_arch(
        if dense { "llama" } else { "qwen3moe" },
        used,
        overflow_first_token,
        layers,
        context,
        4,
    )
}

fn tiny_weights_arch(
    arch: &str,
    used: u32,
    overflow_first_token: bool,
    layers: u32,
    context: u32,
    value_length: u32,
) -> Vec<u8> {
    let dense = arch != "qwen3moe";
    let qk_norm = arch != "llama";
    let mut integers = if dense {
        vec![
            ("embedding_length", 4),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("block_count", layers),
            ("feed_forward_length", 4),
            ("context_length", context),
            ("rope.dimension_count", if qk_norm { 4 } else { 2 }),
        ]
    } else {
        vec![
            ("embedding_length", 4),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("block_count", layers),
            ("expert_feed_forward_length", 4),
            ("expert_count", 3),
            ("expert_used_count", used),
            ("context_length", context),
        ]
    };
    if qk_norm {
        integers.extend([
            ("attention.key_length", 4),
            ("attention.value_length", value_length),
        ]);
    }
    if arch == "gemma3" {
        integers.extend([
            ("attention.sliding_window", 2),
            ("attention.sliding_window_pattern", 2),
        ]);
    }
    let mut tensors: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".to_owned(), vec![4, 4]),
        ("output_norm.weight".to_owned(), vec![4]),
        ("output.weight".to_owned(), vec![4, 4]),
    ];
    for layer in 0..layers {
        let q = if qk_norm { 8 } else { 4 };
        let kv = if qk_norm { 4 } else { 2 };
        for (name, dims) in [
            ("attn_norm.weight", vec![4]),
            ("attn_q.weight", vec![4, q]),
            ("attn_k.weight", vec![4, kv]),
            ("attn_v.weight", vec![4, kv]),
            ("attn_output.weight", vec![q, 4]),
        ] {
            tensors.push((format!("blk.{layer}.{name}"), dims));
        }
        if qk_norm {
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                tensors.push((format!("blk.{layer}.{name}"), vec![4]));
            }
            if arch == "gemma3" {
                for name in ["post_attention_norm.weight", "post_ffw_norm.weight"] {
                    tensors.push((format!("blk.{layer}.{name}"), vec![4]));
                }
            }
        }
        tensors.push((format!("blk.{layer}.ffn_norm.weight"), vec![4]));
        if dense {
            for name in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                tensors.push((format!("blk.{layer}.{name}"), vec![4, 4]));
            }
        } else {
            tensors.push((format!("blk.{layer}.ffn_gate_inp.weight"), vec![4, 3]));
            for name in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                tensors.push((format!("blk.{layer}.{name}"), vec![4, 4, 3]));
            }
        }
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(integers.len() as u64 + 6).to_le_bytes());
    string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    string(&mut bytes, arch);
    for (name, value) in integers {
        string(&mut bytes, &format!("{arch}.{name}"));
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    string(&mut bytes, "tokenizer.ggml.eos_token_id");
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&3u32.to_le_bytes());
    string(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&4u64.to_le_bytes());
    let tokens = if arch == "gemma3" {
        ["a", "b", "<end_of_turn>", "<eos>"]
    } else {
        ["a", "b", "<|endoftext|>", "<|im_end|>"]
    };
    for token in tokens {
        string(&mut bytes, token);
    }
    string(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&4u64.to_le_bytes());
    for kind in [1u32, 1, 3, 3] {
        bytes.extend_from_slice(&kind.to_le_bytes());
    }
    for (name, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-6f32),
        ("rope.freq_base", 1000000.0),
    ] {
        string(&mut bytes, &format!("{arch}.{name}"));
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut data = Vec::new();
    for (t, (name, dims)) in tensors.into_iter().enumerate() {
        while data.len() % 32 != 0 {
            data.push(0);
        }
        string(&mut bytes, &name);
        bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in &dims {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for i in 0..dims.iter().product::<u64>() {
            let value = if dims.len() == 1 {
                1.0
            } else if overflow_first_token {
                if name == "token_embd.weight" {
                    if i == 0 || i == 5 { 1.0 } else { 0.0 }
                } else if (name.ends_with("ffn_gate_exps.weight")
                    || name.ends_with("ffn_up_exps.weight")
                    || name.ends_with("ffn_gate.weight")
                    || name.ends_with("ffn_up.weight"))
                    && i % 4 == 0
                {
                    f32::MAX
                } else {
                    0.0
                }
            } else {
                ((i * 17 + t as u64 * 5) % 31) as f32 / 64.0 - 0.25
            };
            data.extend_from_slice(&value.to_le_bytes());
        }
    }
    while bytes.len() % 32 != 0 {
        bytes.push(0);
    }
    bytes.extend(data);
    bytes
}

struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str, used: u32) -> Self {
        Self::from_bytes(name, &tiny_moe(used))
    }

    fn from_bytes(name: &str, bytes: &[u8]) -> Self {
        use std::io::Write;
        let path =
            std::env::temp_dir().join(format!("rust-cuda-{}-{name}.gguf", std::process::id()));
        fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap()
            .write_all(bytes)
            .unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_file(&self.0).unwrap();
    }
}
fn config() -> Config {
    Config {
        context_tokens: 8,
        batch_tokens: 3,
        prefill_chunk: 3,
        threads: 2,
    }
}

#[test]
#[ignore = "requires CUDA 13 and an idle GPU; run serially in release mode"]
fn captured_decode_matches_full_logits_token_only_generation_and_context_reset() {
    for (dense, matmul) in [
        (false, CudaMatmul::F32),
        (true, CudaMatmul::F32),
        (false, CudaMatmul::F32Tiled),
        (true, CudaMatmul::F32Tiled),
    ] {
        let fixture = Fixture::from_bytes(
            if dense { "graph-dense" } else { "graph-moe" },
            &tiny_weights_shape(if dense { 1 } else { 2 }, false, dense, 2, 32),
        );
        let config = Config {
            context_tokens: 32,
            batch_tokens: 7,
            prefill_chunk: 7,
            threads: 2,
        };
        let mut baseline = CudaBackend::open(
            &fixture.0,
            &config,
            CudaOptions {
                matmul,
                ..Default::default()
            },
        )
        .unwrap();
        let mut captured = CudaBackend::open(
            &fixture.0,
            &config,
            CudaOptions {
                matmul,
                decode_graph: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut position = 0;
        for ids in [
            vec![0, 1, 0],
            vec![1],
            vec![0, 1, 0, 1, 1, 0, 1],
            vec![0],
            vec![1],
        ] {
            baseline.evaluate(&ids, position).unwrap();
            captured.evaluate(&ids, position).unwrap();
            assert_eq!(captured.logits().unwrap(), baseline.logits().unwrap());
            position += ids.len() as u32;
        }
        baseline.evaluate(&[0], position).unwrap();
        captured.evaluate_for_sampling(&[0], position).unwrap();
        assert!(captured.logits().is_err());
        assert_eq!(
            captured.sample_greedy().unwrap(),
            baseline.sample_greedy().unwrap()
        );
        assert!(captured.evaluate_for_sampling(&[4], position + 1).is_err());
        assert_eq!(
            captured.sample_greedy().unwrap(),
            baseline.sample_greedy().unwrap()
        );
        let mut baseline = Executor::new(baseline, config.clone()).unwrap();
        let mut captured = Executor::new(captured, config).unwrap();
        for mode in [GenerationMode::FixedLength, GenerationMode::UntilEog] {
            for prompt in [vec![0], vec![0, 1, 0, 1, 0, 1, 0, 1]] {
                let count = 33 - prompt.len() as u32;
                let expected = baseline.generate(&prompt, count, mode).unwrap();
                let actual = captured.generate(&prompt, count, mode).unwrap();
                assert_eq!(actual.generated_tokens, expected.generated_tokens);
                assert_eq!(actual.decode_steps, expected.decode_steps);
                assert_eq!(
                    captured.memory_usage().unwrap().kv_live_bytes,
                    baseline.memory_usage().unwrap().kv_live_bytes
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA 13 and an idle GPU; run serially in release mode"]
fn captured_decode_poisoning_requires_reset_and_rejects_unsupported_context() {
    let fixture = Fixture::from_bytes("graph-poison", &tiny_moe_weights(2, true));
    let mut backend = CudaBackend::open(
        &fixture.0,
        &config(),
        CudaOptions {
            decode_graph: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(backend.evaluate_for_sampling(&[0], 0).is_err());
    assert!(backend.sample_greedy().is_err());
    assert!(backend.evaluate_for_sampling(&[1], 0).is_err());
    backend.reset().unwrap();
    backend.evaluate_for_sampling(&[1], 0).unwrap();
    assert!(backend.sample_greedy().is_ok());
    let unsupported = Fixture::from_bytes(
        "graph-unsupported",
        &tiny_weights_shape(2, false, false, 1, 2048),
    );
    let config = Config {
        context_tokens: 2048,
        ..config()
    };
    assert!(
        CudaBackend::open(
            &unsupported.0,
            &config,
            CudaOptions {
                decode_graph: true,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn moe_cpu_oracle_preserves_causal_state_across_chunks_and_reset() {
    let fixture = Fixture::new("reference", 2);
    let mut reference = ReferenceBackend::open(&fixture.0, &config()).unwrap();
    assert!(reference.is_eog(2));
    assert!(reference.is_eog(3));
    assert!(!reference.is_eog(0));
    reference.evaluate(&[0, 1, 2], 0).unwrap();
    let expected = reference.logits().unwrap().to_vec();
    assert!(reference.evaluate(&[4], 3).is_err());
    assert_eq!(reference.logits().unwrap(), expected);
    reference.evaluate(&[3, 0, 1], 3).unwrap();
    reference.reset().unwrap();
    assert!(reference.logits().is_err());
    for (i, token) in [0, 1, 2].into_iter().enumerate() {
        reference.evaluate(&[token], i as u32).unwrap();
    }
    assert_eq!(reference.logits().unwrap(), expected);
    let mut executor = Executor::new(reference, config()).unwrap();
    let sample = executor
        .generate(&[0, 1, 2, 0, 1], 4, GenerationMode::FixedLength)
        .unwrap();
    assert_eq!(sample.generated_tokens.len(), 4);
    assert!(
        executor
            .generate(&[0, 1, 2, 0, 1], 5, GenerationMode::FixedLength)
            .is_err()
    );
}

#[test]
fn dense_qwen3_cpu_handles_wide_queries_and_rejects_mismatched_heads() {
    let good = Fixture::from_bytes("qwen3", &tiny_weights_arch("qwen3", 0, false, 2, 8, 4));
    let bad = Fixture::from_bytes(
        "qwen3-bad-heads",
        &tiny_weights_arch("qwen3", 0, false, 2, 8, 2),
    );
    let mut backend = ReferenceBackend::open(&good.0, &config()).unwrap();
    assert_eq!(backend.info().architecture, "qwen3");
    assert!(backend.is_eog(2));
    assert!(backend.is_eog(3));
    assert!(!backend.is_eog(0));
    assert!(ReferenceBackend::open(&bad.0, &config()).is_err());
    backend.evaluate(&[0, 1, 0], 0).unwrap();
    let expected = backend.logits().unwrap().to_vec();
    backend.reset().unwrap();
    for (position, token) in [0, 1, 0].into_iter().enumerate() {
        backend.evaluate(&[token], position as u32).unwrap();
    }
    assert_eq!(backend.logits().unwrap(), expected);
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_dense_qwen3_matches_cpu_across_prefill_and_decode() {
    let fixture = Fixture::from_bytes("qwen3-gpu", &tiny_weights_arch("qwen3", 0, false, 2, 8, 4));
    let mut gpu = CudaBackend::open(&fixture.0, &config(), CudaOptions::default()).unwrap();
    let mut reference = ReferenceBackend::open(&fixture.0, &config()).unwrap();
    for (position, tokens) in [(0, &[0, 1, 0][..]), (3, &[1, 0][..]), (5, &[1][..])] {
        gpu.evaluate(tokens, position).unwrap();
        reference.evaluate(tokens, position).unwrap();
        let expected = reference.logits().unwrap();
        let actual = gpu.logits().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
        assert_eq!(
            gpu.sample_greedy().unwrap(),
            reference.sample_greedy().unwrap()
        );
    }
}

#[test]
fn gemma3_reference_masks_evicted_tokens_only_in_local_layers() {
    let local = Fixture::from_bytes(
        "gemma-local",
        &tiny_weights_arch("gemma3", 0, false, 1, 8, 4),
    );
    let mixed = Fixture::from_bytes(
        "gemma-mixed",
        &tiny_weights_arch("gemma3", 0, false, 2, 8, 4),
    );
    for (fixture, evicted) in [(&local, true), (&mixed, false)] {
        let mut backend = ReferenceBackend::open(&fixture.0, &config()).unwrap();
        assert!(backend.is_eog(2) && backend.is_eog(3));
        assert!(!backend.is_eog(0));
        backend.evaluate(&[0, 1, 0], 0).unwrap();
        let expected = backend.logits().unwrap().to_vec();
        backend.reset().unwrap();
        backend.evaluate(&[0, 1], 0).unwrap();
        backend.evaluate(&[0], 2).unwrap();
        assert_eq!(backend.logits().unwrap(), expected);
        backend.reset().unwrap();
        backend.evaluate(&[1, 1, 0], 0).unwrap();
        assert_eq!(backend.logits().unwrap() == expected, evicted);
    }
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_gemma3_matches_cpu_across_local_window_and_split_prefill() {
    let fixture = Fixture::from_bytes("gemma-gpu", &tiny_weights_arch("gemma3", 0, false, 2, 8, 4));
    let mut gpu = CudaBackend::open(&fixture.0, &config(), CudaOptions::default()).unwrap();
    let mut reference = ReferenceBackend::open(&fixture.0, &config()).unwrap();
    for (position, tokens) in [(0, &[0, 1, 0][..]), (3, &[1][..]), (4, &[0, 1][..])] {
        gpu.evaluate(tokens, position).unwrap();
        reference.evaluate(tokens, position).unwrap();
        let actual = gpu.logits().unwrap();
        let expected = reference.logits().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "position {position}: {a} != {b}");
        }
    }
}

#[test]
fn moe_loader_rejects_empty_or_excessive_top_k() {
    for used in [0, 4] {
        let fixture = Fixture::new(&format!("invalid-{used}"), used);
        assert!(ReferenceBackend::open(&fixture.0, &config()).is_err());
    }
}

#[test]
fn reference_trace_is_position_filtered_and_preserves_execution() {
    let fixture = Fixture::new("reference-trace", 2);
    let path = fixture.0.with_extension("jsonl");
    let mut reference = ReferenceBackend::open(&fixture.0, &config()).unwrap();
    let mut traced = ReferenceBackend::open(&fixture.0, &config()).unwrap();
    traced.trace_at(&path, 2).unwrap();
    assert!(traced.trace_at(&path, 2).is_err());
    reference.evaluate(&[0, 1, 2], 0).unwrap();
    traced.evaluate(&[0, 1, 2], 0).unwrap();
    assert_eq!(traced.logits().unwrap(), reference.logits().unwrap());
    let records: Vec<serde_json::Value> = fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(!records.is_empty());
    assert!(
        records
            .iter()
            .all(|r| r["position"] == 2 && r["layer"] == 0)
    );
    let selected = records
        .iter()
        .find(|r| r["stage"] == "ffn_moe_topk")
        .unwrap();
    assert_eq!(selected["values"].as_array().unwrap().len(), 2);
    drop(traced);
    fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_moe_matches_cpu_with_wider_queries_qk_norm_neox_and_reset() {
    let fixture = Fixture::new("gpu", 2);
    let mut gpu = CudaBackend::open(&fixture.0, &config(), CudaOptions::default()).unwrap();
    let mut reference = ReferenceBackend::open(&fixture.0, &config()).unwrap();
    for tokens in [&[0, 1, 2][..], &[2, 0][..]] {
        gpu.reset().unwrap();
        reference.reset().unwrap();
        gpu.evaluate(tokens, 0).unwrap();
        reference.evaluate(tokens, 0).unwrap();
        for (&a, &b) in gpu
            .logits()
            .unwrap()
            .iter()
            .zip(reference.logits().unwrap())
        {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
        assert_eq!(
            gpu.sample_greedy().unwrap(),
            reference.sample_greedy().unwrap()
        );
        let expected = gpu.logits().unwrap().to_vec();
        assert!(gpu.evaluate(&[4], tokens.len() as u32).is_err());
        assert_eq!(gpu.logits().unwrap(), expected);
    }

    gpu.reset().unwrap();
    reference.reset().unwrap();
    let tokens = [0, 1, 2, 0, 1, 0, 1, 0];
    for (position, chunk) in tokens.chunks(3).enumerate() {
        gpu.evaluate(chunk, (position * 3) as u32).unwrap();
        reference.evaluate(chunk, (position * 3) as u32).unwrap();
        for (a, b) in gpu
            .logits()
            .unwrap()
            .iter()
            .zip(reference.logits().unwrap())
        {
            assert!((a - b).abs() < 1e-5, "nonzero-position batch: {a} != {b}");
        }
    }
    let expected = gpu.logits().unwrap().to_vec();
    gpu.reset().unwrap();
    for (position, token) in tokens.iter().enumerate() {
        gpu.evaluate(&[*token], position as u32).unwrap();
    }
    assert_eq!(gpu.logits().unwrap(), expected);
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_skipped_logits_cannot_hide_an_earlier_tokens_numerical_failure() {
    let fixture = Fixture::from_bytes("overflow", &tiny_moe_weights(2, true));
    let mut gpu = CudaBackend::open(&fixture.0, &config(), CudaOptions::default()).unwrap();
    gpu.evaluate(&[1], 0).unwrap();
    assert!(gpu.logits().unwrap().iter().all(|&x| x == 0.0));
    gpu.reset().unwrap();
    assert!(gpu.evaluate(&[0, 1], 0).is_err());
    assert!(gpu.logits().is_err());
    assert!(gpu.evaluate(&[1], 0).is_err());
    gpu.reset().unwrap();
    gpu.evaluate(&[1], 0).unwrap();
    assert!(gpu.logits().unwrap().iter().all(|&x| x == 0.0));
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_dense_prefill_preserves_causality_chunks_capacity_and_budget() {
    check_batched_prefill(true, 0);
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_grouped_moe_prefill_preserves_causality_chunks_capacity_and_budget() {
    for used in [1, 2, 3] {
        check_batched_prefill(false, used);
    }
}

fn check_batched_prefill(dense: bool, used: u32) {
    let fixture = Fixture::from_bytes(
        &format!("batched-{dense}-{used}"),
        &tiny_weights_shape(used, false, dense, 2, 160),
    );
    let config = Config {
        batch_tokens: 8,
        prefill_chunk: 8,
        ..config()
    };
    let mut gpu = CudaBackend::open(&fixture.0, &config, CudaOptions::default()).unwrap();
    let mut sequential = CudaBackend::open(
        &fixture.0,
        &Config {
            batch_tokens: 1,
            prefill_chunk: 1,
            ..config.clone()
        },
        CudaOptions::default(),
    )
    .unwrap();
    let mut reference = ReferenceBackend::open(&fixture.0, &config).unwrap();
    let tokens = [0, 1, 2, 0, 3, 1, 2, 0];
    for chunks in [&[8][..], &[1, 5, 2][..], &[3, 1, 4][..], &[4, 4][..]] {
        gpu.reset().unwrap();
        sequential.reset().unwrap();
        reference.reset().unwrap();
        let mut position = 0;
        for &count in chunks {
            let input = &tokens[position..position + count];
            gpu.evaluate(input, position as u32).unwrap();
            reference.evaluate(input, position as u32).unwrap();
            for (i, &token) in input.iter().enumerate() {
                sequential
                    .evaluate(&[token], (position + i) as u32)
                    .unwrap();
            }
            assert_eq!(gpu.logits().unwrap(), sequential.logits().unwrap());
            for (&a, &b) in gpu
                .logits()
                .unwrap()
                .iter()
                .zip(reference.logits().unwrap())
            {
                assert!((a - b).abs() < 1e-5, "dense GQA: {a} != {b}");
            }
            let expected = gpu.logits().unwrap().to_vec();
            assert!(gpu.evaluate(&[4], (position + count) as u32).is_err());
            assert_eq!(gpu.logits().unwrap(), expected);
            position += count;
        }
        assert!(gpu.evaluate(&[0], 8).is_err());
    }
    // Reset must hide the future KV written by the preceding full-context batch.
    gpu.reset().unwrap();
    sequential.reset().unwrap();
    gpu.evaluate(&[3, 2, 1], 0).unwrap();
    for (i, token) in [3, 2, 1].into_iter().enumerate() {
        sequential.evaluate(&[token], i as u32).unwrap();
    }
    assert_eq!(gpu.logits().unwrap(), sequential.logits().unwrap());
    let usage = gpu.memory_usage().unwrap();
    let small = sequential.memory_usage().unwrap();
    assert!(usage.workspace_allocated_bytes > small.workspace_allocated_bytes);
    assert_eq!(usage.kv_allocated_bytes, small.kv_allocated_bytes);
    for (budget, accepted) in [
        (usage.numerical_reservation_bytes, true),
        (usage.numerical_reservation_bytes - 1, false),
    ] {
        let result = CudaBackend::open(
            &fixture.0,
            &config,
            CudaOptions {
                memory_limit_bytes: budget,
                ..CudaOptions::default()
            },
        );
        assert_eq!(result.is_ok(), accepted, "dense workspace budget {budget}");
    }

    let large = Config {
        context_tokens: 160,
        batch_tokens: 160,
        prefill_chunk: 160,
        ..config
    };
    let mut gpu = CudaBackend::open(&fixture.0, &large, CudaOptions::default()).unwrap();
    let mut reference = ReferenceBackend::open(&fixture.0, &large).unwrap();
    let tokens: Vec<_> = (0..129).map(|i| i % 4).collect();
    gpu.evaluate(&tokens, 0).unwrap();
    reference.evaluate(&tokens, 0).unwrap();
    for (&a, &b) in gpu
        .logits()
        .unwrap()
        .iter()
        .zip(reference.logits().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-5,
            "internal 128-token boundary: {a} != {b}"
        );
    }
    gpu.evaluate(&[1, 2, 3], 129).unwrap();
    reference.evaluate(&[1, 2, 3], 129).unwrap();
    for (&a, &b) in gpu
        .logits()
        .unwrap()
        .iter()
        .zip(reference.logits().unwrap())
    {
        assert!(
            (a - b).abs() < 1e-5,
            "nonzero internal boundary: {a} != {b}"
        );
    }
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_batched_attention_falls_back_above_fused_context_limit() {
    let fixture = Fixture::from_bytes(
        "attention-fallback",
        &tiny_weights_shape(0, false, true, 2, 1025),
    );
    let config = Config {
        context_tokens: 1025,
        batch_tokens: 8,
        prefill_chunk: 8,
        ..config()
    };
    let mut gpu = CudaBackend::open(&fixture.0, &config, CudaOptions::default()).unwrap();
    let mut reference = ReferenceBackend::open(&fixture.0, &config).unwrap();
    for (position, tokens) in [(0, &[0, 1, 2, 3][..]), (4, &[3, 1, 2][..])] {
        gpu.evaluate(tokens, position).unwrap();
        reference.evaluate(tokens, position).unwrap();
        for (&a, &b) in gpu
            .logits()
            .unwrap()
            .iter()
            .zip(reference.logits().unwrap())
        {
            assert!((a - b).abs() < 1e-5, "unfused fallback: {a} != {b}");
        }
    }
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_dense_prefill_numerical_failure_is_sticky_until_reset() {
    let fixture = Fixture::from_bytes("dense-overflow", &tiny_weights(0, true, true));
    for options in [
        CudaOptions::default(),
        CudaOptions {
            matmul: CudaMatmul::Int8Fast,
            kv_cache: palito::cuda::KvCacheType::Q4_0,
            ..CudaOptions::default()
        },
    ] {
        let mut gpu = CudaBackend::open(&fixture.0, &config(), options).unwrap();
        gpu.evaluate(&[1, 1], 0).unwrap();
        assert!(gpu.logits().unwrap().iter().all(|&x| x == 0.0));
        gpu.reset().unwrap();
        assert!(gpu.evaluate(&[0, 1], 0).is_err());
        assert!(gpu.logits().is_err());
        assert!(gpu.evaluate(&[1, 1], 0).is_err());
        gpu.reset().unwrap();
        gpu.evaluate(&[1, 1], 0).unwrap();
        assert!(gpu.logits().unwrap().iter().all(|&x| x == 0.0));
    }
}

#[test]
#[ignore = "requires CUDA 13 NVRTC/driver; run serially in release mode"]
fn gpu_fit_context_shrinks_to_the_largest_admitted_step() {
    let fixture = Fixture::from_bytes("fit-context", &tiny_weights_shape(2, false, false, 2, 4096));
    let config = Config {
        context_tokens: 4096,
        batch_tokens: 8,
        prefill_chunk: 8,
        ..config()
    };
    let full = CudaBackend::open(&fixture.0, &config, CudaOptions::default()).unwrap();
    let full_bytes = full.memory_usage().unwrap().numerical_reservation_bytes;
    let per_token = full.memory_usage().unwrap().kv_allocated_bytes / 4096;
    drop(full);
    // A budget that admits about half the context: fitted to a 256-token step below.
    let budget = full_bytes - per_token * 2000;
    let options = CudaOptions {
        memory_limit_bytes: budget,
        fit_context: true,
        ..CudaOptions::default()
    };
    let fitted = CudaBackend::open(&fixture.0, &config, options.clone()).unwrap();
    let context = fitted.info().context_tokens;
    assert!(context < 4096 && context % 256 == 0, "fitted {context}");
    assert!(fitted.memory_usage().unwrap().numerical_reservation_bytes <= budget);
    let next = Config {
        context_tokens: context + 256,
        ..config.clone()
    };
    let strict = CudaOptions {
        fit_context: false,
        ..options.clone()
    };
    assert!(CudaBackend::open(&fixture.0, &next, strict).is_err());
    // Without fitting the same budget refuses the full context.
    assert!(
        CudaBackend::open(
            &fixture.0,
            &config,
            CudaOptions {
                fit_context: false,
                ..options
            }
        )
        .is_err()
    );
}

/// Prompt-sized prefill through the relaxed tensor-core profiles against the strict
/// f32-tiled profile on real models whose projections are not K-quants (Q8_0 and
/// F16 take dedicated tensor-core paths there). Relaxed gate of the CUDA policy:
/// same argmax, cosine >= 0.99999 and max_abs <= 0.15 for int8-prefill; int8-fast
/// (llama.cpp precision) only needs the same argmax and cosine >= 0.9999.
/// PALITO_PREFILL_MODELS: colon-separated GGUF paths.
#[test]
#[ignore = "requires CUDA 13, PALITO_PREFILL_MODELS and an idle GPU; run serially in release mode"]
fn relaxed_prefill_profiles_match_f32_tiled_on_dense_projection_types() {
    let models = std::env::var("PALITO_PREFILL_MODELS").expect("PALITO_PREFILL_MODELS");
    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 512,
        threads: 2,
    };
    // Deterministic ids spread over a Llama 3 vocabulary, 300 tokens in one chunk.
    let tokens: Vec<i32> = (0..300).map(|i| (i * 7919 + 13) % 30000 + 100).collect();
    let logits = |path: &str, matmul: CudaMatmul| {
        let options = CudaOptions {
            matmul,
            ..CudaOptions::default()
        };
        let mut gpu = CudaBackend::open(path.as_ref(), &config, options).unwrap();
        gpu.evaluate(&tokens, 0).unwrap();
        gpu.logits().unwrap().to_vec()
    };
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    for path in models.split(':').filter(|p| !p.is_empty()) {
        let expected = logits(path, CudaMatmul::F32Tiled);
        for (matmul, min_cosine, max_abs_bound) in [
            (CudaMatmul::Int8Prefill, 0.99999, 0.15f32),
            (CudaMatmul::Int8Fast, 0.9999, f32::INFINITY),
        ] {
            let actual = logits(path, matmul);
            let (mut dot, mut aa, mut bb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&a, &b) in actual.iter().zip(&expected) {
                dot += f64::from(a) * f64::from(b);
                aa += f64::from(a) * f64::from(a);
                bb += f64::from(b) * f64::from(b);
                max_abs = max_abs.max((a - b).abs());
            }
            let cosine = dot / (aa.sqrt() * bb.sqrt());
            println!("{path} {matmul:?}: cosine {cosine:.7} max_abs {max_abs:.4}");
            assert_eq!(
                argmax(&actual),
                argmax(&expected),
                "{path} {matmul:?} argmax"
            );
            assert!(cosine >= min_cosine, "{path} {matmul:?} cosine {cosine}");
            assert!(
                max_abs <= max_abs_bound,
                "{path} {matmul:?} max_abs {max_abs}"
            );
        }
    }
}

const QWEN4_IQ1S_PATH: &str =
    "/media/loterio/workspace/models/llm/Qwen4-35B-A3B-GGUF/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf";
const QWEN4_Q8_0_PATH: &str =
    "/media/loterio/workspace/models/llm/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf";

// Expert tensor bytes across all 41 MoE layers of Qwen4-35B-A3B UD-IQ1_S (7.312 GiB)
// and Q8_0 (32.672 GiB).
const QWEN4_IQ1S_EXPERT_BYTES: u64 = 7_851_737_088;
const QWEN4_Q8_0_EXPERT_BYTES: u64 = 35_081_158_656;

fn qwen4_ssd_options(
    vram_limit: u64,
    ram_limit: Option<u64>,
    draft_mode: palito::cuda::DraftMode,
    loader: Option<palito::cuda::ExpertLoaderFactory>,
) -> CudaOptions {
    CudaOptions {
        memory_limit_bytes: vram_limit,
        kernel_cache_dir: palito::engine::default_kernel_cache(),
        matmul: CudaMatmul::F32Tiled,
        draft: palito::cuda::DraftOptions {
            mode: draft_mode,
            tokens: None,
            adaptive: false,
        },
        ram_limit_bytes: ram_limit,
        expert_loader: loader,
        ..CudaOptions::default()
    }
}

fn greedy_generate_tokens(
    backend: &mut dyn Backend,
    prompt: &[i32],
    count: usize,
) -> palito::Result<(Vec<i32>, std::time::Duration)> {
    backend.reset()?;
    backend.evaluate_for_sampling(prompt, 0)?;
    let mut pos = prompt.len() as u32;
    let mut generated = Vec::with_capacity(count);
    let t0 = std::time::Instant::now();
    while generated.len() < count {
        let want = count - generated.len();
        let batch = backend.sample_tokens(want, GenerationMode::FixedLength)?;
        assert!(!batch.is_empty());
        let last = *batch.last().unwrap();
        let eval_extra = batch.len().saturating_sub(1);
        pos += eval_extra as u32;
        generated.extend_from_slice(&batch);
        if generated.len() < count {
            backend.evaluate_for_sampling(&[last], pos)?;
            pos += 1;
        }
    }
    Ok((generated, t0.elapsed()))
}

#[test]
fn ssd_tier_is_exact() {
    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!("skipping ssd_tier_is_exact: model missing at {}", path.display());
        return;
    }
    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 96,
        threads: 4,
    };
    // 4 GiB VRAM leaves ~70% of IQ1_S experts outside VRAM so decode exercises the SSD tier.
    let vram_limit = 4u64 << 30;
    let prompt_text = "Write a concise technical explanation of how virtual memory page tables translate virtual addresses to physical addresses on x86-64:";

    // First verify that an undersized RAM limit (< 2 * n_expert slots) is refused at load
    // with a message naming the minimum in bytes.
    let too_small_err = palito::cuda::open_backend(
        path,
        &config,
        qwen4_ssd_options(vram_limit, Some(64 << 20), palito::cuda::DraftMode::None, None),
    )
    .err()
    .expect("undersized RAM limit must be refused at load");
    let msg = too_small_err.to_string();
    assert!(
        msg.contains("bytes"),
        "undersized RAM error should state minimum in bytes, got: {msg}"
    );

    let (prompt, ref_plain, ref_plain_dt) = {
        let mut ref_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(vram_limit, None, palito::cuda::DraftMode::None, None),
        )
        .expect("open all-in-RAM reference (plain)");
        assert!(ref_be.expert_tier_stats().is_none());
        let prompt = ref_be.tokenize(prompt_text).expect("tokenize");
        let (toks, dt) = greedy_generate_tokens(ref_be.as_mut(), &prompt, 256).expect("ref plain");
        (prompt, toks, dt)
    };
    eprintln!(
        "ssd_tier_is_exact ref plain: {:.2} tok/s ({:.2}s)",
        256.0 / ref_plain_dt.as_secs_f64(),
        ref_plain_dt.as_secs_f64()
    );

    let (ref_mtp, ref_mtp_dt) = {
        let mut ref_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(vram_limit, None, palito::cuda::DraftMode::Mtp, None),
        )
        .expect("open all-in-RAM reference (mtp)");
        assert!(ref_be.expert_tier_stats().is_none());
        greedy_generate_tokens(ref_be.as_mut(), &prompt, 256).expect("ref mtp")
    };
    assert_eq!(ref_mtp, ref_plain, "reference MTP must match reference plain");
    eprintln!(
        "ssd_tier_is_exact ref mtp:   {:.2} tok/s ({:.2}s)",
        256.0 / ref_mtp_dt.as_secs_f64(),
        ref_mtp_dt.as_secs_f64()
    );

    for (label, ram_limit) in [
        ("25%", QWEN4_IQ1S_EXPERT_BYTES / 4),
        ("50%", QWEN4_IQ1S_EXPERT_BYTES / 2),
    ] {
        for (draft_label, draft_mode, expected) in [
            ("plain", palito::cuda::DraftMode::None, &ref_plain),
            ("mtp", palito::cuda::DraftMode::Mtp, &ref_mtp),
        ] {
            let mut tier_be = palito::cuda::open_backend(
                path,
                &config,
                qwen4_ssd_options(vram_limit, Some(ram_limit), draft_mode, None),
            )
            .unwrap_or_else(|e| panic!("open tiered ({label}, {draft_label}): {e}"));
            let (toks, dt) = greedy_generate_tokens(tier_be.as_mut(), &prompt, 256)
                .unwrap_or_else(|e| panic!("decode tiered ({label}, {draft_label}): {e}"));
            let stats = tier_be
                .expert_tier_stats()
                .expect("expert_tier_stats must be Some in tiered mode");
            let total = stats.hits + stats.misses;
            let hit_rate = if total > 0 {
                100.0 * stats.hits as f64 / total as f64
            } else {
                0.0
            };
            eprintln!(
                "ssd_tier_is_exact {label} {draft_label}: {:.2} tok/s ({:.2}s), RAM hit={:.1}% (hits={} misses={} bytes_read={:.1} MiB evictions={})",
                256.0 / dt.as_secs_f64(),
                dt.as_secs_f64(),
                hit_rate,
                stats.hits,
                stats.misses,
                stats.bytes_read as f64 / (1024.0 * 1024.0),
                stats.evictions
            );
            assert!(
                stats.misses > 0 && stats.bytes_read > 0,
                "tiered run ({label}, {draft_label}) must actually read experts from disk: {stats:?}"
            );
            if draft_mode == palito::cuda::DraftMode::Mtp {
                let spec = tier_be
                    .speculation_stats()
                    .expect("speculation_stats for MTP");
                assert!(
                    spec.proposed_tokens > 0,
                    "MTP drafting should propose tokens in tiered mode ({label})"
                );
            }
            assert_eq!(
                &toks, expected,
                "greedy 256-token output mismatch at {label} ({draft_label})"
            );
        }
    }
}

#[test]
fn ssd_prefill_is_exact() {
    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!("skipping ssd_prefill_is_exact: model missing at {}", path.display());
        return;
    }
    let config = Config {
        context_tokens: 2560,
        batch_tokens: 2560,
        // As in chat, so that the chunk is as large as the VRAM limit allows.
        prefill_chunk: 2560,
        threads: 4,
    };
    let vram_limit = 4u64 << 30;
    let base_text = "The quick brown fox jumps over the lazy dog while studying distributed systems, operating system kernels, page caches, direct I/O alignment, GPU memory hierarchies, and mixture-of-experts routing dynamics. ";

    let (prompt, ref_logits) = {
        let mut ref_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(vram_limit, None, palito::cuda::DraftMode::None, None),
        )
        .expect("open all-in-RAM reference (prefill)");
        let unit = ref_be.tokenize(base_text).expect("tokenize");
        let mut prompt = Vec::with_capacity(2000);
        while prompt.len() < 2000 {
            prompt.extend_from_slice(&unit);
        }
        prompt.truncate(2000);
        ref_be.evaluate(&prompt, 0).expect("ref prefill evaluate");
        let logits = ref_be.logits().expect("ref logits").to_vec();
        (prompt, logits)
    };

    let mut tier_be = palito::cuda::open_backend(
        path,
        &config,
        qwen4_ssd_options(
            vram_limit,
            Some(QWEN4_IQ1S_EXPERT_BYTES / 4),
            palito::cuda::DraftMode::None,
            None,
        ),
    )
    .expect("open tiered (prefill)");
    tier_be.evaluate(&prompt, 0).expect("tiered prefill evaluate");
    let tier_logits = tier_be.logits().expect("tiered logits").to_vec();
    let stats = tier_be
        .expert_tier_stats()
        .expect("expert_tier_stats must be Some in tiered mode");
    eprintln!(
        "ssd_prefill_is_exact: 2000-tok prompt RAM hits={} misses={} bytes_read={:.1} MiB evictions={}",
        stats.hits,
        stats.misses,
        stats.bytes_read as f64 / (1024.0 * 1024.0),
        stats.evictions
    );
    assert!(
        stats.misses > 0 && stats.bytes_read > 0,
        "tiered prefill must read experts from disk: {stats:?}"
    );
    assert_eq!(tier_logits.len(), ref_logits.len());
    for (i, (&a, &b)) in tier_logits.iter().zip(&ref_logits).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "prefill logit[{i}] differs: tiered={a} ({:#010x}) ref={b} ({:#010x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[test]
fn read_error_fails_request_only() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!(
            "skipping read_error_fails_request_only: model missing at {}",
            path.display()
        );
        return;
    }

    struct FailingOnNthLoader {
        inner: palito::expert_io::ExpertReader,
        armed: Arc<AtomicBool>,
        reads: Arc<AtomicUsize>,
        fail_at: usize,
    }

    impl palito::cuda::ExpertSpanLoader for FailingOnNthLoader {
        fn read_many(
            &self,
            jobs: &mut [(palito::expert_io::ReadSpan, &mut [u8])],
        ) -> palito::Result<()> {
            if self.armed.load(Ordering::Acquire) {
                let n = self.reads.fetch_add(1, Ordering::AcqRel) + 1;
                if n == self.fail_at {
                    return Err(palito::Error::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!("injected SSD read failure on read #{n}"),
                    )));
                }
            }
            self.inner.read_many(jobs)
        }
    }

    let armed = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let factory = {
        let armed = Arc::clone(&armed);
        let reads = Arc::clone(&reads);
        palito::cuda::ExpertLoaderFactory(Arc::new(move |paths: &[PathBuf]| {
            let inner = palito::expert_io::ExpertReader::open(paths, 0)?;
            Ok(Arc::new(FailingOnNthLoader {
                inner,
                armed: Arc::clone(&armed),
                reads: Arc::clone(&reads),
                fail_at: 100,
            }) as Arc<dyn palito::cuda::ExpertSpanLoader>)
        }))
    };

    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 96,
        threads: 4,
    };
    let vram_limit = 4u64 << 30;
    let prompt_text =
        "Explain how NVMe queues and Linux O_DIRECT work together in high-throughput storage:";

    // Clean reference run (all-in-RAM offload) to prove recovery has zero silent weight corruption.
    let (prompt, ref_toks) = {
        let mut ref_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(vram_limit, None, palito::cuda::DraftMode::None, None),
        )
        .expect("open clean reference for recovery comparison");
        let prompt = ref_be.tokenize(prompt_text).expect("tokenize");
        let (toks, _) =
            greedy_generate_tokens(ref_be.as_mut(), &prompt, 32).expect("clean reference decode");
        (prompt, toks)
    };

    let mut tier_be = palito::cuda::open_backend(
        path,
        &config,
        qwen4_ssd_options(
            vram_limit,
            Some(QWEN4_IQ1S_EXPERT_BYTES / 4),
            palito::cuda::DraftMode::None,
            Some(factory),
        ),
    )
    .expect("open tiered with injectable loader");

    // Arm the fault injector after model load so the 100th runtime read fails mid-request.
    armed.store(true, Ordering::Release);
    let err = greedy_generate_tokens(tier_be.as_mut(), &prompt, 128)
        .expect_err("request hitting 100th read failure must return Err");
    let reads_seen = reads.load(Ordering::Acquire);
    eprintln!("read_error_fails_request_only: request 1 failed as expected after {reads_seen} reads: {err}");
    assert!(
        reads_seen >= 100,
        "expected injected 100th read to trigger, only saw {reads_seen} reads"
    );
    assert!(
        err.to_string().contains("injected SSD read failure on read #100"),
        "unexpected error: {err}"
    );

    // Next request on the same engine must succeed cleanly and match the clean reference run.
    let (toks_after, _) = greedy_generate_tokens(tier_be.as_mut(), &prompt, 32)
        .expect("request 2 after read error must succeed");
    let (toks_repeat, _) = greedy_generate_tokens(tier_be.as_mut(), &prompt, 32)
        .expect("request 3 must also succeed");
    assert_eq!(toks_after, ref_toks, "recovered request 2 must match clean reference");
    assert_eq!(toks_repeat, ref_toks, "recovered request 3 must match clean reference");
}

#[test]
#[ignore = "runs Qwen4-35B-A3B Q8_0 (~33 GiB pinned RAM reference + SSD tier); run serially under GPU lock"]
fn ssd_tier_q8_0_short_comparison() {
    let path = std::path::Path::new(QWEN4_Q8_0_PATH);
    if !path.exists() {
        eprintln!("skipping Q8_0 comparison: model missing at {}", path.display());
        return;
    }
    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 96,
        threads: 4,
    };
    let vram_limit = 16u64 << 30;
    let prompt_text = "Explain how a CPU cache line interacts with DMA transfers across PCIe:";
    let n_tokens = 32usize;

    let (prompt, ref_toks, ref_dt) = {
        let mut ref_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(vram_limit, None, palito::cuda::DraftMode::None, None),
        )
        .expect("open Q8_0 reference");
        let prompt = ref_be.tokenize(prompt_text).expect("tokenize");
        let (toks, dt) = greedy_generate_tokens(ref_be.as_mut(), &prompt, n_tokens).expect("Q8_0 ref");
        (prompt, toks, dt)
    };
    eprintln!(
        "Q8_0 ref (16G VRAM, all-in-RAM): {:.2} tok/s ({:.2}s)",
        n_tokens as f64 / ref_dt.as_secs_f64(),
        ref_dt.as_secs_f64()
    );

    let (tier_toks, tier_dt, stats) = {
        let mut tier_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(
                vram_limit,
                Some(QWEN4_Q8_0_EXPERT_BYTES / 2),
                palito::cuda::DraftMode::None,
                None,
            ),
        )
        .expect("open Q8_0 tiered 50%");
        let (toks, dt) = greedy_generate_tokens(tier_be.as_mut(), &prompt, n_tokens).expect("Q8_0 tiered");
        let stats = tier_be.expert_tier_stats().expect("Q8_0 tier stats");
        (toks, dt, stats)
    };
    let total = stats.hits + stats.misses;
    let hit_rate = 100.0 * stats.hits as f64 / total.max(1) as f64;
    eprintln!(
        "Q8_0 tiered 50% (16G VRAM, 16.3G RAM): {:.2} tok/s ({:.2}s), RAM hit={:.1}% (hits={} misses={} bytes_read={:.1} MiB evictions={})",
        n_tokens as f64 / tier_dt.as_secs_f64(),
        tier_dt.as_secs_f64(),
        hit_rate,
        stats.hits,
        stats.misses,
        stats.bytes_read as f64 / (1024.0 * 1024.0),
        stats.evictions
    );
    assert!(stats.misses > 0 && stats.bytes_read > 0);
    assert_eq!(tier_toks, ref_toks, "Q8_0 greedy tokens must match reference exactly");
}

#[test]
fn ram_limit_too_small_names_minimum() {
    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!("skipping: model missing at {}", path.display());
        return;
    }
    let config = Config { context_tokens: 512, batch_tokens: 512, prefill_chunk: 96, threads: 4 };
    let options = qwen4_ssd_options(4 << 30, Some(1 << 20), palito::cuda::DraftMode::None, None);
    let err = palito::cuda::open_backend(path, &config, options).err().expect("1 MiB must be refused");
    let msg = err.to_string();
    assert!(msg.contains("too small") && msg.contains("need at least"), "{msg}");
}

#[test]
fn ram_limit_unused_when_it_fits() {
    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!("skipping: model missing at {}", path.display());
        return;
    }
    let config = Config { context_tokens: 512, batch_tokens: 512, prefill_chunk: 96, threads: 4 };
    let limit = Some(QWEN4_IQ1S_EXPERT_BYTES);
    let options = qwen4_ssd_options(4 << 30, limit, palito::cuda::DraftMode::None, None);
    let be = palito::cuda::open_backend(path, &config, options).expect("open");
    assert!(be.expert_tier_stats().is_none(), "no SSD tier when all experts fit in RAM");
}

#[test]
fn context_is_not_shrunk_before_offload() {
    let path = std::path::Path::new(QWEN4_Q8_0_PATH);
    if !path.exists() {
        eprintln!("skipping: model missing at {}", path.display());
        return;
    }
    // Through the engine, as `serve` does: the model needs 60 GB, so only offloading its
    // experts leaves room for the context.
    for context_tokens in [Some(8192), None] {
        let engine = palito::engine::Engine::open(path, &palito::engine::EngineOptions {
            device: palito::engine::Device::Cuda,
            context_tokens,
            gpu_memory_limit_bytes: Some(16 << 30),
            ram_limit_bytes: Some(8 << 30),
            ..Default::default()
        })
        .expect("open Q8_0 under 16 GiB");
        let got = engine.context_tokens();
        eprintln!("requested {context_tokens:?}, got {got}");
        assert!(got >= 8192, "context shrunk to {got}");
    }
}

#[test]
fn ssd_tier_multi_slot_shrink() {
    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!(
            "skipping ssd_tier_multi_slot_shrink: model missing at {}",
            path.display()
        );
        return;
    }
    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 96,
        threads: 4,
    };
    let mut opts = qwen4_ssd_options(
        4u64 << 30,
        Some(QWEN4_IQ1S_EXPERT_BYTES / 4),
        palito::cuda::DraftMode::None,
        None,
    );
    opts.slots = 2;
    let mut sb = palito::cuda::open_slot_backend(path, &config, opts)
        .expect("open 2-slot tiered Qwen4 backend");
    let prompt = sb
        .tokenize("Summarize how PCIe scatter-gather DMA works in two sentences:")
        .expect("tokenize");

    sb.select_slot(0).expect("select slot 0");
    let (toks0, _) = greedy_generate_tokens(sb.as_mut(), &prompt, 16).expect("slot 0 decode");

    // Activating slot 1 lazily triggers `plan_shrink`, `drop_vram_slots`, and
    // `realloc_vram_slots_tiered`.
    sb.select_slot(1).expect("select slot 1 (triggers shrink)");
    let (toks1, _) = greedy_generate_tokens(sb.as_mut(), &prompt, 16).expect("slot 1 decode");

    assert_eq!(toks0, toks1, "slot 0 and shrunken slot 1 must match identically");
}

#[test]
fn server_panic_fails_without_hang_and_poisons_engine() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!(
            "skipping server_panic_fails_without_hang_and_poisons_engine: model missing at {}",
            path.display()
        );
        return;
    }

    struct PanickingOnNthLoader {
        inner: palito::expert_io::ExpertReader,
        armed: Arc<AtomicBool>,
        reads: Arc<AtomicUsize>,
        panic_at: usize,
    }

    impl palito::cuda::ExpertSpanLoader for PanickingOnNthLoader {
        fn read_many(
            &self,
            jobs: &mut [(palito::expert_io::ReadSpan, &mut [u8])],
        ) -> palito::Result<()> {
            if self.armed.load(Ordering::Acquire) {
                let n = self.reads.fetch_add(1, Ordering::AcqRel) + 1;
                if n == self.panic_at {
                    panic!("injected loader panic on read #{n}");
                }
            }
            self.inner.read_many(jobs)
        }
    }

    let armed = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let factory = {
        let armed = Arc::clone(&armed);
        let reads = Arc::clone(&reads);
        palito::cuda::ExpertLoaderFactory(Arc::new(move |paths: &[PathBuf]| {
            let inner = palito::expert_io::ExpertReader::open(paths, 0)?;
            Ok(Arc::new(PanickingOnNthLoader {
                inner,
                armed: Arc::clone(&armed),
                reads: Arc::clone(&reads),
                panic_at: 50,
            }) as Arc<dyn palito::cuda::ExpertSpanLoader>)
        }))
    };

    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 96,
        threads: 4,
    };
    let mut tier_be = palito::cuda::open_backend(
        path,
        &config,
        qwen4_ssd_options(
            4u64 << 30,
            Some(QWEN4_IQ1S_EXPERT_BYTES / 4),
            palito::cuda::DraftMode::None,
            Some(factory),
        ),
    )
    .expect("open tiered with panicking loader");
    let prompt = tier_be
        .tokenize("Describe how CUDA streams order memory fences between host and device:")
        .expect("tokenize");

    armed.store(true, Ordering::Release);
    let t0 = std::time::Instant::now();
    let err1 = greedy_generate_tokens(tier_be.as_mut(), &prompt, 128)
        .expect_err("panicking server thread must fail the active request without hanging");
    let dt1 = t0.elapsed();
    let reads_seen = reads.load(Ordering::Acquire);
    eprintln!(
        "server_panic_fails_without_hang_and_poisons_engine: req1 failed in {:.3}s after {reads_seen} reads: {err1}",
        dt1.as_secs_f64()
    );
    assert!(reads_seen >= 50, "expected panic on read #50, saw {reads_seen}");
    assert!(
        dt1 < std::time::Duration::from_secs(20),
        "request took too long to fail after server panic: {dt1:?}"
    );
    assert!(
        err1.to_string().contains("server thread exited unexpectedly"),
        "unexpected req1 error: {err1}"
    );

    // Every later request on this engine must also fail cleanly and immediately,
    // never hanging and never computing tokens from the zeroed fallback buffer.
    let t1 = std::time::Instant::now();
    let err2 = greedy_generate_tokens(tier_be.as_mut(), &prompt, 16)
        .expect_err("subsequent request after server panic must also return Err");
    let dt2 = t1.elapsed();
    eprintln!(
        "server_panic_fails_without_hang_and_poisons_engine: req2 failed in {:.3}s: {err2}",
        dt2.as_secs_f64()
    );
    assert!(
        dt2 < std::time::Duration::from_secs(5),
        "subsequent request took too long to fail: {dt2:?}"
    );
    assert!(
        err2.to_string().contains("server thread exited unexpectedly"),
        "unexpected req2 error: {err2}"
    );
}

#[test]
fn shrink_read_error_preserves_slot0_exactness() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    let path = std::path::Path::new(QWEN4_IQ1S_PATH);
    if !path.exists() {
        eprintln!(
            "skipping shrink_read_error_preserves_slot0_exactness: model missing at {}",
            path.display()
        );
        return;
    }

    struct ShrinkFailingLoader {
        inner: palito::expert_io::ExpertReader,
        fail_armed: Arc<AtomicBool>,
        shrink_reads: Arc<AtomicUsize>,
        fail_on: usize,
    }

    impl palito::cuda::ExpertSpanLoader for ShrinkFailingLoader {
        fn read_many(
            &self,
            jobs: &mut [(palito::expert_io::ReadSpan, &mut [u8])],
        ) -> palito::Result<()> {
            if self.fail_armed.load(Ordering::Acquire) {
                let n = self.shrink_reads.fetch_add(1, Ordering::AcqRel) + 1;
                if n >= self.fail_on {
                    return Err(palito::Error::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        format!("injected shrink read failure on batch #{n}"),
                    )));
                }
            }
            self.inner.read_many(jobs)
        }
    }

    let config = Config {
        context_tokens: 512,
        batch_tokens: 512,
        prefill_chunk: 96,
        threads: 4,
    };
    let vram_limit = 4u64 << 30;
    let prompt_text =
        "Explain how a two-level page cache avoids dangling pointers during slab reclamation:";

    // Clean reference run (all-in-RAM offload) first, one engine at a time.
    let (prompt, ref_toks) = {
        let mut ref_be = palito::cuda::open_backend(
            path,
            &config,
            qwen4_ssd_options(vram_limit, None, palito::cuda::DraftMode::None, None),
        )
        .expect("open clean reference for shrink error test");
        let prompt = ref_be.tokenize(prompt_text).expect("tokenize");
        let (toks, _) =
            greedy_generate_tokens(ref_be.as_mut(), &prompt, 32).expect("ref decode");
        (prompt, toks)
    };

    let fail_armed = Arc::new(AtomicBool::new(false));
    let shrink_reads = Arc::new(AtomicUsize::new(0));
    let factory = {
        let fail_armed = Arc::clone(&fail_armed);
        let shrink_reads = Arc::clone(&shrink_reads);
        palito::cuda::ExpertLoaderFactory(Arc::new(move |paths: &[PathBuf]| {
            let inner = palito::expert_io::ExpertReader::open(paths, 0)?;
            Ok(Arc::new(ShrinkFailingLoader {
                inner,
                fail_armed: Arc::clone(&fail_armed),
                shrink_reads: Arc::clone(&shrink_reads),
                // Fail on the 3rd batch during shrink so layer 0 fails mid-place_tiered
                // AND all remaining dropped layers stay un-reallocated.
                fail_on: 3,
            }) as Arc<dyn palito::cuda::ExpertSpanLoader>)
        }))
    };

    let mut opts = qwen4_ssd_options(
        vram_limit,
        Some(QWEN4_IQ1S_EXPERT_BYTES / 4),
        palito::cuda::DraftMode::None,
        Some(factory),
    );
    opts.slots = 2;
    let mut sb = palito::cuda::open_slot_backend(path, &config, opts)
        .expect("open 2-slot tiered backend");

    sb.select_slot(0).expect("select slot 0");
    let (toks_before, _) =
        greedy_generate_tokens(sb.as_mut(), &prompt, 32).expect("slot 0 before shrink");
    assert_eq!(toks_before, ref_toks, "slot 0 before shrink must match reference");

    // Trigger a read error mid-shrink when activating slot 1.
    fail_armed.store(true, Ordering::Release);
    let shrink_err = sb
        .select_slot(1)
        .expect_err("select_slot(1) must return Err when shrink read fails");
    fail_armed.store(false, Ordering::Release);
    eprintln!(
        "shrink_read_error_preserves_slot0_exactness: slot 1 shrink failed as expected after {} batches: {shrink_err}",
        shrink_reads.load(Ordering::Acquire)
    );
    assert!(
        shrink_err.to_string().contains("injected shrink read failure"),
        "unexpected shrink error: {shrink_err}"
    );
    assert!(!sb.slot_allocated(1), "slot 1 must remain unallocated after shrink failure");

    // Slot 0 must remain fully usable with ZERO dangling freed-VRAM pointers, producing
    // exact reference tokens through the RAM tier.
    sb.select_slot(0).expect("select slot 0 after failed shrink");
    let (toks_after, _) =
        greedy_generate_tokens(sb.as_mut(), &prompt, 32).expect("slot 0 after failed shrink");
    assert_eq!(
        toks_after, ref_toks,
        "slot 0 output after failed shrink must equal clean reference"
    );
}
