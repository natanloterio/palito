use palito::{
    Config, Executor, GenerationMode,
    autotune::{AutoTuneConfig, TunePolicy, reset_model, sidecar_paths, tune_model},
    backend::Backend,
    cpu::{CpuBackend, CpuOptions},
};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn write_dense_512_fixture(path: &Path, seed_bias: f32) {
    // Valid 1-layer llama GGUF with width=512, heads=4, kv_heads=4, hidden=512, context=32, vocab=8
    // so Q/K/V/O/gate/up/down all have width=512 (2 x 256-col blocks) and F32 storage.
    let ints = [
        ("llama.embedding_length", 512u32),
        ("llama.attention.head_count", 4),
        ("llama.attention.head_count_kv", 4),
        ("llama.block_count", 1),
        ("llama.feed_forward_length", 512),
        ("llama.context_length", 32),
        ("llama.rope.dimension_count", 128),
        ("tokenizer.ggml.eos_token_id", 7),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&12u64.to_le_bytes()); // 12 tensors
    bytes.extend_from_slice(&14u64.to_le_bytes()); // 14 metadata entries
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
    // 8-token vocab array
    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for tok in ["a", "b", "c", "d", "e", "f", "g", "<eos>"] {
        push_str(&mut bytes, tok);
    }
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for _ in 0..8 {
        bytes.extend_from_slice(&1u32.to_le_bytes());
    }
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
    // Token 1 activates columns 0..256 strongly; token 2 activates columns 256..512 strongly!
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
                let tok = idx / 512;
                let col = idx % 512;
                if tok == 1 && col < 256 {
                    2.0
                } else if tok == 2 && col >= 256 {
                    2.0
                } else {
                    0.001
                }
            } else {
                (((idx * 7 + 3) % 29) as f32 - 14.0) * 0.01 + seed_bias
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
    }
    while !bytes.len().is_multiple_of(32) {
        bytes.push(0);
    }
    bytes.extend_from_slice(&data);
    fs::write(path, bytes).unwrap();
}

fn write_moe_256_fixture(path: &Path) {
    // Valid 1-layer qwen3moe GGUF with width=256, heads=4, kv_heads=4, hidden=256,
    // experts=4, expert_used_count=1, context=32, vocab=8.
    // Token 1 embeds strongly positive on cols 0..128 -> routes deterministically to expert 0.
    // Token 2 embeds strongly positive on cols 128..256 -> routes deterministically to expert 3.
    let ints = [
        ("qwen3moe.embedding_length", 256u32),
        ("qwen3moe.attention.head_count", 4),
        ("qwen3moe.attention.head_count_kv", 4),
        ("qwen3moe.block_count", 1),
        ("qwen3moe.feed_forward_length", 256),
        ("qwen3moe.expert_feed_forward_length", 256),
        ("qwen3moe.expert_count", 4),
        ("qwen3moe.expert_used_count", 1),
        ("qwen3moe.context_length", 32),
        ("qwen3moe.rope.dimension_count", 64),
        ("qwen3moe.attention.key_length", 64),
        ("qwen3moe.attention.value_length", 64),
        ("tokenizer.ggml.eos_token_id", 7),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&15u64.to_le_bytes()); // 15 tensors
    bytes.extend_from_slice(&19u64.to_le_bytes()); // 19 metadata entries
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    push_str(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "qwen3moe");
    push_str(&mut bytes, "tokenizer.ggml.model");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "gpt2");
    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for tok in ["a", "b", "c", "d", "e", "f", "g", "<eos>"] {
        push_str(&mut bytes, tok);
    }
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for _ in 0..8 {
        bytes.extend_from_slice(&1u32.to_le_bytes());
    }
    for (k, v) in ints {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [
        ("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("qwen3moe.rope.freq_base", 10000.0),
    ] {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let tensors: &[(&str, &[u64])] = &[
        ("token_embd.weight", &[256, 8]),
        ("output_norm.weight", &[256]),
        ("output.weight", &[256, 8]),
        ("blk.0.attn_norm.weight", &[256]),
        ("blk.0.attn_q.weight", &[256, 256]),
        ("blk.0.attn_k.weight", &[256, 256]),
        ("blk.0.attn_v.weight", &[256, 256]),
        ("blk.0.attn_q_norm.weight", &[64]),
        ("blk.0.attn_k_norm.weight", &[64]),
        ("blk.0.attn_output.weight", &[256, 256]),
        ("blk.0.ffn_norm.weight", &[256]),
        ("blk.0.ffn_gate_inp.weight", &[256, 4]),
        ("blk.0.ffn_gate_exps.weight", &[256, 256, 4]),
        ("blk.0.ffn_up_exps.weight", &[256, 256, 4]),
        ("blk.0.ffn_down_exps.weight", &[256, 256, 4]),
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
                let tok = idx / 256;
                let col = idx % 256;
                if tok == 1 && col < 128 {
                    2.0
                } else if tok == 2 && col >= 128 {
                    2.0
                } else {
                    0.001
                }
            } else if name == "blk.0.ffn_gate_inp.weight" {
                let expert = idx / 256;
                let col = idx % 256;
                match expert {
                    0 => {
                        if col < 128 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    3 => {
                        if col >= 128 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => 0.0,
                }
            } else if name == "blk.0.attn_output.weight" {
                // Keep attention residual update tiny so token embedding dominates router input.
                0.0001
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
    fs::write(path, bytes).unwrap();
}

fn cfg() -> Config {
    Config {
        context_tokens: 32,
        batch_tokens: 16,
        prefill_chunk: 16,
        threads: 2,
    }
}

#[test]
fn idle_tune_shrinks_ram_auto_heal_restores_spiked_blocks_and_reset_matches_vault() {
    let model = std::env::temp_dir().join(format!("palito-live-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let _ = reset_model(&model, false);

    // 1. Baseline Vault logits & weight memory without auto-tune
    let mut base = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    let vault_weight_bytes = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let vault_logits = base.logits().unwrap().to_vec();
    drop(base);

    // 2. Open with auto-tune (min_tokens=8, heal_window_tokens=4, default heal_spike_ratio=2.0) and feed domain-A tokens (token 1 -> cols 0..256 hot, cols 256..512 cold)
    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 8,
                heal_spike_ratio: TunePolicy::default().heal_spike_ratio,
                heal_window_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let backend = CpuBackend::open_with_options(&model, &cfg(), opts.clone()).unwrap();
    let mut exec = Executor::new(backend, cfg()).unwrap();
    exec.generate(&[1, 1, 1, 1, 1, 1, 1, 1], 2, GenerationMode::FixedLength)
        .unwrap();

    // Idle auto-tune ran at end of generate: active RAM dropped and overlay sidecar exists
    let tuned_weight_bytes = exec.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        tuned_weight_bytes < vault_weight_bytes,
        "expected tuned_weight_bytes ({tuned_weight_bytes}) < vault_weight_bytes ({vault_weight_bytes})"
    );
    assert!(sidecar_paths(&model).unwrap().overlay.exists());

    // 3. Domain shift! Feed token 2 (spikes cold block 1: cols 256..512) -> auto-heal restores cold blocks from Vault!
    let mut live = CpuBackend::open_with_options(&model, &cfg(), opts.clone()).unwrap();
    assert_eq!(
        live.memory_usage().unwrap().weights_allocated_bytes,
        tuned_weight_bytes
    );
    live.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(
        live.memory_usage().unwrap().weights_allocated_bytes > tuned_weight_bytes,
        "expected auto-heal to restore spiked cold blocks from Vault"
    );
    drop(live);

    // 4. Full reset restores exact Vault bit-for-bit logits and baseline bytes
    reset_model(&model, false).unwrap();
    let mut restored = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    assert_eq!(
        restored.memory_usage().unwrap().weights_allocated_bytes,
        vault_weight_bytes
    );
    restored.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert_eq!(restored.logits().unwrap(), vault_logits.as_slice());

    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn ignores_stale_overlay_when_vault_changes() {
    let model = std::env::temp_dir().join(format!("palito-stale-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: false,
        }),
        ..CpuOptions::default()
    };
    {
        let mut b = CpuBackend::open_with_options(&model, &cfg(), opts.clone()).unwrap();
        b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    }
    tune_model(&model, &opts.auto_tune.as_ref().unwrap().policy).unwrap();

    // Replace Vault weights -> stale overlay must be ignored cleanly rather than failing open or mixing weights
    write_dense_512_fixture(&model, 0.05);
    let mut fresh = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    let mut exact = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    fresh.evaluate(&[1, 2], 0).unwrap();
    exact.evaluate(&[1, 2], 0).unwrap();
    assert_eq!(fresh.logits().unwrap(), exact.logits().unwrap());

    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn survives_missing_vault_during_auto_heal_spike() {
    let model: PathBuf =
        std::env::temp_dir().join(format!("palito-missing-vault-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                heal_spike_ratio: 1.5,
                heal_window_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    b.on_request_complete().unwrap(); // triggers idle tune

    // Unlink Vault on disk while session is open and verify spike does not fail evaluate!
    fs::remove_file(&model).unwrap();
    b.reset().unwrap();
    b.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(b.logits().unwrap().iter().all(|v| v.is_finite()));

    let _ = reset_model(&model, false);
}

#[test]
fn moe_idle_tune_and_expert_auto_heal_roundtrip() {
    // 1-layer synthetic qwen3moe GGUF (width=256, hidden=256, experts=4, expert_used_count=1)
    // where token 1 routes to expert 0 (router row 0 positive on cols 0..128) and token 2 routes to expert 3.
    let model: PathBuf =
        std::env::temp_dir().join(format!("palito-moe-live-{}.gguf", std::process::id()));
    write_moe_256_fixture(&model);
    let _ = reset_model(&model, false);

    let baseline = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default())
        .unwrap()
        .memory_usage()
        .unwrap()
        .weights_allocated_bytes;

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                heal_spike_ratio: 1.5,
                heal_window_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap(); // routes exclusively to expert 0; experts 2, 3 have 0 hits
    b.on_request_complete().unwrap(); // demotes 2 coldest experts to Bit1Matrix
    let tuned = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        tuned < baseline,
        "expected MoE tuned ({tuned}) < baseline ({baseline})"
    );

    // Switch domain to token 2 -> routes 4 tokens to cold expert 3 -> auto-heals expert 3 from Vault!
    b.reset().unwrap();
    b.evaluate(&[2, 2, 2, 2], 0).unwrap();
    let healed = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        healed > tuned,
        "expected spiked cold expert 3 to auto-heal ({healed} > {tuned})"
    );

    drop(b);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn survives_sidecar_write_failure_during_generation_and_idle_tune() {
    let model = std::env::temp_dir().join(format!(
        "palito-sidecar-fail-{}.gguf",
        std::process::id()
    ));
    write_dense_512_fixture(&model, 0.0);
    let paths = sidecar_paths(&model).unwrap();
    let _ = fs::remove_dir_all(&paths.stats);
    let _ = fs::remove_dir_all(&paths.overlay);
    let _ = reset_model(&model, false);

    // Baseline Vault weight memory
    let vault_weight_bytes = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default())
        .unwrap()
        .memory_usage()
        .unwrap()
        .weights_allocated_bytes;

    // Pre-create directories at stats and overlay paths so atomic rename fails with EISDIR
    fs::create_dir_all(&paths.stats).unwrap();
    fs::create_dir_all(&paths.overlay).unwrap();

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let backend = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    let mut exec = Executor::new(backend, cfg()).unwrap();

    // First generate crosses min_tokens=4 and triggers idle tune + sidecar writes (both fail with EISDIR)
    let sample = exec
        .generate(&[1, 1, 1, 1], 2, GenerationMode::FixedLength)
        .unwrap();
    assert_eq!(sample.generated_tokens.len(), 2);
    assert!(sample.generated_tokens.iter().all(|&t| (0..8).contains(&t)));

    // In-memory demotion still succeeded and shrank active weight RAM despite overlay save failure
    let tuned_weight_bytes = exec.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        tuned_weight_bytes < vault_weight_bytes,
        "expected tuned_weight_bytes ({tuned_weight_bytes}) < vault_weight_bytes ({vault_weight_bytes})"
    );

    // Subsequent turn still succeeds without crashing even with overlay_dirty remaining true
    let sample2 = exec
        .generate(&[1, 1, 1, 1], 2, GenerationMode::FixedLength)
        .unwrap();
    assert_eq!(sample2.generated_tokens.len(), 2);
    assert!(sample2.generated_tokens.iter().all(|&t| (0..8).contains(&t)));

    drop(exec);
    let _ = fs::remove_dir_all(&paths.stats);
    let _ = fs::remove_dir_all(&paths.overlay);
    let _ = fs::remove_file(&model);
}

fn write_dense_1024_fixture(path: &Path) {
    // Valid 1-layer llama GGUF with width=1024, heads=4, kv_heads=4, hidden=1024, context=32, vocab=8
    // so Q/K/V/O/gate/up/down all have width=1024 (4 x 256-col blocks) and F32 storage.
    let ints = [
        ("llama.embedding_length", 1024u32),
        ("llama.attention.head_count", 4),
        ("llama.attention.head_count_kv", 4),
        ("llama.block_count", 1),
        ("llama.feed_forward_length", 1024),
        ("llama.context_length", 32),
        ("llama.rope.dimension_count", 256),
        ("tokenizer.ggml.eos_token_id", 7),
    ];
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&12u64.to_le_bytes()); // 12 tensors
    bytes.extend_from_slice(&14u64.to_le_bytes()); // 14 metadata entries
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
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for tok in ["a", "b", "c", "d", "e", "f", "g", "<eos>"] {
        push_str(&mut bytes, tok);
    }
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for _ in 0..8 {
        bytes.extend_from_slice(&1u32.to_le_bytes());
    }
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
        ("token_embd.weight", &[1024, 8]),
        ("output_norm.weight", &[1024]),
        ("output.weight", &[1024, 8]),
        ("blk.0.attn_norm.weight", &[1024]),
        ("blk.0.attn_q.weight", &[1024, 1024]),
        ("blk.0.attn_k.weight", &[1024, 1024]),
        ("blk.0.attn_v.weight", &[1024, 1024]),
        ("blk.0.attn_output.weight", &[1024, 1024]),
        ("blk.0.ffn_norm.weight", &[1024]),
        ("blk.0.ffn_gate.weight", &[1024, 1024]),
        ("blk.0.ffn_up.weight", &[1024, 1024]),
        ("blk.0.ffn_down.weight", &[1024, 1024]),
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
                let tok = idx / 1024;
                let col = idx % 1024;
                if tok == 1 {
                    if col < 256 {
                        4.0
                    } else if col < 512 {
                        1.5
                    } else if col < 768 {
                        0.3
                    } else {
                        0.001
                    }
                } else {
                    0.001
                }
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
    fs::write(path, bytes).unwrap();
}

#[test]
fn progressive_tune_25_to_50_and_in_place_vault_reset_staircase() {
    let model = std::env::temp_dir().join(format!(
        "palito-staircase-1024-{}.gguf",
        std::process::id()
    ));
    write_dense_1024_fixture(&model);
    let _ = reset_model(&model, false);

    // Baseline Vault logits without auto-tune
    let mut base = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    assert_eq!(base.autotune_stats(), None);
    assert!(base.tune_now(25).is_err());
    assert!(base.reset_to_vault_in_place().is_err());
    let vault_b0 = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let vault_logits = base.logits().unwrap().to_vec();
    drop(base);

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 25,
                min_tokens: 1024,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: false,
        }),
        ..CpuOptions::default()
    };
    let mut backend = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();

    // Untuned baseline
    let b0 = backend.memory_usage().unwrap().weights_allocated_bytes;
    assert_eq!(b0, vault_b0);
    let stats0 = backend.autotune_stats().unwrap();
    assert_eq!(stats0.cold_dense_blocks, 0);
    assert_eq!(stats0.total_dense_blocks, 28);
    assert_eq!(stats0.total_tokens, 0);

    // Warmup telemetry
    backend.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert_eq!(backend.autotune_stats().unwrap().total_tokens, 4);

    // Step 1: tune_now(25)
    assert!(backend.tune_now(0).is_err());
    assert!(backend.tune_now(91).is_err());
    let demoted25 = backend.tune_now(25).unwrap();
    assert!(demoted25 > 0);
    let stats25 = backend.autotune_stats().unwrap();
    let b25 = backend.memory_usage().unwrap().weights_allocated_bytes;
    assert_eq!(stats25.cold_dense_blocks, demoted25);
    assert!(stats25.cold_dense_blocks > 0);
    assert!(
        b25 < b0,
        "expected b25 ({b25}) < b0 ({b0})"
    );
    // Ensure tuned forward pass produces finite logits
    backend.reset().unwrap();
    backend.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert!(backend.logits().unwrap().iter().all(|v| v.is_finite()));

    // Step 2: progressive tune_now(50)
    let demoted50 = backend.tune_now(50).unwrap();
    assert!(demoted50 > 0);
    let stats50 = backend.autotune_stats().unwrap();
    let b50 = backend.memory_usage().unwrap().weights_allocated_bytes;
    assert_eq!(stats50.cold_dense_blocks, stats25.cold_dense_blocks * 2);
    assert!(
        b50 < b25,
        "expected b50 ({b50}) < b25 ({b25})"
    );
    backend.reset().unwrap();
    backend.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert!(backend.logits().unwrap().iter().all(|v| v.is_finite()));

    // Step 3: calling tune_now(25) after tune_now(50) is a no-op (returns Ok(0), keeps b50 intact)
    let demoted_noop = backend.tune_now(25).unwrap();
    assert_eq!(demoted_noop, 0);
    assert_eq!(
        backend.memory_usage().unwrap().weights_allocated_bytes,
        b50
    );
    assert_eq!(
        backend.autotune_stats().unwrap().cold_dense_blocks,
        stats50.cold_dense_blocks
    );

    // Step 4: reset_to_vault_in_place() heals all cold blocks and restores exact Vault logits & RAM
    let healed = backend.reset_to_vault_in_place().unwrap();
    assert_eq!(healed, stats50.cold_dense_blocks);
    assert_eq!(backend.autotune_stats().unwrap().cold_dense_blocks, 0);
    assert_eq!(
        backend.memory_usage().unwrap().weights_allocated_bytes,
        b0
    );
    assert!(!sidecar_paths(&model).unwrap().overlay.exists());
    backend.reset().unwrap();
    backend.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert_eq!(backend.logits().unwrap(), vault_logits.as_slice());

    drop(backend);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn moe_progressive_tune_25_to_50_and_in_place_vault_reset() {
    let model: PathBuf = std::env::temp_dir().join(format!(
        "palito-moe-staircase-{}.gguf",
        std::process::id()
    ));
    write_moe_256_fixture(&model);
    let _ = reset_model(&model, false);

    let mut base = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    let b0 = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let vault_logits = base.logits().unwrap().to_vec();
    drop(base);

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 25,
                min_tokens: 1024,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: false,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    assert_eq!(b.autotune_stats().unwrap().total_moe_experts, 4);
    assert_eq!(b.autotune_stats().unwrap().cold_moe_experts, 0);

    b.evaluate(&[1, 1, 1, 1], 0).unwrap();

    // 25% of 4 experts = 1 unique cold expert
    assert_eq!(b.tune_now(25).unwrap(), 1);
    assert_eq!(b.autotune_stats().unwrap().cold_moe_experts, 1);
    let b25 = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(b25 < b0);

    // 50% of 4 experts = 2 unique cold experts (1 newly demoted)
    assert_eq!(b.tune_now(50).unwrap(), 1);
    assert_eq!(b.autotune_stats().unwrap().cold_moe_experts, 2);
    let b50 = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(b50 < b25);

    // Lower percentile is a no-op
    assert_eq!(b.tune_now(25).unwrap(), 0);
    assert_eq!(b.memory_usage().unwrap().weights_allocated_bytes, b50);

    // In-place Vault reset heals both experts and restores exact logits
    assert_eq!(b.reset_to_vault_in_place().unwrap(), 2);
    assert_eq!(b.autotune_stats().unwrap().cold_moe_experts, 0);
    assert_eq!(b.memory_usage().unwrap().weights_allocated_bytes, b0);
    b.reset().unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    assert_eq!(b.logits().unwrap(), vault_logits.as_slice());

    drop(b);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn moe_reset_collapses_to_untuned_and_allows_retune() {
    let model: PathBuf = std::env::temp_dir().join(format!(
        "palito-moe-reset-retune-{}.gguf",
        std::process::id()
    ));
    write_moe_256_fixture(&model);
    let _ = reset_model(&model, false);

    // Baseline Vault logits without auto-tune
    let mut base = CpuBackend::open_with_options(&model, &cfg(), CpuOptions::default()).unwrap();
    let b0 = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let vault_logits = base.logits().unwrap().to_vec();
    drop(base);

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                min_tokens: 4,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: true,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();

    // First turn crosses min_tokens=4 and triggers idle auto-tune on MoE experts
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    b.on_request_complete().unwrap();
    let stats_tuned = b.autotune_stats().unwrap();
    assert_eq!(stats_tuned.cold_moe_experts, 2);
    let b_tuned = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        b_tuned < b0,
        "expected tuned weight bytes ({b_tuned}) < vault baseline ({b0})"
    );

    // In-place Vault reset collapses AdaptiveMoe back to Untuned and restores bit-exact Vault logits
    assert_eq!(b.reset_to_vault_in_place().unwrap(), 2);
    assert_eq!(b.autotune_stats().unwrap().cold_moe_experts, 0);
    assert_eq!(b.memory_usage().unwrap().weights_allocated_bytes, b0);
    b.reset().unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let max_abs_diff = b
        .logits()
        .unwrap()
        .iter()
        .zip(&vault_logits)
        .map(|(a, c)| (a - c).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(max_abs_diff, 0.0);

    // Subsequent on_request_complete() with auto_tune_on_idle: true can re-tune the MoE layer again
    b.on_request_complete().unwrap();
    let stats_retuned = b.autotune_stats().unwrap();
    assert_eq!(stats_retuned.cold_moe_experts, 2);
    let b_retuned = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        b_retuned < b0,
        "expected retuned weight bytes ({b_retuned}) < vault baseline ({b0})"
    );

    drop(b);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn moe_tune_now_split_decouples_dense_and_moe_percentiles() {
    let model: PathBuf = std::env::temp_dir().join(format!(
        "palito-moe-split-{}.gguf",
        std::process::id()
    ));
    // Build a 1-layer qwen3moe GGUF with dim=512 (so dense attention projections have 2 blocks of 256
    // and are eligible for dense tuning) and 4 MoE experts (hidden=256).
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    let n_tensors = 15u64;
    let ints: &[(&str, u32)] = &[
        ("qwen3moe.block_count", 1),
        ("qwen3moe.embedding_length", 512),
        ("qwen3moe.attention.head_count", 8),
        ("qwen3moe.attention.head_count_kv", 8),
        ("qwen3moe.attention.key_length", 64),
        ("qwen3moe.attention.value_length", 64),
        ("qwen3moe.expert_count", 4),
        ("qwen3moe.expert_used_count", 1),
        ("qwen3moe.expert_feed_forward_length", 256),
        ("qwen3moe.context_length", 64),
        ("tokenizer.ggml.bos_token_id", 0),
        ("tokenizer.ggml.eos_token_id", 7),
    ];
    let n_kv = 4 + ints.len() as u64 + 2;
    bytes.extend_from_slice(&n_tensors.to_le_bytes());
    bytes.extend_from_slice(&n_kv.to_le_bytes());
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    push_str(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "qwen3moe");
    push_str(&mut bytes, "tokenizer.ggml.model");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut bytes, "gpt2");
    push_str(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for tok in ["a", "b", "c", "d", "e", "f", "g", "<eos>"] {
        push_str(&mut bytes, tok);
    }
    push_str(&mut bytes, "tokenizer.ggml.token_type");
    bytes.extend_from_slice(&9u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    for _ in 0..8 {
        bytes.extend_from_slice(&1u32.to_le_bytes());
    }
    for (k, v) in ints {
        push_str(&mut bytes, k);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [
        ("qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("qwen3moe.rope.freq_base", 10000.0),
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
        ("blk.0.attn_q_norm.weight", &[64]),
        ("blk.0.attn_k_norm.weight", &[64]),
        ("blk.0.attn_output.weight", &[512, 512]),
        ("blk.0.ffn_norm.weight", &[512]),
        ("blk.0.ffn_gate_inp.weight", &[512, 4]),
        ("blk.0.ffn_gate_exps.weight", &[512, 256, 4]),
        ("blk.0.ffn_up_exps.weight", &[512, 256, 4]),
        ("blk.0.ffn_down_exps.weight", &[256, 512, 4]),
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
                let tok = idx / 512;
                let col = idx % 512;
                if tok == 1 && col < 256 {
                    2.0
                } else if tok == 2 && col >= 256 {
                    2.0
                } else {
                    0.001
                }
            } else if name == "blk.0.ffn_gate_inp.weight" {
                let expert = idx / 512;
                let col = idx % 512;
                match expert {
                    0 => if col < 256 { 1.0 } else { -1.0 },
                    3 => if col >= 256 { 1.0 } else { -1.0 },
                    _ => -0.5,
                }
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
    fs::write(&model, bytes).unwrap();
    let _ = reset_model(&model, false);

    let opts = CpuOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 25,
                min_tokens: 1024,
                ..TunePolicy::default()
            },
            auto_tune_on_idle: false,
        }),
        ..CpuOptions::default()
    };
    let mut b = CpuBackend::open_with_options(&model, &cfg(), opts).unwrap();
    let initial = b.autotune_stats().unwrap();
    assert_eq!(initial.total_dense_blocks, 8);
    assert_eq!(initial.total_moe_experts, 4);
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();

    // Invalid combinations rejected
    assert!(b.tune_now_split(0, 0).is_err());
    assert!(b.tune_now_split(91, 50).is_err());
    assert!(b.tune_now_split(0, 91).is_err());

    // MoE-only split: dense=0, moe=50
    let b0 = b.memory_usage().unwrap().weights_allocated_bytes;
    assert_eq!(b.tune_now_split(0, 50).unwrap(), 2);
    let s1 = b.autotune_stats().unwrap();
    assert_eq!(s1.cold_dense_blocks, 0);
    assert_eq!(s1.cold_moe_experts, 2);
    let b1 = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(b1 < b0);

    // Dense-only split: dense=50, moe=0
    assert_eq!(b.tune_now_split(50, 0).unwrap(), 4);
    let s2 = b.autotune_stats().unwrap();
    assert_eq!(s2.cold_dense_blocks, 4);
    assert_eq!(s2.cold_moe_experts, 2);
    let b2 = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(b2 < b1);

    drop(b);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}
