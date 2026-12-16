#![cfg(feature = "cuda")]

use palito::{
    Config, Executor, GenerationMode,
    autotune::{AutoTuneConfig, TunePolicy, reset_model, sidecar_paths, tune_model},
    backend::Backend,
    cpu::{CpuBackend, CpuOptions},
    cuda::{CudaBackend, CudaOptions},
};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn write_dense_512_fixture(path: &Path, seed_bias: f32) {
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
    bytes.extend_from_slice(&12u64.to_le_bytes());
    bytes.extend_from_slice(&14u64.to_le_bytes());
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
    bytes.extend_from_slice(&15u64.to_le_bytes());
    bytes.extend_from_slice(&19u64.to_le_bytes());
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

fn base_cuda_opts() -> CudaOptions {
    CudaOptions {
        memory_limit_bytes: 256 << 20,
        ..CudaOptions::default()
    }
}

#[test]
fn cuda_dense_idle_tune_vram_drop_auto_heal_and_reset_parity() {
    let model = std::env::temp_dir().join(format!("palito-cuda-dense-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let _ = reset_model(&model, false);

    // Reject slots > 1 with auto_tune enabled
    let bad_opts = CudaOptions {
        slots: 2,
        auto_tune: Some(AutoTuneConfig::default()),
        ..base_cuda_opts()
    };
    assert!(CudaBackend::open(&model, &cfg(), bad_opts).is_err());

    // 1. Baseline Vault VRAM & logits without auto-tune
    let mut base = CudaBackend::open(&model, &cfg(), base_cuda_opts()).unwrap();
    let vault_weight_bytes = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let vault_logits = base.logits().unwrap().to_vec();
    drop(base);

    // 2. Open with auto-tune (min_tokens=8, heal_window_tokens=4) and feed domain-A tokens
    let opts = CudaOptions {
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
        ..base_cuda_opts()
    };
    let backend = CudaBackend::open(&model, &cfg(), opts.clone()).unwrap();
    let mut exec = Executor::new(backend, cfg()).unwrap();
    exec.generate(&[1, 1, 1, 1, 1, 1, 1, 1], 2, GenerationMode::FixedLength)
        .unwrap();

    let tuned_weight_bytes = exec.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        tuned_weight_bytes < vault_weight_bytes,
        "expected tuned_weight_bytes ({tuned_weight_bytes}) < vault_weight_bytes ({vault_weight_bytes})"
    );
    assert!(sidecar_paths(&model).unwrap().overlay.exists());
    drop(exec);

    // 3. Startup zero-peak VRAM reload from .autotune.overlay + domain-B auto-heal
    let mut live = CudaBackend::open(&model, &cfg(), opts.clone()).unwrap();
    assert_eq!(
        live.memory_usage().unwrap().weights_allocated_bytes,
        tuned_weight_bytes,
        "startup overlay load should open directly at tuned VRAM"
    );
    assert!(live.autotune_stats().unwrap().cold_dense_blocks > 0);
    live.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(
        live.memory_usage().unwrap().weights_allocated_bytes > tuned_weight_bytes,
        "expected CUDA auto-heal to restore spiked cold blocks from Vault"
    );

    // 4. In-place reset restores exact Vault VRAM & bit-for-bit logits
    live.reset_to_vault_in_place().unwrap();
    assert_eq!(
        live.memory_usage().unwrap().weights_allocated_bytes,
        vault_weight_bytes
    );
    assert_eq!(live.autotune_stats().unwrap().cold_dense_blocks, 0);
    live.reset().unwrap();
    live.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let max_diff = live
        .logits()
        .unwrap()
        .iter()
        .zip(&vault_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "reset_to_vault_in_place logits diverged from Vault: max_diff={max_diff}"
    );
    drop(live);

    // 5. Cross-backend interop: CPU-generated .autotune.overlay loads directly on CUDA
    reset_model(&model, false).unwrap();
    let cpu_opts = CpuOptions {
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
        let mut cpu = CpuBackend::open_with_options(&model, &cfg(), cpu_opts.clone()).unwrap();
        cpu.evaluate(&[1, 1, 1, 1], 0).unwrap();
    }
    tune_model(&model, &cpu_opts.auto_tune.as_ref().unwrap().policy).unwrap();

    let mut from_cpu = CudaBackend::open(&model, &cfg(), opts.clone()).unwrap();
    assert!(
        from_cpu.memory_usage().unwrap().weights_allocated_bytes < vault_weight_bytes,
        "CPU-generated overlay should shrink CUDA VRAM on startup"
    );
    assert!(from_cpu.autotune_stats().unwrap().cold_dense_blocks > 0);
    from_cpu.evaluate(&[1, 1], 0).unwrap();
    assert!(from_cpu.logits().unwrap().iter().all(|v| v.is_finite()));
    drop(from_cpu);

    // 6. Full reset_model + fresh open restores exact baseline VRAM and logits
    reset_model(&model, false).unwrap();
    let mut restored = CudaBackend::open(&model, &cfg(), opts).unwrap();
    assert_eq!(
        restored.memory_usage().unwrap().weights_allocated_bytes,
        vault_weight_bytes
    );
    restored.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let max_diff_reset = restored
        .logits()
        .unwrap()
        .iter()
        .zip(&vault_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_reset < 1e-5,
        "reset_model logits diverged from Vault: max_diff={max_diff_reset}"
    );

    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn cuda_moe_decoupled_tune_and_expert_auto_heal() {
    let model = std::env::temp_dir().join(format!("palito-cuda-moe-{}.gguf", std::process::id()));
    write_moe_256_fixture(&model);
    let _ = reset_model(&model, false);

    let mut base = CudaBackend::open(&model, &cfg(), base_cuda_opts()).unwrap();
    let baseline = base.memory_usage().unwrap().weights_allocated_bytes;
    base.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let baseline_logits = base.logits().unwrap().to_vec();
    drop(base);

    let opts = CudaOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: TunePolicy {
                bottom_percentile: 50,
                dense_bottom_percentile: Some(0),
                moe_bottom_percentile: Some(50),
                min_tokens: 4,
                heal_spike_ratio: 1.5,
                heal_window_tokens: 4,
            },
            auto_tune_on_idle: false,
        }),
        ..base_cuda_opts()
    };
    let mut b = CudaBackend::open(&model, &cfg(), opts).unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap(); // routes exclusively to expert 0; experts 2, 3 cold

    let demoted = b.tune_now_split(0, 50).unwrap();
    assert_eq!(demoted, 2, "expected 2 cold MoE experts demoted");
    let stats_tuned = b.autotune_stats().unwrap();
    assert_eq!(stats_tuned.cold_dense_blocks, 0);
    assert_eq!(stats_tuned.cold_moe_experts, 2);
    assert_eq!(stats_tuned.total_moe_experts, 4);

    let tuned = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        tuned < baseline,
        "expected MoE tuned VRAM ({tuned}) < baseline ({baseline})"
    );

    // Switch domain to token 2 -> routes 4 tokens to cold expert 3 -> auto-heals expert 3!
    b.reset().unwrap();
    b.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(b.logits().unwrap().iter().all(|v| v.is_finite()));
    let healed = b.memory_usage().unwrap().weights_allocated_bytes;
    assert!(
        healed > tuned,
        "expected spiked cold expert 3 to auto-heal on GPU ({healed} > {tuned})"
    );
    assert!(b.autotune_stats().unwrap().cold_moe_experts < 2);

    // Reset to Vault in place restores exact baseline VRAM and logits
    b.reset_to_vault_in_place().unwrap();
    assert_eq!(b.memory_usage().unwrap().weights_allocated_bytes, baseline);
    assert_eq!(b.autotune_stats().unwrap().cold_moe_experts, 0);
    b.reset().unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    let max_diff = b
        .logits()
        .unwrap()
        .iter()
        .zip(&baseline_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "MoE reset_to_vault_in_place logits diverged: max_diff={max_diff}"
    );

    drop(b);
    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}

#[test]
fn cuda_survives_missing_vault_and_sidecar_write_errors() {
    let model: PathBuf =
        std::env::temp_dir().join(format!("palito-cuda-resilient-{}.gguf", std::process::id()));
    write_dense_512_fixture(&model, 0.0);
    let paths = sidecar_paths(&model).unwrap();
    let _ = fs::remove_dir_all(&paths.stats);
    let _ = fs::remove_dir_all(&paths.overlay);
    let _ = reset_model(&model, false);

    let opts = CudaOptions {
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
        ..base_cuda_opts()
    };
    let mut b = CudaBackend::open(&model, &cfg(), opts).unwrap();
    b.evaluate(&[1, 1, 1, 1], 0).unwrap();
    b.on_request_complete().unwrap(); // triggers idle tune

    // Unlink Vault AND block sidecar writes by placing directories at stats & overlay paths
    fs::remove_file(&model).unwrap();
    let _ = fs::remove_file(&paths.stats);
    let _ = fs::remove_file(&paths.overlay);
    fs::create_dir_all(&paths.stats).unwrap();
    fs::create_dir_all(&paths.overlay).unwrap();

    // Auto-heal spike with missing Vault must not fail evaluate
    b.reset().unwrap();
    b.evaluate(&[2, 2, 2, 2], 0).unwrap();
    assert!(b.logits().unwrap().iter().all(|v| v.is_finite()));

    // Executor::generate (which calls on_request_complete with blocked sidecar paths) must succeed
    let mut exec = Executor::new(b, cfg()).unwrap();
    let sample = exec
        .generate(&[2, 2, 2, 2], 2, GenerationMode::FixedLength)
        .unwrap();
    assert_eq!(sample.generated_tokens.len(), 2);
    assert!(sample.generated_tokens.iter().all(|&t| (0..8).contains(&t)));

    drop(exec);
    let _ = fs::remove_dir_all(&paths.stats);
    let _ = fs::remove_dir_all(&paths.overlay);
}

#[test]
fn cuda_pending_telemetry_flushes_on_drop_below_heal_window() {
    let model = std::env::temp_dir().join(format!(
        "palito-cuda-drop-flush-{}.gguf",
        std::process::id()
    ));
    write_dense_512_fixture(&model, 0.0);
    let _ = reset_model(&model, false);

    let policy = TunePolicy {
        bottom_percentile: 50,
        min_tokens: 4,
        heal_window_tokens: 64,
        ..TunePolicy::default()
    };
    let opts = CudaOptions {
        auto_tune: Some(AutoTuneConfig {
            policy: policy.clone(),
            auto_tune_on_idle: false,
        }),
        ..base_cuda_opts()
    };

    {
        let mut b = CudaBackend::open(&model, &cfg(), opts).unwrap();
        // Evaluate 4 tokens (< heal_window_tokens=64) without calling on_request_complete().
        b.evaluate(&[1, 1], 0).unwrap();
        b.evaluate(&[1], 2).unwrap();
        b.evaluate(&[1], 3).unwrap();
        assert_eq!(
            b.autotune_stats().unwrap().total_tokens,
            4,
            "live autotune_stats must include unflushed pending_tokens"
        );
    } // Drop must sync device telemetry into TelemetryStore and flush .autotune.stats

    let report = tune_model(&model, &policy).unwrap();
    assert_eq!(
        report.tokens_observed, 4,
        "dropped CUDA session below heal_window_tokens must persist all 4 tokens"
    );
    assert!(report.cold_dense_blocks > 0);

    let _ = reset_model(&model, false);
    let _ = fs::remove_file(&model);
}
