#![cfg(feature = "cuda")]

//! Cycle 18 (`exp-018-qwen35moe-muse-ricursive-flint`) comprehensive synthetic + schema
//! validation suite covering:
//! 1. `general.architecture = "qwen35moe"` (`qwen3.6:35b`, `ornith-1.5:35b`):
//!    3:1 GQA-DeltaNet + gated full attention + `nextn_predict_layers` MTP skip +
//!    3D routed MoE (`Split` and `FusedGateUp`) + F16 1D sigmoid-gated shared expert +
//!    CUDA Graph decode parity.
//! 2. `general.architecture = "muse-glimmer"` (`muse-glimmer:30b`):
//!    parameterless embedding RMSNorm, 3:1 SWA (`NORM` RoPE) vs global NoPE, QK-RMSNorm,
//!    `sigmoid(attn_gate)` before `wo`, `post_norm_eps = 1e-8`, `logit_scale` + `softcap = 20.0`,
//!    `"llama4"` pre-tokenizer, ATEM Jinja template, and multi-slot `SlotBackend`.
//! 3. `general.architecture = "ricursive"` (`ripple-preview:65b`):
//!    `embedding_scale`, learned value residual `v_in = lerp(x0, attn_in, sigmoid(lambda))`,
//!    4:1 SWA (`NEOX` RoPE) vs global NoPE, `sigmoid(attn_gate)`, active `swiglu_clamp`,
//!    sandwich post-norms, `"dbrx"` pre-tokenizer, and exact 80-layer `ripple-preview:65b`
//!    audit header/tensor schema verification.
//! 4. `general.architecture = "flint"` (`flint-1.1`):
//!    `leading_dense_block_count = 2` + biased-sigmoid MoE (`exp_probs_b.bias` selection bias +
//!    normalized unbiased sigmoid weights) + un-gated shared experts, SWA + `rope_pattern`,
//!    learned per-head `attn_sinks.weight` across both batched prefill and Split-K decode
//!    (`pos >= 16`), `"flint"` 3-stage cascading pre-tokenizer + `<|user|>`/`<|observation|>` EOG,
//!    and Flint Jinja template with `tojson(ensure_ascii=False)`.

use palito::{
    Config, GenerationMode,
    backend::Backend,
    chat::{ChatTemplate, Message},
    cuda::{CudaMatmul, CudaOptions, KvCacheType, open_backend, open_slot_backend},
    reference::ReferenceBackend,
    tokenizer::Tokenizer,
};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn half_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

enum KvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    U32Arr(Vec<u32>),
    I32Arr(Vec<i32>),
    F32Arr(Vec<f32>),
    BoolArr(Vec<bool>),
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    kind: u32,
    bytes: Vec<u8>,
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn encode_gguf(kvs: &[(&str, KvVal)], tensors: &[TensorDef]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for (key, val) in kvs {
        push_str(&mut out, key);
        match val {
            KvVal::U32(v) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            KvVal::F32(v) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            KvVal::Bool(v) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*v));
            }
            KvVal::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut out, s);
            }
            KvVal::StrArr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in arr {
                    push_str(&mut out, s);
                }
            }
            KvVal::U32Arr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for v in arr {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            KvVal::I32Arr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for v in arr {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            KvVal::F32Arr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for v in arr {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            KvVal::BoolArr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&7u32.to_le_bytes());
                out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for v in arr {
                    out.push(u8::from(*v));
                }
            }
        }
    }

    let mut offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offset = (offset + 31) & !31;
        offsets.push(offset);
        offset += t.bytes.len() as u64;
    }

    for (t, &off) in tensors.iter().zip(&offsets) {
        push_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.kind.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
    }

    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let data_base = out.len();
    for (t, &off) in tensors.iter().zip(&offsets) {
        let want = data_base + off as usize;
        if out.len() < want {
            out.resize(want, 0);
        }
        out.extend_from_slice(&t.bytes);
    }
    out
}

fn det_f32(seed: u64, count: usize, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut bytes = Vec::with_capacity(count * 4);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let unit = (((s >> 40) as i32) - (1 << 23)) as f32 / ((1 << 23) as f32);
        bytes.extend_from_slice(&(unit * scale).to_le_bytes());
    }
    bytes
}

fn det_pos_f32(seed: u64, count: usize, base: f32, spread: f32) -> Vec<u8> {
    let mut s = seed ^ 0x517c_c1b7_2722_0a95;
    let mut bytes = Vec::with_capacity(count * 4);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let unit = ((s >> 40) as f32) / ((1u64 << 24) as f32);
        bytes.extend_from_slice(&(base + unit * spread).to_le_bytes());
    }
    bytes
}

fn det_neg_f32(seed: u64, count: usize, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0x243f_6a88_85a3_08d3;
    let mut bytes = Vec::with_capacity(count * 4);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(3);
        let unit = ((s >> 40) as f32) / ((1u64 << 24) as f32);
        bytes.extend_from_slice(&(-(0.1 + unit * scale)).to_le_bytes());
    }
    bytes
}

fn det_f16(seed: u64, count: usize, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0xf160_dead_beef_cafe;
    let mut bytes = Vec::with_capacity(count * 2);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let unit = (((s >> 40) as i32) - (1 << 23)) as f32 / ((1 << 23) as f32);
        bytes.extend_from_slice(&half_bits(unit * scale).to_le_bytes());
    }
    bytes
}

fn det_q4_k(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(256));
    let mut s = seed ^ 0x444b_1234_5678_9abc;
    let blocks = elements / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    let d_bits = half_bits(scale / 32.0).to_le_bytes();
    let dmin_bits = half_bits(scale / 64.0).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d_bits);
        out.extend_from_slice(&dmin_bits);
        for g in 0..12 {
            out.push(((g * 5 + 3) & 0x3f) as u8);
        }
        for _ in 0..128 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(9);
            out.push((s >> 56) as u8);
        }
    }
    out
}

fn det_q6_k(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(256));
    let mut s = seed ^ 0x666b_fedc_ba98_7654;
    let blocks = elements / 256;
    let mut out = Vec::with_capacity(blocks * 210);
    let d_bits = half_bits(scale / 32.0).to_le_bytes();
    for _ in 0..blocks {
        for _ in 0..192 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(11);
            out.push((s >> 56) as u8);
        }
        for g in 0..16 {
            out.push(((g as i8) - 8) as u8);
        }
        out.extend_from_slice(&d_bits);
    }
    out
}

fn byte_alphabet() -> [char; 256] {
    let mut extra = 256u32;
    std::array::from_fn(|byte| {
        let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            byte as u32
        } else {
            let code = extra;
            extra += 1;
            code
        };
        char::from_u32(code).unwrap()
    })
}

fn bpe_encode_str(s: &str) -> String {
    let alpha = byte_alphabet();
    s.bytes().map(|b| alpha[b as usize]).collect()
}

fn gpt2_vocab_with_specials(specials: &[(&str, i32)]) -> (Vec<String>, Vec<i32>, Vec<String>, usize) {
    let alpha = byte_alphabet();
    let mut tokens: Vec<String> = alpha.iter().map(|c| c.to_string()).collect();
    let mut types = vec![1i32; 256];
    let space = alpha[b' ' as usize];
    let merges = vec![
        format!("{space} t"),
        format!("{space} a"),
        "i n".to_string(),
    ];
    for m in &merges {
        let (l, r) = m.split_once(' ').unwrap();
        tokens.push(format!("{l}{r}"));
        types.push(1);
    }
    for &(sp, kind) in specials {
        tokens.push(sp.to_string());
        types.push(kind);
    }
    while !tokens.len().is_multiple_of(32) {
        let idx = tokens.len();
        tokens.push(format!("<|pad_{idx}|>"));
        types.push(3);
    }
    let vocab = tokens.len();
    (tokens, types, merges, vocab)
}

fn vector_metrics(a: &[f32], b: &[f32]) -> (f32, f64, usize, usize) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut a_best = (0usize, f32::NEG_INFINITY);
    let mut b_best = (0usize, f32::NEG_INFINITY);
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "non-finite at {i}: {x} vs {y}");
        max_abs = max_abs.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        if x > a_best.1 {
            a_best = (i, x);
        }
        if y > b_best.1 {
            b_best = (i, y);
        }
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_abs, cos, a_best.0, b_best.0)
}

fn assert_cpu_cuda_parity(
    path: &Path,
    prompt: &[i32],
    decode_steps: usize,
    matmul: CudaMatmul,
    decode_graph: bool,
) {
    let config = Config {
        context_tokens: 64,
        batch_tokens: 32,
        prefill_chunk: 32,
        threads: 4,
    };
    let cuda_opts = CudaOptions {
        device: 0,
        memory_limit_bytes: u64::MAX,
        kernel_cache_dir: None,
        matmul,
        kv_cache: KvCacheType::F32,
        sparse_kv_tokens: None,
        decode_graph,
        fit_context: true,
        prefix_cache: false,
        slots: 1,
        ..CudaOptions::default()
    };

    let mut cpu = ReferenceBackend::open(path, &config).expect("open CPU reference");
    let mut gpu = open_backend(path, &config, cuda_opts).expect("open CUDA backend");

    cpu.evaluate(prompt, 0).expect("CPU prefill");
    gpu.evaluate(prompt, 0).expect("CUDA prefill");
    let (max_abs, cos, cpu_top, gpu_top) = vector_metrics(cpu.logits().unwrap(), gpu.logits().unwrap());
    assert!(
        max_abs <= 0.01 && cos >= 0.99999 && cpu_top == gpu_top,
        "prefill parity failed ({matmul:?}, graph={decode_graph}): max_abs={max_abs}, cos={cos}, cpu_top={cpu_top}, gpu_top={gpu_top}"
    );

    let mut next_tok = cpu.sample_greedy().unwrap();
    assert_eq!(next_tok, gpu.sample_greedy().unwrap());

    for step in 0..decode_steps {
        let pos = (prompt.len() + step) as u32;
        cpu.evaluate(&[next_tok], pos).expect("CPU decode");
        gpu.evaluate(&[next_tok], pos).expect("CUDA decode");
        let (max_abs, cos, cpu_top, gpu_top) =
            vector_metrics(cpu.logits().unwrap(), gpu.logits().unwrap());
        assert!(
            max_abs <= 0.01 && cos >= 0.99999 && cpu_top == gpu_top,
            "decode step {step} parity failed ({matmul:?}, graph={decode_graph}): max_abs={max_abs}, cos={cos}, cpu_top={cpu_top}, gpu_top={gpu_top}"
        );
        next_tok = cpu.sample_greedy().unwrap();
        assert_eq!(next_tok, gpu.sample_greedy().unwrap());
    }

    // Verify fast device-argmax (`evaluate_for_sampling`) matches exact greedy tokens!
    cpu.reset().unwrap();
    gpu.reset().unwrap();
    cpu.evaluate(prompt, 0).unwrap();
    gpu.evaluate_for_sampling(prompt, 0).unwrap();
    let mut tok_cpu = cpu.sample_greedy().unwrap();
    let mut tok_gpu = gpu.sample_greedy().unwrap();
    assert_eq!(tok_cpu, tok_gpu, "evaluate_for_sampling prefill greedy mismatch");
    for step in 0..decode_steps {
        let pos = (prompt.len() + step) as u32;
        cpu.evaluate(&[tok_cpu], pos).unwrap();
        gpu.evaluate_for_sampling(&[tok_gpu], pos).unwrap();
        tok_cpu = cpu.sample_greedy().unwrap();
        tok_gpu = gpu.sample_greedy().unwrap();
        assert_eq!(
            tok_cpu, tok_gpu,
            "evaluate_for_sampling decode step {step} greedy mismatch"
        );
    }

    if decode_graph {
        gpu.reset().unwrap();
        gpu.evaluate_for_sampling(prompt, 0).unwrap();
        let batched = gpu.sample_tokens(decode_steps + 1, GenerationMode::FixedLength).unwrap();
        cpu.reset().unwrap();
        cpu.evaluate(prompt, 0).unwrap();
        let mut expected = vec![cpu.sample_greedy().unwrap()];
        for step in 0..decode_steps {
            let last = *expected.last().unwrap();
            cpu.evaluate(&[last], (prompt.len() + step) as u32).unwrap();
            expected.push(cpu.sample_greedy().unwrap());
        }
        assert_eq!(batched, expected, "CUDA graph pipelined FixedLength mismatch");
    }
}

fn write_temp_gguf(tag: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("palito-exp018-{tag}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn synthetic_qwen35moe_hybrid_3d_routed_and_f16_gated_shexp_cpu_vs_cuda_parity() {
    // Mirrors `qwen3.6:35b` & `ornith-1.5:35b` (`general.architecture = "qwen35moe"`):
    // - 4 trunk layers (layers 0,1,2 = GQA-DeltaNet k_heads=2, v_heads=4, state_dim=128;
    //   layer 3 = gated full attention head_dim=128) + 1 MTP layer (`blk.4` + `d2t` skipped via `nextn_predict_layers = 1`)
    // - Layer 0..2 use split Q4_K `ffn_gate_exps` + `ffn_up_exps` + Q6_K `ffn_down_exps` (`width=256, n_ff_exp=256`);
    //   Layer 3 exercises `ffn_gate_up_exps` (`FusedGateUp`)!
    // - 1D `1:F16` `ffn_gate_inp_shexp.weight` (`[256]`) gating the shared expert via `sigmoid(dot)`!
    let (tokens, types, merges, vocab) = gpt2_vocab_with_specials(&[
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|endoftext|>", 3),
    ]);
    let eos_id = (vocab - 2) as u32;
    let pad_id = (vocab - 1) as u32;

    let width = 256usize;
    let raw_blocks = 5usize; // 4 trunk + 1 nextn
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 128usize;
    let rotary_dim = 64usize;
    let k_heads = 2usize;
    let v_heads = 4usize;
    let state_dim = 128usize;
    let inner = v_heads * state_dim; // 512
    let channels = 2 * k_heads * state_dim + inner; // 1024
    let n_expert = 8usize;
    let n_expert_used = 3usize;
    let n_ff_exp = 256usize;
    let n_ff_shexp = 256usize;

    let kvs = vec![
        ("general.architecture", KvVal::Str("qwen35moe".into())),
        ("qwen35moe.context_length", KvVal::U32(256)),
        ("qwen35moe.embedding_length", KvVal::U32(width as u32)),
        ("qwen35moe.block_count", KvVal::U32(raw_blocks as u32)),
        ("qwen35moe.nextn_predict_layers", KvVal::U32(1)),
        ("qwen35moe.feed_forward_length", KvVal::U32(0)),
        ("qwen35moe.expert_count", KvVal::U32(n_expert as u32)),
        ("qwen35moe.expert_used_count", KvVal::U32(n_expert_used as u32)),
        ("qwen35moe.expert_feed_forward_length", KvVal::U32(n_ff_exp as u32)),
        (
            "qwen35moe.expert_shared_feed_forward_length",
            KvVal::U32(n_ff_shexp as u32),
        ),
        ("qwen35moe.full_attention_interval", KvVal::U32(4)),
        ("qwen35moe.attention.head_count", KvVal::U32(heads as u32)),
        ("qwen35moe.attention.head_count_kv", KvVal::U32(kv_heads as u32)),
        ("qwen35moe.attention.key_length", KvVal::U32(head_dim as u32)),
        ("qwen35moe.attention.value_length", KvVal::U32(head_dim as u32)),
        ("qwen35moe.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("qwen35moe.rope.dimension_count", KvVal::U32(rotary_dim as u32)),
        ("qwen35moe.rope.dimension_sections", KvVal::U32Arr(vec![11, 11, 10, 0])),
        ("qwen35moe.rope.freq_base", KvVal::F32(10_000_000.0)),
        ("qwen35moe.ssm.conv_kernel", KvVal::U32(4)),
        ("qwen35moe.ssm.group_count", KvVal::U32(k_heads as u32)),
        ("qwen35moe.ssm.inner_size", KvVal::U32(inner as u32)),
        ("qwen35moe.ssm.state_size", KvVal::U32(state_dim as u32)),
        ("qwen35moe.ssm.time_step_rank", KvVal::U32(v_heads as u32)),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("qwen35".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.eos_token_ids", KvVal::U32Arr(vec![eos_id, pad_id])),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 12,
            bytes: det_q4_k(1, width * vocab, 0.2),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(2, width, 0.8, 0.4),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14,
            bytes: det_q6_k(3, width * vocab, 0.2),
        },
        // Optional draft-to-target trim tensor skipped with MTP
        TensorDef {
            name: "d2t".into(),
            dims: vec![32],
            kind: 0,
            bytes: vec![0u8; 32 * 4],
        },
    ];

    for i in 0..raw_blocks {
        let base_seed = 100 + (i as u64) * 50;
        tensors.push(TensorDef {
            name: format!("blk.{i}.attn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(base_seed + 1, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.post_attention_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(base_seed + 2, width, 0.9, 0.2),
        });

        let is_recr = i < 4 && (i + 1) % 4 != 0;
        if is_recr {
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_qkv.weight"),
                dims: vec![width as u64, channels as u64],
                kind: 14,
                bytes: det_q6_k(base_seed + 3, width * channels, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_gate.weight"),
                dims: vec![width as u64, inner as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 4, width * inner, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_conv1d.weight"),
                dims: vec![4, channels as u64],
                kind: 0,
                bytes: det_f32(base_seed + 5, 4 * channels, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_dt.bias"),
                dims: vec![v_heads as u64],
                kind: 0,
                bytes: det_f32(base_seed + 6, v_heads, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_a"),
                dims: vec![v_heads as u64],
                kind: 0,
                bytes: det_neg_f32(base_seed + 7, v_heads, 0.5),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_beta.weight"),
                dims: vec![width as u64, v_heads as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 8, width * v_heads, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_alpha.weight"),
                dims: vec![width as u64, v_heads as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 9, width * v_heads, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_norm.weight"),
                dims: vec![state_dim as u64],
                kind: 0,
                bytes: det_pos_f32(base_seed + 10, state_dim, 0.9, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ssm_out.weight"),
                dims: vec![inner as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 11, inner * width, 0.15),
            });
        } else {
            let d_attn = heads * head_dim;
            let kv_w = kv_heads * head_dim;
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_q.weight"),
                dims: vec![width as u64, (2 * d_attn) as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 3, width * 2 * d_attn, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_k.weight"),
                dims: vec![width as u64, kv_w as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 4, width * kv_w, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_v.weight"),
                dims: vec![width as u64, kv_w as u64],
                kind: 14,
                bytes: det_q6_k(base_seed + 5, width * kv_w, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_output.weight"),
                dims: vec![d_attn as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 6, d_attn * width, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_q_norm.weight"),
                dims: vec![head_dim as u64],
                kind: 0,
                bytes: det_pos_f32(base_seed + 7, head_dim, 0.9, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.attn_k_norm.weight"),
                dims: vec![head_dim as u64],
                kind: 0,
                bytes: det_pos_f32(base_seed + 8, head_dim, 0.9, 0.2),
            });
        }

        // MoE routed experts + F16 1D gated shared expert
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_gate_inp.weight"),
            dims: vec![width as u64, n_expert as u64],
            kind: 0,
            bytes: det_f32(base_seed + 20, width * n_expert, 0.4),
        });
        if i == 3 {
            tensors.push(TensorDef {
                name: format!("blk.{i}.ffn_gate_up_exps.weight"),
                dims: vec![width as u64, (2 * n_ff_exp) as u64, n_expert as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 21, width * 2 * n_ff_exp * n_expert, 0.15),
            });
        } else {
            tensors.push(TensorDef {
                name: format!("blk.{i}.ffn_gate_exps.weight"),
                dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 21, width * n_ff_exp * n_expert, 0.15),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.ffn_up_exps.weight"),
                dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 22, width * n_ff_exp * n_expert, 0.15),
            });
        }
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_down_exps.weight"),
            dims: vec![n_ff_exp as u64, width as u64, n_expert as u64],
            kind: 14,
            bytes: det_q6_k(base_seed + 23, n_ff_exp * width * n_expert, 0.15),
        });
        // Exact `1:F16` 1D `[width]` shared expert gate tensor as in `qwen3.6:35b`!
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_gate_inp_shexp.weight"),
            dims: vec![width as u64],
            kind: 1,
            bytes: det_f16(base_seed + 24, width, 0.5),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_gate_shexp.weight"),
            dims: vec![width as u64, n_ff_shexp as u64],
            kind: 12,
            bytes: det_q4_k(base_seed + 25, width * n_ff_shexp, 0.15),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_up_shexp.weight"),
            dims: vec![width as u64, n_ff_shexp as u64],
            kind: 12,
            bytes: det_q4_k(base_seed + 26, width * n_ff_shexp, 0.15),
        });
        tensors.push(TensorDef {
            name: format!("blk.{i}.ffn_down_shexp.weight"),
            dims: vec![n_ff_shexp as u64, width as u64],
            kind: 14,
            bytes: det_q6_k(base_seed + 27, n_ff_shexp * width, 0.15),
        });

        if i == 4 {
            // MTP `nextn` tensors on block 4 (must be cleanly skipped!)
            tensors.push(TensorDef {
                name: format!("blk.{i}.nextn.eh_proj.weight"),
                dims: vec![(2 * width) as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(base_seed + 30, 2 * width * width, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.nextn.enorm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(base_seed + 31, width, 1.0, 0.1),
            });
            tensors.push(TensorDef {
                name: format!("blk.{i}.nextn.hnorm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(base_seed + 32, width, 1.0, 0.1),
            });
        }
    }

    let path = write_temp_gguf("qwen35moe", &encode_gguf(&kvs, &tensors));
    let prompt = [5, 19, 42, 77, 103, 12];
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32, false);
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32Tiled, true);
    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn synthetic_muse_glimmer_swa_nope_postnorm1e8_softcap_and_slots_parity() {
    // Mirrors `muse-glimmer:30b` (`general.architecture = "muse-glimmer"`):
    // - Parameterless RMSNorm on input embeddings
    // - 4 layers `[true, true, true, false]` (`window = 3`, `NORM` RoPE on SWA, NoPE on global)
    // - `attn_gate.weight` sigmoid gating before `wo`, `post_norm_eps = 1e-8` vs `f_norm_rms_eps = 1e-5`
    // - `logit_scale = 0.19611613` + `final_logit_softcapping = 20.0`
    // - `"llama4"` pre-tokenizer + fallback ATEM chat template + multi-slot `SlotBackend`
    let (tokens, types, merges, vocab) = gpt2_vocab_with_specials(&[
        ("<|begin_of_text|>", 3),
        ("<|end_of_text|>", 3),
        ("<|start|>", 3),
        ("<|message|>", 3),
        ("<|eom|>", 3),
        ("<|eot|>", 3),
    ]);
    let bos_id = (vocab - 6) as u32;
    let eos_id = (vocab - 5) as u32;
    let eot_id = (vocab - 1) as u32;

    let width = 256usize;
    let ffn_hidden = 512usize;
    let layers = 4usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let q_w = heads * head_dim; // 256
    let kv_w = kv_heads * head_dim; // 128

    let kvs = vec![
        ("general.architecture", KvVal::Str("muse-glimmer".into())),
        ("muse-glimmer.context_length", KvVal::U32(128)),
        ("muse-glimmer.embedding_length", KvVal::U32(width as u32)),
        ("muse-glimmer.feed_forward_length", KvVal::U32(ffn_hidden as u32)),
        ("muse-glimmer.block_count", KvVal::U32(layers as u32)),
        ("muse-glimmer.attention.head_count", KvVal::U32(heads as u32)),
        ("muse-glimmer.attention.head_count_kv", KvVal::U32(kv_heads as u32)),
        ("muse-glimmer.attention.key_length", KvVal::U32(head_dim as u32)),
        ("muse-glimmer.attention.value_length", KvVal::U32(head_dim as u32)),
        ("muse-glimmer.attention.layer_norm_rms_epsilon", KvVal::F32(1e-5)),
        ("muse-glimmer.attention.sliding_window", KvVal::U32(3)),
        (
            "muse-glimmer.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, true, true, false]),
        ),
        ("muse-glimmer.rope.freq_base", KvVal::F32(500_000.0)),
        ("muse-glimmer.logit_scale", KvVal::F32(0.196_116_13)),
        ("muse-glimmer.final_logit_softcapping", KvVal::F32(20.0)),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("llama4".into())),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(bos_id)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.eot_token_id", KvVal::U32(eot_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 12,
            bytes: det_q4_k(10, width * vocab, 0.3),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(11, width, 1.0, 0.3),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14,
            bytes: det_q6_k(12, width * vocab, 1.5),
        },
    ];

    for il in 0..layers {
        let s = 500 + (il as u64) * 30;
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 1, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_attention_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 2, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 3, width * q_w, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_k.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 4, width * kv_w, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_v.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 14,
            bytes: det_q6_k(s + 5, width * kv_w, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q_norm.weight"),
            dims: vec![head_dim as u64],
            kind: 0,
            bytes: det_pos_f32(s + 6, head_dim, 0.8, 0.4),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_k_norm.weight"),
            dims: vec![head_dim as u64],
            kind: 0,
            bytes: det_pos_f32(s + 7, head_dim, 0.8, 0.4),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_gate.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 8, width * q_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_output.weight"),
            dims: vec![q_w as u64, width as u64],
            kind: 12,
            bytes: det_q4_k(s + 9, q_w * width, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 10, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_ffw_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 11, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_gate.weight"),
            dims: vec![width as u64, ffn_hidden as u64],
            kind: 12,
            bytes: det_q4_k(s + 12, width * ffn_hidden, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_up.weight"),
            dims: vec![width as u64, ffn_hidden as u64],
            kind: 12,
            bytes: det_q4_k(s + 13, width * ffn_hidden, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_down.weight"),
            dims: vec![ffn_hidden as u64, width as u64],
            kind: 14,
            bytes: det_q6_k(s + 14, ffn_hidden * width, 0.2),
        });
    }

    let path = write_temp_gguf("muse-glimmer", &encode_gguf(&kvs, &tensors));

    // Verify fallback chat template + tokenizer + EOG (`eot_token_id` is EOG, `<|eom|>` is NOT!)
    let tmpl = ChatTemplate::from_model(&path, None, true).expect("muse-glimmer fallback template");
    let rendered = tmpl.render(&[Message::user("Hi")], true).unwrap();
    assert!(
        rendered.contains("<|start|>user<|message|>Hi<|eot|><|start|>assistant"),
        "unexpected rendered prompt: {rendered}"
    );
    let tok = Tokenizer::open(&path).expect("muse-glimmer llama4 tokenizer");
    let encoded = tok.tokenize(&rendered).unwrap();
    assert_eq!(encoded[0], bos_id as i32);

    // 7-token prompt exceeds `sliding_window = 3`, actively exercising SWA masking vs global NoPE!
    let prompt = [10, 21, 33, 44, 55, 66, 77];
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32, false);
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32Tiled, false);

    // Verify multi-slot isolation on `Wave3Cuda` (`SlotBackend`)
    let config = Config {
        context_tokens: 64,
        batch_tokens: 32,
        prefill_chunk: 32,
        threads: 2,
    };
    let mut slot_gpu = open_slot_backend(
        &path,
        &config,
        CudaOptions {
            slots: 2,
            matmul: CudaMatmul::F32Tiled,
            ..Default::default()
        },
    )
    .expect("open 2-slot muse-glimmer");
    assert!(slot_gpu.is_eog(eot_id as i32));
    assert!(!slot_gpu.is_eog((eot_id - 1) as i32)); // <|eom|> must NOT stop generation!
    slot_gpu.select_slot(0).unwrap();
    slot_gpu.evaluate(&[10, 21, 33, 44], 0).unwrap();
    let s0_logits = slot_gpu.logits().unwrap().to_vec();
    slot_gpu.select_slot(1).unwrap();
    slot_gpu.evaluate(&[55, 66, 77], 0).unwrap();
    slot_gpu.select_slot(0).unwrap();
    slot_gpu.evaluate(&[88], 4).unwrap();
    let s0_after = slot_gpu.logits().unwrap().to_vec();
    assert_ne!(s0_logits, s0_after);

    // Verify O(W) SWA ring wraparound (42 positions > 2x ring_cap=19) + F16/Q8_0/Q4_0 quantized KV!
    let wrap_cfg = Config {
        context_tokens: 64,
        batch_tokens: 16,
        prefill_chunk: 16,
        threads: 2,
    };
    let wrap_prompt: Vec<i32> = (0..38).map(|i| 10 + (i % 60)).collect();
    let mut cpu = ReferenceBackend::open(&path, &wrap_cfg).unwrap();
    cpu.evaluate(&wrap_prompt[..16], 0).unwrap();
    cpu.evaluate(&wrap_prompt[16..32], 16).unwrap();
    cpu.evaluate(&wrap_prompt[32..], 32).unwrap();
    let cpu_wrap_logits = cpu.logits().unwrap().to_vec();

    let f32_kv_bytes = open_backend(
        &path,
        &wrap_cfg,
        CudaOptions {
            matmul: CudaMatmul::F32,
            kv_cache: KvCacheType::F32,
            ..Default::default()
        },
    )
    .unwrap()
    .memory_usage()
    .unwrap()
    .kv_allocated_bytes;

    for (kv_ty, max_ratio, min_cos) in [
        (KvCacheType::F16, 0.51f64, 0.99999f64),
        (KvCacheType::Q8_0, 0.29f64, 0.999f64),
        (KvCacheType::Q4_0, 0.16f64, 0.95f64),
    ] {
        let mut q_be = open_backend(
            &path,
            &wrap_cfg,
            CudaOptions {
                matmul: CudaMatmul::Int8Fast,
                kv_cache: kv_ty,
                ..Default::default()
            },
        )
        .unwrap();
        let q_kv = q_be.memory_usage().unwrap().kv_allocated_bytes;
        assert!(
            (q_kv as f64) / (f32_kv_bytes as f64) <= max_ratio,
            "{kv_ty:?} KV ratio {:.3} > {max_ratio} ({q_kv} vs {f32_kv_bytes})",
            (q_kv as f64) / (f32_kv_bytes as f64)
        );
        q_be.evaluate(&wrap_prompt[..16], 0).unwrap();
        q_be.evaluate(&wrap_prompt[16..32], 16).unwrap();
        q_be.evaluate(&wrap_prompt[32..], 32).unwrap();
        let (_, cos, _, _) = vector_metrics(&cpu_wrap_logits, q_be.logits().unwrap());
        assert!(cos >= min_cos, "{kv_ty:?} wave3 wrap cosine {cos} < {min_cos}");
    }

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn synthetic_ricursive_vres_lambda_swiglu_clamp_and_ripple_65b_audit_schema() {
    // 1. Validate `ricursive` CPU-vs-CUDA parity with active `embedding_scale`, `attn_vres_lambda`,
    //    4:1 SWA (`window = 3`, `NEOX` RoPE) vs global NoPE, `attn_gate`, and active `swiglu_clamp = 0.5`
    //    (low threshold so both `min(gate, limit)` and `clamp(up, -limit, limit)` actively clamp!).
    let (tokens, types, merges, vocab) = gpt2_vocab_with_specials(&[
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
    ]);
    let bos_id = (vocab - 2) as u32;
    let eos_id = (vocab - 1) as u32;

    let width = 256usize;
    let ffn_hidden = 512usize;
    let layers = 5usize; // 4:1 SWA vs global NoPE
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let q_w = heads * head_dim;
    let kv_w = kv_heads * head_dim;

    let kvs = vec![
        ("general.architecture", KvVal::Str("ricursive".into())),
        ("ricursive.context_length", KvVal::U32(128)),
        ("ricursive.vocab_size", KvVal::U32(vocab as u32)),
        ("ricursive.embedding_length", KvVal::U32(width as u32)),
        ("ricursive.embedding_scale", KvVal::F32(71.554_176)),
        ("ricursive.feed_forward_length", KvVal::U32(ffn_hidden as u32)),
        ("ricursive.block_count", KvVal::U32(layers as u32)),
        ("ricursive.attention.head_count", KvVal::U32(heads as u32)),
        ("ricursive.attention.head_count_kv", KvVal::U32(kv_heads as u32)),
        ("ricursive.attention.key_length", KvVal::U32(head_dim as u32)),
        ("ricursive.attention.value_length", KvVal::U32(head_dim as u32)),
        ("ricursive.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("ricursive.attention.sliding_window", KvVal::U32(3)),
        (
            "ricursive.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, true, true, true, false]),
        ),
        (
            "ricursive.attention.rope_pattern",
            KvVal::BoolArr(vec![true, true, true, true, false]),
        ),
        ("ricursive.rope.dimension_count", KvVal::U32(head_dim as u32)),
        ("ricursive.rope.freq_base", KvVal::F32(10_000.0)),
        (
            "ricursive.swiglu_clamp",
            KvVal::F32Arr(vec![0.5, 0.75, 1.0, 0.5, 20.0]),
        ),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("dbrx".into())),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(bos_id)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.eot_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 12,
            bytes: det_q4_k(20, width * vocab, 0.25),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(21, width, 1.0, 0.2),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14,
            bytes: det_q6_k(22, width * vocab, 0.25),
        },
    ];

    for il in 0..layers {
        let s = 900 + (il as u64) * 30;
        let lam: f32 = -1.2 + (il as f32) * 0.65;
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 1, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 2, width * q_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_k.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 3, width * kv_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_v.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 14,
            bytes: det_q6_k(s + 4, width * kv_w, 0.15),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q_norm.weight"),
            dims: vec![head_dim as u64],
            kind: 0,
            bytes: det_pos_f32(s + 5, head_dim, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_k_norm.weight"),
            dims: vec![head_dim as u64],
            kind: 0,
            bytes: det_pos_f32(s + 6, head_dim, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_gate.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 7, width * q_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_vres_lambda.weight"),
            dims: vec![1],
            kind: 0,
            bytes: lam.to_le_bytes().to_vec(),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_output.weight"),
            dims: vec![q_w as u64, width as u64],
            kind: 12,
            bytes: det_q4_k(s + 8, q_w * width, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_attention_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 9, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 10, width, 0.9, 0.2),
        });
        // Larger FFN scale (`1.4`) ensures values exceed `0.5` and `-0.5`, testing asymmetric swiglu_clamp!
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_gate.weight"),
            dims: vec![width as u64, ffn_hidden as u64],
            kind: 12,
            bytes: det_q4_k(s + 11, width * ffn_hidden, 1.4),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_up.weight"),
            dims: vec![width as u64, ffn_hidden as u64],
            kind: 12,
            bytes: det_q4_k(s + 12, width * ffn_hidden, 1.4),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_down.weight"),
            dims: vec![ffn_hidden as u64, width as u64],
            kind: 14,
            bytes: det_q6_k(s + 13, ffn_hidden * width, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_ffw_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 14, width, 0.9, 0.2),
        });
    }

    let path = write_temp_gguf("ricursive", &encode_gguf(&kvs, &tensors));
    let prompt = [7, 15, 29, 41, 63, 82];
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32, false);
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32Tiled, false);
    let _ = fs::remove_dir_all(path.parent().unwrap());

    // 2. Verify exact real `ripple-preview:65b` header metadata & tensor schema from `ollama-recent-gguf-audit.json`!
    let audit_path = Path::new(
        "/media/loterio/workspace/workspace/gaia/local_inference_rust/palito/results/palito-scientist/ollama-recent-gguf-audit.json",
    );
    if audit_path.exists() {
        let raw = fs::read_to_string(audit_path).expect("read audit json");
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse audit json");
        let ripple = parsed["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["model"] == "ripple-preview" && m["tag"] == "65b")
            .expect("find ripple-preview:65b in audit json");
        let md = &ripple["metadata"];
        assert_eq!(md["general.architecture"], "ricursive");
        assert_eq!(md["ricursive.block_count"], 80);
        assert_eq!(md["ricursive.embedding_length"], 5120);
        assert_eq!(md["ricursive.feed_forward_length"], 40960);
        assert_eq!(md["ricursive.attention.head_count"], 80);
        assert_eq!(md["ricursive.attention.head_count_kv"], 8);
        assert_eq!(md["ricursive.attention.key_length"], 128);
        assert_eq!(md["ricursive.attention.sliding_window"], 1024);
        assert_eq!(md["tokenizer.ggml.pre"], "dbrx");
        assert_eq!(ripple["tensor_count"], 1203); // 3 top-level + 80 * 15 = 1203!
        let swa_pat: Vec<bool> = md["ricursive.attention.sliding_window_pattern"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        let rope_pat: Vec<bool> = md["ricursive.attention.rope_pattern"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();
        assert_eq!(swa_pat.len(), 80);
        assert_eq!(swa_pat, rope_pat);
        assert_eq!(swa_pat[0..5], [true, true, true, true, false]);
    }
}

#[test]
fn synthetic_flint_dense_lead_biased_sigmoid_moe_attn_sinks_and_splitk_parity() {
    // Mirrors `flint-1.1` (`general.architecture = "flint"`):
    // - `leading_dense_block_count = 2` + 2 MoE layers (`16` experts `top-4`, `expert_gating_func = 2`
    //   sigmoid + `exp_probs_b.bias` selection bias + normalized unbiased sigmoid weights + 2 shared experts)
    // - SWA (`window = 5`) + `rope_pattern` (`[false, false, true, false]`)
    // - Learned per-head `attn_sinks.weight` (`[heads]`) tested on an 18-token prefill + 4-step decode
    //   (`pos = 18..21 > 16`) so BOTH batched prefill AND Split-K decode (`num_splits = 2`) are verified!
    // - `"flint"` 3-stage cascading pre-tokenizer (digits `\p{N}{1,3}`, CJK `[一-龥...]+`, `<|user|>`/`<|observation|>` EOG)
    //   and Flint Jinja chat template (`tojson(ensure_ascii=False)`).
    let cjk_ni = bpe_encode_str("你");
    let cjk_hao = bpe_encode_str("好");
    let (mut tokens, mut types, mut merges, _) = gpt2_vocab_with_specials(&[
        ("<|begin_of_text|>", 3),
        ("<|end_of_text|>", 3),
        ("<|system|>", 3),
        ("<|developer|>", 3),
        ("<|user|>", 3),
        ("<|assistant|>", 3),
        ("<|observation|>", 3),
    ]);
    // Add a CJK merge to verify `"flint"` stage-2 CJK isolation
    if tokens.iter().any(|t| t == &cjk_ni) && tokens.iter().any(|t| t == &cjk_hao) {
        merges.push(format!("{cjk_ni} {cjk_hao}"));
        tokens.push(format!("{cjk_ni}{cjk_hao}"));
        types.push(1);
    }
    while !tokens.len().is_multiple_of(32) {
        let idx = tokens.len();
        tokens.push(format!("<|reserved_{idx}|>"));
        types.push(3);
    }
    let vocab = tokens.len();
    let bos_id = tokens.iter().position(|t| t == "<|begin_of_text|>").unwrap() as u32;
    let eos_id = tokens.iter().position(|t| t == "<|end_of_text|>").unwrap() as u32;
    let user_id = tokens.iter().position(|t| t == "<|user|>").unwrap() as i32;
    let obs_id = tokens.iter().position(|t| t == "<|observation|>").unwrap() as i32;

    let flint_jinja = r#"{%- for m in messages -%}
{%- if m.role == 'system' -%}<|system|>{{ m.content }}
{%- elif m.role == 'user' -%}<|user|>{{ m.content }}
{%- elif m.role == 'assistant' -%}<|assistant|>
{{ m.content }}
{%- endif -%}
{%- endfor -%}
{%- if tools -%}{% for t in tools %}{{ t | tojson(ensure_ascii=False) }}{% endfor %}{%- endif -%}
{%- if add_generation_prompt -%}<|assistant|>
{%- endif -%}"#;

    let width = 256usize;
    let ffn_hidden = 512usize;
    let layers = 4usize;
    let leading_dense = 2usize;
    let heads = 8usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let q_w = heads * head_dim; // 512
    let kv_w = kv_heads * head_dim; // 128
    let n_expert = 8usize;
    let n_expert_used = 3usize;
    let n_ff_exp = 256usize;
    let n_ff_shexp = 512usize;

    // Note: swa_window = 20 so at pos = 18..21 on SWA layer 2, `active_kv = 19..20 > 16` -> `num_splits = 2`!
    let kvs = vec![
        ("general.architecture", KvVal::Str("flint".into())),
        ("flint.context_length", KvVal::U32(128)),
        ("flint.embedding_length", KvVal::U32(width as u32)),
        ("flint.feed_forward_length", KvVal::U32(ffn_hidden as u32)),
        ("flint.block_count", KvVal::U32(layers as u32)),
        ("flint.leading_dense_block_count", KvVal::U32(leading_dense as u32)),
        ("flint.attention.head_count", KvVal::U32(heads as u32)),
        ("flint.attention.head_count_kv", KvVal::U32(kv_heads as u32)),
        ("flint.attention.key_length", KvVal::U32(head_dim as u32)),
        ("flint.attention.value_length", KvVal::U32(head_dim as u32)),
        ("flint.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("flint.attention.sliding_window", KvVal::U32(20)),
        (
            "flint.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![false, true, true, false]), // layer 1 SWA w/ NoPE, layer 2 SWA w/ RoPE!
        ),
        (
            "flint.attention.rope_pattern",
            KvVal::BoolArr(vec![false, false, true, true]),
        ),
        ("flint.rope.freq_base", KvVal::F32(10_000.0)),
        ("flint.expert_count", KvVal::U32(n_expert as u32)),
        ("flint.expert_used_count", KvVal::U32(n_expert_used as u32)),
        ("flint.expert_feed_forward_length", KvVal::U32(n_ff_exp as u32)),
        ("flint.expert_shared_count", KvVal::U32(2)),
        (
            "flint.expert_shared_feed_forward_length",
            KvVal::U32(n_ff_shexp as u32),
        ),
        ("flint.expert_gating_func", KvVal::U32(2)), // SIGMOID
        ("flint.expert_weights_norm", KvVal::Bool(true)),
        ("flint.expert_weights_scale", KvVal::F32(1.25)),
        ("tokenizer.chat_template", KvVal::Str(flint_jinja.into())),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("flint".into())),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(bos_id)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 12,
            bytes: det_q4_k(30, width * vocab, 0.25),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(31, width, 1.0, 0.2),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14,
            bytes: det_q6_k(32, width * vocab, 0.25),
        },
    ];

    for il in 0..layers {
        let s = 1400 + (il as u64) * 40;
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 1, width, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 2, width * q_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_k.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 12,
            bytes: det_q4_k(s + 3, width * kv_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_v.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 14,
            bytes: det_q6_k(s + 4, width * kv_w, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q_norm.weight"),
            dims: vec![head_dim as u64],
            kind: 0,
            bytes: det_pos_f32(s + 5, head_dim, 0.9, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_k_norm.weight"),
            dims: vec![head_dim as u64],
            kind: 0,
            bytes: det_pos_f32(s + 6, head_dim, 0.9, 0.2),
        });
        // Strong positive & negative `attn_sinks` so sink mass is non-trivial in softmax denominator!
        let mut sink_bytes = Vec::with_capacity(heads * 4);
        for h in 0..heads {
            let sv = -1.5f32 + (h as f32) * 0.75f32;
            sink_bytes.extend_from_slice(&sv.to_le_bytes());
        }
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_sinks.weight"),
            dims: vec![heads as u64],
            kind: 0,
            bytes: sink_bytes,
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_output.weight"),
            dims: vec![q_w as u64, width as u64],
            kind: 12,
            bytes: det_q4_k(s + 8, q_w * width, 0.25),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 9, width, 0.9, 0.2),
        });

        if il < leading_dense {
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_gate.weight"),
                dims: vec![width as u64, ffn_hidden as u64],
                kind: 12,
                bytes: det_q4_k(s + 10, width * ffn_hidden, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_up.weight"),
                dims: vec![width as u64, ffn_hidden as u64],
                kind: 12,
                bytes: det_q4_k(s + 11, width * ffn_hidden, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_down.weight"),
                dims: vec![ffn_hidden as u64, width as u64],
                kind: 14,
                bytes: det_q6_k(s + 12, ffn_hidden * width, 0.2),
            });
        } else {
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_gate_inp.weight"),
                dims: vec![width as u64, n_expert as u64],
                kind: 0,
                bytes: det_f32(s + 13, width * n_expert, 0.5),
            });
            // Layer 2 carries `exp_probs_b.bias` with large selection offsets (+0.8 / -0.8) to flip top-k
            // selection while keeping unbiased sigmoid weights; Layer 3 tests `exp_probs_b.bias` omitted!
            if il == 2 {
                let mut bias_bytes = Vec::with_capacity(n_expert * 4);
                for e in 0..n_expert {
                    let bv = if e >= n_expert - n_expert_used { 0.85f32 } else { -0.85f32 };
                    bias_bytes.extend_from_slice(&bv.to_le_bytes());
                }
                tensors.push(TensorDef {
                    name: format!("blk.{il}.exp_probs_b.bias"),
                    dims: vec![n_expert as u64],
                    kind: 0,
                    bytes: bias_bytes,
                });
            }
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_gate_exps.weight"),
                dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
                kind: 12,
                bytes: det_q4_k(s + 14, width * n_ff_exp * n_expert, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_up_exps.weight"),
                dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
                kind: 12,
                bytes: det_q4_k(s + 15, width * n_ff_exp * n_expert, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_down_exps.weight"),
                dims: vec![n_ff_exp as u64, width as u64, n_expert as u64],
                kind: 14,
                bytes: det_q6_k(s + 16, n_ff_exp * width * n_expert, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_gate_shexp.weight"),
                dims: vec![width as u64, n_ff_shexp as u64],
                kind: 12,
                bytes: det_q4_k(s + 17, width * n_ff_shexp, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_up_shexp.weight"),
                dims: vec![width as u64, n_ff_shexp as u64],
                kind: 12,
                bytes: det_q4_k(s + 18, width * n_ff_shexp, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_down_shexp.weight"),
                dims: vec![n_ff_shexp as u64, width as u64],
                kind: 14,
                bytes: det_q6_k(s + 19, n_ff_shexp * width, 0.2),
            });
        }
    }

    let path = write_temp_gguf("flint", &encode_gguf(&kvs, &tensors));

    // Verify Flint Jinja template (`tojson(ensure_ascii=False)`), pre-tokenizer, and `<|user|>`/`<|observation|>` EOG!
    let tmpl = ChatTemplate::from_model(&path, None, false).expect("flint jinja template");
    let tool_spec = serde_json::json!({
        "name": "search",
        "description": "查询天气"
    });
    let rendered_tools = tmpl
        .render_tools(&[Message::user("你好 123456")], Some(&[tool_spec]), true)
        .expect("render flint tools with ensure_ascii=False");
    assert!(
        rendered_tools.contains("查询天气") && rendered_tools.contains("<|assistant|>"),
        "unexpected rendered flint tools prompt: {rendered_tools}"
    );
    let tok = Tokenizer::open(&path).expect("flint tokenizer");
    let roundtrip = tok
        .detokenize(&tok.tokenize("Hello 123456 你好!").unwrap())
        .unwrap();
    assert_eq!(roundtrip, "Hello 123456 你好!");

    let config = Config {
        context_tokens: 64,
        batch_tokens: 32,
        prefill_chunk: 32,
        threads: 2,
    };
    let cpu_check = ReferenceBackend::open(&path, &config).unwrap();
    assert!(cpu_check.is_eog(eos_id as i32));
    assert!(cpu_check.is_eog(user_id), "Flint <|user|> must be EOG");
    assert!(cpu_check.is_eog(obs_id), "Flint <|observation|> must be EOG");
    drop(cpu_check);

    // 18-token prompt + 4 decode steps -> `pos = 18..21`, testing BOTH prefill `w3_attend_batch`
    // AND Split-K decode `w3_attend_split_decode` + `w3_attend_combine_decode` (`num_splits = 2`) with `attn_sinks`!
    let prompt: Vec<i32> = (0..18).map(|i| (10 + i * 7) % 240).collect();
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32, false);
    assert_cpu_cuda_parity(&path, &prompt, 4, CudaMatmul::F32Tiled, false);

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

fn proc_vm_rss_bytes() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

#[test]
#[ignore = "measures real downloaded Ollama Wave-3 GGUF (env PALITO_REAL_WAVE3_PATH, PALITO_REAL_WAVE3_CTX)"]
fn measure_single_real_wave3_model() {
    use std::time::Instant;

    let model_path = PathBuf::from(
        std::env::var("PALITO_REAL_WAVE3_PATH").expect("set PALITO_REAL_WAVE3_PATH"),
    );
    let model_tag =
        std::env::var("PALITO_REAL_WAVE3_TAG").unwrap_or_else(|_| "unknown".to_string());
    let ctx: u32 = std::env::var("PALITO_REAL_WAVE3_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let threads: u32 = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(16)
        .min(32);

    let cfg_cuda = Config {
        context_tokens: ctx,
        batch_tokens: 256.min(ctx),
        prefill_chunk: 256.min(ctx),
        threads,
    };

    let use_graph = model_tag.contains("qwen3.6") || model_tag.contains("ornith");
    let cuda_opts = CudaOptions {
        device: 0,
        memory_limit_bytes: u64::MAX,
        kernel_cache_dir: None,
        matmul: CudaMatmul::F32Tiled,
        kv_cache: KvCacheType::F32,
        sparse_kv_tokens: None,
        decode_graph: use_graph,
        fit_context: false,
        prefix_cache: false,
        slots: 1,
        ..CudaOptions::default()
    };

    // Phase 1: Open ONLY CUDA (`Gguf::open_deferred`) to measure true streaming Host RSS (<600 MiB!),
    // VRAM usage, TTFT, Pure Decode tok/s, and CUDA logits on the 5-token parity prompt!
    let open_t0 = Instant::now();
    let mut cuda = open_backend(&model_path, &cfg_cuda, cuda_opts).expect("open real Wave-3 CUDA");
    let open_ms = open_t0.elapsed().as_secs_f64() * 1000.0;
    let host_rss_cuda_only = proc_vm_rss_bytes();
    let info = cuda.info().clone();
    let mem = cuda.memory_usage().expect("CUDA memory usage");
    let vram_bytes = mem.weights_allocated_bytes
        + mem.kv_allocated_bytes
        + mem.workspace_allocated_bytes
        + mem.logits_allocated_bytes
        + mem.token_state_allocated_bytes;

    let all_toks = cuda
        .tokenize("The capital of France is Paris")
        .expect("tokenize parity prompt");
    let short_prompt: Vec<i32> = all_toks.into_iter().take(5).collect();
    assert_eq!(short_prompt.len(), 5, "expected 5-token short parity prompt");

    cuda.evaluate(&short_prompt, 0).expect("CUDA 5-tok prefill");
    let cuda_prefill_logits = cuda.logits().unwrap().to_vec();
    let cuda_tok0 = cuda.sample_greedy().unwrap();
    cuda.evaluate(&[cuda_tok0], short_prompt.len() as u32)
        .expect("CUDA 1-step decode");
    let cuda_decode_logits = cuda.logits().unwrap().to_vec();
    let cuda_tok1 = cuda.sample_greedy().unwrap();

    // Pure decode benchmark on CUDA (`FixedLength` 65 = prefill + 64 pure decode steps)
    let tok_adds_bos = info.architecture == "muse-glimmer";
    let tmpl = ChatTemplate::from_model(&model_path, None, tok_adds_bos).expect("chat template");
    let bench_prompt_str = tmpl
        .render_thinking(
            &[Message::user(
                "What is the capital of France? Answer in one sentence.",
            )],
            true,
            false,
        )
        .expect("render chat prompt");
    let bench_prompt = cuda.tokenize(&bench_prompt_str).expect("tokenize chat prompt");

    cuda.reset().unwrap();
    let mut exec = palito::Executor::new(cuda, cfg_cuda.clone()).unwrap();
    let _warmup = exec
        .generate(&bench_prompt, 8, GenerationMode::FixedLength)
        .expect("CUDA warmup");
    let host_rss_after_bench_warmup = proc_vm_rss_bytes();
    let sample = exec
        .generate(&bench_prompt, 65, GenerationMode::FixedLength)
        .expect("CUDA 64-step decode benchmark");
    let ttft_ms = sample.ttft_ns as f64 / 1e6;
    let pure_decode_tok_s = (sample.decode_steps as f64) / (sample.decode_ns as f64 / 1e9);

    // Coherent UntilEog generation via Executor (`max_tokens = 192` so reasoning models finish cleanly)
    let eog_sample = exec
        .generate(&bench_prompt, 192, GenerationMode::UntilEog)
        .expect("CUDA UntilEog generation");
    let mut clean_gen = eog_sample.generated_tokens.clone();
    if let Some(&last) = clean_gen.last()
        && exec.is_eog(last)
    {
        clean_gen.pop();
    }
    let cuda_completion = exec.detokenize(&clean_gen).expect("detokenize completion");
    drop(exec);

    // Phase 2: Open CPU ReferenceBackend and verify 5-token prefill + 1-step decode parity!
    let cfg_cpu = Config {
        context_tokens: 64,
        batch_tokens: 16,
        prefill_chunk: 16,
        threads,
    };
    let mut cpu = ReferenceBackend::open(&model_path, &cfg_cpu).expect("open real Wave-3 CPU");
    cpu.evaluate(&short_prompt, 0).expect("CPU 5-tok prefill");
    let (pre_abs, pre_cos, cpu_top0, gpu_top0) =
        vector_metrics(cpu.logits().unwrap(), &cuda_prefill_logits);
    let cpu_tok0 = cpu.sample_greedy().unwrap();
    cpu.evaluate(&[cpu_tok0], short_prompt.len() as u32)
        .expect("CPU 1-step decode");
    let (dec_abs, dec_cos, cpu_top1, gpu_top1) =
        vector_metrics(cpu.logits().unwrap(), &cuda_decode_logits);
    let cpu_tok1 = cpu.sample_greedy().unwrap();

    let worst_abs = pre_abs.max(dec_abs);
    let min_cos = pre_cos.min(dec_cos);
    let greedy_match = (cpu_tok0 == cuda_tok0) && (cpu_tok1 == cuda_tok1) && (cpu_top0 == gpu_top0) && (cpu_top1 == gpu_top1);

    let report = serde_json::json!({
        "model": model_tag,
        "file": model_path.file_name().unwrap().to_string_lossy(),
        "weight_bytes": info.weight_bytes,
        "parameters": info.parameters,
        "architecture": info.architecture,
        "tensor_types": info.tensor_types,
        "context_tokens": ctx,
        "cuda_open_ms": (open_ms * 10.0).round() / 10.0,
        "parity_prompt_tokens": short_prompt.len(),
        "parity_steps_checked": 2,
        "prefill_max_abs_err": pre_abs,
        "prefill_cosine": pre_cos,
        "decode_max_abs_err": dec_abs,
        "decode_cosine": dec_cos,
        "worst_max_abs_err": worst_abs,
        "min_cosine": min_cos,
        "greedy_tokens_match": greedy_match,
        "bench_prompt_tokens": bench_prompt.len(),
        "cuda_ttft_ms": (ttft_ms * 100.0).round() / 100.0,
        "cuda_pure_decode_tok_s": (pure_decode_tok_s * 100.0).round() / 100.0,
        "cuda_vram_allocated_bytes": vram_bytes,
        "cuda_vram_allocated_mib": ((vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        "cuda_weights_vram_bytes": mem.weights_allocated_bytes,
        "cuda_kv_allocated_bytes": mem.kv_allocated_bytes,
        "host_rss_cuda_open_bytes": host_rss_cuda_only,
        "host_rss_cuda_open_mib": ((host_rss_cuda_only as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        "host_rss_bytes": host_rss_after_bench_warmup,
        "host_rss_mib": ((host_rss_after_bench_warmup as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        "cuda_completion": cuda_completion,
    });
    println!("REAL_WAVE3_REPORT={}", serde_json::to_string_pretty(&report).unwrap());

    assert!(
        worst_abs <= 0.01 && min_cos >= 0.99999 && greedy_match,
        "Real Wave-3 CPU-vs-CUDA parity gate failed: {report}"
    );
    assert!(
        host_rss_after_bench_warmup < 600 * 1024 * 1024,
        "Streaming CUDA Host RSS exceeded 600 MiB: {} MiB",
        host_rss_after_bench_warmup as f64 / (1024.0 * 1024.0)
    );
}

