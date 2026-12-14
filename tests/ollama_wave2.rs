#![cfg(feature = "cuda")]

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
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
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

fn bf16_bytes(val: f32) -> [u8; 2] {
    ((val.to_bits() >> 16) as u16).to_le_bytes()
}

enum KvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    U32Arr(Vec<u32>),
    I32Arr(Vec<i32>),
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

fn det_bf16(seed: u64, count: usize, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0xbf16_bf16_1234_5678;
    let mut bytes = Vec::with_capacity(count * 2);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let unit = (((s >> 40) as i32) - (1 << 23)) as f32 / ((1 << 23) as f32);
        bytes.extend_from_slice(&bf16_bytes(unit * scale));
    }
    bytes
}

fn det_q8_0(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(32));
    let mut s = seed ^ 0xa076_1d64_78bd_642f;
    let blocks = elements / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    let d_bits = half_bits(scale / 64.0).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d_bits);
        for _ in 0..32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let q = (((s >> 56) as i32) % 63 - 31) as i8;
            out.push(q as u8);
        }
    }
    out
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

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    vector_metrics(a, b).1
}

fn gemma4_vocab_kvs(extra_normal: usize) -> (Vec<String>, Vec<i32>, Vec<String>, usize) {
    let mut tokens: Vec<String> = (0..256).map(|b| format!("<0x{b:02X}>")).collect();
    let mut types = vec![6i32; 256];
    for (tok, kind) in [
        ("<pad>", 3),
        ("<eos>", 3),
        ("<bos>", 3),
        ("<unk>", 3),
        ("<|turn>", 3),
        ("<turn|>", 3),
        ("<|tool_response>", 4),
        ("\u{2581}", 1),
        ("a", 1),
        ("b", 1),
        ("ab", 1),
        ("\u{2581}ab", 1),
        ("\n", 1),
    ] {
        tokens.push(tok.into());
        types.push(kind);
    }
    for i in 0..extra_normal {
        tokens.push(format!("tok_{i}"));
        types.push(1);
    }
    let merges = vec!["a b".to_string(), "\u{2581} ab".to_string()];
    let vocab = tokens.len();
    (tokens, types, merges, vocab)
}

fn write_temp_gguf(tag: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("palito-exp017-{tag}-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
    fs::write(&path, bytes).unwrap();
    path
}

fn default_cuda_opts(matmul: CudaMatmul) -> CudaOptions {
    CudaOptions {
        device: 0,
        memory_limit_bytes: u64::MAX,
        kernel_cache_dir: None,
        matmul,
        kv_cache: KvCacheType::F32,
        sparse_kv_tokens: None,
        decode_graph: false,
        fit_context: true,
        prefix_cache: false,
        slots: 1,
        ..CudaOptions::default()
    }
}

#[test]
fn synthetic_gemma4_ple_kvshare_and_dual_swa_global_cpu_vs_cuda_parity() {
    // 4-layer Gemma 4 with:
    // - Layers 0, 1: own KV cache (layer 0 = SWA head_dim=32, layer 1 = global head_dim=64 with K=V omitted wv + proportional rope_freqs)
    // - Layers 2, 3: shared_kv_layers = 2 (layer 2 SWA reuses layer 0 KV; layer 3 global reuses layer 1 KV; wk/wv/k_norm omitted!)
    // - Per-layer variable FFN hidden [128, 128, 256, 256], PLE (d_ple = 32, BF16 model_proj), layer_output_scale, and final_logit_softcapping = 30.0
    let (tokens, types, merges, vocab) = gemma4_vocab_kvs(51);
    let width = 64usize;
    let layers = 4usize;
    let d_ple = 32usize;
    let ple_total = layers * d_ple;

    let mut rope_freqs = Vec::with_capacity(32 * 4);
    for i in 0..32 {
        let f: f32 = if i < 8 { 1.0 } else { 1.0e30 };
        rope_freqs.extend_from_slice(&f.to_le_bytes());
    }

    let kvs = vec![
        ("general.architecture", KvVal::Str("gemma4".into())),
        ("gemma4.context_length", KvVal::U32(128)),
        ("gemma4.embedding_length", KvVal::U32(width as u32)),
        ("gemma4.embedding_length_per_layer_input", KvVal::U32(d_ple as u32)),
        ("gemma4.block_count", KvVal::U32(layers as u32)),
        ("gemma4.feed_forward_length", KvVal::U32Arr(vec![128, 128, 256, 256])),
        ("gemma4.attention.head_count", KvVal::U32(4)),
        ("gemma4.attention.head_count_kv", KvVal::U32Arr(vec![2, 1, 2, 1])),
        ("gemma4.attention.key_length", KvVal::U32(64)),
        ("gemma4.attention.value_length", KvVal::U32(64)),
        ("gemma4.attention.key_length_swa", KvVal::U32(32)),
        ("gemma4.attention.value_length_swa", KvVal::U32(32)),
        ("gemma4.attention.sliding_window", KvVal::U32(4)),
        (
            "gemma4.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, false, true, false]),
        ),
        ("gemma4.attention.shared_kv_layers", KvVal::U32(2)),
        ("gemma4.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("gemma4.rope.dimension_count", KvVal::U32(64)),
        ("gemma4.rope.dimension_count_swa", KvVal::U32(32)),
        ("gemma4.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa", KvVal::F32(10_000.0)),
        ("gemma4.final_logit_softcapping", KvVal::F32(30.0)),
        ("tokenizer.ggml.model", KvVal::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(258)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(257)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 8,
            bytes: det_q8_0(1, width * vocab, 0.2),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(2, width, 0.8, 0.4),
        },
        TensorDef {
            name: "rope_freqs.weight".into(),
            dims: vec![32],
            kind: 0,
            bytes: rope_freqs,
        },
        TensorDef {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![ple_total as u64, vocab as u64],
            kind: 8,
            bytes: det_q8_0(3, ple_total * vocab, 0.15),
        },
        TensorDef {
            name: "per_layer_model_proj.weight".into(),
            dims: vec![width as u64, ple_total as u64],
            kind: 30, // BF16 just like real gemma4:e2b / e4b!
            bytes: det_bf16(4, width * ple_total, 0.15),
        },
        TensorDef {
            name: "per_layer_proj_norm.weight".into(),
            dims: vec![d_ple as u64],
            kind: 0,
            bytes: det_pos_f32(5, d_ple, 0.9, 0.2),
        },
    ];

    let is_swa = [true, false, true, false];
    let kv_heads = [2usize, 1, 2, 1];
    let ffn_lens = [128usize, 128, 256, 256];
    for il in 0..layers {
        let hd = if is_swa[il] { 32 } else { 64 };
        let qw = 4 * hd;
        let kvw = kv_heads[il] * hd;
        let n_ff = ffn_lens[il];
        let s = (il as u64 + 1) * 100;

        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 1, width, 0.8, 0.3),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q.weight"),
            dims: vec![width as u64, qw as u64],
            kind: 8,
            bytes: det_q8_0(s + 2, width * qw, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_q_norm.weight"),
            dims: vec![hd as u64],
            kind: 0,
            bytes: det_pos_f32(s + 3, hd, 0.9, 0.2),
        });
        if il < 2 {
            tensors.push(TensorDef {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![width as u64, kvw as u64],
                kind: 8,
                bytes: det_q8_0(s + 4, width * kvw, 0.2),
            });
            // Layer 0 (SWA) has explicit wv; Layer 1 (global) omits wv to test K=V!
            if il == 0 {
                tensors.push(TensorDef {
                    name: format!("blk.{il}.attn_v.weight"),
                    dims: vec![width as u64, kvw as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 5, width * kvw, 0.2),
                });
            }
            tensors.push(TensorDef {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 6, hd, 0.9, 0.2),
            });
        }
        tensors.push(TensorDef {
            name: format!("blk.{il}.attn_output.weight"),
            dims: vec![qw as u64, width as u64],
            kind: 8,
            bytes: det_q8_0(s + 7, qw * width, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_attention_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 8, width, 0.8, 0.3),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 9, width, 0.8, 0.3),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_gate.weight"),
            dims: vec![width as u64, n_ff as u64],
            kind: 8,
            bytes: det_q8_0(s + 10, width * n_ff, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_up.weight"),
            dims: vec![width as u64, n_ff as u64],
            kind: 8,
            bytes: det_q8_0(s + 11, width * n_ff, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.ffn_down.weight"),
            dims: vec![n_ff as u64, width as u64],
            kind: 8,
            bytes: det_q8_0(s + 12, n_ff * width, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_ffw_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 13, width, 0.8, 0.3),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.inp_gate.weight"),
            dims: vec![width as u64, d_ple as u64],
            kind: 8,
            bytes: det_q8_0(s + 14, width * d_ple, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.proj.weight"),
            dims: vec![d_ple as u64, width as u64],
            kind: 8,
            bytes: det_q8_0(s + 15, d_ple * width, 0.2),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.post_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 16, width, 0.8, 0.3),
        });
        let scalar = 0.25f32 + 0.15f32 * (il as f32);
        tensors.push(TensorDef {
            name: format!("blk.{il}.layer_output_scale.weight"),
            dims: vec![1],
            kind: 0,
            bytes: scalar.to_le_bytes().to_vec(),
        });
    }

    let gguf_bytes = encode_gguf(&kvs, &tensors);
    let path = write_temp_gguf("gemma4-ple-kvshare", &gguf_bytes);
    let cfg = Config {
        context_tokens: 64,
        batch_tokens: 32,
        prefill_chunk: 16,
        threads: 2,
    };

    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut cuda = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

    // Verify shared_kv_layers allocates KV cache ONLY for layers 0 and 1 (not layers 2 and 3),
    // AND SWA donor layer 0 uses circular ring_cap = min(64, 4 + 16) = 20 while global layer 1 uses 64!
    let mem = cuda.memory_usage().unwrap();
    let expected_kv_bytes = ((20 * 2 * 32 + 64 * 1 * 64) * 2 * 4) as u64;
    assert_eq!(
        mem.kv_allocated_bytes, expected_kv_bytes,
        "shared_kv_layers + SWA ring_cap must allocate exact bounded KV VRAM"
    );

    // Prompt longer than sliding_window=4 so SWA masking is actively exercised!
    let prompt = [258i32, 263, 264, 265, 266, 267, 268, 269, 270];
    cpu.evaluate(&prompt, 0).unwrap();
    cuda.evaluate(&prompt, 0).unwrap();
    let (max_abs, cos, cpu_top, cuda_top) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
    assert!(max_abs <= 1e-4, "prefill max_abs={max_abs}");
    assert!(cos >= 0.999999, "prefill cos={cos}");
    assert_eq!(cpu_top, cuda_top);

    // Multi-step decode + evaluate_for_sampling fast path parity
    let mut next = cpu_top as i32;
    for step in 0..4 {
        let pos = (prompt.len() + step) as u32;
        cpu.evaluate(&[next], pos).unwrap();
        cuda.evaluate(&[next], pos).unwrap();
        let (da, dc, c_arg, g_arg) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert!(da <= 1e-4, "decode step {step} max_abs={da}");
        assert!(dc >= 0.999999, "decode step {step} cos={dc}");
        assert_eq!(c_arg, g_arg);
        next = c_arg as i32;
    }

    cuda.reset().unwrap();
    cuda.evaluate_for_sampling(&prompt, 0).unwrap();
    assert_eq!(cuda.sample_greedy().unwrap(), cpu_top as i32);

    // Multi-wraparound SWA ring test (38 prefill tokens across chunks 16+16+6 + 10 CudaGraph steps = 48 positions > 2x ring_cap=20)
    // plus F16, Q8_0, and Q4_0 quantized KV cache verification!
    cpu.reset().unwrap();
    cuda.reset().unwrap();
    let wrap_prompt: Vec<i32> = (0..38).map(|i| if i == 0 { 258 } else { 263 + (i % 40) }).collect();
    cpu.evaluate(&wrap_prompt[..20], 0).unwrap();
    cpu.evaluate(&wrap_prompt[20..], 20).unwrap();
    cuda.evaluate(&wrap_prompt[..20], 0).unwrap();
    cuda.evaluate(&wrap_prompt[20..], 20).unwrap();
    let (wa, wc, w_cpu, w_cuda) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
    assert!(wa <= 1e-4, "wrap prefill max_abs={wa}");
    assert!(wc >= 0.999999, "wrap prefill cos={wc}");
    assert_eq!(w_cpu, w_cuda);

    let mut graph_wrap = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();
    graph_wrap.evaluate_for_sampling(&wrap_prompt[..20], 0).unwrap();
    graph_wrap.evaluate_for_sampling(&wrap_prompt[20..], 20).unwrap();
    assert_eq!(graph_wrap.sample_greedy().unwrap(), w_cpu as i32);
    let mut tok_w = w_cpu as i32;
    for step in 0..10usize {
        let pos = (wrap_prompt.len() + step) as u32;
        cpu.evaluate(&[tok_w], pos).unwrap();
        cuda.evaluate(&[tok_w], pos).unwrap();
        graph_wrap.evaluate_for_sampling(&[tok_w], pos).unwrap();
        let (da, dc, ca, ga) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert!(da <= 1e-4, "wrap decode {step} max_abs={da}");
        assert!(dc >= 0.999999, "wrap decode {step} cos={dc}");
        assert_eq!(ca, ga);
        assert_eq!(graph_wrap.sample_greedy().unwrap(), ca as i32);
        tok_w = ca as i32;
    }

    let total_kv_elems = (20 * 2 * 32 + 64 * 1 * 64) * 2;
    for (kv_ty, expected_bytes, max_tol, min_cos) in [
        // int8-fast quantizes prefill activations to q8 (one s8 plane per 32 values, the
        // llama.cpp MMQ precision) for 256-multiple widths (ffn_down of layers 2-3 here).
        // On this random 64-wide model that costs cos ~0.9998 (real gemma4:e2b: 0.999997),
        // so the F16 bound covers the INT8 projection error as well as the FP16 KV.
        (KvCacheType::F16, (total_kv_elems * 2) as u64, 1e-1f32, 0.9995f64),
        (KvCacheType::Q8_0, ((total_kv_elems / 32) * 36) as u64, 1.2e-1f32, 0.998f64),
        (KvCacheType::Q4_0, ((total_kv_elems / 32) * 20) as u64, 7.5e-1f32, 0.900f64),
    ] {
        let mut opts = default_cuda_opts(CudaMatmul::Int8Fast);
        opts.kv_cache = kv_ty;
        let mut q_cuda = open_backend(&path, &cfg, opts).unwrap();
        assert_eq!(q_cuda.memory_usage().unwrap().kv_allocated_bytes, expected_bytes);
        cpu.reset().unwrap();
        cpu.evaluate(&wrap_prompt[..20], 0).unwrap();
        cpu.evaluate(&wrap_prompt[20..], 20).unwrap();
        q_cuda.evaluate(&wrap_prompt[..20], 0).unwrap();
        q_cuda.evaluate(&wrap_prompt[20..], 20).unwrap();
        let (qa, qc, _, _) = vector_metrics(cpu.logits().unwrap(), q_cuda.logits().unwrap());
        assert!(qa <= max_tol, "{kv_ty:?} gemma4 max_abs={qa} > {max_tol}");
        assert!(qc >= min_cos, "{kv_ty:?} gemma4 cos={qc} < {min_cos}");
    }

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn synthetic_gemma4_gqa8_d256_d512_tensor_core_prefill_parity() {
    // Gemma 4 e2b attention shapes: 8 query heads per KV head, SWA head_dim 256 and
    // global head_dim 512, so int8-fast + F16 KV prefill runs the tensor-core
    // gqa_attend_prefill_mma_d256_g8 / _d512_g8 kernels (causal + sliding window + ring slots),
    // and the 2048/4096-wide attention outputs run the INT8 MMQ projections.
    // Layers 2-3 reuse layers 0-1 KV (shared_kv_layers = 2).
    let (tokens, types, merges, vocab) = gemma4_vocab_kvs(51);
    let width = 256usize;
    let layers = 4usize;
    let heads = 8usize;
    let window = 8usize;
    let kvs = vec![
        ("general.architecture", KvVal::Str("gemma4".into())),
        ("gemma4.context_length", KvVal::U32(128)),
        ("gemma4.embedding_length", KvVal::U32(width as u32)),
        ("gemma4.embedding_length_per_layer_input", KvVal::U32(0)),
        ("gemma4.block_count", KvVal::U32(layers as u32)),
        ("gemma4.feed_forward_length", KvVal::U32(128)),
        ("gemma4.attention.head_count", KvVal::U32(heads as u32)),
        ("gemma4.attention.head_count_kv", KvVal::U32(1)),
        ("gemma4.attention.key_length", KvVal::U32(512)),
        ("gemma4.attention.value_length", KvVal::U32(512)),
        ("gemma4.attention.key_length_swa", KvVal::U32(256)),
        ("gemma4.attention.value_length_swa", KvVal::U32(256)),
        ("gemma4.attention.sliding_window", KvVal::U32(window as u32)),
        (
            "gemma4.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, false, true, false]),
        ),
        ("gemma4.attention.shared_kv_layers", KvVal::U32(2)),
        ("gemma4.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("gemma4.rope.dimension_count", KvVal::U32(512)),
        ("gemma4.rope.dimension_count_swa", KvVal::U32(256)),
        ("gemma4.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa", KvVal::F32(10_000.0)),
        ("gemma4.final_logit_softcapping", KvVal::F32(30.0)),
        ("tokenizer.ggml.model", KvVal::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(258)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(257)),
    ];
    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 8,
            bytes: det_q8_0(1, width * vocab, 0.2),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(2, width, 0.8, 0.4),
        },
    ];
    let is_swa = [true, false, true, false];
    for il in 0..layers {
        let hd = if is_swa[il] { 256 } else { 512 };
        let qw = heads * hd;
        let s = (il as u64 + 1) * 100;
        let mut push = |name: &str, dims: Vec<u64>, kind: u32, bytes: Vec<u8>| {
            tensors.push(TensorDef {
                name: format!("blk.{il}.{name}"),
                dims,
                kind,
                bytes,
            })
        };
        push(
            "attn_norm.weight",
            vec![width as u64],
            0,
            det_pos_f32(s + 1, width, 0.8, 0.3),
        );
        push(
            "attn_q.weight",
            vec![width as u64, qw as u64],
            8,
            det_q8_0(s + 2, width * qw, 0.2),
        );
        push(
            "attn_q_norm.weight",
            vec![hd as u64],
            0,
            det_pos_f32(s + 3, hd, 0.9, 0.2),
        );
        if il < 2 {
            push(
                "attn_k.weight",
                vec![width as u64, hd as u64],
                8,
                det_q8_0(s + 4, width * hd, 0.2),
            );
            push(
                "attn_v.weight",
                vec![width as u64, hd as u64],
                8,
                det_q8_0(s + 5, width * hd, 0.2),
            );
            push(
                "attn_k_norm.weight",
                vec![hd as u64],
                0,
                det_pos_f32(s + 6, hd, 0.9, 0.2),
            );
        }
        push(
            "attn_output.weight",
            vec![qw as u64, width as u64],
            8,
            det_q8_0(s + 7, qw * width, 0.2),
        );
        push(
            "post_attention_norm.weight",
            vec![width as u64],
            0,
            det_pos_f32(s + 8, width, 0.8, 0.3),
        );
        push(
            "ffn_norm.weight",
            vec![width as u64],
            0,
            det_pos_f32(s + 9, width, 0.8, 0.3),
        );
        push(
            "ffn_gate.weight",
            vec![width as u64, 128],
            8,
            det_q8_0(s + 10, width * 128, 0.2),
        );
        push(
            "ffn_up.weight",
            vec![width as u64, 128],
            8,
            det_q8_0(s + 11, width * 128, 0.2),
        );
        push(
            "ffn_down.weight",
            vec![128, width as u64],
            8,
            det_q8_0(s + 12, 128 * width, 0.2),
        );
        push(
            "post_ffw_norm.weight",
            vec![width as u64],
            0,
            det_pos_f32(s + 13, width, 0.8, 0.3),
        );
    }
    let path = write_temp_gguf("gemma4-gqa8-mma", &encode_gguf(&kvs, &tensors));
    let cfg = Config {
        context_tokens: 96,
        batch_tokens: 32,
        prefill_chunk: 16,
        threads: 2,
    };
    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut control = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();
    // F16 KV selects the tensor-core attention kernels; f32-tiled keeps F32 projections.
    let mut attn_opts = default_cuda_opts(CudaMatmul::F32Tiled);
    attn_opts.kv_cache = KvCacheType::F16;
    let mut attn = open_backend(&path, &cfg, attn_opts).unwrap();
    // int8-fast adds the INT8 MMQ projections (q8 activations, llama.cpp precision).
    let mut fast_opts = default_cuda_opts(CudaMatmul::Int8Fast);
    fast_opts.kv_cache = KvCacheType::F16;
    let mut fast = open_backend(&path, &cfg, fast_opts).unwrap();

    // 45 prompt tokens in 16 + 16 + 13 chunks: later chunks attend keys written by
    // earlier ones, and the SWA ring (window 8 + chunk 16 = 24 slots) wraps.
    let prompt: Vec<i32> = (0..45)
        .map(|i| if i == 0 { 258 } else { 263 + (i * 7) % 40 })
        .collect();
    for w in [0usize, 16, 32, 45].windows(2) {
        let (chunk, pos) = (&prompt[w[0]..w[1]], w[0] as u32);
        cpu.evaluate(chunk, pos).unwrap();
        control.evaluate(chunk, pos).unwrap();
        attn.evaluate(chunk, pos).unwrap();
        fast.evaluate(chunk, pos).unwrap();
    }
    let reference = cpu.logits().unwrap().to_vec();
    let (ca, cc, top, control_top) = vector_metrics(&reference, control.logits().unwrap());
    assert!(ca <= 1e-3, "f32-tiled control max_abs={ca}");
    assert!(cc >= 0.99999, "f32-tiled control cos={cc}");
    assert_eq!(top, control_top);
    // Tensor-core attention: FP16 Q/K/V/P with F32 accumulation and softmax.
    let (aa, ac, _, attn_top) = vector_metrics(&reference, attn.logits().unwrap());
    println!("tensor-core attention: max_abs {aa:.4} cos {ac:.7}");
    assert!(aa <= 2e-2, "tensor-core attention max_abs={aa}");
    assert!(ac >= 0.99999, "tensor-core attention cos={ac}");
    assert_eq!(top, attn_top);
    // This random model is badly conditioned for q8 activations: attention scale 1
    // with head_dim 512 gives q.k logits with std ~20, so the softmax amplifies
    // activation rounding (real gemma4:e2b at 17k tokens: cos 0.999997). The bound
    // checks the MMQ wiring (a layout bug gives cos << 0.99), not precision.
    let (fa, fc, _, fast_top) = vector_metrics(&reference, fast.logits().unwrap());
    println!("int8-fast (MMQ + tensor-core attention): max_abs {fa:.4} cos {fc:.7}");
    assert!(fc >= 0.995, "int8-fast cos={fc}");
    assert_eq!(top, fast_top);

    // Decode continues from the tensor-core-prefilled F16 KV cache.
    let mut next = top as i32;
    for step in 0..4usize {
        let pos = (prompt.len() + step) as u32;
        cpu.evaluate(&[next], pos).unwrap();
        attn.evaluate(&[next], pos).unwrap();
        let (da, dc, ct, at) = vector_metrics(cpu.logits().unwrap(), attn.logits().unwrap());
        // Decode reads the FP16 cache through the unchanged split-decode kernel.
        assert!(da <= 5e-2, "decode step {step} max_abs={da}");
        assert!(dc >= 0.9999, "decode step {step} cos={dc}");
        assert_eq!(ct, at);
        next = ct as i32;
    }
    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn synthetic_gemma4_26b_parallel_dense_and_moe_cpu_vs_cuda_parity() {
    // 26B-style Gemma 4 layer stack: parallel Dense MLP + 8-expert top-2 routed MoE
    // Layer 0 uses fused `ffn_gate_up_exps.weight` + `ffn_down_exps.scale`;
    // Layer 1 uses split `ffn_gate_exps.weight` + `ffn_up_exps.weight` + `ffn_down_exps.scale`!
    let (tokens, types, merges, vocab) = gemma4_vocab_kvs(51);
    let width = 64usize;
    let layers = 2usize;
    let n_ff = 128usize;
    let n_exp = 8usize;
    let k_used = 2usize;
    let n_ff_exp = 64usize;

    let kvs = vec![
        ("general.architecture", KvVal::Str("gemma4".into())),
        ("gemma4.context_length", KvVal::U32(64)),
        ("gemma4.embedding_length", KvVal::U32(width as u32)),
        ("gemma4.embedding_length_per_layer_input", KvVal::U32(0)),
        ("gemma4.block_count", KvVal::U32(layers as u32)),
        ("gemma4.feed_forward_length", KvVal::U32(n_ff as u32)),
        ("gemma4.expert_count", KvVal::U32(n_exp as u32)),
        ("gemma4.expert_used_count", KvVal::U32(k_used as u32)),
        ("gemma4.expert_feed_forward_length", KvVal::U32(n_ff_exp as u32)),
        ("gemma4.attention.head_count", KvVal::U32(4)),
        ("gemma4.attention.head_count_kv", KvVal::U32Arr(vec![2, 1])),
        ("gemma4.attention.key_length", KvVal::U32(64)),
        ("gemma4.attention.value_length", KvVal::U32(64)),
        ("gemma4.attention.key_length_swa", KvVal::U32(32)),
        ("gemma4.attention.value_length_swa", KvVal::U32(32)),
        ("gemma4.attention.sliding_window", KvVal::U32(8)),
        (
            "gemma4.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, false]),
        ),
        ("gemma4.attention.shared_kv_layers", KvVal::U32(0)),
        ("gemma4.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("gemma4.rope.dimension_count", KvVal::U32(64)),
        ("gemma4.rope.dimension_count_swa", KvVal::U32(32)),
        ("gemma4.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa", KvVal::F32(10_000.0)),
        ("gemma4.final_logit_softcapping", KvVal::F32(30.0)),
        ("tokenizer.ggml.model", KvVal::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(258)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(257)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 8,
            bytes: det_q8_0(10, width * vocab, 0.2),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(11, width, 0.8, 0.3),
        },
    ];

    for il in 0..layers {
        let is_swa = il == 0;
        let hd = if is_swa { 32 } else { 64 };
        let kvh = if is_swa { 2 } else { 1 };
        let qw = 4 * hd;
        let kvw = kvh * hd;
        let s = (il as u64 + 1) * 300;

        tensors.extend([
            TensorDef {
                name: format!("blk.{il}.attn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 1, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![width as u64, qw as u64],
                kind: 8,
                bytes: det_q8_0(s + 2, width * qw, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 3, hd, 0.9, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![width as u64, kvw as u64],
                kind: 8,
                bytes: det_q8_0(s + 4, width * kvw, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 5, hd, 0.9, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![qw as u64, width as u64],
                kind: 8,
                bytes: det_q8_0(s + 6, qw * width, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.post_attention_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 7, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 8, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_gate.weight"),
                dims: vec![width as u64, n_ff as u64],
                kind: 8,
                bytes: det_q8_0(s + 9, width * n_ff, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_up.weight"),
                dims: vec![width as u64, n_ff as u64],
                kind: 8,
                bytes: det_q8_0(s + 10, width * n_ff, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_down.weight"),
                dims: vec![n_ff as u64, width as u64],
                kind: 8,
                bytes: det_q8_0(s + 11, n_ff * width, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.post_ffw_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 12, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_gate_inp.weight"),
                dims: vec![width as u64, n_exp as u64],
                kind: 0,
                bytes: det_f32(s + 13, width * n_exp, 0.5),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_gate_inp.scale"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 14, width, 0.7, 0.6),
            },
            TensorDef {
                name: format!("blk.{il}.pre_ffw_norm_2.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 15, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.post_ffw_norm_1.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.post_ffw_norm_2.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 17, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_down_exps.weight"),
                dims: vec![n_ff_exp as u64, width as u64, n_exp as u64],
                kind: 8,
                bytes: det_q8_0(s + 18, n_ff_exp * width * n_exp, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_down_exps.scale"),
                dims: vec![n_exp as u64],
                kind: 0,
                bytes: det_pos_f32(s + 19, n_exp, 0.4, 0.8),
            },
            TensorDef {
                name: format!("blk.{il}.layer_output_scale.weight"),
                dims: vec![1],
                kind: 0,
                bytes: 0.75f32.to_le_bytes().to_vec(),
            },
        ]);
        if il == 0 {
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_gate_up_exps.weight"),
                dims: vec![width as u64, (2 * n_ff_exp) as u64, n_exp as u64],
                kind: 8,
                bytes: det_q8_0(s + 20, width * 2 * n_ff_exp * n_exp, 0.2),
            });
        } else {
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_gate_exps.weight"),
                dims: vec![width as u64, n_ff_exp as u64, n_exp as u64],
                kind: 8,
                bytes: det_q8_0(s + 21, width * n_ff_exp * n_exp, 0.2),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.ffn_up_exps.weight"),
                dims: vec![width as u64, n_ff_exp as u64, n_exp as u64],
                kind: 8,
                bytes: det_q8_0(s + 22, width * n_ff_exp * n_exp, 0.2),
            });
        }
    }

    let path = write_temp_gguf("gemma4-26b-moe", &encode_gguf(&kvs, &tensors));
    let cfg = Config {
        context_tokens: 32,
        batch_tokens: 32,
        prefill_chunk: 16,
        threads: 2,
    };
    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut cuda = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

    let prompt = [258i32, 263, 264, 265, 266, 267];
    cpu.evaluate(&prompt, 0).unwrap();
    cuda.evaluate(&prompt, 0).unwrap();
    let (max_abs, cos, cpu_top, cuda_top) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
    assert!(max_abs <= 1e-4, "26b MoE prefill max_abs={max_abs}");
    assert!(cos >= 0.999999, "26b MoE prefill cos={cos}");
    assert_eq!(cpu_top, cuda_top);

    cpu.evaluate(&[cpu_top as i32], prompt.len() as u32).unwrap();
    cuda.evaluate(&[cuda_top as i32], prompt.len() as u32).unwrap();
    let (da, dc, c2, g2) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
    assert!(da <= 1e-4, "26b MoE decode max_abs={da}");
    assert!(dc >= 0.999999, "26b MoE decode cos={dc}");
    assert_eq!(c2, g2);

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn synthetic_gemma_embedding2_bidirectional_mean_pool_cpu_vs_cuda_parity() {
    let (tokens, types, merges, vocab) = gemma4_vocab_kvs(51);
    let width = 64usize;
    let out_dim = 96usize;
    let layers = 2usize;
    let d_ple = 64usize;
    let ple_total = layers * d_ple;

    let kvs = vec![
        ("general.architecture", KvVal::Str("gemma-embedding2".into())),
        ("gemma-embedding2.attention.causal", KvVal::Bool(false)),
        ("gemma-embedding2.pooling_type", KvVal::U32(1)),
        ("gemma-embedding2.context_length", KvVal::U32(64)),
        ("gemma-embedding2.embedding_length", KvVal::U32(width as u32)),
        ("gemma-embedding2.embedding_length_out", KvVal::U32(out_dim as u32)),
        (
            "gemma-embedding2.embedding_length_per_layer_input",
            KvVal::U32(d_ple as u32),
        ),
        ("gemma-embedding2.block_count", KvVal::U32(layers as u32)),
        ("gemma-embedding2.feed_forward_length", KvVal::U32(128)),
        ("gemma-embedding2.attention.head_count", KvVal::U32(4)),
        ("gemma-embedding2.attention.head_count_kv", KvVal::U32Arr(vec![2, 1])),
        ("gemma-embedding2.attention.key_length", KvVal::U32(64)),
        ("gemma-embedding2.attention.value_length", KvVal::U32(64)),
        ("gemma-embedding2.attention.key_length_swa", KvVal::U32(32)),
        ("gemma-embedding2.attention.value_length_swa", KvVal::U32(32)),
        ("gemma-embedding2.attention.sliding_window", KvVal::U32(4)),
        (
            "gemma-embedding2.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, false]),
        ),
        ("gemma-embedding2.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("gemma-embedding2.rope.dimension_count", KvVal::U32(64)),
        ("gemma-embedding2.rope.dimension_count_swa", KvVal::U32(32)),
        ("gemma-embedding2.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("gemma-embedding2.rope.freq_base_swa", KvVal::F32(10_000.0)),
        ("tokenizer.ggml.model", KvVal::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.add_eos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(258)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(257)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 8,
            bytes: det_q8_0(30, width * vocab, 0.25),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(31, width, 0.8, 0.3),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, out_dim as u64],
            kind: 8,
            bytes: det_q8_0(32, width * out_dim, 0.25),
        },
        TensorDef {
            name: "per_layer_model_proj.weight".into(),
            dims: vec![width as u64, ple_total as u64],
            kind: 8,
            bytes: det_q8_0(33, width * ple_total, 0.2),
        },
        TensorDef {
            name: "per_layer_proj_norm.weight".into(),
            dims: vec![d_ple as u64],
            kind: 0,
            bytes: det_pos_f32(34, d_ple, 0.9, 0.2),
        },
    ];

    for il in 0..layers {
        let is_swa = il == 0;
        let hd = if is_swa { 32 } else { 64 };
        let kvh = if is_swa { 2 } else { 1 };
        let qw = 4 * hd;
        let kvw = kvh * hd;
        let s = (il as u64 + 1) * 500;
        tensors.extend([
            TensorDef {
                name: format!("blk.{il}.attn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 1, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![width as u64, qw as u64],
                kind: 8,
                bytes: det_q8_0(s + 2, width * qw, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 3, hd, 0.9, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![width as u64, kvw as u64],
                kind: 8,
                bytes: det_q8_0(s + 4, width * kvw, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_v.weight"),
                dims: vec![width as u64, kvw as u64],
                kind: 8,
                bytes: det_q8_0(s + 5, width * kvw, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 6, hd, 0.9, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![qw as u64, width as u64],
                kind: 8,
                bytes: det_q8_0(s + 7, qw * width, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.post_attention_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 8, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 9, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_gate.weight"),
                dims: vec![width as u64, 128],
                kind: 8,
                bytes: det_q8_0(s + 10, width * 128, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_up.weight"),
                dims: vec![width as u64, 128],
                kind: 8,
                bytes: det_q8_0(s + 11, width * 128, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_down.weight"),
                dims: vec![128, width as u64],
                kind: 8,
                bytes: det_q8_0(s + 12, 128 * width, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.post_ffw_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 13, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.inp_gate.weight"),
                dims: vec![width as u64, d_ple as u64],
                kind: 8,
                bytes: det_q8_0(s + 14, width * d_ple, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.proj.weight"),
                dims: vec![d_ple as u64, width as u64],
                kind: 8,
                bytes: det_q8_0(s + 15, d_ple * width, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.post_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.layer_output_scale.weight"),
                dims: vec![1],
                kind: 0,
                bytes: 0.42f32.to_le_bytes().to_vec(),
            },
        ]);
    }

    let path = write_temp_gguf("gemma-embedding2", &encode_gguf(&kvs, &tensors));
    let cfg = Config {
        context_tokens: 64,
        batch_tokens: 64,
        prefill_chunk: 64,
        threads: 2,
    };
    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut cuda = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

    // Embedding model allocates 0 persistent KV cache bytes on GPU!
    assert_eq!(cuda.memory_usage().unwrap().kv_allocated_bytes, 0);

    let seq = [258i32, 263, 264, 265, 266, 267, 268, 257];
    let emb_cpu = cpu.embed(&seq).unwrap();
    let emb_cuda = cuda.embed(&seq).unwrap();
    assert_eq!(emb_cpu.len(), out_dim);
    assert_eq!(emb_cuda.len(), out_dim);

    let norm_cpu: f64 = emb_cpu.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    assert!((norm_cpu - 1.0).abs() < 1e-5);
    let (max_abs, cos, _, _) = vector_metrics(&emb_cpu, &emb_cuda);
    assert!(max_abs <= 1e-4, "embedding max_abs={max_abs}");
    assert!(cos >= 0.999999, "embedding cos={cos}");

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn synthetic_lfm3_shortconv_and_gated_swa_global_attention_cpu_vs_cuda_parity() {
    // 4-layer hybrid LFM3:
    // - Layer 0: ShortConv (l_cache = 7)
    // - Layer 1: Global gated GQA attention (is_swa = false, proportional rope_freqs)
    // - Layer 2: ShortConv (l_cache = 7)
    // - Layer 3: Sliding-window gated GQA attention (is_swa = true, sliding_window = 4)
    let (tokens, types, merges, vocab) = gemma4_vocab_kvs(51);
    let width = 64usize;
    let hidden = 128usize;
    let heads = 4usize;
    let head_dim = 32usize;
    let l_cache = 7usize;

    let mut rope_freqs = Vec::with_capacity(16 * 4);
    for i in 0..16 {
        let f: f32 = if i < 6 { 1.0 } else { 1.0e30 };
        rope_freqs.extend_from_slice(&f.to_le_bytes());
    }

    let kvs = vec![
        ("general.architecture", KvVal::Str("lfm3".into())),
        ("lfm3.context_length", KvVal::U32(64)),
        ("lfm3.embedding_length", KvVal::U32(width as u32)),
        ("lfm3.feed_forward_length", KvVal::U32(hidden as u32)),
        ("lfm3.block_count", KvVal::U32(4)),
        ("lfm3.shortconv.l_cache", KvVal::U32(l_cache as u32)),
        ("lfm3.attention.head_count", KvVal::U32(heads as u32)),
        ("lfm3.attention.head_count_kv", KvVal::U32Arr(vec![0, 2, 0, 2])),
        ("lfm3.attention.key_length", KvVal::U32(head_dim as u32)),
        ("lfm3.attention.value_length", KvVal::U32(head_dim as u32)),
        ("lfm3.attention.sliding_window", KvVal::U32(4)),
        (
            "lfm3.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![false, false, false, true]),
        ),
        ("lfm3.attention.layer_norm_rms_epsilon", KvVal::F32(1e-5)),
        ("lfm3.rope.dimension_count", KvVal::U32(head_dim as u32)),
        ("lfm3.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("lfm3.rope.freq_base_swa", KvVal::F32(10_000.0)),
        ("tokenizer.ggml.model", KvVal::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(258)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(257)),
    ];

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 8,
            bytes: det_q8_0(70, width * vocab, 0.25),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(71, width, 0.8, 0.3),
        },
        TensorDef {
            name: "rope_freqs.weight".into(),
            dims: vec![16],
            kind: 0,
            bytes: rope_freqs,
        },
    ];

    for il in 0..4usize {
        let s = (il as u64 + 1) * 700;
        tensors.extend([
            TensorDef {
                name: format!("blk.{il}.attn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 1, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.post_attention_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 2, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 3, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.post_ffw_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 4, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_gate.weight"),
                dims: vec![width as u64, hidden as u64],
                kind: 8,
                bytes: det_q8_0(s + 5, width * hidden, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_up.weight"),
                dims: vec![width as u64, hidden as u64],
                kind: 8,
                bytes: det_q8_0(s + 6, width * hidden, 0.2),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_down.weight"),
                dims: vec![hidden as u64, width as u64],
                kind: 8,
                bytes: det_q8_0(s + 7, hidden * width, 0.2),
            },
        ]);

        if il % 2 == 0 {
            tensors.extend([
                TensorDef {
                    name: format!("blk.{il}.shortconv.in_proj.weight"),
                    dims: vec![width as u64, (3 * width) as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 8, width * 3 * width, 0.2),
                },
                TensorDef {
                    name: format!("blk.{il}.shortconv.conv.weight"),
                    dims: vec![l_cache as u64, width as u64],
                    kind: 0,
                    bytes: det_f32(s + 9, l_cache * width, 0.3),
                },
                TensorDef {
                    name: format!("blk.{il}.shortconv.out_proj.weight"),
                    dims: vec![width as u64, width as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 10, width * width, 0.2),
                },
            ]);
        } else {
            let qw = heads * head_dim;
            let kvw = 2 * head_dim;
            tensors.extend([
                TensorDef {
                    name: format!("blk.{il}.attn_q.weight"),
                    dims: vec![width as u64, qw as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 11, width * qw, 0.2),
                },
                TensorDef {
                    name: format!("blk.{il}.attn_k.weight"),
                    dims: vec![width as u64, kvw as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 12, width * kvw, 0.2),
                },
                TensorDef {
                    name: format!("blk.{il}.attn_v.weight"),
                    dims: vec![width as u64, kvw as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 13, width * kvw, 0.2),
                },
                TensorDef {
                    name: format!("blk.{il}.attn_output.weight"),
                    dims: vec![qw as u64, width as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 14, qw * width, 0.2),
                },
                TensorDef {
                    name: format!("blk.{il}.attn_gate.weight"),
                    dims: vec![width as u64, heads as u64],
                    kind: 0,
                    bytes: det_f32(s + 15, width * heads, 0.4),
                },
                TensorDef {
                    name: format!("blk.{il}.attn_q_norm.weight"),
                    dims: vec![head_dim as u64],
                    kind: 0,
                    bytes: det_pos_f32(s + 16, head_dim, 0.9, 0.2),
                },
                TensorDef {
                    name: format!("blk.{il}.attn_k_norm.weight"),
                    dims: vec![head_dim as u64],
                    kind: 0,
                    bytes: det_pos_f32(s + 17, head_dim, 0.9, 0.2),
                },
            ]);
        }
    }

    let path = write_temp_gguf("lfm3-hybrid", &encode_gguf(&kvs, &tensors));
    let cfg = Config {
        context_tokens: 64,
        batch_tokens: 16,
        prefill_chunk: 4, // chunk=4 < l_cache=7 exercises cross-chunk ShortConv rolling state!
        threads: 2,
    };
    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut cuda = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

    // 10-token prompt (> l_cache=7 and > chunk=4 and > sliding_window=4)
    let prompt = [258i32, 263, 264, 265, 266, 267, 268, 269, 270, 271];
    cpu.evaluate(&prompt, 0).unwrap();
    cuda.evaluate(&prompt, 0).unwrap();
    let baseline_logits = cuda.logits().unwrap().to_vec();
    let (max_abs, cos, cpu_top, cuda_top) = vector_metrics(cpu.logits().unwrap(), &baseline_logits);
    assert!(max_abs <= 1e-4, "lfm3 prefill max_abs={max_abs}");
    assert!(cos >= 0.999999, "lfm3 prefill cos={cos}");
    assert_eq!(cpu_top, cuda_top);

    let mut next = cpu_top as i32;
    for step in 0..5 {
        let pos = (prompt.len() + step) as u32;
        cpu.evaluate(&[next], pos).unwrap();
        cuda.evaluate(&[next], pos).unwrap();
        let (da, dc, ca, ga) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert!(da <= 1e-4, "lfm3 decode {step} max_abs={da}");
        assert!(dc >= 0.999999, "lfm3 decode {step} cos={dc}");
        assert_eq!(ca, ga);
        next = ca as i32;
    }

    // Verify reset() clears the 6-step rolling ShortConv state for exact replay!
    cuda.reset().unwrap();
    cuda.evaluate(&prompt, 0).unwrap();
    let (reset_err, _, _, _) = vector_metrics(&baseline_logits, cuda.logits().unwrap());
    assert_eq!(
        reset_err, 0.0,
        "ShortConv rolling state must reset cleanly to bitwise-identical logits"
    );

    // Verify LFM3 SWA ring_cap = min(64, 4 + 4) = 8 on layer 3 + global cap = 64 on layer 1,
    // plus F16, Q8_0, and Q4_0 quantized KV parity across multi-wraparound (22 tokens > 2.5x ring_cap)!
    let lfm_kv_elems = (64 * 2 * head_dim + 8 * 2 * head_dim) * 2;
    assert_eq!(
        cuda.memory_usage().unwrap().kv_allocated_bytes,
        (lfm_kv_elems * 4) as u64
    );
    let long_lfm: Vec<i32> = (0..22).map(|i| if i == 0 { 258 } else { 263 + (i % 40) }).collect();
    cpu.reset().unwrap();
    cpu.evaluate(&long_lfm[..12], 0).unwrap();
    cpu.evaluate(&long_lfm[12..], 12).unwrap();
    for (kv_ty, expected_bytes, max_tol, min_cos) in [
        (KvCacheType::F16, (lfm_kv_elems * 2) as u64, 1e-2f32, 0.99999f64),
        (KvCacheType::Q8_0, ((lfm_kv_elems / 32) * 36) as u64, 1.2e-1f32, 0.9999f64),
        (KvCacheType::Q4_0, ((lfm_kv_elems / 32) * 20) as u64, 3.5e-1f32, 0.990f64),
    ] {
        let mut opts = default_cuda_opts(CudaMatmul::Int8Fast);
        opts.kv_cache = kv_ty;
        let mut q_cuda = open_backend(&path, &cfg, opts).unwrap();
        assert_eq!(q_cuda.memory_usage().unwrap().kv_allocated_bytes, expected_bytes);
        q_cuda.evaluate(&long_lfm[..12], 0).unwrap();
        q_cuda.evaluate(&long_lfm[12..], 12).unwrap();
        let (qa, qc, _, _) = vector_metrics(cpu.logits().unwrap(), q_cuda.logits().unwrap());
        assert!(qa <= max_tol, "{kv_ty:?} lfm3 max_abs={qa} > {max_tol}");
        assert!(qc >= min_cos, "{kv_ty:?} lfm3 cos={qc} < {min_cos}");
    }

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

fn ollama_model_path(filename: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("PALITO_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("/media/loterio/workspace/workspace/gaia/local_inference_rust/palito/models/ollama-recent")
        });
    let p = dir.join(filename);
    p.is_file().then_some(p)
}

#[test]
fn real_ollama_wave2_embeddinggemma2_lfm3_and_gemma4_end_to_end() {
    let Some(emb_path) = ollama_model_path("ollama--embeddinggemma-2--270m.gguf") else {
        eprintln!("skipping real wave-2 validation: models not present in PALITO_MODELS");
        return;
    };
    let lfm_path = ollama_model_path("ollama--lfm3--1.7b.gguf").expect("lfm3:1.7b GGUF");
    let g4_path = ollama_model_path("ollama--gemma4--e2b.gguf").expect("gemma4:e2b GGUF");

    // 1. Verify real Gemma 4 tokenizer on both embeddinggemma-2:270m and gemma4:e2b
    let emb_tok = Tokenizer::open(&emb_path).unwrap();
    let g4_tok = Tokenizer::open(&g4_path).unwrap();
    assert_eq!(emb_tok.vocab_tokens(), 262_144);
    assert_eq!(g4_tok.vocab_tokens(), 262_144);

    let emb_ids = emb_tok.tokenize("Paris is the capital of France.").unwrap();
    assert_eq!(emb_ids[0], 2, "embeddinggemma-2 prepends <bos>=2");
    assert_eq!(*emb_ids.last().unwrap(), 1, "embeddinggemma-2 appends <eos>=1");
    assert_eq!(emb_tok.detokenize(&emb_ids).unwrap(), "Paris is the capital of France.");

    let g4_turn = g4_tok.tokenize("<|turn>user\nHello\n\nWorld!<turn|>\n<|turn>model\n").unwrap();
    assert_eq!(g4_turn[0], 2, "gemma4 prepends <bos>=2");
    assert_eq!(g4_turn[1], 105, "<|turn> == 105");
    assert!(g4_turn.contains(&106), "<turn|> == 106");
    assert_eq!(g4_tok.detokenize(&g4_turn).unwrap(), "user\nHello\n\nWorld!\nmodel\n");

    // 2. Real `ollama:embeddinggemma-2:270m` CPU vs CUDA parity + semantic similarity + /v1/embeddings
    {
        let cfg = Config {
            context_tokens: 512,
            batch_tokens: 512,
            prefill_chunk: 512,
            threads: 4,
        };
        let mut cpu = ReferenceBackend::open(&emb_path, &cfg).unwrap();
        let mut cuda = open_backend(&emb_path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

        let q1 = cpu.tokenize("Paris is the capital of France").unwrap();
        let q2 = cpu.tokenize("France's capital city is Paris").unwrap();
        let q3 = cpu.tokenize("Quantum chromodynamics gluons").unwrap();

        let c1 = cpu.embed(&q1).unwrap();
        let g1 = cuda.embed(&q1).unwrap();
        let g2 = cuda.embed(&q2).unwrap();
        let g3 = cuda.embed(&q3).unwrap();

        assert_eq!(c1.len(), 768);
        let (max_abs, cos_parity, _, _) = vector_metrics(&c1, &g1);
        eprintln!(
            "[embeddinggemma-2:270m] CPU-vs-CUDA embed parity: max_abs={max_abs:.6}, cos={cos_parity:.8}"
        );
        assert!(max_abs <= 1e-3, "embedding max_abs {max_abs} > 1e-3");
        assert!(cos_parity >= 0.99999, "embedding cos {cos_parity} < 0.99999");

        let sim_related = cosine(&g1, &g2);
        let sim_unrelated = cosine(&g1, &g3);
        eprintln!(
            "[embeddinggemma-2:270m] cos(Paris, France's capital)={sim_related:.4} vs cos(Paris, QCD gluons)={sim_unrelated:.4}"
        );
        assert!(
            sim_related > sim_unrelated + 0.30,
            "expected semantic separation: related={sim_related} vs unrelated={sim_unrelated}"
        );

        // Also validate `palito serve` POST /v1/embeddings end-to-end!
        verify_http_embeddings(&emb_path, &g1);
    }

    // 3. Real `ollama:lfm3:1.7b` CPU vs CUDA logit parity + greedy generation
    {
        let cfg = Config {
            context_tokens: 512,
            batch_tokens: 128,
            prefill_chunk: 64,
            threads: 4,
        };
        let mut cpu = ReferenceBackend::open(&lfm_path, &cfg).unwrap();
        let mut cuda = open_backend(&lfm_path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

        let tmpl = ChatTemplate::from_model(&lfm_path, None, false).unwrap();
        let prompt_str = tmpl
            .render_thinking(
                &[Message::user("What is the capital of France? Answer in one sentence.")],
                true,
                false,
            )
            .unwrap();
        let prompt = cpu.tokenize(&prompt_str).unwrap();
        assert_eq!(prompt[0], 124894, "<|startoftext|> == 124894");

        cpu.evaluate(&prompt, 0).unwrap();
        cuda.evaluate(&prompt, 0).unwrap();
        let (max_abs, cos, cpu_top, cuda_top) =
            vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        eprintln!(
            "[lfm3:1.7b] prefill ({} toks) CPU-vs-CUDA: max_abs={max_abs:.6}, cos={cos:.8}, argmax={cpu_top}/{cuda_top}",
            prompt.len()
        );
        assert!(max_abs <= 0.01, "lfm3 max_abs {max_abs} > 0.01");
        assert!(cos >= 0.99999, "lfm3 cos {cos} < 0.99999");
        assert_eq!(cpu_top, cuda_top);

        let mut cpu_exec = palito::Executor::new(cpu, cfg.clone()).unwrap();
        let mut cuda_exec = palito::Executor::new(cuda, cfg).unwrap();
        let cpu_gen = cpu_exec.generate(&prompt, 24, GenerationMode::UntilEog).unwrap();
        let cuda_gen = cuda_exec.generate(&prompt, 24, GenerationMode::UntilEog).unwrap();
        assert_eq!(cpu_gen.generated_tokens, cuda_gen.generated_tokens);
        let reply = cuda_exec.detokenize(&cuda_gen.generated_tokens).unwrap();
        eprintln!("[lfm3:1.7b] greedy reply: {reply:?}");
        assert!(reply.contains("Paris"), "expected coherent Paris reply, got {reply:?}");
    }

    // 4. Real `ollama:gemma4:e2b` CPU vs CUDA logit parity + KV-share VRAM check + greedy generation
    {
        let cfg = Config {
            context_tokens: 512,
            batch_tokens: 128,
            prefill_chunk: 64,
            threads: 4,
        };
        let mut cpu = ReferenceBackend::open(&g4_path, &cfg).unwrap();
        let mut cuda = open_backend(&g4_path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

        let mem = cuda.memory_usage().unwrap();
        // Only the first 15 layers (12 SWA * 256 + 3 global * 512 = 4608 floats/token) allocate KV!
        // Without shared_kv_layers (all 35 layers: 28 SWA * 256 + 7 global * 512 = 10752 floats/token),
        // KV cache would be 2.33x larger (-57.1% KV VRAM reduction!).
        let expected_kv = (512usize * (12 * 256 + 3 * 512) * 2 * 4) as u64;
        assert_eq!(mem.kv_allocated_bytes, expected_kv);

        let tmpl = ChatTemplate::from_model(&g4_path, None, true).unwrap();
        let prompt_str = tmpl
            .render_thinking(
                &[Message::user("What is the capital of France? Answer in one sentence.")],
                true,
                false,
            )
            .unwrap();
        let prompt = cpu.tokenize(&prompt_str).unwrap();
        assert_eq!(prompt[0], 2, "<bos> == 2");

        cpu.evaluate(&prompt, 0).unwrap();
        cuda.evaluate(&prompt, 0).unwrap();
        let (max_abs, cos, cpu_top, cuda_top) =
            vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        eprintln!(
            "[gemma4:e2b] prefill ({} toks) CPU-vs-CUDA: max_abs={max_abs:.6}, cos={cos:.8}, argmax={cpu_top}/{cuda_top}",
            prompt.len()
        );
        assert!(max_abs <= 0.01, "gemma4 max_abs {max_abs} > 0.01");
        assert!(cos >= 0.99999, "gemma4 cos {cos} < 0.99999");
        assert_eq!(cpu_top, cuda_top);
        let cpu_prefill_logits = cpu.logits().unwrap().to_vec();

        let mut cpu_exec = palito::Executor::new(cpu, cfg.clone()).unwrap();
        let mut cuda_exec = palito::Executor::new(cuda, cfg).unwrap();
        let cpu_gen = cpu_exec.generate(&prompt, 24, GenerationMode::UntilEog).unwrap();
        let cuda_gen = cuda_exec.generate(&prompt, 24, GenerationMode::UntilEog).unwrap();
        assert_eq!(cpu_gen.generated_tokens, cuda_gen.generated_tokens);
        let reply = cuda_exec.detokenize(&cuda_gen.generated_tokens).unwrap();
        eprintln!("[gemma4:e2b] greedy reply: {reply:?}");
        assert!(reply.contains("Paris"), "expected coherent Paris reply, got {reply:?}");

        // Also verify default Int8Fast (F16 KV + SWA ring at 4096 ctx) & Q8_0 KV on real gemma4:e2b!
        let cfg_4k = Config {
            context_tokens: 4096,
            batch_tokens: 512,
            prefill_chunk: 512,
            threads: 4,
        };
        for kv_ty in [KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0] {
            let mut opts = default_cuda_opts(CudaMatmul::Int8Fast);
            opts.kv_cache = kv_ty;
            let mut q_be = open_backend(&g4_path, &cfg_4k, opts).unwrap();
            let q_kv = q_be.memory_usage().unwrap().kv_allocated_bytes;
            let unringed_f32_4k = (4096usize * (12 * 256 + 3 * 512) * 2 * 4) as u64;
            assert!(
                q_kv * 3 < unringed_f32_4k,
                "{kv_ty:?} @ 4k must cut KV VRAM >3x via SWA ring + quant ({q_kv} vs {unringed_f32_4k})"
            );
            q_be.evaluate(&prompt, 0).unwrap();
            let (_, q_cos, _, _) = vector_metrics(&cpu_prefill_logits, q_be.logits().unwrap());
            let min_real_cos = if kv_ty == KvCacheType::Q4_0 { 0.998 } else { 0.9999 };
            assert!(
                q_cos >= min_real_cos,
                "real gemma4:e2b {kv_ty:?} prefill cosine {q_cos} < {min_real_cos}"
            );
            q_be.reset().unwrap();
            let mut q_exec = palito::Executor::new(q_be, cfg_4k.clone()).unwrap();
            let q_gen = q_exec.generate(&prompt, 24, GenerationMode::UntilEog).unwrap();
            if kv_ty != KvCacheType::Q4_0 {
                assert_eq!(
                    q_gen.generated_tokens, cuda_gen.generated_tokens,
                    "{kv_ty:?} real gemma4:e2b 24-token greedy generation mismatch"
                );
            } else {
                let q4_reply = q_exec.detokenize(&q_gen.generated_tokens).unwrap();
                assert!(q4_reply.contains("Paris"), "Q4_0 real gemma4:e2b reply={q4_reply:?}");
            }
        }
    }
}

fn verify_http_embeddings(model_path: &Path, expected_first: &[f32]) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let bin = env!("CARGO_BIN_EXE_palito");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--backend",
            "cuda",
            "--context",
            "512",
            "--host",
            "127.0.0.1",
            "--port",
            &addr.port().to_string(),
            "--model",
        ])
        .arg(model_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn palito serve");

    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(30) {
        if let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(100)) {
            let req = format!(
                "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut resp = String::new();
                let _ = s.read_to_string(&mut resp);
                if resp.contains("200 OK") {
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let body = serde_json::json!({
        "model": "embeddinggemma-2",
        "input": [
            "Paris is the capital of France",
            "France's capital city is Paris",
            "Quantum chromodynamics gluons"
        ]
    })
    .to_string();

    let mut stream = TcpStream::connect(addr).expect("connect to palito serve");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    let req = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();

    let _ = child.kill();
    let _ = child.wait();

    assert!(raw.starts_with("HTTP/1.1 200 OK"), "unexpected HTTP status: {raw}");
    let (_, json_body) = raw.split_once("\r\n\r\n").expect("HTTP headers/body split");
    let parsed: serde_json::Value = serde_json::from_str(json_body).unwrap();
    let data = parsed["data"].as_array().unwrap();
    assert_eq!(data.len(), 3);

    let parse_vec = |idx: usize| -> Vec<f32> {
        data[idx]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    };
    let e0 = parse_vec(0);
    let e1 = parse_vec(1);
    let e2 = parse_vec(2);
    assert_eq!(e0.len(), 768);
    let (err, cos_match, _, _) = vector_metrics(&e0, expected_first);
    assert!(err <= 1e-5 && cos_match >= 0.999999);
    assert!(cosine(&e0, &e1) > cosine(&e0, &e2) + 0.30);
}

#[test]
#[ignore = "collects full multi-step parity, throughput, VRAM, and Host RSS metrics on real Wave-2 GGUFs"]
fn measure_wave2_validation_metrics() {
    let emb_path = ollama_model_path("ollama--embeddinggemma-2--270m.gguf").unwrap();
    let lfm_path = ollama_model_path("ollama--lfm3--1.7b.gguf").unwrap();
    let g4_path = ollama_model_path("ollama--gemma4--e2b.gguf").unwrap();

    // 1. EmbeddingGemma-2 270M
    let emb_json = {
        let cfg = Config {
            context_tokens: 512,
            batch_tokens: 512,
            prefill_chunk: 512,
            threads: 4,
        };
        let mut cpu = ReferenceBackend::open(&emb_path, &cfg).unwrap();
        let mut cuda =
            open_backend(&emb_path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();
        let info = cuda.info().clone();
        let mem = cuda.memory_usage().unwrap();
        let vram_bytes = mem.weights_allocated_bytes
            + mem.kv_allocated_bytes
            + mem.workspace_allocated_bytes
            + mem.logits_allocated_bytes
            + mem.token_state_allocated_bytes;

        let t1 = cpu.tokenize("Paris is the capital of France").unwrap();
        let t2 = cpu.tokenize("France's capital city is Paris").unwrap();
        let t3 = cpu.tokenize("Quantum chromodynamics gluons").unwrap();

        let _ = cuda.embed(&t1).unwrap(); // warmup
        let t0 = Instant::now();
        let g1 = cuda.embed(&t1).unwrap();
        let cuda_embed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let c1 = cpu.embed(&t1).unwrap();
        let g2 = cuda.embed(&t2).unwrap();
        let g3 = cuda.embed(&t3).unwrap();

        let (max_abs, cos_p, _, _) = vector_metrics(&c1, &g1);
        serde_json::json!({
            "model": "ollama:embeddinggemma-2:270m",
            "file": "ollama--embeddinggemma-2--270m.gguf",
            "weight_bytes": info.weight_bytes,
            "parameters": info.parameters,
            "architecture": info.architecture,
            "tensor_types": info.tensor_types,
            "prompt_tokens": t1.len(),
            "embedding_dim": g1.len(),
            "embed_max_abs_err": max_abs,
            "embed_cosine": cos_p,
            "cos_paris_related": cosine(&g1, &g2),
            "cos_paris_unrelated": cosine(&g1, &g3),
            "cuda_embed_latency_ms": (cuda_embed_ms * 100.0).round() / 100.0,
            "cuda_vram_allocated_bytes": vram_bytes,
            "cuda_vram_allocated_mib": ((vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
        })
    };

    // Helper for causal models (`lfm3:1.7b` and `gemma4:e2b`)
    let measure_causal = |tag: &str, file: &str, path: &Path, tok_adds_bos: bool| -> serde_json::Value {
        let cfg = Config {
            context_tokens: 4096,
            batch_tokens: 512,
            prefill_chunk: 512,
            threads: 4,
        };
        let mut cpu = ReferenceBackend::open(path, &cfg).unwrap();
        let mut cuda = open_backend(path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();
        let info = cuda.info().clone();
        let mem = cuda.memory_usage().unwrap();
        let vram_bytes = mem.weights_allocated_bytes
            + mem.kv_allocated_bytes
            + mem.workspace_allocated_bytes
            + mem.logits_allocated_bytes
            + mem.token_state_allocated_bytes;

        let tmpl = ChatTemplate::from_model(path, None, tok_adds_bos).unwrap();
        let prompt_str = tmpl
            .render_thinking(
                &[Message::user("What is the capital of France? Answer in one sentence.")],
                true,
                false,
            )
            .unwrap();
        let prompt = cpu.tokenize(&prompt_str).unwrap();

        cpu.evaluate(&prompt, 0).unwrap();
        cuda.evaluate(&prompt, 0).unwrap();
        let (prefill_abs, prefill_cos, c_top, g_top) =
            vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert_eq!(c_top, g_top);

        let mut worst_abs = prefill_abs;
        let mut min_cos = prefill_cos;
        let mut greedy_match = true;
        let mut next = c_top as i32;
        let steps = 8usize;
        for s in 0..steps - 1 {
            let pos = (prompt.len() + s) as u32;
            cpu.evaluate(&[next], pos).unwrap();
            cuda.evaluate(&[next], pos).unwrap();
            let (da, dc, ca, ga) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
            worst_abs = worst_abs.max(da);
            min_cos = min_cos.min(dc);
            if ca != ga {
                greedy_match = false;
            }
            next = ca as i32;
        }

        // Pure decode benchmark on CUDA (`FixedLength` 65 tokens = prefill + 64 decode steps)
        cuda.reset().unwrap();
        let mut exec = palito::Executor::new(cuda, cfg).unwrap();
        let _warmup = exec.generate(&prompt, 8, GenerationMode::FixedLength).unwrap();
        let sample = exec.generate(&prompt, 65, GenerationMode::FixedLength).unwrap();
        let ttft_ms = sample.ttft_ns as f64 / 1e6;
        let tok_s = (sample.decode_steps as f64) / (sample.decode_ns as f64 / 1e9);

        serde_json::json!({
            "model": tag,
            "file": file,
            "weight_bytes": info.weight_bytes,
            "parameters": info.parameters,
            "architecture": info.architecture,
            "tensor_types": info.tensor_types,
            "prompt_tokens": prompt.len(),
            "parity_steps_checked": steps,
            "prefill_max_abs_err": prefill_abs,
            "prefill_cosine": prefill_cos,
            "worst_max_abs_err": worst_abs,
            "min_cosine": min_cos,
            "greedy_tokens_match": greedy_match,
            "cuda_no_eagle3_ttft_ms": (ttft_ms * 100.0).round() / 100.0,
            "cuda_no_eagle3_pure_decode_tok_s": (tok_s * 100.0).round() / 100.0,
            "cuda_vram_allocated_bytes": vram_bytes,
            "cuda_vram_allocated_mib": ((vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
            "cuda_kv_allocated_bytes": mem.kv_allocated_bytes,
        })
    };

    let lfm_json = measure_causal("ollama:lfm3:1.7b", "ollama--lfm3--1.7b.gguf", &lfm_path, false);
    let g4_json = measure_causal("ollama:gemma4:e2b", "ollama--gemma4--e2b.gguf", &g4_path, true);

    println!(
        "WAVE2_METRICS_JSON={}",
        serde_json::to_string_pretty(&serde_json::json!([emb_json, lfm_json, g4_json])).unwrap()
    );
}

fn det_q4_k(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(256));
    let mut s = seed ^ 0x444b_1234_5678_9abc;
    let blocks = elements / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    let d_bits = half_bits(scale / 64.0).to_le_bytes();
    let dm_bits = half_bits(scale * 7.5 / 64.0).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d_bits);
        out.extend_from_slice(&dm_bits);
        for _ in 0..12 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sc = (((s >> 56) as u8) & 0x07).max(1);
            out.push(sc | (sc << 4));
        }
        for _ in 0..128 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 56) as u8);
        }
    }
    out
}

fn det_q6_k(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(256));
    let mut s = seed ^ 0x664b_fedc_ba98_7654;
    let blocks = elements / 256;
    let mut out = Vec::with_capacity(blocks * 210);
    let d_bits = half_bits(scale / 128.0).to_le_bytes();
    for _ in 0..blocks {
        for _ in 0..192 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 56) as u8);
        }
        for _ in 0..16 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sc = (((s >> 56) as i32) % 15 - 7) as i8;
            out.push((if sc == 0 { 1 } else { sc }) as u8);
        }
        out.extend_from_slice(&d_bits);
    }
    out
}

#[test]
fn synthetic_gemma4_cudagraph_lazy_ple_bf16_q6k_q4k_and_multislot_parity() {
    // Exercises all 5 exp-021 optimizations simultaneously at width=256 (block-aligned):
    // 1. Off-GPU lazy `pread` `per_layer_token_embd.weight` (`Q6_K`, excluded from GPU weight VRAM!)
    // 2. Vectorized `bf16_wide_row_part` + `g4_matvec_bf16_multi16` (`per_layer_model_proj` BF16)
    // 3. Vectorized `matvec_q6k_multi16` + `g4_matvec_q4k_multi16` across >16-token prefill
    // 4. Fused `g4_matvec_qkv_rows`, `g4_matvec_geglu_rows`, `g4_matvec_ple_geglu`, `g4_post_norm_add_scale_norm`
    // 5. Position-dynamic per-slot `CudaGraph` capture + replay across 20 decode steps (crossing
    //    both `sliding_window=6` and the 16-key `active_splits` 1->2 boundary) + 2-slot `SlotBackend`!
    let (tokens, types, merges, vocab) = gemma4_vocab_kvs(51);
    let width = 256usize;
    let layers = 4usize;
    let d_ple = 256usize;
    let ple_total = layers * d_ple; // 1024 (% 256 == 0)

    let kvs = vec![
        ("general.architecture", KvVal::Str("gemma4".into())),
        ("gemma4.context_length", KvVal::U32(128)),
        ("gemma4.embedding_length", KvVal::U32(width as u32)),
        ("gemma4.embedding_length_per_layer_input", KvVal::U32(d_ple as u32)),
        ("gemma4.block_count", KvVal::U32(layers as u32)),
        ("gemma4.feed_forward_length", KvVal::U32Arr(vec![512, 512, 768, 768])),
        ("gemma4.attention.head_count", KvVal::U32(4)),
        ("gemma4.attention.head_count_kv", KvVal::U32Arr(vec![2, 1, 2, 1])),
        ("gemma4.attention.key_length", KvVal::U32(128)),
        ("gemma4.attention.value_length", KvVal::U32(128)),
        ("gemma4.attention.key_length_swa", KvVal::U32(64)),
        ("gemma4.attention.value_length_swa", KvVal::U32(64)),
        ("gemma4.attention.sliding_window", KvVal::U32(6)),
        (
            "gemma4.attention.sliding_window_pattern",
            KvVal::BoolArr(vec![true, false, true, false]),
        ),
        ("gemma4.attention.shared_kv_layers", KvVal::U32(2)),
        ("gemma4.attention.layer_norm_rms_epsilon", KvVal::F32(1e-6)),
        ("gemma4.rope.dimension_count", KvVal::U32(128)),
        ("gemma4.rope.dimension_count_swa", KvVal::U32(64)),
        ("gemma4.rope.freq_base", KvVal::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa", KvVal::F32(10_000.0)),
        ("gemma4.final_logit_softcapping", KvVal::F32(30.0)),
        ("tokenizer.ggml.model", KvVal::Str("gemma4".into())),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(true)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(258)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(257)),
    ];

    let ple_tok_bytes = det_q6_k(903, ple_total * vocab, 0.15);
    let ple_tok_len = ple_tok_bytes.len() as u64;

    let mut tensors = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14,
            bytes: det_q6_k(901, width * vocab, 0.2),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(902, width, 0.8, 0.4),
        },
        TensorDef {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![ple_total as u64, vocab as u64],
            kind: 14,
            bytes: ple_tok_bytes,
        },
        TensorDef {
            name: "per_layer_model_proj.weight".into(),
            dims: vec![width as u64, ple_total as u64],
            kind: 30, // BF16 with width=256 -> hits bf16_wide_row_part & g4_matvec_bf16_multi16!
            bytes: det_bf16(904, width * ple_total, 0.12),
        },
        TensorDef {
            name: "per_layer_proj_norm.weight".into(),
            dims: vec![d_ple as u64],
            kind: 0,
            bytes: det_pos_f32(905, d_ple, 0.9, 0.2),
        },
    ];

    let is_swa = [true, false, true, false];
    let kv_heads = [2usize, 1, 2, 1];
    let ffn_lens = [512usize, 512, 768, 768];
    for il in 0..layers {
        let hd = if is_swa[il] { 64 } else { 128 };
        let qw = 4 * hd; // 256 or 512
        let kvw = kv_heads[il] * hd; // 128
        let n_ff = ffn_lens[il];
        let s = (il as u64 + 1) * 1100;

        tensors.extend([
            TensorDef {
                name: format!("blk.{il}.attn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 1, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![width as u64, qw as u64],
                kind: 14,
                bytes: det_q6_k(s + 2, width * qw, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 3, hd, 0.9, 0.2),
            },
        ]);
        if il < 2 {
            tensors.push(TensorDef {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![width as u64, kvw as u64],
                kind: 14,
                bytes: det_q6_k(s + 4, width * kvw, 0.18),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.attn_v.weight"),
                dims: vec![width as u64, kvw as u64],
                kind: 14,
                bytes: det_q6_k(s + 5, width * kvw, 0.18),
            });
            tensors.push(TensorDef {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![hd as u64],
                kind: 0,
                bytes: det_pos_f32(s + 6, hd, 0.9, 0.2),
            });
        }
        tensors.extend([
            TensorDef {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![qw as u64, width as u64],
                kind: 14,
                bytes: det_q6_k(s + 7, qw * width, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.post_attention_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 8, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 9, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_gate.weight"),
                dims: vec![width as u64, n_ff as u64],
                kind: 12,
                bytes: det_q4_k(s + 10, width * n_ff, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_up.weight"),
                dims: vec![width as u64, n_ff as u64],
                kind: 12,
                bytes: det_q4_k(s + 11, width * n_ff, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.ffn_down.weight"),
                dims: vec![n_ff as u64, width as u64],
                kind: 14,
                bytes: det_q6_k(s + 12, n_ff * width, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.post_ffw_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 13, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.inp_gate.weight"),
                dims: vec![width as u64, d_ple as u64],
                kind: 12,
                bytes: det_q4_k(s + 14, width * d_ple, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.proj.weight"),
                dims: vec![d_ple as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 15, d_ple * width, 0.18),
            },
            TensorDef {
                name: format!("blk.{il}.post_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, width, 0.8, 0.3),
            },
            TensorDef {
                name: format!("blk.{il}.layer_output_scale.weight"),
                dims: vec![1],
                kind: 0,
                bytes: (0.4f32 + 0.1f32 * il as f32).to_le_bytes().to_vec(),
            },
        ]);
    }

    let total_gguf_weight_bytes: u64 = tensors.iter().map(|t| t.bytes.len() as u64).sum();
    let path = write_temp_gguf("gemma4-exp021-cudagraph-ple", &encode_gguf(&kvs, &tensors));
    let cfg = Config {
        context_tokens: 96,
        batch_tokens: 64,
        prefill_chunk: 64,
        threads: 2,
    };

    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut cuda = open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();

    // 1. Verify `per_layer_token_embd.weight` stays off-GPU!
    let mem = cuda.memory_usage().unwrap();
    let expected_gpu_weights = total_gguf_weight_bytes - ple_tok_len - 4 * 4; // minus 4 scalar layer_output_scale
    assert_eq!(
        mem.weights_allocated_bytes, expected_gpu_weights,
        "GPU weights_allocated_bytes must exclude deferred per_layer_token_embd.weight"
    );

    // 2. 20-token prefill check (exercises >16 multi-chunk `matvec_q6k_multi16`, `g4_matvec_q4k_multi16`, `g4_matvec_bf16_multi16`)
    let long_prompt: Vec<i32> = (0..20).map(|i| if i == 0 { 258 } else { 263 + (i % 40) }).collect();
    cpu.evaluate(&long_prompt, 0).unwrap();
    cuda.evaluate(&long_prompt, 0).unwrap();
    let (lp_abs, lp_cos, lp_cpu, lp_cuda) =
        vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
    assert!(lp_abs <= 1e-3, "20-tok prefill max_abs={lp_abs}");
    assert!(lp_cos >= 0.999999, "20-tok prefill cos={lp_cos}");
    assert_eq!(lp_cpu, lp_cuda);
    cpu.reset().unwrap();
    cuda.reset().unwrap();

    // 12-token prefill + 24 decode steps (crosses `sliding_window=6` AND `total=16->17`
    // `active_splits: 1->2` direct-write->split transition and `32->33` `2->3` transition!)
    let prompt: Vec<i32> = (0..12).map(|i| if i == 0 { 258 } else { 263 + (i % 40) }).collect();
    cpu.evaluate(&prompt, 0).unwrap();
    cuda.evaluate(&prompt, 0).unwrap();
    let (p_abs, p_cos, cpu_first, cuda_first) =
        vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
    assert!(p_abs <= 1e-3, "prefill max_abs={p_abs}");
    assert!(p_cos >= 0.999999, "prefill cos={p_cos}");
    assert_eq!(cpu_first, cuda_first);

    // 3. Multi-step logit parity (`evaluate` 1-token fused decode kernels) AND `CudaGraph` replay (`evaluate_for_sampling`)!
    let mut cuda_graph_arm =
        open_backend(&path, &cfg, default_cuda_opts(CudaMatmul::F32Tiled)).unwrap();
    cuda_graph_arm.evaluate_for_sampling(&prompt, 0).unwrap();
    assert_eq!(cuda_graph_arm.sample_greedy().unwrap(), cpu_first as i32);

    let mut next_tok = cpu_first as i32;
    for step in 0..24usize {
        let pos = (prompt.len() + step) as u32;
        cpu.evaluate(&[next_tok], pos).unwrap();
        cuda.evaluate(&[next_tok], pos).unwrap();
        cuda_graph_arm.evaluate_for_sampling(&[next_tok], pos).unwrap();

        let (da, dc, c_arg, g_arg) = vector_metrics(cpu.logits().unwrap(), cuda.logits().unwrap());
        let graph_tok = cuda_graph_arm.sample_greedy().unwrap();
        assert!(da <= 1e-3, "decode step {step} max_abs={da}");
        assert!(dc >= 0.999999, "decode step {step} cos={dc}");
        assert_eq!(c_arg, g_arg, "decode step {step} argmax mismatch");
        assert_eq!(
            graph_tok, c_arg as i32,
            "CudaGraph replay step {step} token mismatch"
        );
        next_tok = c_arg as i32;
    }

    // 4. Multi-slot (`slots = 2`) independent `CudaGraph` capture + interleaved replay isolation!
    let mut slot_opts = default_cuda_opts(CudaMatmul::F32Tiled);
    slot_opts.slots = 2;
    let mut slots_cuda = open_slot_backend(&path, &cfg, slot_opts).unwrap();
    assert_eq!(slots_cuda.slot_count(), 2);

    let prompt_b = [258i32, 270, 271, 272, 273];
    let mut cpu_a = ReferenceBackend::open(&path, &cfg).unwrap();
    let mut cpu_b = ReferenceBackend::open(&path, &cfg).unwrap();
    cpu_a.evaluate(&prompt, 0).unwrap();
    cpu_b.evaluate(&prompt_b, 0).unwrap();

    slots_cuda.select_slot(0).unwrap();
    slots_cuda.evaluate_for_sampling(&prompt, 0).unwrap();
    let mut tok_a = slots_cuda.sample_greedy().unwrap();

    slots_cuda.select_slot(1).unwrap();
    slots_cuda.evaluate_for_sampling(&prompt_b, 0).unwrap();
    let mut tok_b = slots_cuda.sample_greedy().unwrap();

    assert_eq!(tok_a, vector_metrics(cpu_a.logits().unwrap(), cpu_a.logits().unwrap()).2 as i32);
    assert_eq!(tok_b, vector_metrics(cpu_b.logits().unwrap(), cpu_b.logits().unwrap()).2 as i32);

    for step in 0..6usize {
        let pos_a = (prompt.len() + step) as u32;
        cpu_a.evaluate(&[tok_a], pos_a).unwrap();
        let exp_a = vector_metrics(cpu_a.logits().unwrap(), cpu_a.logits().unwrap()).2 as i32;

        slots_cuda.select_slot(0).unwrap();
        slots_cuda.evaluate_for_sampling(&[tok_a], pos_a).unwrap();
        tok_a = slots_cuda.sample_greedy().unwrap();
        assert_eq!(tok_a, exp_a, "slot 0 step {step} mismatch");

        let pos_b = (prompt_b.len() + step) as u32;
        cpu_b.evaluate(&[tok_b], pos_b).unwrap();
        let exp_b = vector_metrics(cpu_b.logits().unwrap(), cpu_b.logits().unwrap()).2 as i32;

        slots_cuda.select_slot(1).unwrap();
        slots_cuda.evaluate_for_sampling(&[tok_b], pos_b).unwrap();
        tok_b = slots_cuda.sample_greedy().unwrap();
        assert_eq!(tok_b, exp_b, "slot 1 step {step} mismatch");
    }

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

