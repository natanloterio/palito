#![cfg(feature = "cuda")]

use palito::{
    Config,
    backend::Backend,
    cpu::{CpuBackend, CpuOptions},
    cuda::{CudaBackend, CudaMatmul, CudaOptions, KvCacheType, open_backend},
    slots::{BatchOutput, RowSample, SampledPromptChunk, SlotBackend},
};
use std::{fs, path::PathBuf};

fn half_bits(val: f32) -> u16 {
    half::f16::from_f32(val).to_bits()
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

enum Kv {
    U32(u32),
    F32(f32),
    Str(&'static str),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
}

struct TDef {
    name: String,
    dims: Vec<u64>,
    kind: u32,
    bytes: Vec<u8>,
}

fn write_gguf(tag: &str, kvs: &[(&str, Kv)], tensors: &[TDef]) -> PathBuf {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut b, k);
        match v {
            Kv::U32(x) => {
                b.extend_from_slice(&4u32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            Kv::F32(x) => {
                b.extend_from_slice(&6u32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            Kv::Str(s) => {
                b.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut b, s);
            }
            Kv::StrArr(arr) => {
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&8u32.to_le_bytes());
                b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in arr {
                    push_str(&mut b, s);
                }
            }
            Kv::I32Arr(arr) => {
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&5u32.to_le_bytes());
                b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for x in arr {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    let mut off = 0u64;
    for t in tensors {
        push_str(&mut b, &t.name);
        b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&t.kind.to_le_bytes());
        b.extend_from_slice(&off.to_le_bytes());
        off = (off + t.bytes.len() as u64).div_ceil(32) * 32;
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for t in tensors {
        b.extend_from_slice(&t.bytes);
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    let dir = std::env::temp_dir().join(format!("palito-unlocks-{tag}-{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let path = dir.join("model.gguf");
    fs::write(&path, b).unwrap();
    path
}

fn det_iq4_xs(seed: u64, elems: usize) -> Vec<u8> {
    assert_eq!(elems % 256, 0);
    let mut s = seed ^ 0x1453_9876;
    let mut out = Vec::with_capacity((elems / 256) * 136);
    for _ in 0..(elems / 256) {
        out.extend_from_slice(&half_bits(0.002).to_le_bytes()); // f16 d
        out.extend_from_slice(&0x5555u16.to_le_bytes()); // scales_h
        out.extend_from_slice(&[0x31, 0x42, 0x53, 0x64]); // scales_l
        for _ in 0..128 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 56) as u8);
        }
    }
    out
}

fn det_mxfp4(seed: u64, elems: usize) -> Vec<u8> {
    assert_eq!(elems % 32, 0);
    let mut s = seed ^ 0x3939_1234;
    let mut out = Vec::with_capacity((elems / 32) * 17);
    for _ in 0..(elems / 32) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        out.push(123 + ((s >> 60) as u8 % 5)); // E8M0 exponent around 2^-4..2^0
        for _ in 0..16 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 56) as u8);
        }
    }
    out
}

fn det_f32_ones(n: usize) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (0.9f32 + 0.05 * ((i % 5) as f32)).to_le_bytes())
        .collect()
}

fn check_parity(cpu: &[f32], gpu: &[f32]) {
    let mut max_abs = 0.0f32;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in cpu.iter().zip(gpu.iter()) {
        max_abs = max_abs.max((a - b).abs());
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(max_abs <= 1e-4, "max_abs={max_abs}");
    assert!(cos >= 0.999999, "cos={cos}");
    let arg_c = cpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let arg_g = gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(arg_c, arg_g);
}

#[test]
fn yarn_rope_scaling_with_iq4_xs_and_mxfp4_cpu_vs_cuda_parity() {
    let width = 256usize;
    let hidden = 512usize;
    let vocab = 32usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let types = vec![1i32; vocab];

    let kvs = vec![
        ("general.architecture", Kv::Str("llama")),
        ("llama.context_length", Kv::U32(8192)),
        ("llama.embedding_length", Kv::U32(width as u32)),
        ("llama.feed_forward_length", Kv::U32(hidden as u32)),
        ("llama.block_count", Kv::U32(2)),
        ("llama.attention.head_count", Kv::U32(heads as u32)),
        ("llama.attention.head_count_kv", Kv::U32(kv_heads as u32)),
        ("llama.attention.layer_norm_rms_epsilon", Kv::F32(1e-5)),
        ("llama.rope.dimension_count", Kv::U32(head_dim as u32)),
        ("llama.rope.freq_base", Kv::F32(500_000.0)),
        ("llama.rope.scaling.type", Kv::Str("yarn")),
        ("llama.rope.scaling.factor", Kv::F32(4.0)),
        ("llama.rope.scaling.original_context_length", Kv::U32(2048)),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen2")),
        ("tokenizer.ggml.eos_token_id", Kv::U32((vocab - 1) as u32)),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.token_type", Kv::I32Arr(types)),
        ("tokenizer.ggml.merges", Kv::StrArr(vec![])),
    ];

    let mut tensors = vec![
        TDef { name: "token_embd.weight".into(), dims: vec![width as u64, vocab as u64], kind: 39, bytes: det_mxfp4(1, width * vocab) },
        TDef { name: "output_norm.weight".into(), dims: vec![width as u64], kind: 0, bytes: det_f32_ones(width) },
        TDef { name: "output.weight".into(), dims: vec![width as u64, vocab as u64], kind: 23, bytes: det_iq4_xs(2, width * vocab) },
    ];
    for il in 0..2usize {
        let s = (il as u64 + 1) * 100;
        let q_w = heads * head_dim;
        let kv_w = kv_heads * head_dim;
        tensors.extend([
            TDef { name: format!("blk.{il}.attn_norm.weight"), dims: vec![width as u64], kind: 0, bytes: det_f32_ones(width) },
            TDef { name: format!("blk.{il}.attn_q.weight"), dims: vec![width as u64, q_w as u64], kind: 23, bytes: det_iq4_xs(s + 1, width * q_w) },
            TDef { name: format!("blk.{il}.attn_k.weight"), dims: vec![width as u64, kv_w as u64], kind: 39, bytes: det_mxfp4(s + 2, width * kv_w) },
            TDef { name: format!("blk.{il}.attn_v.weight"), dims: vec![width as u64, kv_w as u64], kind: 39, bytes: det_mxfp4(s + 3, width * kv_w) },
            TDef { name: format!("blk.{il}.attn_output.weight"), dims: vec![q_w as u64, width as u64], kind: 23, bytes: det_iq4_xs(s + 4, q_w * width) },
            TDef { name: format!("blk.{il}.ffn_norm.weight"), dims: vec![width as u64], kind: 0, bytes: det_f32_ones(width) },
            TDef { name: format!("blk.{il}.ffn_gate.weight"), dims: vec![width as u64, hidden as u64], kind: 23, bytes: det_iq4_xs(s + 5, width * hidden) },
            TDef { name: format!("blk.{il}.ffn_up.weight"), dims: vec![width as u64, hidden as u64], kind: 39, bytes: det_mxfp4(s + 6, width * hidden) },
            TDef { name: format!("blk.{il}.ffn_down.weight"), dims: vec![hidden as u64, width as u64], kind: 39, bytes: det_mxfp4(s + 7, hidden * width) },
        ]);
    }

    let path = write_gguf("yarn-iq4xs-mxfp4", &kvs, &tensors);
    let cfg = Config { context_tokens: 128, batch_tokens: 32, prefill_chunk: 32, threads: 2 };
    let mut cpu = CpuBackend::open_with_options(&path, &cfg, CpuOptions::default()).unwrap();
    let mut gpu = open_backend(&path, &cfg, CudaOptions { matmul: CudaMatmul::F32, ..Default::default() }).unwrap();

    let prompt = [1, 2, 3, 4, 5, 6, 7];
    cpu.evaluate(&prompt, 0).unwrap();
    gpu.evaluate(&prompt, 0).unwrap();
    check_parity(cpu.logits().unwrap(), gpu.logits().unwrap());

    cpu.evaluate(&[8], 7).unwrap();
    gpu.evaluate(&[8], 7).unwrap();
    check_parity(cpu.logits().unwrap(), gpu.logits().unwrap());

    let _ = fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn wordpiece_and_nomic_bert_and_bert_bidirectional_embeddings() {
    let width = 64usize;
    let hidden = 128usize;
    let heads = 4usize;
    let vocab_strs: Vec<String> = vec![
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "un", "##known", "play", "##ing", ".",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let vocab = vocab_strs.len();
    let types = vec![3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1];

    let det_f32 = |seed: u64, n: usize| -> Vec<u8> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (((s >> 40) as i32 % 200) - 100) as f32 * 0.002;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    for (arch, is_nomic, pooling) in [("nomic-bert", true, 1u32), ("bert", false, 2u32)] {
        let kvs = vec![
            ("general.architecture", Kv::Str(arch)),
            (if is_nomic { "nomic-bert.context_length" } else { "bert.context_length" }, Kv::U32(64)),
            (if is_nomic { "nomic-bert.embedding_length" } else { "bert.embedding_length" }, Kv::U32(width as u32)),
            (if is_nomic { "nomic-bert.feed_forward_length" } else { "bert.feed_forward_length" }, Kv::U32(hidden as u32)),
            (if is_nomic { "nomic-bert.block_count" } else { "bert.block_count" }, Kv::U32(2)),
            (if is_nomic { "nomic-bert.attention.head_count" } else { "bert.attention.head_count" }, Kv::U32(heads as u32)),
            (if is_nomic { "nomic-bert.attention.layer_norm_epsilon" } else { "bert.attention.layer_norm_epsilon" }, Kv::F32(1e-12)),
            (if is_nomic { "nomic-bert.pooling_type" } else { "bert.pooling_type" }, Kv::U32(pooling)),
            ("tokenizer.ggml.model", Kv::Str("bert")),
            ("tokenizer.ggml.bos_token_id", Kv::U32(2)),
            ("tokenizer.ggml.sep_token_id", Kv::U32(3)),
            ("tokenizer.ggml.unknown_token_id", Kv::U32(1)),
            ("tokenizer.ggml.tokens", Kv::StrArr(vocab_strs.clone())),
            ("tokenizer.ggml.token_type", Kv::I32Arr(types.clone())),
        ];
        let mut tensors = vec![
            TDef { name: "token_embd.weight".into(), dims: vec![width as u64, vocab as u64], kind: 0, bytes: det_f32(1, width * vocab) },
            TDef { name: "token_types.weight".into(), dims: vec![width as u64, 2], kind: 0, bytes: det_f32(2, width * 2) },
            TDef { name: "token_embd_norm.weight".into(), dims: vec![width as u64], kind: 0, bytes: det_f32_ones(width) },
            TDef { name: "token_embd_norm.bias".into(), dims: vec![width as u64], kind: 0, bytes: det_f32(3, width) },
        ];
        if !is_nomic {
            tensors.push(TDef { name: "position_embd.weight".into(), dims: vec![width as u64, 64], kind: 0, bytes: det_f32(4, width * 64) });
        }
        for il in 0..2usize {
            let s = (il as u64 + 1) * 50;
            if is_nomic {
                tensors.push(TDef { name: format!("blk.{il}.attn_qkv.weight"), dims: vec![width as u64, (3 * width) as u64], kind: 0, bytes: det_f32(s + 1, width * 3 * width) });
                tensors.extend([
                    TDef { name: format!("blk.{il}.ffn_gate.weight"), dims: vec![width as u64, hidden as u64], kind: 0, bytes: det_f32(s + 5, width * hidden) },
                    TDef { name: format!("blk.{il}.ffn_up.weight"), dims: vec![width as u64, hidden as u64], kind: 0, bytes: det_f32(s + 6, width * hidden) },
                    TDef { name: format!("blk.{il}.ffn_down.weight"), dims: vec![hidden as u64, width as u64], kind: 0, bytes: det_f32(s + 7, hidden * width) },
                ]);
            } else {
                tensors.extend([
                    TDef { name: format!("blk.{il}.attn_q.weight"), dims: vec![width as u64, width as u64], kind: 0, bytes: det_f32(s + 1, width * width) },
                    TDef { name: format!("blk.{il}.attn_k.weight"), dims: vec![width as u64, width as u64], kind: 0, bytes: det_f32(s + 2, width * width) },
                    TDef { name: format!("blk.{il}.attn_v.weight"), dims: vec![width as u64, width as u64], kind: 0, bytes: det_f32(s + 3, width * width) },
                    TDef { name: format!("blk.{il}.ffn_up.weight"), dims: vec![width as u64, hidden as u64], kind: 0, bytes: det_f32(s + 5, width * hidden) },
                    TDef { name: format!("blk.{il}.ffn_down.weight"), dims: vec![hidden as u64, width as u64], kind: 0, bytes: det_f32(s + 6, hidden * width) },
                ]);
            }
            tensors.extend([
                TDef { name: format!("blk.{il}.attn_output.weight"), dims: vec![width as u64, width as u64], kind: 0, bytes: det_f32(s + 8, width * width) },
                TDef { name: format!("blk.{il}.attn_output_norm.weight"), dims: vec![width as u64], kind: 0, bytes: det_f32_ones(width) },
                TDef { name: format!("blk.{il}.attn_output_norm.bias"), dims: vec![width as u64], kind: 0, bytes: det_f32(s + 9, width) },
                TDef { name: format!("blk.{il}.layer_output_norm.weight"), dims: vec![width as u64], kind: 0, bytes: det_f32_ones(width) },
                TDef { name: format!("blk.{il}.layer_output_norm.bias"), dims: vec![width as u64], kind: 0, bytes: det_f32(s + 10, width) },
            ]);
        }

        let path = write_gguf(arch, &kvs, &tensors);
        let cfg = Config { context_tokens: 64, batch_tokens: 64, prefill_chunk: 64, threads: 2 };
        let mut be = palito::reference::ReferenceBackend::open(&path, &cfg).unwrap();
        let ids = be.tokenize("Hello, Playing!").unwrap();
        // [CLS]=2, "hello"=4, ","->[UNK]=1, "play"=8, "##ing"=9, "!"->[UNK]=1, [SEP]=3
        assert_eq!(ids, vec![2, 4, 1, 8, 9, 1, 3], "{arch} WordPiece ids={ids:?}");
        let emb = be.embed(&ids).unwrap();
        assert_eq!(emb.len(), width);
        let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "{arch} L2 norm={norm}");
        let emb2 = be.embed(&be.tokenize("World.").unwrap()).unwrap();
        assert_ne!(emb, emb2);
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}

/// Q4_K (`kind = 12`) super-blocks: 12 scale bytes, f16 `d` and `dmin`, 128 bytes of nibbles.
fn det_q4_k(seed: u64, elems: usize) -> Vec<u8> {
    assert_eq!(elems % 256, 0);
    let mut s = seed ^ 0x1212_4321;
    let mut out = Vec::with_capacity((elems / 256) * 144);
    for _ in 0..(elems / 256) {
        out.extend_from_slice(&[20u8; 4]); // scales 0-3
        out.extend_from_slice(&[20u8; 4]); // mins 0-3
        out.extend_from_slice(&[0x44u8; 4]); // low nibbles of scales and mins 4-7
        out.extend_from_slice(&half_bits(0.0008).to_le_bytes());
        out.extend_from_slice(&half_bits(0.006).to_le_bytes());
        for _ in 0..128 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 56) as u8);
        }
    }
    out
}

/// Q6_K (`kind = 14`) super-blocks: 192 bytes of codes, 16 scales, f16 `d`.
fn det_q6_k(seed: u64, elems: usize) -> Vec<u8> {
    assert_eq!(elems % 256, 0);
    let mut s = seed ^ 0x1414_8765;
    let mut out = Vec::with_capacity((elems / 256) * 210);
    for _ in 0..(elems / 256) {
        for _ in 0..192 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push((s >> 56) as u8);
        }
        out.extend_from_slice(&[20u8; 16]);
        out.extend_from_slice(&half_bits(0.0005).to_le_bytes());
    }
    out
}

fn det_f16(seed: u64, elems: usize) -> Vec<u8> {
    let mut s = seed ^ 0x0f16_0f16;
    (0..elems)
        .flat_map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            half_bits(((s >> 40) as i32 % 200 - 100) as f32 * 0.0004).to_le_bytes()
        })
        .collect()
}

/// Two-layer Qwen3 with the given kinds for `[q, k, v, output, gate, up, down]`.
fn write_qwen3(label: &str, kinds: [u32; 7]) -> PathBuf {
    let (width, hidden, vocab) = (1024usize, 1024usize, 32usize);
    let (heads, kv_heads, head_dim) = (8usize, 4usize, 128usize);
    let (q_w, kv_w) = (heads * head_dim, kv_heads * head_dim);
    let packed = |kind: u32, seed: u64, elems: usize| match kind {
        12 => det_q4_k(seed, elems),
        14 => det_q6_k(seed, elems),
        1 => det_f16(seed, elems),
        _ => unreachable!(),
    };
    let kvs = vec![
        ("general.architecture", Kv::Str("qwen3")),
        ("qwen3.context_length", Kv::U32(256)),
        ("qwen3.embedding_length", Kv::U32(width as u32)),
        ("qwen3.feed_forward_length", Kv::U32(hidden as u32)),
        ("qwen3.block_count", Kv::U32(2)),
        ("qwen3.attention.head_count", Kv::U32(heads as u32)),
        ("qwen3.attention.head_count_kv", Kv::U32(kv_heads as u32)),
        ("qwen3.attention.key_length", Kv::U32(head_dim as u32)),
        ("qwen3.attention.value_length", Kv::U32(head_dim as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("qwen3.rope.freq_base", Kv::F32(1_000_000.0)),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen2")),
        ("tokenizer.ggml.eos_token_id", Kv::U32((vocab - 1) as u32)),
        ("tokenizer.ggml.tokens", Kv::StrArr((0..vocab).map(|i| format!("t{i}")).collect())),
        ("tokenizer.ggml.token_type", Kv::I32Arr(vec![1; vocab])),
        ("tokenizer.ggml.merges", Kv::StrArr(vec![])),
    ];
    let norm = |name: String, n: usize| TDef { name, dims: vec![n as u64], kind: 0, bytes: det_f32_ones(n) };
    let matrix = |name: String, kind: u32, seed: u64, w: usize, rows: usize| TDef {
        name,
        dims: vec![w as u64, rows as u64],
        kind,
        bytes: packed(kind, seed, w * rows),
    };
    let mut tensors = vec![
        matrix("token_embd.weight".into(), 14, 1, width, vocab),
        norm("output_norm.weight".into(), width),
    ];
    for il in 0..2u64 {
        let blk = |suffix: &str| format!("blk.{il}.{suffix}.weight");
        let seed = (il + 1) * 100;
        tensors.extend([
            norm(blk("attn_norm"), width),
            norm(blk("attn_q_norm"), head_dim),
            norm(blk("attn_k_norm"), head_dim),
            norm(blk("ffn_norm"), width),
            matrix(blk("attn_q"), kinds[0], seed + 1, width, q_w),
            matrix(blk("attn_k"), kinds[1], seed + 2, width, kv_w),
            matrix(blk("attn_v"), kinds[2], seed + 3, width, kv_w),
            matrix(blk("attn_output"), kinds[3], seed + 4, q_w, width),
            matrix(blk("ffn_gate"), kinds[4], seed + 5, width, hidden),
            matrix(blk("ffn_up"), kinds[5], seed + 6, width, hidden),
            matrix(blk("ffn_down"), kinds[6], seed + 7, hidden, width),
        ]);
    }
    write_gguf(label, &kvs, &tensors)
}

fn assert_cosine(cpu: &[f32], gpu: &[f32], label: &str) {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in cpu.iter().zip(gpu) {
        dot += a as f64 * b as f64;
        na += a as f64 * a as f64;
        nb += b as f64 * b as f64;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos >= 0.999, "{label}: cos={cos}");
}

/// Q4_K_M files mix Q4_K and Q6_K inside one layer's Q/K/V and gate/up. Int8Fast stores
/// Q6_K as SoA on the device, which the fused mixed-kind kernels cannot read.
#[test]
fn int8_fast_decode_of_mixed_q4_k_and_q6_k_layers_matches_cpu() {
    // [q, k, v, output, gate, up, down]
    for (label, kinds) in [
        ("qwen3-q4_k_m", [12, 12, 14, 12, 12, 12, 14]),
        ("q6-first", [14, 12, 12, 12, 14, 12, 12]),
        ("mixed-up", [12, 14, 12, 14, 12, 14, 12]),
    ] {
        let path = write_qwen3(label, kinds);
        let cfg = Config { context_tokens: 64, batch_tokens: 32, prefill_chunk: 32, threads: 2 };
        let mut cpu = CpuBackend::open_with_options(&path, &cfg, CpuOptions::default()).unwrap();
        let mut gpu = open_backend(&path, &cfg, CudaOptions { matmul: CudaMatmul::Int8Fast, ..Default::default() }).unwrap();
        cpu.evaluate(&[1, 2, 3, 4, 5, 6, 7], 0).unwrap();
        gpu.evaluate(&[1, 2, 3, 4, 5, 6, 7], 0).unwrap();
        for (position, token) in [(7, 8), (8, 9)] {
            cpu.evaluate(&[token], position).unwrap();
            gpu.evaluate(&[token], position).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_cosine(cpu.logits().unwrap(), gpu.logits().unwrap(), &format!("{label} position {position}"));
        }
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}

/// `serve --parallel N` evaluates prompts with the generic slot prefill whenever the model
/// is not 4:1 GQA with 128-dim heads.
#[test]
fn generic_slot_prefill_matches_cpu() {
    for (label, kinds) in [
        ("slots-f16", [1; 7]),
        ("slots-q4_k", [12; 7]),
        ("slots-q4_k_m", [12, 12, 14, 12, 12, 12, 14]),
    ] {
        let path = write_qwen3(label, kinds);
        let cfg = Config { context_tokens: 256, batch_tokens: 256, prefill_chunk: 256, threads: 2 };
        let options = CudaOptions {
            matmul: CudaMatmul::Int8Fast,
            kv_cache: KvCacheType::F16,
            slots: 2,
            decode_graph: true,
            ..Default::default()
        };
        let mut gpu = CudaBackend::open(&path, &cfg, options).unwrap();
        assert!(gpu.prompt_batch_capacity() > 0, "{label}: slot prefill unsupported");
        // Row counts on both sides of every kernel's token tile.
        for lens in [[7usize, 3], [40, 33], [70, 60]] {
            let prompts = lens.map(|n| (0..n).map(|i| (i * 7 + n) as i32 % 31).collect::<Vec<i32>>());
            for (slot, prompt) in prompts.iter().enumerate() {
                gpu.restore_slot_prompt(slot, prompt).unwrap();
            }
            let chunks = [0, 1].map(|slot| SampledPromptChunk {
                slot,
                position: 0,
                tokens: &prompts[slot],
                sample: Some(RowSample::HostLogits),
            });
            let out = gpu.prefill_chunks_sampled(&chunks).unwrap_or_else(|e| panic!("{label} {lens:?}: {e}"));
            for (slot, prompt) in prompts.iter().enumerate() {
                let what = format!("{label} {lens:?} slot {slot}");
                let Some(BatchOutput::Logits(prefill)) = &out[slot] else {
                    panic!("{what}: no logits");
                };
                let mut cpu = CpuBackend::open_with_options(&path, &cfg, CpuOptions::default()).unwrap();
                cpu.evaluate(prompt, 0).unwrap();
                assert_cosine(cpu.logits().unwrap(), prefill, &format!("{what} prefill"));
                // The next token reads the K/V the prefill wrote.
                cpu.evaluate(&[5], prompt.len() as u32).unwrap();
                gpu.select_slot(slot).unwrap();
                gpu.evaluate(&[5], prompt.len() as u32).unwrap();
                assert_cosine(cpu.logits().unwrap(), gpu.logits().unwrap(), &format!("{what} decode"));
            }
            for slot in 0..2 {
                gpu.abandon_slot(slot).unwrap();
            }
        }
        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
