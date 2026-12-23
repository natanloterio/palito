#![cfg(feature = "cuda")]

//! Cycle 19 (`exp-019-ollama-wave4-qwen4-nemotron-inkling`) comprehensive synthetic
//! validation suite covering:
//! 1. `general.architecture = "nemotron_h_moe"` (`nemotron-3.5-lightning:30b`):
//!    heterogeneous Mamba-2 SSM (`Q5_0`, `k=4` conv + bias, grouped RMSNorm) + NoPE GQA
//!    (batched + Split-K decode) + `ReLU^2` biased-sigmoid routed MoE (`Q5_0`/`Q8_0`/`BF16`)
//!    + `ReLU^2` shared expert + `nextn_predict_layers=1` skip + `"pixtral"` tokenizer +
//!    Nemotron Jinja chat template + 2-slot `SlotBackend`.
//! 2. `general.architecture = "inkling2_loop"` (`inkling-2-mini`):
//!    3-pass looped `[2, 4)` core across 10 distinct KV & ShortConv state slots, cross-pass
//!    `loop_msg_query` depth mix + low-rank `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`,
//!    dynamic & static `k=4` ShortConv, QK/Rel L2 `clip` + active `tau(pos)` log-scale,
//!    learned `attn_rel_bias` + token-dependent `attn_sink_proj` NoPE attention (batched +
//!    Split-K decode), Block-2 attention residuals, `IQ4_NL` (`kind=20`) **Situ** MoE,
//!    `vocab_size_unpadded` crop + `final_logit_softcapping=30.0`, `"inkling2"` tokenizer +
//!    `tojson(sort_keys=true, separators=(",", ":"))` chat template + reset/replay.
//! 3. `general.architecture = "qwen4exp"` (`qwen4`):
//!    lazy `pread` `Q5_0` `per_layer_token_embd.weight` 3-gram PLE gather (including mid-prompt
//!    `ple.eos_token_id` window reset!), `F16` `ple_conv1d` (`k=4, dil=3`) + signed-sqrt gate,
//!    4-stream Low-Rank Hyper-Connections (`hc_count=4`), GQA-DeltaNet (`k_heads=2, v_heads=4`)
//!    with **`sigmoid(z)`** output gate, Query-Sparse Attention (`QSA`) Lightning Indexer
//!    (`BF16` `indexer.{q,k}_proj`, `compress_ratio=4, top_k=8`) tested at BOTH `seq_len < top_k`
//!    AND `seq_len > top_k`, `Q4_K`/`Q6_K` routed + sigmoid-shared MoE, `nextn_predict_layers=1`
//!    skip, `"qwen4"` tokenizer + Qwen4 Jinja template (`messages + [none]`) + 2-slot `SlotBackend`.

use palito::{
    Config,
    backend::Backend,
    chat::{ChatTemplate, Message},
    cuda::{CudaMatmul, CudaOptions, KvCacheType, open_backend, open_slot_backend},
    reference::ReferenceBackend,
    tokenizer::Tokenizer,
};
use std::{fs, path::PathBuf};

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

fn bf16_bits(val: f32) -> u16 {
    (val.to_bits() >> 16) as u16
}

enum KvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    U32Arr(Vec<u32>),
    U64Arr(Vec<u64>),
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
            KvVal::U64Arr(arr) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&10u32.to_le_bytes());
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

fn det_bf16(seed: u64, count: usize, scale: f32) -> Vec<u8> {
    let mut s = seed ^ 0xbf16_cafe_babe_1234;
    let mut bytes = Vec::with_capacity(count * 2);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(7);
        let unit = (((s >> 40) as i32) - (1 << 23)) as f32 / ((1 << 23) as f32);
        bytes.extend_from_slice(&bf16_bits(unit * scale).to_le_bytes());
    }
    bytes
}

fn det_q5_0(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(32));
    let mut s = seed ^ 0x5500_aaaa_5555_1234;
    let blocks = elements / 32;
    let mut out = Vec::with_capacity(blocks * 22);
    let d_bits = half_bits(scale / 16.0).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d_bits);
        for _ in 0..20 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(13);
            out.push((s >> 56) as u8);
        }
    }
    out
}

fn det_q8_0(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(32));
    let mut s = seed ^ 0x8800_1122_3344_5566;
    let blocks = elements / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    let d_bits = half_bits(scale / 127.0).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d_bits);
        for _ in 0..32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(17);
            out.push((s >> 56) as u8);
        }
    }
    out
}

fn det_iq4_nl(seed: u64, elements: usize, scale: f32) -> Vec<u8> {
    assert!(elements.is_multiple_of(32));
    let mut s = seed ^ 0x2020_beef_4321_9999;
    let blocks = elements / 32;
    let mut out = Vec::with_capacity(blocks * 18);
    let d_bits = half_bits(scale / 127.0).to_le_bytes();
    for _ in 0..blocks {
        out.extend_from_slice(&d_bits);
        for _ in 0..16 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(19);
            out.push((s >> 56) as u8);
        }
    }
    out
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

fn gpt2_vocab_with_specials(
    specials: &[(&str, i32)],
) -> (Vec<String>, Vec<i32>, Vec<String>, usize) {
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

fn assert_logit_parity(label: &str, cpu: &[f32], gpu: &[f32]) {
    assert_eq!(cpu.len(), gpu.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut c_best = (0usize, f32::NEG_INFINITY);
    let mut g_best = (0usize, f32::NEG_INFINITY);
    for (i, (&x, &y)) in cpu.iter().zip(gpu).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "{label}: non-finite at {i}: {x} vs {y}"
        );
        max_abs = max_abs.max((x - y).abs());
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        if x > c_best.1 {
            c_best = (i, x);
        }
        if y > g_best.1 {
            g_best = (i, y);
        }
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    assert!(
        max_abs <= 0.01,
        "{label}: max_abs_err {max_abs} > 0.01 (cpu_top={} gpu_top={})",
        c_best.0,
        g_best.0
    );
    assert!(cos >= 0.99999, "{label}: cosine {cos} < 0.99999");
    assert_eq!(
        c_best.0, g_best.0,
        "{label}: greedy argmax mismatch cpu={} ({}) vs gpu={} ({})",
        c_best.0, c_best.1, g_best.0, g_best.1
    );
}

fn temp_gguf_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("palito-wave4-{name}-{}.gguf", std::process::id()))
}

fn kernel_cache_dir() -> Option<PathBuf> {
    let dir = std::env::temp_dir().join("palito-wave4-kernel-cache");
    let _ = fs::create_dir_all(&dir);
    Some(dir)
}

#[test]
fn synthetic_nemotron_h_moe_heterogeneous_mamba2_nope_relu2_q5_bf16_and_slots_parity() {
    let specials = [
        ("<s>", 3),
        ("</s>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
    ];
    let (tokens, types, merges, vocab) = gpt2_vocab_with_specials(&specials);
    let bos_id = tokens.iter().position(|t| t == "<s>").unwrap() as u32;
    let eos_id = tokens.iter().position(|t| t == "<|im_end|>").unwrap() as u32;

    // 4 trunk blocks + 1 MTP nextn block (`block_count = 5`, `nextn_predict_layers = 1`):
    // - Layer 0: Mamba-2 SSM (`head_count_kv=0, ffn=0`)
    // - Layer 1: ReLU^2 MoE (`head_count_kv=0, ffn=64`) with `Q5_0` `up_exps` + `Q8_0` `down_exps` + `BF16` `shared_up`
    // - Layer 2: NoPE GQA Attention (`head_count_kv=2, ffn=0`)
    // - Layer 3: Mamba-2 SSM (`head_count_kv=0, ffn=0`)
    // - Layer 4: skipped MTP block (`nextn`)
    let width = 256usize;
    let heads = 4usize;
    let head_dim = 64usize;
    let d_conv = 4usize;
    let d_inner = 256usize;
    let d_state = 64usize;
    let n_ssm_head = 8usize;
    let n_group = 2usize;
    let conv_dim = d_inner + 2 * n_group * d_state; // 512
    let d_in_proj = d_inner + conv_dim + n_ssm_head; // 776
    let n_expert = 8usize;
    let n_expert_used = 3usize;
    let n_ff_exp = 64usize;
    let n_ff_shexp = 64usize;

    let nemo_template = "{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n' if enable_thinking else '<|im_start|>assistant\\n<think></think>' }}{% endif %}";

    let kvs = vec![
        ("general.architecture", KvVal::Str("nemotron_h_moe".into())),
        ("nemotron_h_moe.block_count", KvVal::U32(5)),
        ("nemotron_h_moe.nextn_predict_layers", KvVal::U32(1)),
        ("nemotron_h_moe.context_length", KvVal::U32(512)),
        ("nemotron_h_moe.embedding_length", KvVal::U32(width as u32)),
        ("nemotron_h_moe.vocab_size", KvVal::U32(vocab as u32)),
        ("nemotron_h_moe.attention.head_count", KvVal::U32(heads as u32)),
        (
            "nemotron_h_moe.attention.head_count_kv",
            KvVal::U32Arr(vec![0, 0, 2, 0, 2]),
        ),
        (
            "nemotron_h_moe.attention.key_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "nemotron_h_moe.attention.value_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "nemotron_h_moe.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-5),
        ),
        (
            "nemotron_h_moe.feed_forward_length",
            KvVal::U32Arr(vec![0, n_ff_exp as u32, 0, 0, n_ff_exp as u32]),
        ),
        ("nemotron_h_moe.ssm.conv_kernel", KvVal::U32(d_conv as u32)),
        ("nemotron_h_moe.ssm.inner_size", KvVal::U32(d_inner as u32)),
        ("nemotron_h_moe.ssm.state_size", KvVal::U32(d_state as u32)),
        (
            "nemotron_h_moe.ssm.time_step_rank",
            KvVal::U32(n_ssm_head as u32),
        ),
        ("nemotron_h_moe.ssm.group_count", KvVal::U32(n_group as u32)),
        ("nemotron_h_moe.expert_count", KvVal::U32(n_expert as u32)),
        (
            "nemotron_h_moe.expert_used_count",
            KvVal::U32(n_expert_used as u32),
        ),
        (
            "nemotron_h_moe.expert_feed_forward_length",
            KvVal::U32(n_ff_exp as u32),
        ),
        (
            "nemotron_h_moe.expert_shared_feed_forward_length",
            KvVal::U32(n_ff_shexp as u32),
        ),
        ("nemotron_h_moe.expert_weights_norm", KvVal::Bool(true)),
        ("nemotron_h_moe.expert_weights_scale", KvVal::F32(2.5)),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("pixtral".into())),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.add_eos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(bos_id)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.chat_template", KvVal::Str(nemo_template.into())),
    ];

    let mut tdefs = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 6, // Q5_0
            bytes: det_q5_0(101, width * vocab, 0.25),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(102, width, 0.8, 0.4),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 8, // Q8_0
            bytes: det_q8_0(103, width * vocab, 0.25),
        },
    ];

    let add_mamba2 = |tdefs: &mut Vec<TensorDef>, il: usize, seed: u64| {
        tdefs.push(TensorDef {
            name: format!("blk.{il}.attn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(seed + 1, width, 0.8, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_in.weight"),
            dims: vec![width as u64, d_in_proj as u64],
            kind: 6, // Q5_0
            bytes: det_q5_0(seed + 2, width * d_in_proj, 0.2),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_conv1d.weight"),
            dims: vec![d_conv as u64, conv_dim as u64],
            kind: 0,
            bytes: det_f32(seed + 3, d_conv * conv_dim, 0.2),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_conv1d.bias"),
            dims: vec![conv_dim as u64],
            kind: 0,
            bytes: det_f32(seed + 4, conv_dim, 0.05),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_dt.bias"),
            dims: vec![n_ssm_head as u64],
            kind: 0,
            bytes: det_f32(seed + 5, n_ssm_head, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_a"),
            dims: vec![1, n_ssm_head as u64],
            kind: 0,
            bytes: det_neg_f32(seed + 6, n_ssm_head, 0.8),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_d"),
            dims: vec![1, n_ssm_head as u64],
            kind: 0,
            bytes: det_pos_f32(seed + 7, n_ssm_head, 0.1, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_norm.weight"),
            dims: vec![(d_inner / n_group) as u64, n_group as u64],
            kind: 0,
            bytes: det_pos_f32(seed + 8, d_inner, 0.8, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ssm_out.weight"),
            dims: vec![d_inner as u64, width as u64],
            kind: 12, // Q4_K
            bytes: det_q4_k(seed + 9, d_inner * width, 0.2),
        });
    };

    add_mamba2(&mut tdefs, 0, 200);

    // Layer 1: ReLU^2 MoE
    tdefs.push(TensorDef {
        name: "blk.1.attn_norm.weight".into(),
        dims: vec![width as u64],
        kind: 0,
        bytes: det_pos_f32(301, width, 0.8, 0.4),
    });
    tdefs.push(TensorDef {
        name: "blk.1.ffn_gate_inp.weight".into(),
        dims: vec![width as u64, n_expert as u64],
        kind: 30, // BF16 router
        bytes: det_bf16(302, width * n_expert, 0.5),
    });
    tdefs.push(TensorDef {
        name: "blk.1.exp_probs_b.bias".into(),
        dims: vec![n_expert as u64],
        kind: 0,
        bytes: det_f32(303, n_expert, 0.15),
    });
    tdefs.push(TensorDef {
        name: "blk.1.ffn_up_exps.weight".into(),
        dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
        kind: 6, // Q5_0
        bytes: det_q5_0(304, width * n_ff_exp * n_expert, 0.25),
    });
    tdefs.push(TensorDef {
        name: "blk.1.ffn_down_exps.weight".into(),
        dims: vec![n_ff_exp as u64, width as u64, n_expert as u64],
        kind: 8, // Q8_0
        bytes: det_q8_0(305, n_ff_exp * width * n_expert, 0.25),
    });
    tdefs.push(TensorDef {
        name: "blk.1.ffn_up_shexp.weight".into(),
        dims: vec![width as u64, n_ff_shexp as u64],
        kind: 30, // BF16
        bytes: det_bf16(306, width * n_ff_shexp, 0.2),
    });
    tdefs.push(TensorDef {
        name: "blk.1.ffn_down_shexp.weight".into(),
        dims: vec![n_ff_shexp as u64, width as u64],
        kind: 6, // Q5_0
        bytes: det_q5_0(307, n_ff_shexp * width, 0.2),
    });

    // Layer 2: NoPE GQA Attention
    let q_w = heads * head_dim;
    let kv_w = 2 * head_dim;
    tdefs.push(TensorDef {
        name: "blk.2.attn_norm.weight".into(),
        dims: vec![width as u64],
        kind: 0,
        bytes: det_pos_f32(401, width, 0.8, 0.4),
    });
    tdefs.push(TensorDef {
        name: "blk.2.attn_q.weight".into(),
        dims: vec![width as u64, q_w as u64],
        kind: 6,
        bytes: det_q5_0(402, width * q_w, 0.25),
    });
    tdefs.push(TensorDef {
        name: "blk.2.attn_k.weight".into(),
        dims: vec![width as u64, kv_w as u64],
        kind: 6,
        bytes: det_q5_0(403, width * kv_w, 0.25),
    });
    tdefs.push(TensorDef {
        name: "blk.2.attn_v.weight".into(),
        dims: vec![width as u64, kv_w as u64],
        kind: 8,
        bytes: det_q8_0(404, width * kv_w, 0.25),
    });
    tdefs.push(TensorDef {
        name: "blk.2.attn_output.weight".into(),
        dims: vec![q_w as u64, width as u64],
        kind: 12,
        bytes: det_q4_k(405, q_w * width, 0.25),
    });

    add_mamba2(&mut tdefs, 3, 500);

    // Layer 4: trailing MTP block (must be cleanly skipped!)
    tdefs.push(TensorDef {
        name: "blk.4.nextn.enorm.weight".into(),
        dims: vec![width as u64],
        kind: 0,
        bytes: det_pos_f32(601, width, 1.0, 0.0),
    });

    let path = temp_gguf_path("nemotron-h-moe");
    fs::write(&path, encode_gguf(&kvs, &tdefs)).unwrap();

    // Verify tokenizer & chat template
    let tok = Tokenizer::open(&path).unwrap();
    let tpl = ChatTemplate::from_model(&path, None, false).unwrap();
    let rendered = tpl.render(&[Message::user("Hi 1234!")], true).unwrap();
    assert!(rendered.contains("<|im_start|>user\nHi 1234!<|im_end|>"));
    let prompt_ids = tok.tokenize(&rendered).unwrap();
    assert!(prompt_ids.len() >= 18, "prompt len={} should exceed Split-K threshold 16", prompt_ids.len());

    let cfg = Config {
        context_tokens: 128,
        batch_tokens: 64,
        prefill_chunk: 8,
        threads: 2,
    };
    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    assert!(cpu.is_eog(eos_id as i32));
    cpu.evaluate(&prompt_ids, 0).unwrap();
    let cpu_prefill = cpu.logits().unwrap().to_vec();
    let step1_tok = cpu.sample_greedy().unwrap();
    cpu.evaluate(&[step1_tok], prompt_ids.len() as u32).unwrap();
    let cpu_decode1 = cpu.logits().unwrap().to_vec();
    let step2_tok = cpu.sample_greedy().unwrap();

    for matmul in [CudaMatmul::F32, CudaMatmul::F32Tiled] {
        let mut gpu = open_backend(
            &path,
            &cfg,
            CudaOptions {
                matmul,
                kv_cache: KvCacheType::F32,
                ..Default::default()
            },
        )
        .unwrap();
        gpu.evaluate(&prompt_ids, 0).unwrap();
        assert_logit_parity(
            &format!("nemotron_h_moe prefill ({matmul:?})"),
            &cpu_prefill,
            gpu.logits().unwrap(),
        );
        gpu.evaluate(&[step1_tok], prompt_ids.len() as u32).unwrap();
        assert_logit_parity(
            &format!("nemotron_h_moe decode ({matmul:?})"),
            &cpu_decode1,
            gpu.logits().unwrap(),
        );

        // Device argmax (`evaluate_for_sampling`) + reset/replay check!
        gpu.reset().unwrap();
        gpu.evaluate(&prompt_ids, 0).unwrap();
        assert_logit_parity(
            &format!("nemotron_h_moe replay ({matmul:?})"),
            &cpu_prefill,
            gpu.logits().unwrap(),
        );
        gpu.evaluate_for_sampling(&[step1_tok], prompt_ids.len() as u32)
            .unwrap();
        assert_eq!(gpu.sample_greedy().unwrap(), step2_tok);
    }

    // Embedding parity + 2-slot SlotBackend isolation
    let cpu_emb = cpu.embed(&prompt_ids[..6]).unwrap();
    let mut slots = open_slot_backend(
        &path,
        &cfg,
        CudaOptions {
            matmul: CudaMatmul::F32Tiled,
            slots: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let gpu_emb = slots.embed(&prompt_ids[..6]).unwrap();
    assert_logit_parity("nemotron_h_moe embed", &cpu_emb, &gpu_emb);

    slots.select_slot(0).unwrap();
    slots.evaluate(&prompt_ids[..8], 0).unwrap();
    slots.select_slot(1).unwrap();
    slots.evaluate(&[5, 6, 7], 0).unwrap();
    slots.select_slot(0).unwrap();
    slots.evaluate(&prompt_ids[8..], 8).unwrap();
    assert_logit_parity("nemotron_h_moe slot0 resume", &cpu_prefill, slots.logits().unwrap());

    // Verify native F16, Q8_0, and Walsh-Hadamard Q4_0 KV cache on NemotronHCuda!
    let f32_kv = open_backend(
        &path,
        &cfg,
        CudaOptions {
            matmul: CudaMatmul::F32,
            kv_cache: palito::cuda::KvCacheType::F32,
            ..Default::default()
        },
    )
    .unwrap()
    .memory_usage()
    .unwrap()
    .kv_allocated_bytes;
    for (kv_ty, min_cos) in [
        (palito::cuda::KvCacheType::F16, 0.99999f64),
        (palito::cuda::KvCacheType::Q8_0, 0.9995f64),
        (palito::cuda::KvCacheType::Q4_0, 0.985f64),
    ] {
        let mut q_gpu = open_backend(
            &path,
            &cfg,
            CudaOptions {
                matmul: CudaMatmul::Int8Fast,
                kv_cache: kv_ty,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            q_gpu.memory_usage().unwrap().kv_allocated_bytes < f32_kv,
            "{kv_ty:?} must shrink NemotronH KV VRAM"
        );
        q_gpu.evaluate(&prompt_ids, 0).unwrap();
        let g = q_gpu.logits().unwrap();
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in cpu_prefill.iter().zip(g.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos >= min_cos, "{kv_ty:?} nemotron_h cosine {cos} < {min_cos}");
    }

    let _ = fs::remove_file(&path);
}

#[test]
fn synthetic_inkling2_loop_3pass_48slots_dynamic_shortconv_situ_iq4nl_and_replay_parity() {
    let specials = [
        ("<|endoftext|>", 3),
        ("<|message_user|>", 3),
        ("<|message_model|>", 3),
        ("<|message_system|>", 3),
        ("<|content_text|>", 3),
        ("<|content_thinking|>", 3),
        ("<|end_message|>", 3),
        ("<|content_model_end_sampling|>", 3),
    ];
    let (mut tokens, mut types, merges, vocab_unpadded) = gpt2_vocab_with_specials(&specials);
    let eos_id = tokens
        .iter()
        .position(|t| t == "<|content_model_end_sampling|>")
        .unwrap() as u32;
    let end_msg_id = tokens.iter().position(|t| t == "<|end_message|>").unwrap() as i32;
    let vocab_padded = vocab_unpadded + 32;
    let _ = (&mut tokens, &mut types);

    // 6 physical layers, `attn_res.block_size = 2`, `loop = [2, 4)` x 3 passes -> 10 state slots!
    // Pattern `[T, F, T, F, T, F]` exercises SWA + full-attention inside prelude, looped core, and coda!
    let width = 128usize;
    let n_phys = 6usize;
    let core_start = 2usize;
    let core_end = 4usize;
    let n_passes = 3usize;
    let gate_rank = 16usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 32usize;
    let q_w = heads * head_dim; // 128
    let kv_w = kv_heads * head_dim; // 64
    let n_rel = 8usize;
    let swa_window = 6usize;
    let rel_extent = 16usize;
    let n_conv = 4usize;
    let n_expert = 8usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 64usize;
    let is_swa = vec![true, false, true, false, true, false];

    let ink_template = r#"{%- set spec = {"b": 2, "a": 1} | tojson(sort_keys=true, separators=(",", ":")) -%}
{%- for message in messages -%}
{%- if message.role == "user" -%}{{- "<|message_user|><|content_text|>" ~ message.content ~ spec ~ "<|end_message|>" -}}{%- endif -%}
{%- endfor -%}"#;

    let kvs = vec![
        ("general.architecture", KvVal::Str("inkling2_loop".into())),
        ("inkling2_loop.block_count", KvVal::U32(n_phys as u32)),
        ("inkling2_loop.context_length", KvVal::U32(512)),
        ("inkling2_loop.embedding_length", KvVal::U32(width as u32)),
        ("inkling2_loop.vocab_size", KvVal::U32(vocab_padded as u32)),
        (
            "inkling2_loop.vocab_size_unpadded",
            KvVal::U32(vocab_unpadded as u32),
        ),
        (
            "inkling2_loop.attention.head_count",
            KvVal::U32Arr(vec![heads as u32; n_phys]),
        ),
        (
            "inkling2_loop.attention.head_count_kv",
            KvVal::U32Arr(vec![kv_heads as u32; n_phys]),
        ),
        (
            "inkling2_loop.attention.key_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "inkling2_loop.attention.value_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "inkling2_loop.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-6),
        ),
        ("inkling2_loop.attention.qk_clip", KvVal::F32(4.0)),
        (
            "inkling2_loop.attention.relative_length",
            KvVal::U32(n_rel as u32),
        ),
        (
            "inkling2_loop.attention.relative_extent",
            KvVal::U32(rel_extent as u32),
        ),
        ("inkling2_loop.attention.relative_clip", KvVal::F32(3.0)),
        ("inkling2_loop.attention.log_scale_floor", KvVal::U32(4)),
        ("inkling2_loop.attention.log_scale_alpha", KvVal::F32(0.15)),
        (
            "inkling2_loop.attention.sliding_window",
            KvVal::U32(swa_window as u32),
        ),
        (
            "inkling2_loop.attention.sliding_window_pattern",
            KvVal::BoolArr(is_swa.clone()),
        ),
        ("inkling2_loop.attn_res.block_size", KvVal::U32(2)),
        ("inkling2_loop.shortconv.l_cache", KvVal::U32(n_conv as u32)),
        ("inkling2_loop.loop.start", KvVal::U32(core_start as u32)),
        ("inkling2_loop.loop.end", KvVal::U32(core_end as u32)),
        ("inkling2_loop.loop.count", KvVal::U32(n_passes as u32)),
        ("inkling2_loop.loop.gate_rank", KvVal::U32(gate_rank as u32)),
        ("inkling2_loop.loop.varying", KvVal::Bool(false)),
        ("inkling2_loop.expert_count", KvVal::U32(n_expert as u32)),
        (
            "inkling2_loop.expert_used_count",
            KvVal::U32(n_expert_used as u32),
        ),
        (
            "inkling2_loop.expert_feed_forward_length",
            KvVal::U32(n_ff_exp as u32),
        ),
        ("inkling2_loop.expert_weights_scale", KvVal::F32(8.0)),
        ("inkling2_loop.activation.situ_beta", KvVal::F32(4.0)),
        (
            "inkling2_loop.activation.situ_linear_beta",
            KvVal::F32(25.0),
        ),
        ("inkling2_loop.final_logit_softcapping", KvVal::F32(30.0)),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("inkling2".into())),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.add_eos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.eot_token_id", KvVal::U32(eos_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.chat_template", KvVal::Str(ink_template.into())),
    ];

    let mut tdefs = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab_padded as u64],
            kind: 8,
            bytes: det_q8_0(701, width * vocab_padded, 0.3),
        },
        TensorDef {
            name: "token_embd_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(702, width, 0.8, 0.4),
        },
        TensorDef {
            name: "output_res_query.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_f32(703, width, 0.3),
        },
        TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(704, width, 0.8, 0.4),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab_padded as u64],
            kind: 8,
            bytes: det_q8_0(705, width * vocab_padded, 0.5),
        },
    ];

    for i in 0..n_phys {
        let s = 1000 + (i as u64) * 50;
        let swa = is_swa[i];
        let ext = if swa { swa_window } else { rel_extent };
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_q.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 8,
            bytes: det_q8_0(s + 1, width * q_w, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_k.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 8,
            bytes: det_q8_0(s + 2, width * kv_w, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_v.weight"),
            dims: vec![width as u64, kv_w as u64],
            kind: 8,
            bytes: det_q8_0(s + 3, width * kv_w, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_output.weight"),
            dims: vec![q_w as u64, width as u64],
            kind: 8,
            bytes: det_q8_0(s + 4, q_w * width, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_gate.weight"),
            dims: vec![width as u64, q_w as u64],
            kind: 8,
            bytes: det_q8_0(s + 5, width * q_w, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_q_clip.weight"),
            dims: vec![head_dim as u64, heads as u64],
            kind: 0,
            bytes: det_pos_f32(s + 6, head_dim * heads, 0.8, 0.8),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_sink_proj.weight"),
            dims: vec![width as u64, heads as u64],
            kind: 8,
            bytes: det_q8_0(s + 7, width * heads, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_rel.weight"),
            dims: vec![width as u64, (n_rel * heads) as u64],
            kind: 8,
            bytes: det_q8_0(s + 8, width * n_rel * heads, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_rel_bias.weight"),
            dims: vec![n_rel as u64, ext as u64],
            kind: 0,
            bytes: det_f32(s + 9, n_rel * ext, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_rel_clip.weight"),
            dims: vec![n_rel as u64, heads as u64],
            kind: 0,
            bytes: det_pos_f32(s + 10, n_rel * heads, 0.7, 0.8),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_k_conv.weight"),
            dims: vec![n_conv as u64, kv_w as u64],
            kind: 0,
            bytes: det_f32(s + 11, n_conv * kv_w, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_v_conv.weight"),
            dims: vec![n_conv as u64, kv_w as u64],
            kind: 0,
            bytes: det_f32(s + 12, n_conv * kv_w, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.attn_post_conv.weight"),
            dims: vec![n_conv as u64, width as u64],
            kind: 0,
            bytes: det_f32(s + 13, n_conv * width, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.ffn_post_conv.weight"),
            dims: vec![n_conv as u64, width as u64],
            kind: 0,
            bytes: det_f32(s + 14, n_conv * width, 0.25),
        });

        if swa {
            tdefs.push(TensorDef {
                name: format!("blk.{i}.attn_norm.weight"),
                dims: vec![width as u64],
                kind: 0,
                bytes: det_pos_f32(s + 15, width, 0.8, 0.4),
            });
        } else {
            for (k_idx, nm) in ["q", "k", "v"].iter().enumerate() {
                tdefs.push(TensorDef {
                    name: format!("blk.{i}.attn_{nm}_inp_norm.weight"),
                    dims: vec![width as u64],
                    kind: 0,
                    bytes: det_pos_f32(s + 16 + k_idx as u64, width, 0.8, 0.4),
                });
            }
            for (k_idx, nm) in ["k", "v"].iter().enumerate() {
                tdefs.push(TensorDef {
                    name: format!("blk.{i}.attn_{nm}_conv_proj.weight"),
                    dims: vec![width as u64, (n_conv * kv_heads) as u64],
                    kind: 8,
                    bytes: det_q8_0(s + 20 + k_idx as u64, width * n_conv * kv_heads, 0.3),
                });
            }
        }

        if i > 0 {
            tdefs.push(TensorDef {
                name: format!("blk.{i}.attn_res_query.weight"),
                dims: if swa {
                    vec![width as u64]
                } else {
                    vec![width as u64, 3]
                },
                kind: 0,
                bytes: det_f32(s + 22, width * if swa { 1 } else { 3 }, 0.3),
            });
        }
        tdefs.push(TensorDef {
            name: format!("blk.{i}.ffn_res_query.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_f32(s + 23, width, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.ffn_norm.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_pos_f32(s + 24, width, 0.8, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.ffn_gate_inp.weight"),
            dims: vec![width as u64, n_expert as u64],
            kind: 0,
            bytes: det_f32(s + 25, width * n_expert, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.exp_probs_b.bias"),
            dims: vec![n_expert as u64],
            kind: 0,
            bytes: det_f32(s + 26, n_expert, 0.1),
        });
        // Use `IQ4_NL` (`kind = 20`) on layers `0..5` and `Q8_0` (`kind = 8`) on layer `5` (just like real `inkling-2-mini`!)
        let exp_kind = if i < 5 { 20u32 } else { 8u32 };
        tdefs.push(TensorDef {
            name: format!("blk.{i}.ffn_gate_up_exps.weight"),
            dims: vec![width as u64, (2 * n_ff_exp) as u64, n_expert as u64],
            kind: exp_kind,
            bytes: if exp_kind == 20 {
                det_iq4_nl(s + 27, width * 2 * n_ff_exp * n_expert, 0.3)
            } else {
                det_q8_0(s + 27, width * 2 * n_ff_exp * n_expert, 0.3)
            },
        });
        tdefs.push(TensorDef {
            name: format!("blk.{i}.ffn_down_exps.weight"),
            dims: vec![n_ff_exp as u64, width as u64, n_expert as u64],
            kind: exp_kind,
            bytes: if exp_kind == 20 {
                det_iq4_nl(s + 28, n_ff_exp * width * n_expert, 0.3)
            } else {
                det_q8_0(s + 28, n_ff_exp * width * n_expert, 0.3)
            },
        });

        if (core_start..core_end).contains(&i) {
            tdefs.push(TensorDef {
                name: format!("blk.{i}.loop_msg_query.weight"),
                dims: vec![width as u64, 4],
                kind: 0,
                bytes: det_f32(s + 30, width * 4, 0.3),
            });
            for (c_idx, tag) in ["q", "k", "v", "ffn"].iter().enumerate() {
                let cs = s + 31 + (c_idx as u64) * 3;
                tdefs.push(TensorDef {
                    name: format!("blk.{i}.loop_{tag}_ctrl_down.weight"),
                    dims: vec![(2 * width) as u64, gate_rank as u64],
                    kind: 0,
                    bytes: det_f32(cs, 2 * width * gate_rank, 0.25),
                });
                tdefs.push(TensorDef {
                    name: format!("blk.{i}.loop_{tag}_ctrl_gain.weight"),
                    dims: vec![gate_rank as u64, width as u64],
                    kind: 0,
                    bytes: det_f32(cs + 1, gate_rank * width, 0.25),
                });
                tdefs.push(TensorDef {
                    name: format!("blk.{i}.loop_{tag}_ctrl_forget.weight"),
                    dims: vec![gate_rank as u64, width as u64],
                    kind: 0,
                    bytes: det_f32(cs + 2, gate_rank * width, 0.25),
                });
            }
        }
    }

    let path = temp_gguf_path("inkling2-loop");
    fs::write(&path, encode_gguf(&kvs, &tdefs)).unwrap();

    let tok = Tokenizer::open(&path).unwrap();
    let tpl = ChatTemplate::from_model(&path, None, false).unwrap();
    let rendered = tpl.render(&[Message::user("Test 987654")], true).unwrap();
    assert!(
        rendered.contains(r#"{"a":1,"b":2}"#),
        "tojson(sort_keys=true, separators=(',',':')) failed: {rendered}"
    );
    let prompt_ids = tok.tokenize(&rendered).unwrap();
    assert!(prompt_ids.len() >= 18, "prompt len={} should exercise Split-K + SWA + rel_extent", prompt_ids.len());

    let cfg = Config {
        context_tokens: 128,
        batch_tokens: 64,
        prefill_chunk: 7,
        threads: 2,
    };
    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    assert_eq!(cpu.info().vocab_tokens as usize, vocab_unpadded);
    assert!(cpu.is_eog(eos_id as i32));
    assert!(
        !cpu.is_eog(end_msg_id),
        "<|end_message|> separates thinking from answer and must NOT be EOG!"
    );

    cpu.evaluate(&prompt_ids, 0).unwrap();
    let cpu_prefill = cpu.logits().unwrap().to_vec();
    assert_eq!(cpu_prefill.len(), vocab_unpadded);
    let next1 = cpu.sample_greedy().unwrap();
    cpu.evaluate(&[next1], prompt_ids.len() as u32).unwrap();
    let cpu_decode1 = cpu.logits().unwrap().to_vec();
    let next2 = cpu.sample_greedy().unwrap();
    cpu.evaluate(&[next2], (prompt_ids.len() + 1) as u32)
        .unwrap();
    let cpu_decode2 = cpu.logits().unwrap().to_vec();

    // CPU reset/replay across all 10 3-pass loop slots
    cpu.reset().unwrap();
    cpu.evaluate(&prompt_ids, 0).unwrap();
    assert_logit_parity("inkling2_loop cpu reset/replay", &cpu_prefill, cpu.logits().unwrap());

    for matmul in [CudaMatmul::F32, CudaMatmul::F32Tiled] {
        let mut gpu = open_backend(
            &path,
            &cfg,
            CudaOptions {
                matmul,
                kv_cache: KvCacheType::F32,
                ..Default::default()
            },
        )
        .unwrap();
        gpu.evaluate(&prompt_ids, 0).unwrap();
        assert_logit_parity(
            &format!("inkling2_loop prefill ({matmul:?})"),
            &cpu_prefill,
            gpu.logits().unwrap(),
        );
        gpu.evaluate(&[next1], prompt_ids.len() as u32).unwrap();
        assert_logit_parity(
            &format!("inkling2_loop decode1 ({matmul:?})"),
            &cpu_decode1,
            gpu.logits().unwrap(),
        );
        gpu.evaluate(&[next2], (prompt_ids.len() + 1) as u32)
            .unwrap();
        assert_logit_parity(
            &format!("inkling2_loop decode2 ({matmul:?})"),
            &cpu_decode2,
            gpu.logits().unwrap(),
        );

        // GPU reset/replay across all 3-pass ShortConv & KV state slots!
        gpu.reset().unwrap();
        gpu.evaluate(&prompt_ids, 0).unwrap();
        assert_logit_parity(
            &format!("inkling2_loop gpu reset/replay ({matmul:?})"),
            &cpu_prefill,
            gpu.logits().unwrap(),
        );
    }

    let _ = fs::remove_file(&path);
}

#[test]
fn synthetic_qwen4exp_lazy_pread_ple_hc4_gdn_sigmoid_and_qsa_sub_and_super_topk_parity() {
    let specials = [
        ("<|endoftext|>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|image_pad|>", 3),
        ("<think>", 3),
        ("</think>", 3),
    ];
    let (tokens, types, merges, vocab) = gpt2_vocab_with_specials(&specials);
    let pad_eos_id = tokens.iter().position(|t| t == "<|endoftext|>").unwrap() as u32;
    let im_end_id = tokens.iter().position(|t| t == "<|im_end|>").unwrap() as u32;
    let img_id = tokens.iter().position(|t| t == "<|image_pad|>").unwrap() as u32;

    // 4 trunk blocks + 1 MTP nextn block (`block_count = 5`, `nextn_predict_layers = 1`):
    // - Layers 0, 1, 2: GQA-DeltaNet (`k_heads=2, v_heads=4, state_dim=64`), with PLE on Layer 1!
    // - Layer 3: Full QSA Attention (`compress_ratio=4, top_k=8` -> `max_pools = 2`!)
    // - Layer 4: skipped MTP block (`nextn`)
    let width = 256usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let hc_dim = hc * width; // 1024
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 32usize;
    let idx_heads = 4usize;
    let idx_dim = 64usize;
    let idx_top_k = 8usize; // `max_pools = 8 / 4 = 2`!
    let kpool = 4usize;

    let k_heads = 2usize;
    let v_heads = 4usize;
    let state_dim = 64usize;
    let inner = v_heads * state_dim; // 256
    let conv_ch = 2 * k_heads * state_dim + inner; // 512

    let ple_ngram = 3usize;
    let ple_h_per = 4usize;
    let ple_n_heads = 8usize;
    let ple_head_dim = 32usize; // multiple of 32 for Q5_0!
    let ple_emb_dim = ple_n_heads * ple_head_dim; // 256
    let ple_head_vocab: Vec<u64> = vec![127, 131, 137, 139, 149, 151, 157, 163];
    let mut ple_offsets = Vec::with_capacity(ple_n_heads);
    let mut cur_off = 0u64;
    for &sz in &ple_head_vocab {
        ple_offsets.push(cur_off);
        cur_off += sz;
    }
    let ple_total_rows = (cur_off as usize) + 16;

    let n_expert = 8usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 256usize;
    let n_ff_shexp = 256usize;

    let qwen4_template = r#"{%- set order = namespace(messages=[]) -%}
{%- for message in messages + [none] -%}
{%- if message is not none -%}{%- set order.messages = order.messages + [message] -%}{%- endif -%}
{%- endfor -%}
{{- '<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n' -}}
{%- for message in order.messages -%}
{{- '<|im_start|>' + message.get('role') + '\n' + message.get('content') + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- endif -%}"#;

    let kvs = vec![
        ("general.architecture", KvVal::Str("qwen4exp".into())),
        ("qwen4exp.block_count", KvVal::U32(5)),
        ("qwen4exp.nextn_predict_layers", KvVal::U32(1)),
        ("qwen4exp.context_length", KvVal::U32(512)),
        ("qwen4exp.embedding_length", KvVal::U32(width as u32)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            KvVal::U32(ple_head_dim as u32),
        ),
        ("qwen4exp.hyper_connection.count", KvVal::U32(hc as u32)),
        (
            "qwen4exp.hyper_connection.low_rank",
            KvVal::U32(hc_lr as u32),
        ),
        (
            "qwen4exp.attention.recurrent_layers",
            KvVal::BoolArr(vec![true, true, true, false, false]),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            KvVal::U32Arr(vec![0, 0, 0, kpool as u32, kpool as u32]),
        ),
        ("qwen4exp.attention.head_count", KvVal::U32(heads as u32)),
        (
            "qwen4exp.attention.head_count_kv",
            KvVal::U32(kv_heads as u32),
        ),
        ("qwen4exp.attention.key_length", KvVal::U32(head_dim as u32)),
        (
            "qwen4exp.attention.value_length",
            KvVal::U32(head_dim as u32),
        ),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-6),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            KvVal::U32(idx_heads as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            KvVal::U32(idx_dim as u32),
        ),
        (
            "qwen4exp.attention.indexer.top_k",
            KvVal::U32(idx_top_k as u32),
        ),
        (
            "qwen4exp.rope.dimension_count",
            KvVal::U32(rotary_dim as u32),
        ),
        (
            "qwen4exp.rope.dimension_sections",
            KvVal::U32Arr(vec![6, 5, 5, 0]),
        ),
        ("qwen4exp.rope.freq_base", KvVal::F32(10_000_000.0)),
        ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ssm.group_count", KvVal::U32(k_heads as u32)),
        ("qwen4exp.ssm.time_step_rank", KvVal::U32(v_heads as u32)),
        ("qwen4exp.ssm.state_size", KvVal::U32(state_dim as u32)),
        ("qwen4exp.ssm.inner_size", KvVal::U32(inner as u32)),
        ("qwen4exp.ple.layers", KvVal::U32Arr(vec![1])),
        ("qwen4exp.ple.ngram_size", KvVal::U32(ple_ngram as u32)),
        (
            "qwen4exp.ple.heads_per_ngram",
            KvVal::U32(ple_h_per as u32),
        ),
        ("qwen4exp.ple.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ple.eos_token_id", KvVal::U32(pad_eos_id)),
        ("qwen4exp.ple.image_token_id", KvVal::U32(img_id)),
        (
            "qwen4exp.ple.layer_multipliers",
            KvVal::U64Arr(vec![23703573157769, 20109073645365, 8052911324071]),
        ),
        ("qwen4exp.ple.head_offsets", KvVal::U64Arr(ple_offsets)),
        (
            "qwen4exp.ple.head_vocab_sizes",
            KvVal::U64Arr(ple_head_vocab),
        ),
        ("qwen4exp.expert_count", KvVal::U32(n_expert as u32)),
        (
            "qwen4exp.expert_used_count",
            KvVal::U32(n_expert_used as u32),
        ),
        (
            "qwen4exp.expert_feed_forward_length",
            KvVal::U32(n_ff_exp as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            KvVal::U32(n_ff_shexp as u32),
        ),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("qwen4".into())),
        ("tokenizer.ggml.add_bos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.add_eos_token", KvVal::Bool(false)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(im_end_id)),
        ("tokenizer.ggml.padding_token_id", KvVal::U32(pad_eos_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
        ("tokenizer.chat_template", KvVal::Str(qwen4_template.into())),
    ];

    let mut tdefs = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 12, // Q4_K
            bytes: det_q4_k(2001, width * vocab, 0.3),
        },
        TensorDef {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![ple_head_dim as u64, ple_total_rows as u64],
            kind: 6, // Q5_0 (exact match to real `ollama:qwen4`!)
            bytes: det_q5_0(2002, ple_head_dim * ple_total_rows, 0.35),
        },
        TensorDef {
            name: "output_hc_norm.weight".into(),
            dims: vec![hc_dim as u64],
            kind: 0,
            bytes: det_pos_f32(2003, hc_dim, 0.8, 0.4),
        },
        TensorDef {
            name: "output_hc_down.weight".into(),
            dims: vec![hc_dim as u64, hc_lr as u64],
            kind: 12,
            bytes: det_q4_k(2004, hc_dim * hc_lr, 0.3),
        },
        TensorDef {
            name: "output_hc_up.weight".into(),
            dims: vec![hc_lr as u64, hc_dim as u64],
            kind: 6,
            bytes: det_q5_0(2005, hc_lr * hc_dim, 0.3),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14, // Q6_K
            bytes: det_q6_k(2006, width * vocab, 0.35),
        },
    ];

    for il in 0..4usize {
        let s = 3000 + (il as u64) * 50;
        for (ti, tag) in ["attn", "ffn"].iter().enumerate() {
            let ts = s + (ti as u64) * 5;
            tdefs.push(TensorDef {
                name: format!("blk.{il}.hc_{tag}_norm.weight"),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(ts + 1, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.hc_{tag}_down_inject.weight"),
                dims: vec![hc_dim as u64, (hc_lr + hc) as u64],
                kind: 12,
                bytes: det_q4_k(ts + 2, hc_dim * (hc_lr + hc), 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.hc_{tag}_up.weight"),
                dims: vec![hc_lr as u64, hc_dim as u64],
                kind: 6,
                bytes: det_q5_0(ts + 3, hc_lr * hc_dim, 0.3),
            });
        }

        if il < 3 {
            // GQA-DeltaNet layer
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_qkv_gate.weight"),
                dims: vec![width as u64, (conv_ch + inner) as u64],
                kind: 14,
                bytes: det_q6_k(s + 11, width * (conv_ch + inner), 0.25),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_beta_alpha.weight"),
                dims: vec![width as u64, (2 * v_heads) as u64],
                kind: 12,
                bytes: det_q4_k(s + 12, width * 2 * v_heads, 0.25),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_conv1d.weight"),
                dims: vec![4, conv_ch as u64],
                kind: 0,
                bytes: det_f32(s + 13, 4 * conv_ch, 0.25),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_dt.bias"),
                dims: vec![v_heads as u64],
                kind: 0,
                bytes: det_f32(s + 14, v_heads, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_a"),
                dims: vec![v_heads as u64],
                kind: 0,
                bytes: det_neg_f32(s + 15, v_heads, 0.8),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_norm.weight"),
                dims: vec![state_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, state_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_out.weight"),
                dims: vec![inner as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 17, inner * width, 0.25),
            });
        } else {
            // QSA Full-Attention layer (`il == 3`)
            let q_w = heads * head_dim;
            let kv_w = kv_heads * head_dim;
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![width as u64, (2 * q_w) as u64],
                kind: 12,
                bytes: det_q4_k(s + 11, width * 2 * q_w, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![width as u64, kv_w as u64],
                kind: 12,
                bytes: det_q4_k(s + 12, width * kv_w, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_v.weight"),
                dims: vec![width as u64, kv_w as u64],
                kind: 14,
                bytes: det_q6_k(s + 13, width * kv_w, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![q_w as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 14, q_w * width, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![head_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 15, head_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![head_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, head_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.q_proj.weight"),
                dims: vec![width as u64, (idx_heads * idx_dim) as u64],
                kind: 30, // BF16 (exact match to real `ollama:qwen4`!)
                bytes: det_bf16(s + 17, width * idx_heads * idx_dim, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.k_proj.weight"),
                dims: vec![width as u64, idx_dim as u64],
                kind: 30, // BF16
                bytes: det_bf16(s + 18, width * idx_dim, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.q_norm.weight"),
                dims: vec![idx_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 19, idx_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.k_norm.weight"),
                dims: vec![idx_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 20, idx_dim, 0.8, 0.4),
            });
        }

        if il == 1 {
            // PLE tensors (`ple_conv1d.weight` is `kind = 1` F16, exact match to real `ollama:qwen4`!)
            tdefs.push(TensorDef {
                name: "blk.1.ple_key.weight".into(),
                dims: vec![ple_emb_dim as u64, hc_dim as u64],
                kind: 12,
                bytes: det_q4_k(s + 21, ple_emb_dim * hc_dim, 0.3),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_value.weight".into(),
                dims: vec![ple_emb_dim as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 22, ple_emb_dim * width, 0.3),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_norm_key.weight".into(),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 23, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_norm_query.weight".into(),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 24, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_norm_conv.weight".into(),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 25, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_conv1d.weight".into(),
                dims: vec![4, hc_dim as u64],
                kind: 1, // F16!
                bytes: det_f16(s + 26, 4 * hc_dim, 0.3),
            });
        }

        // MoE + sigmoid-gated shared expert
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_inp.weight"),
            dims: vec![width as u64, n_expert as u64],
            kind: 0,
            bytes: det_f32(s + 30, width * n_expert, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_exps.weight"),
            dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
            kind: 12,
            bytes: det_q4_k(s + 31, width * n_ff_exp * n_expert, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_up_exps.weight"),
            dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
            kind: 12,
            bytes: det_q4_k(s + 32, width * n_ff_exp * n_expert, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_down_exps.weight"),
            dims: vec![n_ff_exp as u64, width as u64, n_expert as u64],
            kind: 14,
            bytes: det_q6_k(s + 33, n_ff_exp * width * n_expert, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_f32(s + 34, width, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_shexp.weight"),
            dims: vec![width as u64, n_ff_shexp as u64],
            kind: 12,
            bytes: det_q4_k(s + 35, width * n_ff_shexp, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_up_shexp.weight"),
            dims: vec![width as u64, n_ff_shexp as u64],
            kind: 12,
            bytes: det_q4_k(s + 36, width * n_ff_shexp, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_down_shexp.weight"),
            dims: vec![n_ff_shexp as u64, width as u64],
            kind: 14,
            bytes: det_q6_k(s + 37, n_ff_shexp * width, 0.25),
        });
    }

    // Trailing MTP block `blk.4.*` (must be skipped cleanly!)
    tdefs.push(TensorDef {
        name: "blk.4.nextn.enorm.weight".into(),
        dims: vec![width as u64],
        kind: 0,
        bytes: det_pos_f32(4001, width, 1.0, 0.0),
    });
    tdefs.push(TensorDef {
        name: "blk.4.nextn.hnorm.weight".into(),
        dims: vec![hc_dim as u64],
        kind: 0,
        bytes: det_pos_f32(4002, hc_dim, 1.0, 0.0),
    });

    let path = temp_gguf_path("qwen4exp");
    fs::write(&path, encode_gguf(&kvs, &tdefs)).unwrap();

    // Verify `"qwen4"` tokenizer + Qwen4 Jinja template (`messages + [none]`, `message.get(...)`)
    let tok = Tokenizer::open(&path).unwrap();
    let tpl = ChatTemplate::from_model(&path, None, false).unwrap();
    let rendered = tpl.render(&[Message::user("Paris")], true).unwrap();
    assert!(rendered.contains("Reasoning effort is set to high."));
    assert!(rendered.contains("<|im_start|>user\nParis<|im_end|>"));
    let _ = tok.tokenize(&rendered).unwrap();

    let cfg = Config {
        context_tokens: 128,
        batch_tokens: 64,
        prefill_chunk: 6,
        threads: 2,
    };

    // Sequence specifically crafted to test:
    // 1. `sub_topk`: `6` tokens (`< top_k = 8`, 1 pool of 4 + 2 tail tokens), containing `pad_eos_id`
    //    at index 2 to exercise the PLE 3-gram EOS window-reset rule AND `dil = 3` conv!
    // 2. `super_topk_batch`: append `9` more tokens -> total `15` tokens (`> top_k = 8`: 3 complete
    //    pools of 4 > `max_pools = 2` + 3 incomplete tail tokens -> active QSA top-2 pool selection!)
    // 3. `super_topk_decode`: single-token decode steps at `pos = 15, 16, 17` (`4` complete pools > `max_pools = 2`!)
    let sub_topk = vec![10, 11, pad_eos_id as i32, 12, 13, 14];
    let super_ext = vec![15, 16, 17, 18, 19, 20, 21, 22, 23];

    let mut cpu = ReferenceBackend::open(&path, &cfg).unwrap();
    assert!(cpu.is_eog(im_end_id as i32));
    assert!(cpu.is_eog(pad_eos_id as i32));

    cpu.evaluate(&sub_topk, 0).unwrap();
    let cpu_sub = cpu.logits().unwrap().to_vec();

    cpu.evaluate(&super_ext, sub_topk.len() as u32).unwrap();
    let cpu_super = cpu.logits().unwrap().to_vec();
    let dec1_tok = cpu.sample_greedy().unwrap();

    let pos_dec1 = (sub_topk.len() + super_ext.len()) as u32; // pos = 15 (completes pool #3!)
    cpu.evaluate(&[dec1_tok], pos_dec1).unwrap();
    let cpu_dec1 = cpu.logits().unwrap().to_vec();
    let dec2_tok = cpu.sample_greedy().unwrap();

    cpu.evaluate(&[dec2_tok], pos_dec1 + 1).unwrap();
    let cpu_dec2 = cpu.logits().unwrap().to_vec();

    let ple_table_bytes = (ple_head_dim * ple_total_rows / 32 * 22) as u64;

    for matmul in [CudaMatmul::F32, CudaMatmul::F32Tiled] {
        let mut gpu = open_backend(
            &path,
            &cfg,
            CudaOptions {
                matmul,
                kv_cache: KvCacheType::F32,
                ..Default::default()
            },
        )
        .unwrap();

        // Confirm `per_layer_token_embd.weight` was NOT uploaded into GPU VRAM!
        let mem = gpu.memory_usage().unwrap();
        assert!(
            mem.weights_allocated_bytes + ple_table_bytes <= gpu.info().weight_bytes,
            "per_layer_token_embd.weight must remain off-GPU (gpu_weights={}, ple={}, file={})",
            mem.weights_allocated_bytes,
            ple_table_bytes,
            gpu.info().weight_bytes
        );

        // Regime 1: `seq_len = 6 < top_k = 8`
        gpu.evaluate(&sub_topk, 0).unwrap();
        assert_logit_parity(
            &format!("qwen4exp seq_len < top_k ({matmul:?})"),
            &cpu_sub,
            gpu.logits().unwrap(),
        );

        // Regime 2: `seq_len = 15 > top_k = 8` (chunked prefill crossing pool boundaries + active QSA top-k!)
        gpu.evaluate(&super_ext, sub_topk.len() as u32).unwrap();
        assert_logit_parity(
            &format!("qwen4exp seq_len > top_k batch ({matmul:?})"),
            &cpu_super,
            gpu.logits().unwrap(),
        );

        // Regime 3: single-token decode completing pool #3 (`pos = 15`) and with tail (`pos = 16`)
        gpu.evaluate(&[dec1_tok], pos_dec1).unwrap();
        assert_logit_parity(
            &format!("qwen4exp seq_len > top_k decode1 ({matmul:?})"),
            &cpu_dec1,
            gpu.logits().unwrap(),
        );
        gpu.evaluate(&[dec2_tok], pos_dec1 + 1).unwrap();
        assert_logit_parity(
            &format!("qwen4exp seq_len > top_k decode2 ({matmul:?})"),
            &cpu_dec2,
            gpu.logits().unwrap(),
        );

        // Reset + single-shot 15-token replay check (proving chunked == single-shot and PLE/GDN/QSA reset cleanly!)
        gpu.reset().unwrap();
        let mut all15 = sub_topk.clone();
        all15.extend_from_slice(&super_ext);
        gpu.evaluate(&all15, 0).unwrap();
        assert_logit_parity(
            &format!("qwen4exp reset + full15 replay ({matmul:?})"),
            &cpu_super,
            gpu.logits().unwrap(),
        );
    }

    // 2-slot SlotBackend isolation on `qwen4exp` (independent PLE `tok_history` + `ple_conv_hist` + GDN + QSA!)
    let mut slots = open_slot_backend(
        &path,
        &cfg,
        CudaOptions {
            matmul: CudaMatmul::F32Tiled,
            slots: 2,
            kernel_cache_dir: kernel_cache_dir(),
            ..Default::default()
        },
    )
    .unwrap();
    slots.select_slot(0).unwrap();
    slots.evaluate(&sub_topk, 0).unwrap();
    slots.select_slot(1).unwrap();
    slots.evaluate(&[30, 31, 32, 33, 34], 0).unwrap();
    slots.select_slot(0).unwrap();
    slots.evaluate(&super_ext, sub_topk.len() as u32).unwrap();
    assert_logit_parity(
        "qwen4exp slot0 resume after slot1",
        &cpu_super,
        slots.logits().unwrap(),
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn wave4_audit_schemas_and_real_chat_templates_verified() {
    let audit_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("results/palito-scientist/ollama-recent-gguf-audit.json"));
    if let Some(p) = audit_path.filter(|p| p.is_file()) {
        let raw = fs::read_to_string(&p).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let models = doc["models"].as_array().unwrap();
        for (want_model, want_arch, want_pre) in [
            ("inkling-2-mini", "inkling2_loop", "inkling2"),
            ("nemotron-3.5-lightning", "nemotron_h_moe", "pixtral"),
            ("qwen4", "qwen4exp", "qwen4"),
        ] {
            let entry = models
                .iter()
                .find(|m| m["model"].as_str() == Some(want_model))
                .unwrap_or_else(|| panic!("missing {want_model} in audit JSON"));
            assert_eq!(entry["general.architecture"].as_str(), Some(want_arch));
            assert_eq!(
                entry["metadata"]["tokenizer.ggml.pre"].as_str(),
                Some(want_pre)
            );
        }
    }

    // Verify MiniJinja renders tool + reasoning + generation-tag constructs of all 3 Wave-4 dialects
    let qwen4_tpl = ChatTemplate::new(
        r#"{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set effort = 'high' if enable_thinking else 'off' -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- set order = namespace(messages=[]) -%}
{%- for message in messages + [none] -%}
    {%- if message is not none -%}{%- set order.messages = order.messages + [message] -%}{%- endif -%}
{%- endfor -%}
{%- for message in order.messages -%}
    {%- if message.get('role') == 'user' -%}
        {{- '<|im_start|>user\n' + message.get('content') + '<|im_end|>\n' -}}
    {%- elif message.get('role') == 'assistant' -%}
        {{- '<|im_start|>assistant\n' -}}{%- generation -%}{{- '<think></think>' + message.get('content') + '<|im_end|>' -}}{%- endgeneration -%}{{- '\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}"#,
        "",
        "<|im_end|>",
    )
    .unwrap();
    let r_on = qwen4_tpl
        .render_thinking(
            &[
                Message::user("What is 2+2?"),
                Message::assistant("4"),
                Message::user("And 3+3?"),
            ],
            true,
            true,
        )
        .unwrap();
    assert!(r_on.ends_with("<|im_start|>assistant\n<think>"));
    let r_off = qwen4_tpl
        .render_thinking(&[Message::user("Quick")], true, false)
        .unwrap();
    assert!(r_off.ends_with("<|im_start|>assistant\n<think></think>"));
}

fn read_vm_rss_bytes() -> u64 {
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
#[ignore]
fn validate_real_wave4_model_from_env() {
    use palito::{Executor, GenerationMode};

    let model_path = PathBuf::from(
        std::env::var("PALITO_WAVE4_MODEL_PATH").expect("set PALITO_WAVE4_MODEL_PATH"),
    );
    let context_tokens: u32 = std::env::var("PALITO_WAVE4_CONTEXT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);

    let cfg_cuda = Config {
        context_tokens,
        batch_tokens: context_tokens.min(512),
        prefill_chunk: context_tokens.min(128),
        threads: 16,
    };

    // 1. Open streaming CUDA backend ALONE first so VmRSS measures pure streaming Host RSS!
    let gpu = open_backend(
        &model_path,
        &cfg_cuda,
        CudaOptions {
            matmul: CudaMatmul::F32Tiled,
            kv_cache: KvCacheType::F32,
            kernel_cache_dir: kernel_cache_dir(),
            ..Default::default()
        },
    )
    .expect("open streaming CUDA backend");

    let rss_bytes = read_vm_rss_bytes();
    let rss_mib = rss_bytes as f64 / (1024.0 * 1024.0);
    let mem = gpu.memory_usage().expect("CUDA memory usage");
    let info = gpu.info().clone();

    let prompt_tokens = gpu
        .tokenize("The capital of France is")
        .expect("tokenize parity prompt");
    let parity_prompt: Vec<i32> = if prompt_tokens.len() >= 5 {
        prompt_tokens[..5].to_vec()
    } else {
        prompt_tokens
    };

    // Capture exact CUDA logits for 2 steps (`prefill` + `decode1`)
    let mut gpu = gpu;
    gpu.evaluate(&parity_prompt, 0).expect("gpu prefill");
    let gpu_prefill_logits = gpu.logits().unwrap().to_vec();
    let gpu_t1 = gpu.sample_greedy().unwrap();
    let pos1 = parity_prompt.len() as u32;
    gpu.evaluate(&[gpu_t1], pos1).expect("gpu decode 1");
    let gpu_decode_logits = gpu.logits().unwrap().to_vec();
    gpu.reset().expect("gpu reset before benchmark");

    // Warmup + pure decode throughput (`32` decode steps -> 33 total generated tokens)
    let mut exec = Executor::new(gpu, cfg_cuda.clone()).expect("Executor::new");
    let _warm = exec
        .generate(&parity_prompt, 4, GenerationMode::FixedLength)
        .expect("CUDA warmup");
    let sample = exec
        .generate(&parity_prompt, 33, GenerationMode::FixedLength)
        .expect("CUDA decode benchmark");
    let ttft_ms = sample.ttft_ns as f64 / 1e6;
    let pure_decode_tok_s = if sample.decode_ns > 0 && sample.decode_steps > 0 {
        (sample.decode_steps as f64) / (sample.decode_ns as f64 * 1e-9)
    } else {
        0.0
    };
    drop(exec);

    // 2. Open CPU ReferenceBackend (16 threads) and compare against saved CUDA logits!
    let mut cpu = ReferenceBackend::open(&model_path, &cfg_cuda).expect("open ReferenceBackend");
    cpu.evaluate(&parity_prompt, 0).expect("cpu prefill");

    let metrics = |a: &[f32], b: &[f32]| -> (f32, f64, usize, usize) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut ab = (0usize, f32::NEG_INFINITY);
        let mut bb = (0usize, f32::NEG_INFINITY);
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(x.is_finite() && y.is_finite());
            max_abs = max_abs.max((x - y).abs());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
            if x > ab.1 {
                ab = (i, x);
            }
            if y > bb.1 {
                bb = (i, y);
            }
        }
        (max_abs, dot / (na.sqrt() * nb.sqrt()), ab.0, bb.0)
    };

    let (pre_err, pre_cos, cpu_t1, gpu_t1_idx) =
        metrics(cpu.logits().unwrap(), &gpu_prefill_logits);
    assert_eq!(gpu_t1_idx as i32, gpu_t1);
    cpu.evaluate(&[cpu_t1 as i32], pos1).expect("cpu decode 1");
    let (dec_err, dec_cos, cpu_t2, gpu_t2) = metrics(cpu.logits().unwrap(), &gpu_decode_logits);

    let greedy_match = cpu_t1 == gpu_t1_idx && cpu_t2 == gpu_t2;
    let worst_err = pre_err.max(dec_err);
    let min_cos = pre_cos.min(dec_cos);

    let report = serde_json::json!({
        "architecture": info.architecture,
        "weight_bytes": info.weight_bytes,
        "parameters": info.parameters,
        "tensor_types": info.tensor_types,
        "context_tokens": context_tokens,
        "parity_prompt_tokens": parity_prompt.len(),
        "parity_steps_checked": 2,
        "prefill_max_abs_err": pre_err,
        "prefill_cosine": pre_cos,
        "decode_max_abs_err": dec_err,
        "decode_cosine": dec_cos,
        "worst_max_abs_err": worst_err,
        "min_cosine": min_cos,
        "greedy_tokens_match": greedy_match,
        "cuda_ttft_ms": (ttft_ms * 100.0).round() / 100.0,
        "cuda_pure_decode_tok_s": (pure_decode_tok_s * 100.0).round() / 100.0,
        "cuda_vram_allocated_bytes": mem.numerical_reservation_bytes,
        "cuda_vram_allocated_mib": ((mem.numerical_reservation_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        "cuda_weights_vram_bytes": mem.weights_allocated_bytes,
        "cuda_kv_allocated_bytes": mem.kv_allocated_bytes,
        "host_rss_bytes": rss_bytes,
        "host_rss_mib": (rss_mib * 100.0).round() / 100.0,
    });
    println!("WAVE4_REAL_REPORT_JSON={}", serde_json::to_string(&report).unwrap());

    assert!(worst_err <= 0.01, "worst_max_abs_err {worst_err} > 0.01");
    assert!(min_cos >= 0.99999, "min_cosine {min_cos} < 0.99999");
    assert!(greedy_match, "greedy mismatch: prefill ({cpu_t1} vs {gpu_t1}), decode ({cpu_t2} vs {gpu_t2})");
    assert!(rss_mib < 600.0, "streaming Host RSS {rss_mib:.1} MiB >= 600 MiB");
}

#[test]
fn trace_lists_routed_experts() {
    use palito::{
        Executor, GenerationMode,
        cuda::{DraftMode, DraftOptions},
    };

    let specials = [
        ("<|endoftext|>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|image_pad|>", 3),
        ("<think>", 3),
        ("</think>", 3),
    ];
    let (tokens, types, merges, vocab) = gpt2_vocab_with_specials(&specials);
    let pad_eos_id = tokens.iter().position(|t| t == "<|endoftext|>").unwrap() as u32;
    let im_end_id = tokens.iter().position(|t| t == "<|im_end|>").unwrap() as u32;
    let img_id = tokens.iter().position(|t| t == "<|image_pad|>").unwrap() as u32;

    let width = 256usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let hc_dim = hc * width;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 32usize;
    let idx_heads = 4usize;
    let idx_dim = 64usize;
    let idx_top_k = 8usize;
    let kpool = 4usize;

    let k_heads = 2usize;
    let v_heads = 4usize;
    let state_dim = 64usize;
    let inner = v_heads * state_dim;
    let conv_ch = 2 * k_heads * state_dim + inner;

    let ple_ngram = 3usize;
    let ple_h_per = 4usize;
    let ple_n_heads = 8usize;
    let ple_head_dim = 32usize;
    let ple_emb_dim = ple_n_heads * ple_head_dim;
    let ple_head_vocab: Vec<u64> = vec![127, 131, 137, 139, 149, 151, 157, 163];
    let mut ple_offsets = Vec::with_capacity(ple_n_heads);
    let mut cur_off = 0u64;
    for &sz in &ple_head_vocab {
        ple_offsets.push(cur_off);
        cur_off += sz;
    }
    let ple_total_rows = (cur_off as usize) + 16;

    let n_expert = 8usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 256usize;
    let n_ff_shexp = 256usize;

    let kvs = vec![
        ("general.architecture", KvVal::Str("qwen4exp".into())),
        ("qwen4exp.block_count", KvVal::U32(5)),
        ("qwen4exp.nextn_predict_layers", KvVal::U32(1)),
        ("qwen4exp.context_length", KvVal::U32(512)),
        ("qwen4exp.embedding_length", KvVal::U32(width as u32)),
        (
            "qwen4exp.embedding_length_per_layer_input",
            KvVal::U32(ple_head_dim as u32),
        ),
        ("qwen4exp.hyper_connection.count", KvVal::U32(hc as u32)),
        ("qwen4exp.hyper_connection.low_rank", KvVal::U32(hc_lr as u32)),
        (
            "qwen4exp.attention.recurrent_layers",
            KvVal::BoolArr(vec![true, true, true, false, false]),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            KvVal::U32Arr(vec![0, 0, 0, kpool as u32, kpool as u32]),
        ),
        ("qwen4exp.attention.head_count", KvVal::U32(heads as u32)),
        ("qwen4exp.attention.head_count_kv", KvVal::U32(kv_heads as u32)),
        ("qwen4exp.attention.key_length", KvVal::U32(head_dim as u32)),
        ("qwen4exp.attention.value_length", KvVal::U32(head_dim as u32)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            KvVal::F32(1e-6),
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            KvVal::U32(idx_heads as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            KvVal::U32(idx_dim as u32),
        ),
        ("qwen4exp.attention.indexer.top_k", KvVal::U32(idx_top_k as u32)),
        ("qwen4exp.rope.dimension_count", KvVal::U32(rotary_dim as u32)),
        (
            "qwen4exp.rope.dimension_sections",
            KvVal::I32Arr(vec![8, 4, 4, 0]),
        ),
        ("qwen4exp.rope.freq_base", KvVal::F32(10_000_000.0)),
        ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ssm.group_count", KvVal::U32(k_heads as u32)),
        ("qwen4exp.ssm.time_step_rank", KvVal::U32(v_heads as u32)),
        ("qwen4exp.ssm.state_size", KvVal::U32(state_dim as u32)),
        ("qwen4exp.ssm.inner_size", KvVal::U32(inner as u32)),
        ("qwen4exp.ple.layers", KvVal::U32Arr(vec![1])),
        ("qwen4exp.ple.ngram_size", KvVal::U32(ple_ngram as u32)),
        ("qwen4exp.ple.heads_per_ngram", KvVal::U32(ple_h_per as u32)),
        ("qwen4exp.ple.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ple.eos_token_id", KvVal::U32(pad_eos_id)),
        ("qwen4exp.ple.image_token_id", KvVal::U32(img_id)),
        (
            "qwen4exp.ple.layer_multipliers",
            KvVal::U64Arr(vec![23703573157769, 20109073645365, 8052911324071]),
        ),
        ("qwen4exp.ple.head_offsets", KvVal::U64Arr(ple_offsets)),
        ("qwen4exp.ple.head_vocab_sizes", KvVal::U64Arr(ple_head_vocab)),
        ("qwen4exp.expert_count", KvVal::U32(n_expert as u32)),
        ("qwen4exp.expert_used_count", KvVal::U32(n_expert_used as u32)),
        (
            "qwen4exp.expert_feed_forward_length",
            KvVal::U32(n_ff_exp as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            KvVal::U32(n_ff_shexp as u32),
        ),
        ("tokenizer.ggml.model", KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre", KvVal::Str("qwen4".into())),
        ("tokenizer.ggml.bos_token_id", KvVal::U32(pad_eos_id)),
        ("tokenizer.ggml.eos_token_id", KvVal::U32(im_end_id)),
        ("tokenizer.ggml.padding_token_id", KvVal::U32(pad_eos_id)),
        ("tokenizer.ggml.tokens", KvVal::StrArr(tokens)),
        ("tokenizer.ggml.token_type", KvVal::I32Arr(types)),
        ("tokenizer.ggml.merges", KvVal::StrArr(merges)),
    ];

    let mut tdefs = vec![
        TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 12,
            bytes: det_q4_k(2001, width * vocab, 0.3),
        },
        TensorDef {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![ple_head_dim as u64, ple_total_rows as u64],
            kind: 6,
            bytes: det_q5_0(2002, ple_head_dim * ple_total_rows, 0.35),
        },
        TensorDef {
            name: "output_hc_norm.weight".into(),
            dims: vec![hc_dim as u64],
            kind: 0,
            bytes: det_pos_f32(2003, hc_dim, 0.8, 0.4),
        },
        TensorDef {
            name: "output_hc_down.weight".into(),
            dims: vec![hc_dim as u64, hc_lr as u64],
            kind: 12,
            bytes: det_q4_k(2004, hc_dim * hc_lr, 0.3),
        },
        TensorDef {
            name: "output_hc_up.weight".into(),
            dims: vec![hc_lr as u64, hc_dim as u64],
            kind: 6,
            bytes: det_q5_0(2005, hc_lr * hc_dim, 0.3),
        },
        TensorDef {
            name: "output.weight".into(),
            dims: vec![width as u64, vocab as u64],
            kind: 14,
            bytes: det_q6_k(2006, width * vocab, 0.35),
        },
    ];

    // 4 trunk layers (0..4) + 1 complete MTP layer (4)
    for il in 0..5usize {
        let s = 3000 + (il as u64) * 50;
        for (ti, tag) in ["attn", "ffn"].iter().enumerate() {
            let ts = s + (ti as u64) * 5;
            tdefs.push(TensorDef {
                name: format!("blk.{il}.hc_{tag}_norm.weight"),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(ts + 1, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.hc_{tag}_down_inject.weight"),
                dims: vec![hc_dim as u64, (hc_lr + hc) as u64],
                kind: 12,
                bytes: det_q4_k(ts + 2, hc_dim * (hc_lr + hc), 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.hc_{tag}_up.weight"),
                dims: vec![hc_lr as u64, hc_dim as u64],
                kind: 6,
                bytes: det_q5_0(ts + 3, hc_lr * hc_dim, 0.3),
            });
        }

        if il < 3 {
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_qkv_gate.weight"),
                dims: vec![width as u64, (conv_ch + inner) as u64],
                kind: 14,
                bytes: det_q6_k(s + 11, width * (conv_ch + inner), 0.25),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_beta_alpha.weight"),
                dims: vec![width as u64, (2 * v_heads) as u64],
                kind: 12,
                bytes: det_q4_k(s + 12, width * 2 * v_heads, 0.25),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_conv1d.weight"),
                dims: vec![4, conv_ch as u64],
                kind: 0,
                bytes: det_f32(s + 13, 4 * conv_ch, 0.25),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_dt.bias"),
                dims: vec![v_heads as u64],
                kind: 0,
                bytes: det_f32(s + 14, v_heads, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_a"),
                dims: vec![v_heads as u64],
                kind: 0,
                bytes: det_neg_f32(s + 15, v_heads, 0.8),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_norm.weight"),
                dims: vec![state_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, state_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.ssm_out.weight"),
                dims: vec![inner as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 17, inner * width, 0.25),
            });
        } else {
            let q_w = heads * head_dim;
            let kv_w = kv_heads * head_dim;
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![width as u64, (2 * q_w) as u64],
                kind: 12,
                bytes: det_q4_k(s + 11, width * 2 * q_w, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![width as u64, kv_w as u64],
                kind: 12,
                bytes: det_q4_k(s + 12, width * kv_w, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_v.weight"),
                dims: vec![width as u64, kv_w as u64],
                kind: 14,
                bytes: det_q6_k(s + 13, width * kv_w, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![q_w as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 14, q_w * width, 0.3),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![head_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 15, head_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![head_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 16, head_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.q_proj.weight"),
                dims: vec![width as u64, (idx_heads * idx_dim) as u64],
                kind: 30,
                bytes: det_bf16(s + 17, width * idx_heads * idx_dim, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.k_proj.weight"),
                dims: vec![width as u64, idx_dim as u64],
                kind: 30,
                bytes: det_bf16(s + 18, width * idx_dim, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.q_norm.weight"),
                dims: vec![idx_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 19, idx_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: format!("blk.{il}.indexer.k_norm.weight"),
                dims: vec![idx_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 20, idx_dim, 0.8, 0.4),
            });
        }

        if il == 1 {
            tdefs.push(TensorDef {
                name: "blk.1.ple_key.weight".into(),
                dims: vec![ple_emb_dim as u64, hc_dim as u64],
                kind: 12,
                bytes: det_q4_k(s + 21, ple_emb_dim * hc_dim, 0.3),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_value.weight".into(),
                dims: vec![ple_emb_dim as u64, width as u64],
                kind: 12,
                bytes: det_q4_k(s + 22, ple_emb_dim * width, 0.3),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_norm_key.weight".into(),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 23, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_norm_query.weight".into(),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 24, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_norm_conv.weight".into(),
                dims: vec![hc_dim as u64],
                kind: 0,
                bytes: det_pos_f32(s + 25, hc_dim, 0.8, 0.4),
            });
            tdefs.push(TensorDef {
                name: "blk.1.ple_conv1d.weight".into(),
                dims: vec![4, hc_dim as u64],
                kind: 1,
                bytes: det_f16(s + 26, 4 * hc_dim, 0.3),
            });
        }

        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_inp.weight"),
            dims: vec![width as u64, n_expert as u64],
            kind: 0,
            bytes: det_f32(s + 30, width * n_expert, 0.4),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_exps.weight"),
            dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
            kind: 12,
            bytes: det_q4_k(s + 31, width * n_ff_exp * n_expert, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_up_exps.weight"),
            dims: vec![width as u64, n_ff_exp as u64, n_expert as u64],
            kind: 12,
            bytes: det_q4_k(s + 32, width * n_ff_exp * n_expert, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_down_exps.weight"),
            dims: vec![n_ff_exp as u64, width as u64, n_expert as u64],
            kind: 14,
            bytes: det_q6_k(s + 33, n_ff_exp * width * n_expert, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            dims: vec![width as u64],
            kind: 0,
            bytes: det_f32(s + 34, width, 0.3),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_gate_shexp.weight"),
            dims: vec![width as u64, n_ff_shexp as u64],
            kind: 12,
            bytes: det_q4_k(s + 35, width * n_ff_shexp, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_up_shexp.weight"),
            dims: vec![width as u64, n_ff_shexp as u64],
            kind: 12,
            bytes: det_q4_k(s + 36, width * n_ff_shexp, 0.25),
        });
        tdefs.push(TensorDef {
            name: format!("blk.{il}.ffn_down_shexp.weight"),
            dims: vec![n_ff_shexp as u64, width as u64],
            kind: 14,
            bytes: det_q6_k(s + 37, n_ff_shexp * width, 0.25),
        });
    }

    tdefs.push(TensorDef {
        name: "blk.4.nextn.enorm.weight".into(),
        dims: vec![width as u64],
        kind: 0,
        bytes: det_pos_f32(4001, width, 1.0, 0.0),
    });
    tdefs.push(TensorDef {
        name: "blk.4.nextn.hnorm.weight".into(),
        dims: vec![hc_dim as u64],
        kind: 0,
        bytes: det_pos_f32(4002, hc_dim, 1.0, 0.0),
    });
    tdefs.push(TensorDef {
        name: "blk.4.nextn.eh_proj.weight".into(),
        dims: vec![(2 * width) as u64, width as u64],
        kind: 12,
        bytes: det_q4_k(4003, 2 * width * width, 0.25),
    });
    tdefs.push(TensorDef {
        name: "blk.4.nextn.hc_head_norm.weight".into(),
        dims: vec![hc_dim as u64],
        kind: 0,
        bytes: det_pos_f32(4004, hc_dim, 0.8, 0.4),
    });
    tdefs.push(TensorDef {
        name: "blk.4.nextn.hc_head_down.weight".into(),
        dims: vec![hc_dim as u64, hc_lr as u64],
        kind: 12,
        bytes: det_q4_k(4005, hc_dim * hc_lr, 0.3),
    });
    tdefs.push(TensorDef {
        name: "blk.4.nextn.hc_head_up.weight".into(),
        dims: vec![hc_lr as u64, hc_dim as u64],
        kind: 6,
        bytes: det_q5_0(4006, hc_lr * hc_dim, 0.3),
    });

    let model_path = temp_gguf_path("qwen4exp_trace");
    fs::write(&model_path, encode_gguf(&kvs, &tdefs)).unwrap();

    let cfg = Config {
        context_tokens: 128,
        batch_tokens: 64,
        prefill_chunk: 6,
        threads: 2,
    };
    let prompt = vec![10i32, 11, 12, 13, 14, 15, 16, 17];

    // 1. Plain decode (`DraftMode::None`): 4 trunk MoE layers, prefill + decode.
    let plain_trace = temp_gguf_path("qwen4exp_trace_plain").with_extension("jsonl");
    unsafe { std::env::set_var("PALITO_EXPERT_TRACE", &plain_trace) };
    {
        let gpu = open_backend(
            &model_path,
            &cfg,
            CudaOptions {
                matmul: CudaMatmul::F32Tiled,
                kv_cache: KvCacheType::F32,
                draft: DraftOptions {
                    mode: DraftMode::None,
                    tokens: None,
                    adaptive: false,
                },
                ..Default::default()
            },
        )
        .unwrap();
        let mut exec = Executor::new(gpu, cfg.clone()).unwrap();
        let _sample = exec
            .generate(&prompt, 4, GenerationMode::FixedLength)
            .unwrap();
    }
    unsafe { std::env::remove_var("PALITO_EXPERT_TRACE") };

    let plain_raw = fs::read_to_string(&plain_trace)
        .expect("PALITO_EXPERT_TRACE must create and write trace file");
    let plain_lines: Vec<serde_json::Value> = plain_raw
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON line"))
        .collect();
    assert!(!plain_lines.is_empty(), "plain trace must not be empty");
    let mut saw_prefill = false;
    let mut saw_decode = false;
    for line in &plain_lines {
        let _pos = line["pos"].as_u64().expect("pos u32");
        let kind = line["kind"].as_str().expect("kind string");
        if kind == "prefill" {
            saw_prefill = true;
        } else if kind == "decode" {
            saw_decode = true;
        }
        let layers = line["layers"].as_array().expect("layers array");
        assert_eq!(layers.len(), 4, "plain mode has 4 trunk MoE layers");
        let tokens_n = line["tokens"].as_u64().expect("tokens count") as usize;
        for layer in layers {
            let ids = layer.as_array().expect("layer expert list");
            assert_eq!(ids.len(), tokens_n * n_expert_used);
            for id in ids {
                let eid = id.as_u64().expect("expert id u64") as usize;
                assert!(eid < n_expert, "expert id {eid} >= n_expert {n_expert}");
            }
        }
    }
    assert!(saw_prefill, "plain trace must contain prefill batches");
    assert!(saw_decode, "plain trace must contain decode batches");

    // 2. MTP speculative decode (`DraftMode::Mtp`): 5 MoE layers (4 trunk + 1 MTP),
    //    must contain prefill, mtp_draft, and verify batches.
    let mtp_trace = temp_gguf_path("qwen4exp_trace_mtp").with_extension("jsonl");
    unsafe { std::env::set_var("PALITO_EXPERT_TRACE", &mtp_trace) };
    {
        let gpu = open_backend(
            &model_path,
            &cfg,
            CudaOptions {
                matmul: CudaMatmul::F32Tiled,
                kv_cache: KvCacheType::F32,
                draft: DraftOptions {
                    mode: DraftMode::Mtp,
                    tokens: Some(2),
                    adaptive: false,
                },
                ..Default::default()
            },
        )
        .unwrap();
        let mut exec = Executor::new(gpu, cfg.clone()).unwrap();
        let sample = exec
            .generate(&prompt, 6, GenerationMode::FixedLength)
            .unwrap();
        assert_eq!(sample.generated_tokens.len(), 6);
    }
    unsafe { std::env::remove_var("PALITO_EXPERT_TRACE") };

    let mtp_raw = fs::read_to_string(&mtp_trace)
        .expect("PALITO_EXPERT_TRACE must write MTP trace file");
    let mtp_lines: Vec<serde_json::Value> = mtp_raw
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid JSON line"))
        .collect();
    let mut saw_mtp_prefill = false;
    let mut saw_mtp_draft = false;
    let mut saw_verify = false;
    let mut committed_decode = 0u64;
    for line in &mtp_lines {
        let _pos = line["pos"].as_u64().expect("pos u32");
        let kind = line["kind"].as_str().expect("kind string");
        let layers = line["layers"].as_array().expect("layers array");
        assert_eq!(layers.len(), 5, "MTP mode has 5 MoE layers (4 trunk + 1 MTP)");
        for layer in layers {
            for id in layer.as_array().expect("layer expert list") {
                let eid = id.as_u64().expect("expert id u64") as usize;
                assert!(eid < n_expert, "expert id {eid} >= n_expert {n_expert}");
            }
        }
        match kind {
            "prefill" => saw_mtp_prefill = true,
            "mtp_draft" => {
                saw_mtp_draft = true;
                assert_eq!(layers[4].as_array().unwrap().len(), n_expert_used);
            }
            "verify" => {
                saw_verify = true;
                assert!(line["speculative"].as_bool().unwrap());
                assert!(line["drafts"].as_u64().unwrap() >= 1);
                committed_decode += line["committed"].as_u64().unwrap();
            }
            "decode" => {
                committed_decode += line["committed"].as_u64().unwrap();
            }
            other => panic!("unexpected trace kind: {other}"),
        }
    }
    assert!(saw_mtp_prefill, "MTP trace must contain prefill batches");
    assert!(saw_mtp_draft, "MTP trace must contain mtp_draft batches");
    assert!(saw_verify, "MTP trace must contain verify batches");
    assert_eq!(
        committed_decode, 5,
        "6 generated tokens = 1 from prefill + 5 decode tokens"
    );

    let _ = fs::remove_file(&plain_trace);
    let _ = fs::remove_file(&mtp_trace);
    let _ = fs::remove_file(&model_path);
}
