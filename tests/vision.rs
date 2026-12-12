//! End-to-end tests for native Vision (`image_url` / `mmproj`) across:
//! - Qwen3-VL / Qwen3.5 / Qwen4-VL (`qwen3vl_merger`) ViT + 2x2 merger + DeepStack
//! - Gemma 4 Vision (`gemma4v`) ViT + ClippableLinear + 3x3 pooler + embedder
//! - Multimodal `Engine::chat` embedding injection (CPU + CUDA parity)
//! - `palito serve --mmproj` HTTP routes (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`)

use base64::Engine as _;
use palito::{
    Config,
    backend::Backend,
    chat::Message,
    engine::{Device, Engine, EngineOptions, GenerationOptions},
    reference::ReferenceBackend,
    vision::{ImageInput, VisionArch, VisionProjector, image_placeholder},
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Cursor, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

enum Kv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(&'static str),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
    F32Arr(Vec<f32>),
    BoolArr(Vec<bool>),
}

struct TDef {
    name: String,
    dims: Vec<u64>,
    kind: u32,
    bytes: Vec<u8>,
}

fn f32_tensor(name: impl Into<String>, dims: &[usize], seed: u64, scale: f32) -> TDef {
    let elems: usize = dims.iter().product();
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut bytes = Vec::with_capacity(elems * 4);
    for _ in 0..elems {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0;
        bytes.extend_from_slice(&(u * scale).to_le_bytes());
    }
    TDef {
        name: name.into(),
        dims: dims.iter().map(|&d| d as u64).collect(),
        kind: 0,
        bytes,
    }
}

fn const_f32_tensor(name: impl Into<String>, dims: &[usize], val: f32) -> TDef {
    let elems: usize = dims.iter().product();
    let mut bytes = Vec::with_capacity(elems * 4);
    for _ in 0..elems {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    TDef {
        name: name.into(),
        dims: dims.iter().map(|&d| d as u64).collect(),
        kind: 0,
        bytes,
    }
}

fn write_gguf(tag: &str, filename: &str, kvs: &[(&str, Kv)], tensors: &[TDef]) -> PathBuf {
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
            Kv::Bool(x) => {
                b.extend_from_slice(&7u32.to_le_bytes());
                b.push(u8::from(*x));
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
            Kv::F32Arr(arr) => {
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&6u32.to_le_bytes());
                b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for x in arr {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            Kv::BoolArr(arr) => {
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&7u32.to_le_bytes());
                b.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &x in arr {
                    b.push(u8::from(x));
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
    let dir = std::env::temp_dir().join(format!("palito-vision-{tag}-{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let path = dir.join(filename);
    fs::write(&path, b).unwrap();
    path
}

fn make_png_bytes(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let mut img = image::RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = image::Rgb([
            color[0].wrapping_add((x % 17) as u8),
            color[1].wrapping_add((y % 13) as u8),
            color[2],
        ]);
    }
    let mut buf = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
        .unwrap();
    buf
}

fn make_data_url(width: u32, height: u32, color: [u8; 3]) -> String {
    let png = make_png_bytes(width, height, color);
    let b64 = base64::engine::general_purpose::STANDARD.encode(png);
    format!("data:image/png;base64,{b64}")
}

/// Builds a compact synthetic `qwen3vl_merger` mmproj GGUF (`patch_size = 4`, `n_merge = 2`,
/// `n_embd = 16`, `n_head = 2`, `n_ff = 32`, `n_layer = 2`, `projection_dim = proj_dim`).
fn build_qwen3vl_mmproj(tag: &str, proj_dim: usize) -> PathBuf {
    let ps = 4usize;
    let n_embd = 16usize;
    let n_ff = 32usize;
    let n_layer = 2usize;
    let merge = 2usize;
    let merge_dim = n_embd * merge * merge;

    let kvs = vec![
        ("general.architecture", Kv::Str("clip")),
        ("clip.projector_type", Kv::Str("qwen3vl_merger")),
        ("clip.has_vision_encoder", Kv::Bool(true)),
        ("clip.use_gelu", Kv::Bool(true)),
        ("clip.vision.embedding_length", Kv::U32(n_embd as u32)),
        ("clip.vision.attention.head_count", Kv::U32(2)),
        ("clip.vision.feed_forward_length", Kv::U32(n_ff as u32)),
        ("clip.vision.block_count", Kv::U32(n_layer as u32)),
        ("clip.vision.projection_dim", Kv::U32(proj_dim as u32)),
        ("clip.vision.patch_size", Kv::U32(ps as u32)),
        ("clip.vision.spatial_merge_size", Kv::U32(merge as u32)),
        ("clip.vision.image_size", Kv::U32(16)),
        ("clip.vision.image_min_pixels", Kv::U32(64)),
        ("clip.vision.image_max_pixels", Kv::U32(256)),
        ("clip.vision.attention.layer_norm_epsilon", Kv::F32(1e-6)),
        ("clip.vision.image_mean", Kv::F32Arr(vec![0.5, 0.5, 0.5])),
        ("clip.vision.image_std", Kv::F32Arr(vec![0.5, 0.5, 0.5])),
    ];

    let mut tensors = vec![
        f32_tensor("v.patch_embd.weight", &[ps, ps, 3, n_embd], 101, 0.1),
        f32_tensor("v.patch_embd.weight.1", &[ps, ps, 3, n_embd], 102, 0.1),
        f32_tensor("v.patch_embd.bias", &[n_embd], 103, 0.05),
        f32_tensor("v.position_embd.weight", &[n_embd, 16], 104, 0.05), // 4x4 grid
        const_f32_tensor("v.pre_ln.weight", &[n_embd], 1.0),
        const_f32_tensor("v.pre_ln.bias", &[n_embd], 0.0),
        const_f32_tensor("v.post_ln.weight", &[n_embd], 1.0),
        const_f32_tensor("v.post_ln.bias", &[n_embd], 0.0),
    ];

    for il in 0..n_layer {
        let base = 200 + (il as u64) * 20;
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ln1.weight"), &[n_embd], 1.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ln1.bias"), &[n_embd], 0.0));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_qkv.weight"), &[n_embd, 3 * n_embd], base + 1, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_qkv.bias"), &[3 * n_embd], base + 2, 0.02));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_out.weight"), &[n_embd, n_embd], base + 3, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_out.bias"), &[n_embd], base + 4, 0.02));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ln2.weight"), &[n_embd], 1.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ln2.bias"), &[n_embd], 0.0));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_up.weight"), &[n_embd, n_ff], base + 5, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_up.bias"), &[n_ff], base + 6, 0.02));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_down.weight"), &[n_ff, n_embd], base + 7, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_down.bias"), &[n_embd], base + 8, 0.02));
    }

    // DeepStack merger on layer 0
    tensors.push(const_f32_tensor("v.deepstack.0.norm.weight", &[merge_dim], 1.0));
    tensors.push(const_f32_tensor("v.deepstack.0.norm.bias", &[merge_dim], 0.0));
    tensors.push(f32_tensor("v.deepstack.0.fc1.weight", &[merge_dim, merge_dim], 301, 0.08));
    tensors.push(f32_tensor("v.deepstack.0.fc1.bias", &[merge_dim], 302, 0.02));
    tensors.push(f32_tensor("v.deepstack.0.fc2.weight", &[merge_dim, proj_dim], 303, 0.08));
    tensors.push(f32_tensor("v.deepstack.0.fc2.bias", &[proj_dim], 304, 0.02));

    // Final spatial merger MLP
    tensors.push(f32_tensor("mm.0.weight", &[merge_dim, merge_dim], 401, 0.08));
    tensors.push(f32_tensor("mm.0.bias", &[merge_dim], 402, 0.02));
    tensors.push(f32_tensor("mm.2.weight", &[merge_dim, proj_dim], 403, 0.08));
    tensors.push(f32_tensor("mm.2.bias", &[proj_dim], 404, 0.02));

    write_gguf(tag, "mmproj-qwen3vl.gguf", &kvs, &tensors)
}

/// Builds a compact synthetic `gemma4v` mmproj GGUF (`patch_size = 4`, `n_merge = 3`,
/// `n_embd = 16`, `n_head = 2`, `n_ff = 32`, `n_layer = 2`, `projection_dim = proj_dim`).
fn build_gemma4v_mmproj(tag: &str, proj_dim: usize) -> PathBuf {
    let ps = 4usize;
    let n_embd = 16usize;
    let n_head = 2usize;
    let d_head = n_embd / n_head;
    let n_ff = 32usize;
    let n_layer = 2usize;
    let merge = 3usize;
    let pos_size = 12usize;

    let kvs = vec![
        ("general.architecture", Kv::Str("clip")),
        ("clip.projector_type", Kv::Str("gemma4v")),
        ("clip.has_vision_encoder", Kv::Bool(true)),
        ("clip.vision.embedding_length", Kv::U32(n_embd as u32)),
        ("clip.vision.attention.head_count", Kv::U32(n_head as u32)),
        ("clip.vision.attention.head_count_kv", Kv::U32(n_head as u32)),
        ("clip.vision.feed_forward_length", Kv::U32(n_ff as u32)),
        ("clip.vision.block_count", Kv::U32(n_layer as u32)),
        ("clip.vision.projection_dim", Kv::U32(proj_dim as u32)),
        ("clip.vision.patch_size", Kv::U32(ps as u32)),
        ("clip.vision.projector.scale_factor", Kv::U32(merge as u32)),
        ("clip.vision.image_size", Kv::U32(24)),
        ("clip.vision.image_min_pixels", Kv::U32(144)),
        ("clip.vision.image_max_pixels", Kv::U32(576)),
        ("clip.vision.attention.layer_norm_epsilon", Kv::F32(1e-6)),
    ];

    let mut tensors = vec![
        f32_tensor("v.patch_embd.weight", &[ps, ps, 3, n_embd], 501, 0.1),
        f32_tensor("v.position_embd.weight", &[n_embd, pos_size, 2], 502, 0.05),
        const_f32_tensor("v.std_bias", &[n_embd], 0.01),
        const_f32_tensor("v.std_scale", &[n_embd], 0.95),
    ];

    for il in 0..n_layer {
        let base = 600 + (il as u64) * 30;
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ln1.weight"), &[n_embd], 1.0));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_q.weight"), &[n_embd, n_embd], base + 1, 0.1));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_q.input_min"), &[1], -2.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_q.input_max"), &[1], 2.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_q.output_min"), &[1], -2.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_q.output_max"), &[1], 2.0));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_k.weight"), &[n_embd, n_embd], base + 2, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_v.weight"), &[n_embd, n_embd], base + 3, 0.1));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_q_norm.weight"), &[d_head], 1.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_k_norm.weight"), &[d_head], 1.0));
        tensors.push(f32_tensor(format!("v.blk.{il}.attn_out.weight"), &[n_embd, n_embd], base + 4, 0.1));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.attn_post_norm.weight"), &[n_embd], 1.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ln2.weight"), &[n_embd], 1.0));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_up.weight"), &[n_embd, n_ff], base + 5, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_gate.weight"), &[n_embd, n_ff], base + 6, 0.1));
        tensors.push(f32_tensor(format!("v.blk.{il}.ffn_down.weight"), &[n_ff, n_embd], base + 7, 0.1));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.ffn_post_norm.weight"), &[n_embd], 1.0));
        tensors.push(const_f32_tensor(format!("v.blk.{il}.out_scale.weight"), &[1], 0.9));
    }

    tensors.push(f32_tensor("mm.input_projection.weight", &[n_embd, proj_dim], 701, 0.1));
    tensors.push(const_f32_tensor("mm.input_projection.output_min", &[1], -1.5));
    tensors.push(const_f32_tensor("mm.input_projection.output_max", &[1], 1.5));

    write_gguf(tag, "mmproj-gemma4v.gguf", &kvs, &tensors)
}

fn gpt2_byte_vocab(specials: &[&str]) -> (Vec<String>, Vec<i32>) {
    let mut table = [0u32; 256];
    let mut next = 256u32;
    for b in 0..256usize {
        let direct = (33..=126).contains(&b)
            || (161..=172).contains(&b)
            || (174..=255).contains(&b);
        if direct {
            table[b] = b as u32;
        } else {
            table[b] = next;
            next += 1;
        }
    }
    let mut tokens = Vec::with_capacity(256 + specials.len());
    let mut types = Vec::with_capacity(256 + specials.len());
    for &cp in &table {
        tokens.push(char::from_u32(cp).unwrap().to_string());
        types.push(1i32);
    }
    for &s in specials {
        tokens.push(s.to_owned());
        types.push(3i32);
    }
    (tokens, types)
}

/// Builds a tiny valid chat-capable Qwen2-architecture LLM GGUF (`n_embd = 64`)
/// with `<|vision_start|>` and `<|vision_end|>` control tokens and a ChatML template.
fn build_tiny_dense_llm(tag: &str, width: usize) -> PathBuf {
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image>",
        "<image|>",
        "<|endoftext|>",
        "<|pad|>",
    ];
    let (tokens, token_types) = gpt2_byte_vocab(&specials);
    let vocab = tokens.len();
    let eos_id = 256 + 1; // <|im_end|>
    let hidden = 128usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let dim = width / heads;
    let kw = kv_heads * dim;

    let template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    let kvs = vec![
        ("general.architecture", Kv::Str("qwen2")),
        ("qwen2.context_length", Kv::U32(256)),
        ("qwen2.embedding_length", Kv::U32(width as u32)),
        ("qwen2.block_count", Kv::U32(2)),
        ("qwen2.feed_forward_length", Kv::U32(hidden as u32)),
        ("qwen2.attention.head_count", Kv::U32(heads as u32)),
        ("qwen2.attention.head_count_kv", Kv::U32(kv_heads as u32)),
        ("qwen2.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("qwen2.rope.freq_base", Kv::F32(10000.0)),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen2")),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.token_type", Kv::I32Arr(token_types)),
        ("tokenizer.ggml.merges", Kv::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id", Kv::U32(256)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(eos_id as u32)),
        ("tokenizer.ggml.add_bos_token", Kv::Bool(false)),
        ("tokenizer.chat_template", Kv::Str(template)),
    ];

    let mut tensors = vec![
        f32_tensor("token_embd.weight", &[width, vocab], 1001, 0.05),
        const_f32_tensor("output_norm.weight", &[width], 1.0),
        f32_tensor("output.weight", &[width, vocab], 1002, 0.05),
    ];
    for il in 0..2usize {
        let base = 1100 + (il as u64) * 20;
        tensors.push(const_f32_tensor(format!("blk.{il}.attn_norm.weight"), &[width], 1.0));
        tensors.push(f32_tensor(format!("blk.{il}.attn_q.weight"), &[width, width], base + 1, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.attn_q.bias"), &[width], base + 2, 0.01));
        tensors.push(f32_tensor(format!("blk.{il}.attn_k.weight"), &[width, kw], base + 3, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.attn_k.bias"), &[kw], base + 4, 0.01));
        tensors.push(f32_tensor(format!("blk.{il}.attn_v.weight"), &[width, kw], base + 5, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.attn_v.bias"), &[kw], base + 6, 0.01));
        tensors.push(f32_tensor(format!("blk.{il}.attn_output.weight"), &[width, width], base + 7, 0.05));
        tensors.push(const_f32_tensor(format!("blk.{il}.ffn_norm.weight"), &[width], 1.0));
        tensors.push(f32_tensor(format!("blk.{il}.ffn_gate.weight"), &[width, hidden], base + 8, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.ffn_up.weight"), &[width, hidden], base + 9, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.ffn_down.weight"), &[hidden, width], base + 10, 0.05));
    }
    write_gguf(tag, "tiny-qwen2.gguf", &kvs, &tensors)
}

/// Builds a tiny valid `gemma4` LLM GGUF (`n_embd = 64`, 2 layers: 1 SWA + 1 global)
/// for verifying CPU-vs-CUDA multimodal embedding injection parity on Gemma 4.
fn build_tiny_gemma4_llm(tag: &str, width: usize) -> PathBuf {
    let specials = ["<|turn>", "<turn|>", "<|image>", "<image|>", "<eos>", "<bos>", "a", "b"];
    let (tokens, token_types) = gpt2_byte_vocab(&specials);
    let vocab = tokens.len();
    let hidden = 128usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let d_ple = 16usize;
    let layers = 2usize;
    let kw = kv_heads * head_dim;

    let kvs = vec![
        ("general.architecture", Kv::Str("gemma4")),
        ("gemma4.context_length", Kv::U32(256)),
        ("gemma4.embedding_length", Kv::U32(width as u32)),
        ("gemma4.block_count", Kv::U32(layers as u32)),
        ("gemma4.feed_forward_length", Kv::I32Arr(vec![hidden as i32; layers])),
        ("gemma4.attention.head_count", Kv::U32(heads as u32)),
        ("gemma4.attention.head_count_kv", Kv::U32(kv_heads as u32)),
        ("gemma4.attention.key_length", Kv::U32(head_dim as u32)),
        ("gemma4.attention.value_length", Kv::U32(head_dim as u32)),
        ("gemma4.attention.key_length_swa", Kv::U32(head_dim as u32)),
        ("gemma4.attention.value_length_swa", Kv::U32(head_dim as u32)),
        ("gemma4.attention.sliding_window", Kv::U32(32)),
        ("gemma4.attention.sliding_window_pattern", Kv::BoolArr(vec![true, false])),
        ("gemma4.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("gemma4.rope.freq_base", Kv::F32(100000.0)),
        ("gemma4.rope.freq_base_swa", Kv::F32(10000.0)),
        ("gemma4.embedding_length_per_layer_input", Kv::U32(d_ple as u32)),
        ("gemma4.final_logit_softcapping", Kv::F32(30.0)),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen2")),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.token_type", Kv::I32Arr(token_types)),
        ("tokenizer.ggml.merges", Kv::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id", Kv::U32(261)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(260)),
        ("tokenizer.ggml.add_bos_token", Kv::Bool(false)),
    ];

    let mut tensors = vec![
        f32_tensor("token_embd.weight", &[width, vocab], 2001, 0.05),
        const_f32_tensor("output_norm.weight", &[width], 1.0),
        f32_tensor("per_layer_token_embd.weight", &[layers * d_ple, vocab], 2002, 0.05),
        f32_tensor("per_layer_model_proj.weight", &[width, layers * d_ple], 2003, 0.05),
        const_f32_tensor("per_layer_proj_norm.weight", &[d_ple], 1.0),
    ];
    for il in 0..layers {
        let base = 2100 + (il as u64) * 30;
        tensors.push(const_f32_tensor(format!("blk.{il}.attn_norm.weight"), &[width], 1.0));
        tensors.push(f32_tensor(format!("blk.{il}.attn_q.weight"), &[width, heads * head_dim], base + 1, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.attn_k.weight"), &[width, kw], base + 2, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.attn_v.weight"), &[width, kw], base + 3, 0.05));
        tensors.push(const_f32_tensor(format!("blk.{il}.attn_q_norm.weight"), &[head_dim], 1.0));
        tensors.push(const_f32_tensor(format!("blk.{il}.attn_k_norm.weight"), &[head_dim], 1.0));
        tensors.push(f32_tensor(format!("blk.{il}.attn_output.weight"), &[heads * head_dim, width], base + 4, 0.05));
        tensors.push(const_f32_tensor(format!("blk.{il}.post_attention_norm.weight"), &[width], 1.0));
        tensors.push(const_f32_tensor(format!("blk.{il}.ffn_norm.weight"), &[width], 1.0));
        tensors.push(f32_tensor(format!("blk.{il}.ffn_gate.weight"), &[width, hidden], base + 5, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.ffn_up.weight"), &[width, hidden], base + 6, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.ffn_down.weight"), &[hidden, width], base + 7, 0.05));
        tensors.push(const_f32_tensor(format!("blk.{il}.post_ffw_norm.weight"), &[width], 1.0));
        tensors.push(f32_tensor(format!("blk.{il}.inp_gate.weight"), &[width, d_ple], base + 8, 0.05));
        tensors.push(f32_tensor(format!("blk.{il}.proj.weight"), &[d_ple, width], base + 9, 0.05));
        tensors.push(const_f32_tensor(format!("blk.{il}.post_norm.weight"), &[width], 1.0));
        tensors.push(const_f32_tensor(format!("blk.{il}.layer_output_scale.weight"), &[1], 1.0));
    }
    write_gguf(tag, "tiny-gemma4.gguf", &kvs, &tensors)
}

/// Builds a tiny valid `qwen35` LLM GGUF (`n_embd = 64`, 2 layers: 1 DeltaNet + 1 Full Attention)
/// for verifying CPU-vs-CUDA multimodal embedding injection parity on Qwen3.5.
fn build_tiny_qwen35_llm(tag: &str, width: usize) -> PathBuf {
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|endoftext|>",
        "<|pad|>",
        "a",
        "b",
    ];
    let (tokens, token_types) = gpt2_byte_vocab(&specials);
    let vocab = tokens.len();
    let hidden = 128usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let head_dim = 16usize;
    let rotary_dim = 8usize;
    let d_attn = heads * head_dim;
    let kw = kv_heads * head_dim;
    let k_heads = 2usize;
    let v_heads = 2usize;
    let state_dim = 16usize;
    let inner = v_heads * state_dim; // 32
    let d_qk = k_heads * state_dim; // 32
    let channels = 2 * d_qk + inner; // 96
    let kernel = 4usize;

    let kvs = vec![
        ("general.architecture", Kv::Str("qwen35")),
        ("qwen35.context_length", Kv::U32(256)),
        ("qwen35.embedding_length", Kv::U32(width as u32)),
        ("qwen35.block_count", Kv::U32(2)),
        ("qwen35.feed_forward_length", Kv::U32(hidden as u32)),
        ("qwen35.attention.head_count", Kv::U32(heads as u32)),
        ("qwen35.attention.head_count_kv", Kv::U32(kv_heads as u32)),
        ("qwen35.attention.key_length", Kv::U32(head_dim as u32)),
        ("qwen35.attention.value_length", Kv::U32(head_dim as u32)),
        ("qwen35.rope.dimension_count", Kv::U32(rotary_dim as u32)),
        ("qwen35.rope.freq_base", Kv::F32(10000.0)),
        ("qwen35.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("qwen35.full_attention_interval", Kv::U32(2)),
        ("qwen35.ssm.conv_kernel", Kv::U32(kernel as u32)),
        ("qwen35.ssm.state_size", Kv::U32(state_dim as u32)),
        ("qwen35.ssm.group_count", Kv::U32(k_heads as u32)),
        ("qwen35.ssm.time_step_rank", Kv::U32(v_heads as u32)),
        ("qwen35.ssm.inner_size", Kv::U32(inner as u32)),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen2")),
        ("tokenizer.ggml.tokens", Kv::StrArr(tokens)),
        ("tokenizer.ggml.token_type", Kv::I32Arr(token_types)),
        ("tokenizer.ggml.merges", Kv::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id", Kv::U32(256)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(257)),
        ("tokenizer.ggml.add_bos_token", Kv::Bool(false)),
    ];

    let mut tensors = vec![
        f32_tensor("token_embd.weight", &[width, vocab], 3001, 0.05),
        const_f32_tensor("output_norm.weight", &[width], 1.0),
        f32_tensor("output.weight", &[width, vocab], 3002, 0.05),
    ];

    // Layer 0: DeltaNet
    tensors.push(const_f32_tensor("blk.0.attn_norm.weight", &[width], 1.0));
    tensors.push(f32_tensor("blk.0.attn_qkv.weight", &[width, channels], 3101, 0.05));
    tensors.push(f32_tensor("blk.0.attn_gate.weight", &[width, inner], 3102, 0.05));
    tensors.push(f32_tensor("blk.0.ssm_beta.weight", &[width, v_heads], 3103, 0.05));
    tensors.push(f32_tensor("blk.0.ssm_alpha.weight", &[width, v_heads], 3104, 0.05));
    tensors.push(const_f32_tensor("blk.0.ssm_dt.bias", &[v_heads], -1.0));
    tensors.push(const_f32_tensor("blk.0.ssm_a", &[v_heads], -0.5));
    tensors.push(f32_tensor("blk.0.ssm_conv1d.weight", &[kernel, channels], 3105, 0.05));
    tensors.push(const_f32_tensor("blk.0.ssm_norm.weight", &[state_dim], 1.0));
    tensors.push(f32_tensor("blk.0.ssm_out.weight", &[inner, width], 3106, 0.05));
    tensors.push(const_f32_tensor("blk.0.post_attention_norm.weight", &[width], 1.0));
    tensors.push(f32_tensor("blk.0.ffn_gate.weight", &[width, hidden], 3107, 0.05));
    tensors.push(f32_tensor("blk.0.ffn_up.weight", &[width, hidden], 3108, 0.05));
    tensors.push(f32_tensor("blk.0.ffn_down.weight", &[hidden, width], 3109, 0.05));

    // Layer 1: Full Attention
    tensors.push(const_f32_tensor("blk.1.attn_norm.weight", &[width], 1.0));
    tensors.push(f32_tensor("blk.1.attn_q.weight", &[width, 2 * d_attn], 3201, 0.05));
    tensors.push(f32_tensor("blk.1.attn_k.weight", &[width, kw], 3202, 0.05));
    tensors.push(f32_tensor("blk.1.attn_v.weight", &[width, kw], 3203, 0.05));
    tensors.push(const_f32_tensor("blk.1.attn_q_norm.weight", &[head_dim], 1.0));
    tensors.push(const_f32_tensor("blk.1.attn_k_norm.weight", &[head_dim], 1.0));
    tensors.push(f32_tensor("blk.1.attn_output.weight", &[d_attn, width], 3204, 0.05));
    tensors.push(const_f32_tensor("blk.1.post_attention_norm.weight", &[width], 1.0));
    tensors.push(f32_tensor("blk.1.ffn_gate.weight", &[width, hidden], 3205, 0.05));
    tensors.push(f32_tensor("blk.1.ffn_up.weight", &[width, hidden], 3206, 0.05));
    tensors.push(f32_tensor("blk.1.ffn_down.weight", &[hidden, width], 3207, 0.05));

    write_gguf(tag, "tiny-qwen35.gguf", &kvs, &tensors)
}

#[test]
fn qwen3vl_mmproj_encodes_png_with_spatial_merger_and_deepstack() {
    let mmproj = build_qwen3vl_mmproj("qwen3vl-unit", 64);
    let projector = VisionProjector::open(&mmproj).unwrap();
    assert_eq!(projector.arch(), VisionArch::Qwen3Vl);
    assert_eq!(projector.projection_dim(), 64);

    let red = ImageInput::from_url(make_data_url(16, 16, [220, 20, 20])).unwrap();
    let blue = ImageInput::from_url(make_data_url(16, 16, [20, 20, 220])).unwrap();
    let e_red = projector.encode_input(&red).unwrap();
    let e_blue = projector.encode_input(&blue).unwrap();

    // 16x16 image with patch=4, merge=2 -> 4x4 patches -> 2x2 = 4 visual tokens.
    assert_eq!((e_red.grid_w, e_red.grid_h, e_red.n_tokens), (2, 2, 4));
    assert_eq!(e_red.n_embd, 64);
    assert_eq!(e_red.embeddings.len(), 4 * 64);
    assert_eq!(e_red.deepstack.len(), 1);
    assert_eq!(e_red.deepstack[0].len(), 4 * 64);
    assert!(e_red.embeddings.iter().all(|v| v.is_finite()));

    let max_diff = e_red
        .embeddings
        .iter()
        .zip(&e_blue.embeddings)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-4, "distinct images must produce distinct vision embeddings (diff={max_diff})");
}

#[test]
fn gemma4v_mmproj_encodes_png_with_clippable_linear_and_pooling() {
    let mmproj = build_gemma4v_mmproj("gemma4v-unit", 64);
    let projector = VisionProjector::open(&mmproj).unwrap();
    assert_eq!(projector.arch(), VisionArch::Gemma4V);
    assert_eq!(projector.projection_dim(), 64);

    let green = ImageInput::from_url(make_data_url(24, 24, [10, 230, 30])).unwrap();
    let white = ImageInput::from_url(make_data_url(24, 24, [245, 245, 245])).unwrap();
    let e_green = projector.encode_input(&green).unwrap();
    let e_white = projector.encode_input(&white).unwrap();

    // 24x24 image with patch=4, merge=3 -> 6x6 patches -> 2x2 = 4 visual tokens.
    assert_eq!((e_green.grid_w, e_green.grid_h, e_green.n_tokens), (2, 2, 4));
    assert_eq!(e_green.embeddings.len(), 4 * 64);
    assert!(e_green.embeddings.iter().all(|v| v.is_finite()));
    // Output clamp on mm.input_projection is [-1.5, 1.5].
    assert!(
        e_green.embeddings.iter().all(|&v| (-1.5..=1.5).contains(&v)),
        "Gemma4ClippableLinear output clamp must be enforced"
    );

    let max_diff = e_green
        .embeddings
        .iter()
        .zip(&e_white.embeddings)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-4, "distinct images must produce distinct embeddings (diff={max_diff})");
}

#[test]
fn engine_chat_multimodal_cpu_injects_vision_embeddings() {
    let llm_path = build_tiny_dense_llm("engine-cpu", 64);
    let mmproj_path = build_qwen3vl_mmproj("engine-cpu", 64);

    let opts = EngineOptions {
        device: Device::Cpu,
        mmproj: Some(mmproj_path),
        ..EngineOptions::default()
    };
    let mut engine = Engine::open(&llm_path, &opts).unwrap();
    assert!(engine.has_vision());
    assert_eq!(engine.vision_arch(), Some(VisionArch::Qwen3Vl));

    let mut msg = Message::user(format!("{}describe", image_placeholder(0)));
    msg.images
        .push(ImageInput::from_url(make_data_url(16, 16, [255, 0, 0])).unwrap());

    let gen_opts = GenerationOptions {
        max_tokens: Some(4),
        ..GenerationOptions::default()
    };
    let mut streamed = String::new();
    let completion = engine
        .chat(&[msg], &gen_opts, |piece| {
            streamed.push_str(piece);
            true
        })
        .unwrap();
    // 4 visual tokens + text + special markers must be reflected in prompt_tokens.
    assert!(completion.prompt_tokens >= 10, "prompt_tokens={}", completion.prompt_tokens);
    assert!(completion.generated_tokens >= 1);

    // Also exercise Gemma 4 multimodal embedding injection on CPU ReferenceBackend.
    let g4_llm = build_tiny_gemma4_llm("engine-g4-cpu", 64);
    let g4_mm = build_gemma4v_mmproj("engine-g4-cpu", 64);
    let proj = VisionProjector::open(&g4_mm).unwrap();
    let enc = proj
        .encode_input(&ImageInput::from_url(make_data_url(24, 24, [120, 40, 200])).unwrap())
        .unwrap();
    let cfg = Config {
        context_tokens: 128,
        batch_tokens: 64,
        prefill_chunk: 64,
        threads: 2,
    };
    let mut g4_ref = ReferenceBackend::open(&g4_llm, &cfg).unwrap();
    g4_ref.reset().unwrap();
    g4_ref.evaluate(&[10, 20], 0).unwrap();
    g4_ref.evaluate_embeddings(&enc.embeddings, 2).unwrap();
    g4_ref.evaluate(&[30], 2 + enc.n_tokens as u32).unwrap();
    let g4_logits = g4_ref.logits().unwrap();
    assert!(g4_logits.iter().all(|v| v.is_finite()));

    // Also exercise Qwen3.5 (DeltaNet + Full Attention) multimodal embedding injection on CPU.
    let q35_llm = build_tiny_qwen35_llm("engine-q35-cpu", 64);
    let q35_mm = build_qwen3vl_mmproj("engine-q35-cpu", 64);
    let q35_proj = VisionProjector::open(&q35_mm).unwrap();
    let q35_enc = q35_proj
        .encode_input(&ImageInput::from_url(make_data_url(16, 16, [40, 200, 120])).unwrap())
        .unwrap();
    let mut q35_ref = ReferenceBackend::open(&q35_llm, &cfg).unwrap();
    q35_ref.reset().unwrap();
    q35_ref.evaluate(&[10, 20], 0).unwrap();
    q35_ref.evaluate_embeddings(&q35_enc.embeddings, 2).unwrap();
    q35_ref.evaluate(&[30], 2 + q35_enc.n_tokens as u32).unwrap();
    assert!(q35_ref.logits().unwrap().iter().all(|v| v.is_finite()));
}

#[cfg(feature = "cuda")]
#[test]
fn multimodal_embedding_injection_cpu_vs_cuda_parity_dense_and_gemma4() {
    use palito::cuda::{CudaMatmul, CudaOptions, open_backend};

    if !palito::cuda::is_available(0) {
        return;
    }

    let check_parity = |model_path: &Path, mmproj_path: &Path, label: &str| {
        let proj = VisionProjector::open(mmproj_path).unwrap();
        let img = ImageInput::from_url(make_data_url(24, 24, [180, 90, 40])).unwrap();
        let enc = proj.encode_input(&img).unwrap();

        let cfg = Config {
            context_tokens: 128,
            batch_tokens: 64,
            prefill_chunk: 64,
            threads: 2,
        };
        let mut cpu = ReferenceBackend::open(model_path, &cfg).unwrap();
        let mut cuda = open_backend(
            model_path,
            &cfg,
            CudaOptions {
                matmul: CudaMatmul::F32,
                decode_graph: false,
                ..CudaOptions::default()
            },
        )
        .unwrap();

        // Interleave tokens -> vision embeddings -> tokens and compare final logits.
        let prefix = vec![10i32, 20, 30];
        let suffix = vec![40i32, 50];
        cpu.reset().unwrap();
        cpu.evaluate(&prefix, 0).unwrap();
        cpu.evaluate_embeddings(&enc.embeddings, prefix.len() as u32).unwrap();
        cpu.evaluate(&suffix, (prefix.len() + enc.n_tokens) as u32).unwrap();
        let cpu_logits = cpu.logits().unwrap().to_vec();

        cuda.reset().unwrap();
        cuda.evaluate(&prefix, 0).unwrap();
        cuda.evaluate_embeddings(&enc.embeddings, prefix.len() as u32).unwrap();
        cuda.evaluate(&suffix, (prefix.len() + enc.n_tokens) as u32).unwrap();
        let cuda_logits = cuda.logits().unwrap().to_vec();

        assert_eq!(cpu_logits.len(), cuda_logits.len());
        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in cpu_logits.iter().zip(&cuda_logits) {
            max_abs = max_abs.max((a - b).abs());
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(
            max_abs <= 1e-3 && cos >= 0.99999,
            "{label}: CPU vs CUDA multimodal parity mismatch: max_abs={max_abs}, cos={cos}"
        );
    };

    let dense_llm = build_tiny_dense_llm("cuda-parity-dense", 64);
    let qwen_mm = build_qwen3vl_mmproj("cuda-parity-dense", 64);
    check_parity(&dense_llm, &qwen_mm, "Dense + Qwen3VL");

    let g4_llm = build_tiny_gemma4_llm("cuda-parity-gemma4", 64);
    let g4_mm = build_gemma4v_mmproj("cuda-parity-gemma4", 64);
    check_parity(&g4_llm, &g4_mm, "Gemma4 + Gemma4V");

    let q35_llm = build_tiny_qwen35_llm("cuda-parity-qwen35", 64);
    let q35_mm = build_qwen3vl_mmproj("cuda-parity-qwen35", 64);
    check_parity(&q35_llm, &q35_mm, "Qwen3.5 + Qwen3VL");
}

struct ServerGuard {
    child: Child,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_server(port: u16, model: &Path, mmproj: Option<&Path>) -> ServerGuard {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_palito"));
    cmd.args([
        "serve",
        "--backend",
        "cpu",
        "--context",
        "256",
        "--port",
        &port.to_string(),
        "--model",
    ])
    .arg(model);
    if let Some(mm) = mmproj {
        cmd.arg("--mmproj").arg(mm);
    }
    let mut child = cmd
        .env_remove("PALITO_API_KEY")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    loop {
        let line = lines.next().expect("palito serve exited early").unwrap();
        if line.starts_with("Serving") {
            break;
        }
    }
    std::thread::spawn(move || lines.for_each(drop));
    ServerGuard { child }
}

fn http_json(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let status = response[9..12].parse().unwrap();
    let body = response.split_once("\r\n\r\n").map_or("", |(_, b)| b).to_owned();
    (status, body)
}

#[test]
fn serve_multimodal_openai_anthropic_and_responses_endpoints() {
    let llm_path = build_tiny_dense_llm("serve-mm", 64);
    let mmproj_path = build_qwen3vl_mmproj("serve-mm", 64);
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(make_png_bytes(16, 16, [50, 180, 90]));
    let data_url = format!("data:image/png;base64,{png_b64}");

    // 1. With --mmproj attached: all 3 multimodal APIs succeed.
    let port_mm = 18941;
    let _srv_mm = spawn_server(port_mm, &llm_path, Some(&mmproj_path));

    let (st, body) = http_json(port_mm, "GET", "/health", None);
    assert_eq!(st, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["vision"], json!(true));
    assert_eq!(health["vision_arch"], json!("qwen3vl_merger"));

    // OpenAI /v1/chat/completions (non-streaming)
    let (st, body) = http_json(
        port_mm,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tiny",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "describe"}
                ]
            }]
        })),
    );
    assert_eq!(st, 200, "OpenAI chat/completions failed: {body}");
    let resp: Value = serde_json::from_str(&body).unwrap();
    assert!(resp["usage"]["prompt_tokens"].as_u64().unwrap() >= 10);

    // OpenAI /v1/chat/completions (SSE streaming)
    let (st, sse) = http_json(
        port_mm,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tiny",
            "max_tokens": 3,
            "stream": true,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "hi"}
                ]
            }]
        })),
    );
    assert_eq!(st, 200, "OpenAI streaming failed: {sse}");
    assert!(sse.contains("data: [DONE]"), "{sse}");

    // Anthropic /v1/messages with base64 image block
    let (st, body) = http_json(
        port_mm,
        "POST",
        "/v1/messages",
        Some(json!({
            "model": "tiny",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    {"type": "text", "text": "what is this?"}
                ]
            }]
        })),
    );
    assert_eq!(st, 200, "Anthropic /v1/messages failed: {body}");

    // OpenAI Responses /v1/responses with input_image
    let (st, body) = http_json(
        port_mm,
        "POST",
        "/v1/responses",
        Some(json!({
            "model": "tiny",
            "max_output_tokens": 4,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": data_url},
                    {"type": "input_text", "text": "what is this?"}
                ]
            }]
        })),
    );
    assert_eq!(st, 200, "OpenAI /v1/responses failed: {body}");

    // 2. Without --mmproj: /health reports vision=false and image_url returns 400.
    let port_no = 18942;
    let _srv_no = spawn_server(port_no, &llm_path, None);
    let (st, body) = http_json(port_no, "GET", "/health", None);
    assert_eq!(st, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["vision"], json!(false));

    let (st, body) = http_json(
        port_no,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "tiny",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "describe"}
                ]
            }]
        })),
    );
    assert_eq!(st, 400, "expected 400 without --mmproj, got {st}: {body}");
    assert!(body.contains("no vision projector loaded"), "{body}");
}
