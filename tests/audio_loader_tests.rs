//! TDD integration tests for GGUF STT & TTS weight loaders (`src/audio/loader.rs`)
//! and audio model entries in `registry/models.json`.

use palito::{
    Error,
    audio::{
        CpuSttEngine, CpuTtsEngine, MelConfig, SttConfig, SttConv1dWeights,
        SttDecoderLayerWeights, SttEncoderLayerWeights, SttLayerNormWeights, SttLinearWeights,
        SttWeights, TtsActivation, TtsConfig, TtsConv1dWeights, TtsConvTranspose1dWeights,
        TtsRequest, TtsResidualBlockWeights, TtsUpsampleStageWeights, TtsWeights,
        load_stt_weights_from_gguf, load_tts_weights_from_gguf,
    },
    slots::CancelFlag,
};
use std::{
    f32::consts::PI,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

// ---------------------------------------------------------------------------
// Minimal Synthetic GGUF v3 Writer (test helper)
// ---------------------------------------------------------------------------

const GGUF_TYPE_F32: u32 = 0;
const GGUF_TYPE_F16: u32 = 1;

enum MetaVal {
    U32(u32),
    F32(f32),
    Str(String),
    StrArray(Vec<String>),
}

struct GgufBuilder {
    metadata: Vec<(String, MetaVal)>,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn meta_u32(&mut self, k: impl Into<String>, v: u32) {
        self.metadata.push((k.into(), MetaVal::U32(v)));
    }

    fn meta_f32(&mut self, k: impl Into<String>, v: f32) {
        self.metadata.push((k.into(), MetaVal::F32(v)));
    }

    fn meta_str(&mut self, k: impl Into<String>, v: impl Into<String>) {
        self.metadata.push((k.into(), MetaVal::Str(v.into())));
    }

    fn meta_str_array(&mut self, k: impl Into<String>, v: Vec<String>) {
        self.metadata.push((k.into(), MetaVal::StrArray(v)));
    }

    fn tensor_f32(&mut self, name: impl Into<String>, dims: Vec<usize>, data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors
            .push((name.into(), dims, GGUF_TYPE_F32, bytes));
    }

    fn tensor_f16(&mut self, name: impl Into<String>, dims: Vec<usize>, data: &[f32]) {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            let bits = f32_to_f16_bits(v);
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        self.tensors
            .push((name.into(), dims, GGUF_TYPE_F16, bytes));
    }

    fn tensor_raw(&mut self, name: impl Into<String>, dims: Vec<usize>, kind: u32, bytes: Vec<u8>) {
        self.tensors.push((name.into(), dims, kind, bytes));
    }

    fn write_to(&self, path: &Path) {
        const ALIGN: usize = 32;
        let align = |n: usize| (n + ALIGN - 1) & !(ALIGN - 1);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

        for (k, v) in &self.metadata {
            write_gguf_str(&mut buf, k);
            match v {
                MetaVal::U32(n) => {
                    buf.extend_from_slice(&4u32.to_le_bytes()); // GGUF_METADATA_VALUE_TYPE_UINT32
                    buf.extend_from_slice(&n.to_le_bytes());
                }
                MetaVal::F32(f) => {
                    buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_METADATA_VALUE_TYPE_FLOAT32
                    buf.extend_from_slice(&f.to_le_bytes());
                }
                MetaVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_METADATA_VALUE_TYPE_STRING
                    write_gguf_str(&mut buf, s);
                }
                MetaVal::StrArray(items) => {
                    buf.extend_from_slice(&9u32.to_le_bytes()); // GGUF_METADATA_VALUE_TYPE_ARRAY
                    buf.extend_from_slice(&8u32.to_le_bytes()); // element type STRING
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        write_gguf_str(&mut buf, s);
                    }
                }
            }
        }

        let mut rel_offset = 0usize;
        for (name, dims, kind, data) in &self.tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&kind.to_le_bytes());
            buf.extend_from_slice(&(rel_offset as u64).to_le_bytes());
            rel_offset = align(rel_offset + data.len());
        }

        buf.resize(align(buf.len()), 0);

        for (_, _, _, data) in &self.tensors {
            buf.extend_from_slice(data);
            let pad = align(data.len()) - data.len();
            buf.resize(buf.len() + pad, 0);
        }

        fs::write(path, &buf).expect("write synthetic GGUF file");
    }
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// IEEE 754 binary32 -> binary16 conversion for test fixtures (finite normal/zero values).
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp <= 0 {
        return sign;
    }
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn temp_gguf_path(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "palito_audio_loader_test_{}_{}_{}",
        std::process::id(),
        label,
        id
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir.join(format!("{label}.gguf"))
}

// ---------------------------------------------------------------------------
// Deterministic Synthetic Weight Fixtures
// ---------------------------------------------------------------------------

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

fn det_positive_vec(len: usize, seed: u64, min_val: f32, max_val: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
        out.push(min_val + u * (max_val - min_val));
    }
    out
}

fn sine_wave(sample_rate_hz: u32, freq_hz: f32, amplitude: f32, n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|i| {
            let t = i as f32 / sample_rate_hz as f32;
            amplitude * (2.0 * PI * freq_hz * t).sin()
        })
        .collect()
}

fn synthetic_stt_weights() -> SttWeights {
    let mel = MelConfig {
        sample_rate_hz: 16_000,
        n_fft: 400,
        hop_length: 160,
        n_mels: 32,
        f_min: 0.0,
        f_max: 8_000.0,
    };
    let d_model = 32;
    let n_head = 4;
    let d_ff = 64;
    let n_encoder_layers = 2;
    let n_decoder_layers = 2;
    let vocab_size = 24;
    let max_source_positions = 64;
    let max_target_positions = 32;

    let config = SttConfig {
        mel: mel.clone(),
        d_model,
        n_head,
        d_ff,
        n_encoder_layers,
        n_decoder_layers,
        vocab_size,
        max_source_positions,
        max_target_positions,
        sot_token_id: 1,
        eot_token_id: 2,
        max_decode_tokens: 8,
        eps: 1e-5,
    };

    let make_linear = |in_dim: usize, out_dim: usize, seed: u64, with_bias: bool| SttLinearWeights {
        in_dim,
        out_dim,
        weight: det_vec(out_dim * in_dim, seed, 0.12),
        bias: with_bias.then(|| det_vec(out_dim, seed + 1, 0.03)),
    };
    let make_ln = |seed: u64| SttLayerNormWeights {
        weight: vec![1.0; d_model],
        bias: det_vec(d_model, seed, 0.02),
    };

    let conv1 = SttConv1dWeights {
        in_channels: mel.n_mels,
        out_channels: d_model,
        kernel_size: 3,
        stride: 1,
        padding: 1,
        weight: det_vec(d_model * mel.n_mels * 3, 10, 0.08),
        bias: det_vec(d_model, 11, 0.02),
    };
    let conv2 = SttConv1dWeights {
        in_channels: d_model,
        out_channels: d_model,
        kernel_size: 3,
        stride: 2,
        padding: 1,
        weight: det_vec(d_model * d_model * 3, 20, 0.08),
        bias: det_vec(d_model, 21, 0.02),
    };

    let mut encoder_layers = Vec::with_capacity(n_encoder_layers);
    for il in 0..n_encoder_layers {
        let s = 100 + (il as u64) * 50;
        encoder_layers.push(SttEncoderLayerWeights {
            self_attn_ln: make_ln(s + 1),
            q_proj: make_linear(d_model, d_model, s + 2, true),
            k_proj: make_linear(d_model, d_model, s + 4, false),
            v_proj: make_linear(d_model, d_model, s + 6, true),
            o_proj: make_linear(d_model, d_model, s + 8, true),
            ffn_ln: make_ln(s + 10),
            fc1: make_linear(d_model, d_ff, s + 12, true),
            fc2: make_linear(d_ff, d_model, s + 14, true),
        });
    }

    let mut decoder_layers = Vec::with_capacity(n_decoder_layers);
    for il in 0..n_decoder_layers {
        let s = 1000 + (il as u64) * 80;
        decoder_layers.push(SttDecoderLayerWeights {
            self_attn_ln: make_ln(s + 1),
            self_q_proj: make_linear(d_model, d_model, s + 2, true),
            self_k_proj: make_linear(d_model, d_model, s + 4, false),
            self_v_proj: make_linear(d_model, d_model, s + 6, true),
            self_o_proj: make_linear(d_model, d_model, s + 8, true),
            cross_attn_ln: make_ln(s + 10),
            cross_q_proj: make_linear(d_model, d_model, s + 12, true),
            cross_k_proj: make_linear(d_model, d_model, s + 14, false),
            cross_v_proj: make_linear(d_model, d_model, s + 16, true),
            cross_o_proj: make_linear(d_model, d_model, s + 18, true),
            ffn_ln: make_ln(s + 20),
            fc1: make_linear(d_model, d_ff, s + 22, true),
            fc2: make_linear(d_ff, d_model, s + 24, true),
        });
    }

    let vocab_pieces: Vec<String> = (0..vocab_size)
        .map(|i| match i {
            0 => String::new(),
            1 => "<|sot|>".to_string(),
            2 => "<|eot|>".to_string(),
            _ => format!("w{i} "),
        })
        .collect();

    SttWeights {
        config,
        conv1,
        conv2,
        enc_pos_embd: det_vec(max_source_positions * d_model, 30, 0.05),
        encoder_layers,
        enc_ln_post: make_ln(40),
        token_embd: det_vec(vocab_size * d_model, 50, 0.25),
        dec_pos_embd: det_vec(max_target_positions * d_model, 60, 0.05),
        decoder_layers,
        dec_ln_post: make_ln(70),
        vocab_pieces,
    }
}

fn build_stt_gguf(w: &SttWeights, use_f16_matrices: bool, omit_tensor: Option<&str>) -> GgufBuilder {
    let c = &w.config;
    let mut b = GgufBuilder::new();
    b.meta_str("general.architecture", "whisper");
    b.meta_u32("whisper.audio.sample_rate", c.mel.sample_rate_hz);
    b.meta_u32("whisper.audio.n_fft", c.mel.n_fft as u32);
    b.meta_u32("whisper.audio.hop_length", c.mel.hop_length as u32);
    b.meta_u32("whisper.audio.n_mels", c.mel.n_mels as u32);
    b.meta_f32("whisper.audio.f_min", c.mel.f_min);
    b.meta_f32("whisper.audio.f_max", c.mel.f_max);
    b.meta_u32("whisper.embedding_length", c.d_model as u32);
    b.meta_u32("whisper.attention.head_count", c.n_head as u32);
    b.meta_u32("whisper.feed_forward_length", c.d_ff as u32);
    b.meta_u32("whisper.encoder.block_count", c.n_encoder_layers as u32);
    b.meta_u32("whisper.decoder.block_count", c.n_decoder_layers as u32);
    b.meta_u32("whisper.vocab_size", c.vocab_size as u32);
    b.meta_u32(
        "whisper.encoder.max_source_positions",
        c.max_source_positions as u32,
    );
    b.meta_u32(
        "whisper.decoder.max_target_positions",
        c.max_target_positions as u32,
    );
    b.meta_u32("whisper.sot_token_id", c.sot_token_id as u32);
    b.meta_u32("whisper.eot_token_id", c.eot_token_id as u32);
    b.meta_u32("whisper.max_decode_tokens", c.max_decode_tokens as u32);
    b.meta_f32("whisper.attention.layer_norm_epsilon", c.eps);
    b.meta_u32("whisper.encoder.conv1.stride", c.conv1_stride_or(w.conv1.stride));
    b.meta_u32("whisper.encoder.conv1.padding", w.conv1.padding as u32);
    b.meta_u32("whisper.encoder.conv2.stride", w.conv2.stride as u32);
    b.meta_u32("whisper.encoder.conv2.padding", w.conv2.padding as u32);
    b.meta_str_array("tokenizer.ggml.tokens", w.vocab_pieces.clone());

    let add_f32 = |b: &mut GgufBuilder, name: String, dims: Vec<usize>, data: &[f32]| {
        if omit_tensor == Some(name.as_str()) {
            return;
        }
        b.tensor_f32(name, dims, data);
    };
    let add_mat = |b: &mut GgufBuilder, name: String, dims: Vec<usize>, data: &[f32]| {
        if omit_tensor == Some(name.as_str()) {
            return;
        }
        if use_f16_matrices {
            b.tensor_f16(name, dims, data);
        } else {
            b.tensor_f32(name, dims, data);
        }
    };

    // Conv stem
    add_f32(
        &mut b,
        "encoder.conv1.weight".into(),
        vec![w.conv1.kernel_size, w.conv1.in_channels, w.conv1.out_channels],
        &w.conv1.weight,
    );
    add_f32(&mut b, "encoder.conv1.bias".into(), vec![w.conv1.out_channels], &w.conv1.bias);
    add_f32(
        &mut b,
        "encoder.conv2.weight".into(),
        vec![w.conv2.kernel_size, w.conv2.in_channels, w.conv2.out_channels],
        &w.conv2.weight,
    );
    add_f32(&mut b, "encoder.conv2.bias".into(), vec![w.conv2.out_channels], &w.conv2.bias);
    add_f32(
        &mut b,
        "encoder.positional_embedding".into(),
        vec![c.d_model, c.max_source_positions],
        &w.enc_pos_embd,
    );

    // Encoder layers
    for (i, l) in w.encoder_layers.iter().enumerate() {
        add_f32(&mut b, format!("encoder.blocks.{i}.attn_ln.weight"), vec![c.d_model], &l.self_attn_ln.weight);
        add_f32(&mut b, format!("encoder.blocks.{i}.attn_ln.bias"), vec![c.d_model], &l.self_attn_ln.bias);
        for (suffix, lin) in [
            ("attn.query", &l.q_proj),
            ("attn.key", &l.k_proj),
            ("attn.value", &l.v_proj),
            ("attn.out", &l.o_proj),
            ("mlp.0", &l.fc1),
            ("mlp.2", &l.fc2),
        ] {
            add_mat(
                &mut b,
                format!("encoder.blocks.{i}.{suffix}.weight"),
                vec![lin.in_dim, lin.out_dim],
                &lin.weight,
            );
            if let Some(bias) = &lin.bias {
                add_f32(&mut b, format!("encoder.blocks.{i}.{suffix}.bias"), vec![lin.out_dim], bias);
            }
        }
        add_f32(&mut b, format!("encoder.blocks.{i}.mlp_ln.weight"), vec![c.d_model], &l.ffn_ln.weight);
        add_f32(&mut b, format!("encoder.blocks.{i}.mlp_ln.bias"), vec![c.d_model], &l.ffn_ln.bias);
    }
    add_f32(&mut b, "encoder.ln_post.weight".into(), vec![c.d_model], &w.enc_ln_post.weight);
    add_f32(&mut b, "encoder.ln_post.bias".into(), vec![c.d_model], &w.enc_ln_post.bias);

    // Decoder embeddings & layers
    add_mat(
        &mut b,
        "decoder.token_embedding.weight".into(),
        vec![c.d_model, c.vocab_size],
        &w.token_embd,
    );
    add_f32(
        &mut b,
        "decoder.positional_embedding".into(),
        vec![c.d_model, c.max_target_positions],
        &w.dec_pos_embd,
    );
    for (i, l) in w.decoder_layers.iter().enumerate() {
        add_f32(&mut b, format!("decoder.blocks.{i}.attn_ln.weight"), vec![c.d_model], &l.self_attn_ln.weight);
        add_f32(&mut b, format!("decoder.blocks.{i}.attn_ln.bias"), vec![c.d_model], &l.self_attn_ln.bias);
        add_f32(&mut b, format!("decoder.blocks.{i}.cross_attn_ln.weight"), vec![c.d_model], &l.cross_attn_ln.weight);
        add_f32(&mut b, format!("decoder.blocks.{i}.cross_attn_ln.bias"), vec![c.d_model], &l.cross_attn_ln.bias);
        add_f32(&mut b, format!("decoder.blocks.{i}.mlp_ln.weight"), vec![c.d_model], &l.ffn_ln.weight);
        add_f32(&mut b, format!("decoder.blocks.{i}.mlp_ln.bias"), vec![c.d_model], &l.ffn_ln.bias);

        for (suffix, lin) in [
            ("attn.query", &l.self_q_proj),
            ("attn.key", &l.self_k_proj),
            ("attn.value", &l.self_v_proj),
            ("attn.out", &l.self_o_proj),
            ("cross_attn.query", &l.cross_q_proj),
            ("cross_attn.key", &l.cross_k_proj),
            ("cross_attn.value", &l.cross_v_proj),
            ("cross_attn.out", &l.cross_o_proj),
            ("mlp.0", &l.fc1),
            ("mlp.2", &l.fc2),
        ] {
            add_mat(
                &mut b,
                format!("decoder.blocks.{i}.{suffix}.weight"),
                vec![lin.in_dim, lin.out_dim],
                &lin.weight,
            );
            if let Some(bias) = &lin.bias {
                add_f32(&mut b, format!("decoder.blocks.{i}.{suffix}.bias"), vec![lin.out_dim], bias);
            }
        }
    }
    add_f32(&mut b, "decoder.ln.weight".into(), vec![c.d_model], &w.dec_ln_post.weight);
    add_f32(&mut b, "decoder.ln.bias".into(), vec![c.d_model], &w.dec_ln_post.bias);

    b
}

trait StrideHelper {
    fn conv1_stride_or(&self, s: usize) -> u32 {
        s as u32
    }
}
impl StrideHelper for SttConfig {}

fn make_tts_conv1d(
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    seed: u64,
    scale: f32,
) -> TtsConv1dWeights {
    TtsConv1dWeights {
        in_channels: in_c,
        out_channels: out_c,
        kernel_size,
        stride,
        padding,
        dilation,
        weight: det_vec(out_c * in_c * kernel_size, seed, scale),
        bias: det_vec(out_c, seed + 1, scale * 0.25),
    }
}

fn make_tts_conv_transpose1d(
    in_c: usize,
    out_c: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    seed: u64,
    scale: f32,
) -> TtsConvTranspose1dWeights {
    TtsConvTranspose1dWeights {
        in_channels: in_c,
        out_channels: out_c,
        kernel_size,
        stride,
        padding,
        weight: det_vec(in_c * out_c * kernel_size, seed, scale),
        bias: det_vec(out_c, seed + 1, scale * 0.25),
    }
}

fn make_tts_res_block(
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    activation: TtsActivation,
    seed: u64,
) -> TtsResidualBlockWeights {
    let pad1 = (dilation * (kernel_size - 1)) / 2;
    let pad2 = (kernel_size - 1) / 2;
    let (snake_alpha1, snake_alpha2) = match activation {
        TtsActivation::Silu => (Vec::new(), Vec::new()),
        TtsActivation::Snake => (
            det_positive_vec(channels, seed + 2, 0.5, 2.5),
            det_positive_vec(channels, seed + 3, 0.5, 2.5),
        ),
    };
    TtsResidualBlockWeights {
        channels,
        activation,
        snake_alpha1,
        conv1: make_tts_conv1d(channels, channels, kernel_size, 1, pad1, dilation, seed + 10, 0.035),
        snake_alpha2,
        conv2: make_tts_conv1d(channels, channels, kernel_size, 1, pad2, 1, seed + 20, 0.035),
    }
}

fn synthetic_tts_weights() -> TtsWeights {
    let vocab_size = 128;
    let n_voices = 4;
    let d_acoustic = 24;
    let mel_channels = 16;

    let config = TtsConfig {
        sample_rate_hz: 24_000,
        vocab_size,
        n_voices,
        d_acoustic,
        mel_channels,
        base_frames_per_token: 4,
        chunk_samples: 160,
        stream_channel_capacity: 4,
    };

    let acoustic_in_conv = make_tts_conv1d(d_acoustic, d_acoustic, 3, 1, 1, 1, 100, 0.05);
    let acoustic_blocks = vec![
        make_tts_res_block(d_acoustic, 3, 1, TtsActivation::Silu, 200),
        make_tts_res_block(d_acoustic, 3, 2, TtsActivation::Silu, 250),
    ];
    let acoustic_out_conv = make_tts_conv1d(d_acoustic, mel_channels, 3, 1, 1, 1, 300, 0.05);
    let vocoder_conv_pre = make_tts_conv1d(mel_channels, 32, 3, 1, 1, 1, 400, 0.05);

    let stage0 = TtsUpsampleStageWeights {
        activation: TtsActivation::Silu,
        snake_alpha: Vec::new(),
        upsample: make_tts_conv_transpose1d(32, 16, 8, 4, 2, 500, 0.04),
        res_blocks: vec![
            make_tts_res_block(16, 3, 1, TtsActivation::Snake, 520),
            make_tts_res_block(16, 3, 3, TtsActivation::Snake, 560),
        ],
    };
    let stage1 = TtsUpsampleStageWeights {
        activation: TtsActivation::Snake,
        snake_alpha: det_positive_vec(16, 600, 0.5, 2.0),
        upsample: make_tts_conv_transpose1d(16, 8, 8, 4, 2, 610, 0.04),
        res_blocks: vec![
            make_tts_res_block(8, 3, 1, TtsActivation::Snake, 630),
            make_tts_res_block(8, 5, 2, TtsActivation::Snake, 670),
        ],
    };
    let vocoder_conv_post = make_tts_conv1d(8, 1, 5, 1, 2, 1, 700, 0.06);

    TtsWeights {
        config,
        token_embd: det_vec(vocab_size * d_acoustic, 10, 0.2),
        voice_embd: det_vec(n_voices * d_acoustic, 20, 0.15),
        voice_names: vec![
            "af_bella".to_string(),
            "am_adam".to_string(),
            "bf_emma".to_string(),
            "bm_george".to_string(),
        ],
        acoustic_in_conv,
        acoustic_blocks,
        acoustic_out_conv,
        vocoder_conv_pre,
        vocoder_stages: vec![stage0, stage1],
        vocoder_post_activation: TtsActivation::Snake,
        vocoder_post_snake_alpha: det_positive_vec(8, 690, 0.5, 2.0),
        vocoder_conv_post,
    }
}

fn act_str(a: TtsActivation) -> &'static str {
    match a {
        TtsActivation::Silu => "silu",
        TtsActivation::Snake => "snake",
    }
}

fn build_tts_gguf(w: &TtsWeights, omit_tensor: Option<&str>) -> GgufBuilder {
    let c = &w.config;
    let mut b = GgufBuilder::new();
    b.meta_str("general.architecture", "kokoro");
    b.meta_u32("kokoro.sample_rate", c.sample_rate_hz);
    b.meta_u32("kokoro.vocab_size", c.vocab_size as u32);
    b.meta_u32("kokoro.n_voices", c.n_voices as u32);
    b.meta_u32("kokoro.d_acoustic", c.d_acoustic as u32);
    b.meta_u32("kokoro.mel_channels", c.mel_channels as u32);
    b.meta_u32("kokoro.base_frames_per_token", c.base_frames_per_token as u32);
    b.meta_u32("kokoro.chunk_samples", c.chunk_samples as u32);
    b.meta_u32(
        "kokoro.stream_channel_capacity",
        c.stream_channel_capacity as u32,
    );
    b.meta_str_array("kokoro.voice_names", w.voice_names.clone());
    b.meta_u32("kokoro.acoustic.block_count", w.acoustic_blocks.len() as u32);
    b.meta_u32("kokoro.vocoder.stage_count", w.vocoder_stages.len() as u32);
    b.meta_str(
        "kokoro.vocoder.post_activation",
        act_str(w.vocoder_post_activation),
    );

    let add_conv_meta = |b: &mut GgufBuilder, prefix: &str, conv: &TtsConv1dWeights| {
        b.meta_u32(format!("{prefix}.stride"), conv.stride as u32);
        b.meta_u32(format!("{prefix}.padding"), conv.padding as u32);
        b.meta_u32(format!("{prefix}.dilation"), conv.dilation as u32);
    };
    add_conv_meta(&mut b, "acoustic.in_conv", &w.acoustic_in_conv);
    add_conv_meta(&mut b, "acoustic.out_conv", &w.acoustic_out_conv);
    add_conv_meta(&mut b, "vocoder.conv_pre", &w.vocoder_conv_pre);
    add_conv_meta(&mut b, "vocoder.conv_post", &w.vocoder_conv_post);

    for (i, blk) in w.acoustic_blocks.iter().enumerate() {
        b.meta_str(format!("acoustic.blocks.{i}.activation"), act_str(blk.activation));
        add_conv_meta(&mut b, &format!("acoustic.blocks.{i}.conv1"), &blk.conv1);
        add_conv_meta(&mut b, &format!("acoustic.blocks.{i}.conv2"), &blk.conv2);
    }
    for (s, stage) in w.vocoder_stages.iter().enumerate() {
        b.meta_str(format!("vocoder.stages.{s}.activation"), act_str(stage.activation));
        b.meta_u32(
            format!("vocoder.stages.{s}.upsample.stride"),
            stage.upsample.stride as u32,
        );
        b.meta_u32(
            format!("vocoder.stages.{s}.upsample.padding"),
            stage.upsample.padding as u32,
        );
        b.meta_u32(
            format!("vocoder.stages.{s}.res_block_count"),
            stage.res_blocks.len() as u32,
        );
        for (r, blk) in stage.res_blocks.iter().enumerate() {
            b.meta_str(
                format!("vocoder.stages.{s}.res_blocks.{r}.activation"),
                act_str(blk.activation),
            );
            add_conv_meta(
                &mut b,
                &format!("vocoder.stages.{s}.res_blocks.{r}.conv1"),
                &blk.conv1,
            );
            add_conv_meta(
                &mut b,
                &format!("vocoder.stages.{s}.res_blocks.{r}.conv2"),
                &blk.conv2,
            );
        }
    }

    let add_f32 = |b: &mut GgufBuilder, name: String, dims: Vec<usize>, data: &[f32]| {
        if omit_tensor == Some(name.as_str()) {
            return;
        }
        b.tensor_f32(name, dims, data);
    };
    let add_conv = |b: &mut GgufBuilder, prefix: &str, conv: &TtsConv1dWeights| {
        add_f32(
            b,
            format!("{prefix}.weight"),
            vec![conv.kernel_size, conv.in_channels, conv.out_channels],
            &conv.weight,
        );
        add_f32(b, format!("{prefix}.bias"), vec![conv.out_channels], &conv.bias);
    };

    add_f32(
        &mut b,
        "token_embd.weight".into(),
        vec![c.d_acoustic, c.vocab_size],
        &w.token_embd,
    );
    add_f32(
        &mut b,
        "voice_embd.weight".into(),
        vec![c.d_acoustic, c.n_voices],
        &w.voice_embd,
    );
    add_conv(&mut b, "acoustic.in_conv", &w.acoustic_in_conv);
    for (i, blk) in w.acoustic_blocks.iter().enumerate() {
        if blk.activation == TtsActivation::Snake {
            add_f32(
                &mut b,
                format!("acoustic.blocks.{i}.snake_alpha1"),
                vec![blk.channels],
                &blk.snake_alpha1,
            );
            add_f32(
                &mut b,
                format!("acoustic.blocks.{i}.snake_alpha2"),
                vec![blk.channels],
                &blk.snake_alpha2,
            );
        }
        add_conv(&mut b, &format!("acoustic.blocks.{i}.conv1"), &blk.conv1);
        add_conv(&mut b, &format!("acoustic.blocks.{i}.conv2"), &blk.conv2);
    }
    add_conv(&mut b, "acoustic.out_conv", &w.acoustic_out_conv);
    add_conv(&mut b, "vocoder.conv_pre", &w.vocoder_conv_pre);

    for (s, stage) in w.vocoder_stages.iter().enumerate() {
        if stage.activation == TtsActivation::Snake {
            add_f32(
                &mut b,
                format!("vocoder.stages.{s}.snake_alpha"),
                vec![stage.upsample.in_channels],
                &stage.snake_alpha,
            );
        }
        add_f32(
            &mut b,
            format!("vocoder.stages.{s}.upsample.weight"),
            vec![
                stage.upsample.kernel_size,
                stage.upsample.out_channels,
                stage.upsample.in_channels,
            ],
            &stage.upsample.weight,
        );
        add_f32(
            &mut b,
            format!("vocoder.stages.{s}.upsample.bias"),
            vec![stage.upsample.out_channels],
            &stage.upsample.bias,
        );
        for (r, blk) in stage.res_blocks.iter().enumerate() {
            if blk.activation == TtsActivation::Snake {
                add_f32(
                    &mut b,
                    format!("vocoder.stages.{s}.res_blocks.{r}.snake_alpha1"),
                    vec![blk.channels],
                    &blk.snake_alpha1,
                );
                add_f32(
                    &mut b,
                    format!("vocoder.stages.{s}.res_blocks.{r}.snake_alpha2"),
                    vec![blk.channels],
                    &blk.snake_alpha2,
                );
            }
            add_conv(
                &mut b,
                &format!("vocoder.stages.{s}.res_blocks.{r}.conv1"),
                &blk.conv1,
            );
            add_conv(
                &mut b,
                &format!("vocoder.stages.{s}.res_blocks.{r}.conv2"),
                &blk.conv2,
            );
        }
    }

    if w.vocoder_post_activation == TtsActivation::Snake {
        add_f32(
            &mut b,
            "vocoder.post.snake_alpha".into(),
            vec![w.vocoder_conv_post.in_channels],
            &w.vocoder_post_snake_alpha,
        );
    }
    add_conv(&mut b, "vocoder.conv_post", &w.vocoder_conv_post);
    b
}

// ---------------------------------------------------------------------------
// CPU Loader & Forward Pass Tests
// ---------------------------------------------------------------------------

#[test]
fn stt_gguf_roundtrip_loads_and_runs_cpu_forward_pass() {
    let expected = synthetic_stt_weights();
    let path = temp_gguf_path("stt_f32");
    build_stt_gguf(&expected, false, None).write_to(&path);

    let loaded = load_stt_weights_from_gguf(&path).expect("load STT weights from GGUF");
    let _ = fs::remove_dir_all(path.parent().unwrap());

    assert_eq!(loaded.config, expected.config);
    assert_eq!(loaded.vocab_pieces, expected.vocab_pieces);

    let pcm = sine_wave(16_000, 440.0, 0.3, 3_200);
    let cancel = CancelFlag::new();

    let ref_engine = CpuSttEngine::new(expected).expect("ref CpuSttEngine");
    let loaded_engine = CpuSttEngine::new(loaded).expect("loaded CpuSttEngine");

    let (ref_enc, ref_frames) = ref_engine.encode_pcm(&pcm, &cancel).expect("ref encode");
    let (got_enc, got_frames) = loaded_engine.encode_pcm(&pcm, &cancel).expect("loaded encode");
    assert_eq!(got_frames, ref_frames);
    assert_eq!(got_enc, ref_enc);

    let ref_tx = ref_engine.transcribe(&pcm, &cancel).expect("ref transcribe");
    let got_tx = loaded_engine.transcribe(&pcm, &cancel).expect("loaded transcribe");
    assert_eq!(got_tx, ref_tx);
    assert!(!got_tx.token_ids.is_empty());
}

#[test]
fn stt_gguf_f16_matrices_decode_and_run_cpu_forward_pass() {
    let expected = synthetic_stt_weights();
    let path = temp_gguf_path("stt_f16");
    build_stt_gguf(&expected, true, None).write_to(&path);

    let loaded = load_stt_weights_from_gguf(&path).expect("load F16 STT weights from GGUF");
    let _ = fs::remove_dir_all(path.parent().unwrap());

    let engine = CpuSttEngine::new(loaded).expect("CpuSttEngine from F16 GGUF");
    let pcm = sine_wave(16_000, 600.0, 0.25, 3_200);
    let tx = engine
        .transcribe(&pcm, &CancelFlag::new())
        .expect("transcribe F16 STT");
    assert!(!tx.token_ids.is_empty());
    assert!(tx.encoder_frames > 0);
}

fn write_whisper_ggml_tensor_f32(buf: &mut Vec<u8>, name: &str, dims: &[usize], data: &[f32]) {
    buf.extend_from_slice(&(dims.len() as i32).to_le_bytes());
    buf.extend_from_slice(&(name.len() as i32).to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes()); // GGML_TYPE_F32
    for &d in dims {
        buf.extend_from_slice(&(d as i32).to_le_bytes());
    }
    buf.extend_from_slice(name.as_bytes());
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_whisper_ggml_tensor_f16(buf: &mut Vec<u8>, name: &str, dims: &[usize], data: &[f32]) {
    buf.extend_from_slice(&(dims.len() as i32).to_le_bytes());
    buf.extend_from_slice(&(name.len() as i32).to_le_bytes());
    buf.extend_from_slice(&1i32.to_le_bytes()); // GGML_TYPE_F16
    for &d in dims {
        buf.extend_from_slice(&(d as i32).to_le_bytes());
    }
    buf.extend_from_slice(name.as_bytes());
    for &v in data {
        buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

fn write_whisper_ggml_tensor_q8_0(buf: &mut Vec<u8>, name: &str, dims: &[usize], data: &[f32]) {
    assert_eq!(data.len() % 32, 0);
    buf.extend_from_slice(&(dims.len() as i32).to_le_bytes());
    buf.extend_from_slice(&(name.len() as i32).to_le_bytes());
    buf.extend_from_slice(&8i32.to_le_bytes()); // GGML_TYPE_Q8_0
    for &d in dims {
        buf.extend_from_slice(&(d as i32).to_le_bytes());
    }
    buf.extend_from_slice(name.as_bytes());
    for block in data.chunks_exact(32) {
        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        buf.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        for &v in block {
            let q = if scale > 0.0 {
                (v / scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            buf.push(q as u8);
        }
    }
}

fn write_synthetic_whisper_ggml_bin(w: &SttWeights, path: &Path) {
    let c = &w.config;
    let mut buf = Vec::new();

    // 1. Magic: 0x67676d6c (b"lmgg" little-endian)
    buf.extend_from_slice(&0x6767_6d6cu32.to_le_bytes());

    // 2. 11 whisper_hparams i32 fields
    for val in [
        c.vocab_size as i32,
        c.max_source_positions as i32,
        c.d_model as i32,
        c.n_head as i32,
        c.n_encoder_layers as i32,
        c.max_target_positions as i32,
        c.d_model as i32,
        c.n_head as i32,
        c.n_decoder_layers as i32,
        c.mel.n_mels as i32,
        1i32, // ftype = F16
    ] {
        buf.extend_from_slice(&val.to_le_bytes());
    }

    // 3. Mel filters section
    let n_mel_filters = c.mel.n_mels as i32;
    let n_fft_bins = (c.mel.n_fft / 2 + 1) as i32;
    buf.extend_from_slice(&n_mel_filters.to_le_bytes());
    buf.extend_from_slice(&n_fft_bins.to_le_bytes());
    for i in 0..(n_mel_filters as usize * n_fft_bins as usize) {
        buf.extend_from_slice(&((i % 7) as f32 * 0.01).to_le_bytes());
    }

    // 4. Vocabulary section
    buf.extend_from_slice(&(w.vocab_pieces.len() as i32).to_le_bytes());
    for piece in &w.vocab_pieces {
        buf.extend_from_slice(&(piece.len() as i32).to_le_bytes());
        buf.extend_from_slice(piece.as_bytes());
    }

    // 5. Tensor stream (mix of F32, F16, Q8_0, whisper.cpp 2D conv biases, and an extra tensor)
    write_whisper_ggml_tensor_f16(
        &mut buf,
        "encoder.conv1.weight",
        &[w.conv1.kernel_size, w.conv1.in_channels, w.conv1.out_channels],
        &w.conv1.weight,
    );
    // Official whisper.cpp stores conv biases with 2D ne = [1, d_model]
    write_whisper_ggml_tensor_f32(&mut buf, "encoder.conv1.bias", &[1, w.conv1.out_channels], &w.conv1.bias);
    write_whisper_ggml_tensor_f16(
        &mut buf,
        "encoder.conv2.weight",
        &[w.conv2.kernel_size, w.conv2.in_channels, w.conv2.out_channels],
        &w.conv2.weight,
    );
    write_whisper_ggml_tensor_f32(&mut buf, "encoder.conv2.bias", &[1, w.conv2.out_channels], &w.conv2.bias);
    write_whisper_ggml_tensor_f32(
        &mut buf,
        "encoder.positional_embedding",
        &[c.d_model, c.max_source_positions],
        &w.enc_pos_embd,
    );

    // Extra/unknown whisper tensor to verify the loader ignores it cleanly
    write_whisper_ggml_tensor_f32(&mut buf, "whisper.extra_alignment_heads", &[4, 2], &[0.0; 8]);

    for (i, l) in w.encoder_layers.iter().enumerate() {
        write_whisper_ggml_tensor_f32(&mut buf, &format!("encoder.blocks.{i}.attn_ln.weight"), &[c.d_model], &l.self_attn_ln.weight);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("encoder.blocks.{i}.attn_ln.bias"), &[c.d_model], &l.self_attn_ln.bias);
        for (suffix, lin) in [
            ("attn.query", &l.q_proj),
            ("attn.key", &l.k_proj),
            ("attn.value", &l.v_proj),
            ("attn.out", &l.o_proj),
            ("mlp.0", &l.fc1),
            ("mlp.2", &l.fc2),
        ] {
            write_whisper_ggml_tensor_q8_0(
                &mut buf,
                &format!("encoder.blocks.{i}.{suffix}.weight"),
                &[lin.in_dim, lin.out_dim],
                &lin.weight,
            );
            if let Some(bias) = &lin.bias {
                write_whisper_ggml_tensor_f32(
                    &mut buf,
                    &format!("encoder.blocks.{i}.{suffix}.bias"),
                    &[lin.out_dim],
                    bias,
                );
            }
        }
        write_whisper_ggml_tensor_f32(&mut buf, &format!("encoder.blocks.{i}.mlp_ln.weight"), &[c.d_model], &l.ffn_ln.weight);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("encoder.blocks.{i}.mlp_ln.bias"), &[c.d_model], &l.ffn_ln.bias);
    }
    write_whisper_ggml_tensor_f32(&mut buf, "encoder.ln_post.weight", &[c.d_model], &w.enc_ln_post.weight);
    write_whisper_ggml_tensor_f32(&mut buf, "encoder.ln_post.bias", &[c.d_model], &w.enc_ln_post.bias);

    write_whisper_ggml_tensor_f16(
        &mut buf,
        "decoder.token_embedding.weight",
        &[c.d_model, c.vocab_size],
        &w.token_embd,
    );
    write_whisper_ggml_tensor_f32(
        &mut buf,
        "decoder.positional_embedding",
        &[c.d_model, c.max_target_positions],
        &w.dec_pos_embd,
    );
    for (i, l) in w.decoder_layers.iter().enumerate() {
        write_whisper_ggml_tensor_f32(&mut buf, &format!("decoder.blocks.{i}.attn_ln.weight"), &[c.d_model], &l.self_attn_ln.weight);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("decoder.blocks.{i}.attn_ln.bias"), &[c.d_model], &l.self_attn_ln.bias);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("decoder.blocks.{i}.cross_attn_ln.weight"), &[c.d_model], &l.cross_attn_ln.weight);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("decoder.blocks.{i}.cross_attn_ln.bias"), &[c.d_model], &l.cross_attn_ln.bias);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("decoder.blocks.{i}.mlp_ln.weight"), &[c.d_model], &l.ffn_ln.weight);
        write_whisper_ggml_tensor_f32(&mut buf, &format!("decoder.blocks.{i}.mlp_ln.bias"), &[c.d_model], &l.ffn_ln.bias);

        for (suffix, lin) in [
            ("attn.query", &l.self_q_proj),
            ("attn.key", &l.self_k_proj),
            ("attn.value", &l.self_v_proj),
            ("attn.out", &l.self_o_proj),
            ("cross_attn.query", &l.cross_q_proj),
            ("cross_attn.key", &l.cross_k_proj),
            ("cross_attn.value", &l.cross_v_proj),
            ("cross_attn.out", &l.cross_o_proj),
            ("mlp.0", &l.fc1),
            ("mlp.2", &l.fc2),
        ] {
            write_whisper_ggml_tensor_f16(
                &mut buf,
                &format!("decoder.blocks.{i}.{suffix}.weight"),
                &[lin.in_dim, lin.out_dim],
                &lin.weight,
            );
            if let Some(bias) = &lin.bias {
                write_whisper_ggml_tensor_f32(
                    &mut buf,
                    &format!("decoder.blocks.{i}.{suffix}.bias"),
                    &[lin.out_dim],
                    bias,
                );
            }
        }
    }
    write_whisper_ggml_tensor_f32(&mut buf, "decoder.ln.weight", &[c.d_model], &w.dec_ln_post.weight);
    write_whisper_ggml_tensor_f32(&mut buf, "decoder.ln.bias", &[c.d_model], &w.dec_ln_post.bias);

    fs::write(path, &buf).expect("write synthetic whisper GGML .bin file");
}

#[test]
fn stt_whisper_ggml_bin_loads_and_runs_cpu_forward_pass() {
    let expected = synthetic_stt_weights();
    let dir = temp_gguf_path("stt_whisper_ggml").parent().unwrap().to_path_buf();
    let path = dir.join("ggml-synthetic.bin");
    write_synthetic_whisper_ggml_bin(&expected, &path);

    let loaded = load_stt_weights_from_gguf(&path).expect("load STT weights from whisper GGML .bin");
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(loaded.config.mel.n_mels, expected.config.mel.n_mels);
    assert_eq!(loaded.config.mel.n_fft, expected.config.mel.n_fft);
    assert_eq!(loaded.config.d_model, expected.config.d_model);
    assert_eq!(loaded.config.n_head, expected.config.n_head);
    assert_eq!(loaded.config.d_ff, expected.config.d_ff);
    assert_eq!(loaded.config.n_encoder_layers, expected.config.n_encoder_layers);
    assert_eq!(loaded.config.n_decoder_layers, expected.config.n_decoder_layers);
    assert_eq!(loaded.config.vocab_size, expected.config.vocab_size);
    assert_eq!(loaded.config.max_source_positions, expected.config.max_source_positions);
    assert_eq!(loaded.config.max_target_positions, expected.config.max_target_positions);
    assert_eq!(loaded.config.sot_token_id, expected.config.sot_token_id);
    assert_eq!(loaded.config.eot_token_id, expected.config.eot_token_id);
    assert_eq!(loaded.vocab_pieces, expected.vocab_pieces);
    assert!(!loaded.conv1.weight.is_empty());
    assert!(!loaded.token_embd.is_empty());

    let engine = CpuSttEngine::new(loaded).expect("CpuSttEngine from whisper GGML .bin");
    let pcm = sine_wave(16_000, 440.0, 0.3, 3_200);
    let tx = engine
        .transcribe(&pcm, &CancelFlag::new())
        .expect("transcribe whisper GGML .bin STT");
    assert!(!tx.token_ids.is_empty());
    assert!(tx.encoder_frames > 0);
}

#[test]
fn stt_whisper_ggml_bin_vocab_decodes_bpe_utf8_and_strips_special_tokens() {
    let mut expected = synthetic_stt_weights();
    let vocab_size = expected.config.vocab_size; // 24
    let mut vocab = vec![
        "Hello".to_string(),               // 0
        ",".to_string(),                   // 1
        "\u{0120}world".to_string(),       // 2 ('Ġworld' -> " world")
        "!".to_string(),                   // 3
        "<|startoftranscript|>".into(),    // 4
        "<|en|>".into(),                   // 5
        "<|transcribe|>".into(),           // 6
        "<|notimestamps|>".into(),         // 7
        "<|nospeech|>".into(),             // 8
        "<|endoftext|>".into(),            // 9
        "<|0.00|>".into(),                 // 10
        "<|1.50|>".into(),                 // 11
    ];
    while vocab.len() < vocab_size {
        vocab.push(format!("\u{0120}tok{}", vocab.len()));
    }
    expected.vocab_pieces = vocab;
    expected.config.sot_token_id = 4;
    expected.config.eot_token_id = 9;

    // Make dec_ln_post output a constant positive unit direction along dim 0 so the tied
    // LM head logits[v] = dot(normed_last, token_embd[v]) are deterministically ordered:
    //   1st highest: token 7 (<|notimestamps|>) — special token, must NOT repeat!
    //   2nd highest: token 2 ('Ġworld')
    //   3rd highest: token 9 (<|endoftext|>)
    // Wait: once token 7 is suppressed after step 0, if we make token 9 (<|endoftext|>)
    // 2nd highest? Better yet: make token 7 highest, then token 9 (EOT) 2nd highest?
    // Even better: test both (a) special-token suppression + BPE text decode, and (b) EOT stop!
    let d_model = expected.config.d_model;
    expected.dec_ln_post.weight = vec![0.0; d_model];
    expected.dec_ln_post.bias = vec![0.0; d_model];
    expected.dec_ln_post.bias[0] = 1.0;

    expected.token_embd = vec![0.0; vocab_size * d_model];
    // Step 0 picks token 7 (<|notimestamps|>, logit = 10.0), which is then suppressed on step 1+.
    // Step 1 picks token 8 (<|nospeech|>, logit = 9.0), which is then suppressed on step 2+.
    // Step 2 picks token 0 ("Hello", logit = 5.0)... wait, if token 0 is not special it would repeat.
    // To verify immediate EOT stop + special-token non-repetition cleanly:
    //   token 7 (<|notimestamps|>): 10.0 -> emitted at step 0, then suppressed
    //   token 9 (<|endoftext|>):     8.0 -> emitted at step 1, stops greedy decoding immediately!
    expected.token_embd[7 * d_model] = 10.0;
    expected.token_embd[9 * d_model] = 8.0;
    expected.token_embd[2 * d_model] = 4.0;

    let dir = temp_gguf_path("stt_whisper_ggml_bpe")
        .parent()
        .unwrap()
        .to_path_buf();
    let path = dir.join("ggml-bpe-vocab.bin");
    write_synthetic_whisper_ggml_bin(&expected, &path);

    let loaded = load_stt_weights_from_gguf(&path).expect("load whisper GGML .bin with BPE vocab");
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(loaded.vocab_pieces, expected.vocab_pieces);
    assert_eq!(loaded.config.sot_token_id, 4);
    assert_eq!(loaded.config.eot_token_id, 9);

    let tokenizer = loaded
        .tokenizer()
        .expect("SttWeights::tokenizer() should be Some when vocab is populated");
    // Verify WhisperTokenizer strips special tokens, timestamps (both in-vocab and >= 50364),
    // stops at EOT, and byte-level BPE-decodes 'Ġ' into clean UTF-8 spaces.
    let decoded = tokenizer.decode(&[4, 5, 6, 7, 10, 0, 1, 2, 3, 11, 50_364, 9, 0, 2]);
    assert_eq!(decoded, "Hello, world!");
    assert!(!decoded.contains("<|"));
    assert!(!decoded.contains("<tok_"));

    // Verify CpuSttEngine suppresses repeating special token 7 and stops immediately on EOT (9).
    let engine = CpuSttEngine::new(loaded.clone()).expect("CpuSttEngine");
    let pcm = sine_wave(16_000, 440.0, 0.3, 3_200);
    let tx = engine
        .transcribe(&pcm, &CancelFlag::new())
        .expect("transcribe with special suppression and EOT stop");
    assert_eq!(
        tx.token_ids,
        vec![7, 9],
        "special token 7 must not repeat; EOT (9) must terminate greedy decoding immediately"
    );
    assert_eq!(tx.text, "", "special tokens and EOT must be stripped from text");

    // Now make a normal BPE token ("Ġworld", id=2) highest after special token 7 so we verify
    // end-to-end BPE UTF-8 decoding in CpuSttEngine::transcribe with special tokens stripped.
    let mut text_weights = loaded;
    text_weights.config.max_decode_tokens = 3;
    text_weights.token_embd[9 * d_model] = 1.0;
    text_weights.token_embd[2 * d_model] = 8.0; // 'Ġworld'
    let text_engine = CpuSttEngine::new(text_weights).expect("CpuSttEngine for text decode");
    let text_tx = text_engine
        .transcribe(&pcm, &CancelFlag::new())
        .expect("transcribe BPE text");
    assert_eq!(text_tx.token_ids, vec![7, 2, 2]);
    assert_eq!(text_tx.text, "world world");
    assert!(!text_tx.text.contains("<|"));
    assert!(!text_tx.text.contains("<tok_"));
}

#[test]
fn tts_gguf_roundtrip_loads_and_runs_cpu_forward_pass() {
    let expected = synthetic_tts_weights();
    let path = temp_gguf_path("tts_f32");
    build_tts_gguf(&expected, None).write_to(&path);

    let loaded = load_tts_weights_from_gguf(&path).expect("load TTS weights from GGUF");
    let _ = fs::remove_dir_all(path.parent().unwrap());

    assert_eq!(loaded.config, expected.config);
    assert_eq!(loaded.voice_names, expected.voice_names);

    let req = TtsRequest {
        text: "Hello from GGUF!".to_string(),
        voice: Some("am_adam".to_string()),
        speed: 1.0,
    };
    let cancel = CancelFlag::new();

    let ref_engine = CpuTtsEngine::new(expected).expect("ref CpuTtsEngine");
    let loaded_engine = CpuTtsEngine::new(loaded).expect("loaded CpuTtsEngine");

    let ref_pcm = ref_engine.synthesize_pcm(&req, &cancel).expect("ref synth");
    let got_pcm = loaded_engine.synthesize_pcm(&req, &cancel).expect("loaded synth");
    assert!(!got_pcm.is_empty());
    assert!(got_pcm.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
    assert_eq!(got_pcm, ref_pcm);
}

#[test]
fn stt_and_tts_loaders_report_clear_errors_on_missing_tensors_and_unsupported_dtypes() {
    // 1. Missing required tensor in STT GGUF.
    let stt = synthetic_stt_weights();
    let stt_missing_path = temp_gguf_path("stt_missing");
    build_stt_gguf(&stt, false, Some("encoder.blocks.0.attn.query.weight"))
        .write_to(&stt_missing_path);
    let err = load_stt_weights_from_gguf(&stt_missing_path)
        .expect_err("expected missing tensor error for STT");
    let _ = fs::remove_dir_all(stt_missing_path.parent().unwrap());
    match err {
        Error::Invalid(msg) => assert!(
            msg.contains("encoder.blocks.0.attn.query.weight"),
            "error should name missing tensor, got: {msg}"
        ),
        other => panic!("expected Error::Invalid, got {other:?}"),
    }

    // 2. Missing required tensor in TTS GGUF.
    let tts = synthetic_tts_weights();
    let tts_missing_path = temp_gguf_path("tts_missing");
    build_tts_gguf(&tts, Some("vocoder.stages.0.upsample.weight")).write_to(&tts_missing_path);
    let err = load_tts_weights_from_gguf(&tts_missing_path)
        .expect_err("expected missing tensor error for TTS");
    let _ = fs::remove_dir_all(tts_missing_path.parent().unwrap());
    match err {
        Error::Invalid(msg) => assert!(
            msg.contains("vocoder.stages.0.upsample.weight"),
            "error should name missing tensor, got: {msg}"
        ),
        other => panic!("expected Error::Invalid, got {other:?}"),
    }

    // 3. Unsupported GGUF tensor dtype (kind = 999).
    let bad_dtype_path = temp_gguf_path("bad_dtype");
    let mut b = GgufBuilder::new();
    b.meta_str("general.architecture", "whisper");
    b.tensor_raw("encoder.conv1.weight", vec![3, 32, 32], 999, vec![0u8; 64]);
    b.write_to(&bad_dtype_path);
    let err = load_stt_weights_from_gguf(&bad_dtype_path)
        .expect_err("expected unsupported dtype error");
    let _ = fs::remove_dir_all(bad_dtype_path.parent().unwrap());
    match err {
        Error::Invalid(msg) => assert!(
            msg.contains("unsupported tensor type") || msg.contains("999"),
            "error should report unsupported dtype, got: {msg}"
        ),
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn registry_models_json_has_valid_audio_entries_and_preserves_existing() {
    let raw = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("registry/models.json"))
        .expect("read registry/models.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
    assert_eq!(doc["schema_version"], 1);
    let models = doc["models"].as_array().expect("models array");

    let find = |name: &str| models.iter().find(|m| m["name"].as_str() == Some(name));
    assert!(find("qwen3-8b").is_some(), "existing qwen3-8b preserved");
    assert!(find("llama-3.1-8b").is_some(), "existing llama-3.1-8b preserved");

    for required in ["whisper-small", "moonshine-base", "kokoro-82m"] {
        let entry = find(required).unwrap_or_else(|| panic!("missing registry entry {required}"));
        let repo = entry["repo"].as_str().expect("repo string");
        assert_eq!(repo.split('/').count(), 2, "{required} repo must be org/name");
        let sha = entry["sha256"].as_str().expect("sha256 string");
        assert_eq!(sha.len(), 64, "{required} sha256 must be 64 hex chars");
        assert!(
            sha.bytes().all(|b| b.is_ascii_hexdigit()),
            "{required} sha256 must be hex"
        );
        assert!(
            entry["size"].as_u64().unwrap_or(0) > 0,
            "{required} size must be > 0"
        );
        assert!(
            !entry["file"].as_str().unwrap_or("").is_empty(),
            "{required} file must be non-empty"
        );
        assert!(
            !entry["revision"].as_str().unwrap_or("").is_empty(),
            "{required} revision must be non-empty"
        );
    }
}

#[test]
fn model_manager_from_manifest_loads_and_runs_gguf_stt_and_tts_end_to_end() {
    use palito::manager::{HardwareProbe, Manifest, ModelManager, Target};

    let stt_weights = synthetic_stt_weights();
    let tts_weights = synthetic_tts_weights();

    let stt_path = temp_gguf_path("manager_e2e_stt");
    let tts_path = temp_gguf_path("manager_e2e_tts");
    build_stt_gguf(&stt_weights, false, None).write_to(&stt_path);
    build_tts_gguf(&tts_weights, None).write_to(&tts_path);

    let stt_source = format!("file:{}", stt_path.display());
    let tts_source = tts_path.display().to_string();

    let toml = format!(
        r#"
manifest_version = 1

[roles]
stt = "stt_local"
tts = "tts_local"

[models.stt_local]
kind = "stt"
source = {stt_source:?}
residency = "evictable_gpu"
cpu_fallback = true

[models.tts_local]
kind = "tts"
source = {tts_source:?}
residency = "evictable_gpu"
cpu_fallback = true
"#
    );

    let manifest = Manifest::from_toml_str(&toml).expect("parse audio manifest TOML");
    let hw = HardwareProbe::detect(manifest.runtime.backend.as_deref(), 0);
    let resolved = manifest
        .resolve_profile(&hw, None)
        .expect("resolve audio manifest");

    let manager = ModelManager::from_manifest(resolved).expect("construct ModelManager");

    // 1. STT end-to-end through ModelManager::stt
    let stt_client = manager
        .stt(Target::Role("stt".into()))
        .expect("load STT engine via built-in GGUF loader");
    let pcm = sine_wave(16_000, 440.0, 0.3, 3_200);
    let cancel = CancelFlag::new();
    let transcript = stt_client
        .transcribe(&pcm, cancel.clone())
        .expect("transcribe via ModelManager SttClient");
    assert!(transcript.encoder_frames > 0);
    assert!(!transcript.token_ids.is_empty());

    let ref_stt = CpuSttEngine::new(stt_weights).expect("ref CpuSttEngine");
    let ref_tx = ref_stt.transcribe(&pcm, &cancel).expect("ref transcribe");
    assert_eq!(transcript.token_ids, ref_tx.token_ids);
    assert_eq!(transcript.text, ref_tx.text);

    // 2. TTS end-to-end through ModelManager::tts
    let tts_client = manager
        .tts(Target::Role("tts".into()))
        .expect("load TTS engine via built-in GGUF loader");
    #[cfg(feature = "cuda")]
    if let Some(shared_rt) = manager.shared_gpu_runtime()
        && let (Some(stt_rt), Some(tts_rt)) = (stt_client.gpu_runtime(), tts_client.gpu_runtime())
    {
        assert!(std::sync::Arc::ptr_eq(&shared_rt, stt_rt));
        assert!(std::sync::Arc::ptr_eq(&shared_rt, tts_rt));
        assert!(std::sync::Arc::ptr_eq(stt_rt.context(), tts_rt.context()));
    }
    assert_eq!(tts_client.sample_rate_hz(), 24_000);
    let req = TtsRequest {
        text: "Hello from ModelManager!".to_string(),
        voice: Some("af_bella".to_string()),
        speed: 1.0,
    };
    let synth_pcm = tts_client
        .synthesize_pcm(req.clone(), cancel.clone())
        .expect("synthesize via ModelManager TtsClient");
    assert!(!synth_pcm.is_empty());
    assert!(
        synth_pcm
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v)),
        "synthesized PCM must be finite and within [-1.0, 1.0]"
    );

    let ref_tts = CpuTtsEngine::new(tts_weights).expect("ref CpuTtsEngine");
    let ref_pcm = ref_tts.synthesize_pcm(&req, &cancel).expect("ref synth");
    assert_eq!(synth_pcm.len(), ref_pcm.len());

    let _ = fs::remove_dir_all(stt_path.parent().unwrap());
    let _ = fs::remove_dir_all(tts_path.parent().unwrap());
}

// ---------------------------------------------------------------------------
// CUDA Forward Pass Tests
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod cuda_loader_tests {
    use super::*;
    use palito::{
        audio::{CudaSttEngine, CudaTtsEngine},
        manager::GpuRuntime,
    };
    use std::sync::Arc;

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xd = f64::from(x);
            let yd = f64::from(y);
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }

    #[test]
    fn cuda_stt_and_tts_gguf_forward_pass_matches_cpu() {
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));

        // 1. STT GGUF -> CPU & CUDA engines.
        let stt_ref = synthetic_stt_weights();
        let stt_path = temp_gguf_path("cuda_stt_f32");
        build_stt_gguf(&stt_ref, false, None).write_to(&stt_path);
        let stt_loaded = load_stt_weights_from_gguf(&stt_path).expect("load STT GGUF");
        let _ = fs::remove_dir_all(stt_path.parent().unwrap());

        let cpu_stt = CpuSttEngine::new(stt_loaded.clone()).expect("CpuSttEngine");
        let cuda_stt = CudaSttEngine::new(Arc::clone(&runtime), &stt_loaded).expect("CudaSttEngine");

        let pcm = sine_wave(16_000, 440.0, 0.3, 4_800);
        let cancel = CancelFlag::new();
        let (cpu_enc, cpu_frames) = cpu_stt.encode_pcm(&pcm, &cancel).expect("CPU STT encode");
        let (cuda_enc, cuda_frames) = cuda_stt.encode_pcm(&pcm, &cancel).expect("CUDA STT encode");
        assert_eq!(cuda_frames, cpu_frames);
        let stt_cos = cosine_similarity(&cuda_enc, &cpu_enc);
        assert!(stt_cos >= 0.999, "STT cosine {stt_cos:.6} < 0.999");

        let cpu_tx = cpu_stt.transcribe(&pcm, &cancel).expect("CPU STT transcribe");
        let cuda_tx = cuda_stt.transcribe(&pcm, &cancel).expect("CUDA STT transcribe");
        assert_eq!(cuda_tx.token_ids, cpu_tx.token_ids);
        assert_eq!(cuda_tx.text, cpu_tx.text);

        // 2. TTS GGUF -> CPU & CUDA engines.
        let tts_ref = synthetic_tts_weights();
        let tts_path = temp_gguf_path("cuda_tts_f32");
        build_tts_gguf(&tts_ref, None).write_to(&tts_path);
        let tts_loaded = load_tts_weights_from_gguf(&tts_path).expect("load TTS GGUF");
        let _ = fs::remove_dir_all(tts_path.parent().unwrap());

        let cpu_tts = CpuTtsEngine::new(tts_loaded.clone()).expect("CpuTtsEngine");
        let cuda_tts = CudaTtsEngine::new(runtime, &tts_loaded).expect("CudaTtsEngine");

        let req = TtsRequest {
            text: "CUDA GGUF voice synthesis!".to_string(),
            voice: Some("bf_emma".to_string()),
            speed: 1.0,
        };
        let cpu_pcm = cpu_tts.synthesize_pcm(&req, &cancel).expect("CPU TTS synth");
        let cuda_pcm = cuda_tts.synthesize_pcm(&req, &cancel).expect("CUDA TTS synth");
        assert_eq!(cuda_pcm.len(), cpu_pcm.len());
        assert!(cuda_pcm.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        let tts_cos = cosine_similarity(&cuda_pcm, &cpu_pcm);
        assert!(tts_cos >= 0.999, "TTS cosine {tts_cos:.6} < 0.999");
    }
}
