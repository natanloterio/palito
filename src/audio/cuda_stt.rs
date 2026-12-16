//! Native CUDA & CPU encoder-decoder Speech-to-Text (Whisper/Moonshine-style) kernels.
//!
//! - [`CpuSttEngine`] provides the exact FP32 CPU reference and 8 GB GPU fallback.
//! - [`CudaSttEngine`] (enabled with `--features cuda`) compiles NVRTC CUDA C kernels for
//!   Conv1D + GELU stem, LayerNorm, GEMM, bidirectional/causal multi-head self-attention,
//!   multi-head cross-attention, and FFN executing on [`GpuRuntime`]'s shared `CudaContext`
//!   and a dedicated `CU_STREAM_NON_BLOCKING` stream.
//! - Both engines check [`CancelFlag`] before every encoder/decoder block and decode step
//!   so barge-in / Kill Switch aborts cleanly.

use crate::{
    Error, Result,
    audio::{MelConfig, WhisperTokenizer, compute_log_mel, mel_frame_count},
    slots::CancelFlag,
};

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};

#[cfg(feature = "cuda")]
use crate::manager::GpuRuntime;

const MAX_HEAD_DIM: usize = 256;

/// Output of an STT transcription pass.
#[derive(Clone, Debug, PartialEq)]
pub struct SttTranscript {
    pub text: String,
    pub token_ids: Vec<i32>,
    pub encoder_frames: usize,
}

/// Model hyperparameters for the encoder-decoder STT engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SttConfig {
    pub mel: MelConfig,
    pub d_model: usize,
    pub n_head: usize,
    pub d_ff: usize,
    pub n_encoder_layers: usize,
    pub n_decoder_layers: usize,
    pub vocab_size: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub sot_token_id: i32,
    pub eot_token_id: i32,
    pub max_decode_tokens: usize,
    pub eps: f32,
}

impl SttConfig {
    pub fn d_head(&self) -> usize {
        self.d_model / self.n_head.max(1)
    }
}

/// 1D convolution layer weights `[out_channels, in_channels, kernel_size]` + bias `[out_channels]`.
#[derive(Clone, Debug)]
pub struct SttConv1dWeights {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Linear projection weights `[out_dim, in_dim]` + optional bias `[out_dim]`.
#[derive(Clone, Debug)]
pub struct SttLinearWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

/// LayerNorm affine parameters `[d_model]`.
#[derive(Clone, Debug)]
pub struct SttLayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Transformer encoder block weights.
#[derive(Clone, Debug)]
pub struct SttEncoderLayerWeights {
    pub self_attn_ln: SttLayerNormWeights,
    pub q_proj: SttLinearWeights,
    pub k_proj: SttLinearWeights,
    pub v_proj: SttLinearWeights,
    pub o_proj: SttLinearWeights,
    pub ffn_ln: SttLayerNormWeights,
    pub fc1: SttLinearWeights,
    pub fc2: SttLinearWeights,
}

/// Transformer decoder block weights (causal self-attention + encoder cross-attention + FFN).
#[derive(Clone, Debug)]
pub struct SttDecoderLayerWeights {
    pub self_attn_ln: SttLayerNormWeights,
    pub self_q_proj: SttLinearWeights,
    pub self_k_proj: SttLinearWeights,
    pub self_v_proj: SttLinearWeights,
    pub self_o_proj: SttLinearWeights,
    pub cross_attn_ln: SttLayerNormWeights,
    pub cross_q_proj: SttLinearWeights,
    pub cross_k_proj: SttLinearWeights,
    pub cross_v_proj: SttLinearWeights,
    pub cross_o_proj: SttLinearWeights,
    pub ffn_ln: SttLayerNormWeights,
    pub fc1: SttLinearWeights,
    pub fc2: SttLinearWeights,
}

/// Complete host-side weights for an encoder-decoder STT model.
#[derive(Clone, Debug)]
pub struct SttWeights {
    pub config: SttConfig,
    pub conv1: SttConv1dWeights,
    pub conv2: SttConv1dWeights,
    /// `[max_source_positions, d_model]`
    pub enc_pos_embd: Vec<f32>,
    pub encoder_layers: Vec<SttEncoderLayerWeights>,
    pub enc_ln_post: SttLayerNormWeights,
    /// `[vocab_size, d_model]` (also used as tied LM head projection)
    pub token_embd: Vec<f32>,
    /// `[max_target_positions, d_model]`
    pub dec_pos_embd: Vec<f32>,
    pub decoder_layers: Vec<SttDecoderLayerWeights>,
    pub dec_ln_post: SttLayerNormWeights,
    /// Optional token-id -> string piece table for detokenizing `SttTranscript.text`.
    pub vocab_pieces: Vec<String>,
}

impl SttWeights {
    pub fn validate(&self) -> Result<()> {
        let c = &self.config;
        if c.d_model == 0 || c.n_head == 0 || !c.d_model.is_multiple_of(c.n_head) {
            return Err(Error::Invalid(format!(
                "STT invalid d_model ({}) / n_head ({})",
                c.d_model, c.n_head
            )));
        }
        let d_head = c.d_head();
        if d_head == 0 || d_head > MAX_HEAD_DIM {
            return Err(Error::Invalid(format!(
                "STT d_head ({d_head}) must be in 1..={MAX_HEAD_DIM}"
            )));
        }
        if c.vocab_size == 0 || c.max_source_positions == 0 || c.max_target_positions == 0 {
            return Err(Error::Invalid(
                "STT vocab_size and max positions must be non-zero".into(),
            ));
        }
        if c.sot_token_id < 0 || (c.sot_token_id as usize) >= c.vocab_size {
            return Err(Error::Invalid(format!(
                "STT sot_token_id ({}) out of vocab range {}",
                c.sot_token_id, c.vocab_size
            )));
        }
        validate_conv(&self.conv1, c.mel.n_mels, c.d_model, "conv1")?;
        validate_conv(&self.conv2, c.d_model, c.d_model, "conv2")?;
        if self.enc_pos_embd.len() != c.max_source_positions * c.d_model {
            return Err(Error::Invalid("STT enc_pos_embd shape mismatch".into()));
        }
        if self.encoder_layers.len() != c.n_encoder_layers {
            return Err(Error::Invalid("STT encoder_layers count mismatch".into()));
        }
        for (i, layer) in self.encoder_layers.iter().enumerate() {
            validate_ln(&layer.self_attn_ln, c.d_model, &format!("enc[{i}].ln1"))?;
            validate_linear(&layer.q_proj, c.d_model, c.d_model, &format!("enc[{i}].q"))?;
            validate_linear(&layer.k_proj, c.d_model, c.d_model, &format!("enc[{i}].k"))?;
            validate_linear(&layer.v_proj, c.d_model, c.d_model, &format!("enc[{i}].v"))?;
            validate_linear(&layer.o_proj, c.d_model, c.d_model, &format!("enc[{i}].o"))?;
            validate_ln(&layer.ffn_ln, c.d_model, &format!("enc[{i}].ln2"))?;
            validate_linear(&layer.fc1, c.d_model, c.d_ff, &format!("enc[{i}].fc1"))?;
            validate_linear(&layer.fc2, c.d_ff, c.d_model, &format!("enc[{i}].fc2"))?;
        }
        validate_ln(&self.enc_ln_post, c.d_model, "enc_ln_post")?;
        if self.token_embd.len() != c.vocab_size * c.d_model {
            return Err(Error::Invalid("STT token_embd shape mismatch".into()));
        }
        if self.dec_pos_embd.len() != c.max_target_positions * c.d_model {
            return Err(Error::Invalid("STT dec_pos_embd shape mismatch".into()));
        }
        if self.decoder_layers.len() != c.n_decoder_layers {
            return Err(Error::Invalid("STT decoder_layers count mismatch".into()));
        }
        for (i, layer) in self.decoder_layers.iter().enumerate() {
            validate_ln(&layer.self_attn_ln, c.d_model, &format!("dec[{i}].ln1"))?;
            validate_linear(
                &layer.self_q_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].sq"),
            )?;
            validate_linear(
                &layer.self_k_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].sk"),
            )?;
            validate_linear(
                &layer.self_v_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].sv"),
            )?;
            validate_linear(
                &layer.self_o_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].so"),
            )?;
            validate_ln(&layer.cross_attn_ln, c.d_model, &format!("dec[{i}].ln2"))?;
            validate_linear(
                &layer.cross_q_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].cq"),
            )?;
            validate_linear(
                &layer.cross_k_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].ck"),
            )?;
            validate_linear(
                &layer.cross_v_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].cv"),
            )?;
            validate_linear(
                &layer.cross_o_proj,
                c.d_model,
                c.d_model,
                &format!("dec[{i}].co"),
            )?;
            validate_ln(&layer.ffn_ln, c.d_model, &format!("dec[{i}].ln3"))?;
            validate_linear(&layer.fc1, c.d_model, c.d_ff, &format!("dec[{i}].fc1"))?;
            validate_linear(&layer.fc2, c.d_ff, c.d_model, &format!("dec[{i}].fc2"))?;
        }
        validate_ln(&self.dec_ln_post, c.d_model, "dec_ln_post")?;
        Ok(())
    }

    /// Builds a [`WhisperTokenizer`] from [`Self::vocab_pieces`] when a vocabulary is present.
    pub fn tokenizer(&self) -> Option<WhisperTokenizer> {
        WhisperTokenizer::from_vocab(self.vocab_pieces.clone()).ok()
    }
}

fn validate_conv(conv: &SttConv1dWeights, in_c: usize, out_c: usize, name: &str) -> Result<()> {
    if conv.in_channels != in_c
        || conv.out_channels != out_c
        || conv.kernel_size == 0
        || conv.stride == 0
        || conv.weight.len() != out_c * in_c * conv.kernel_size
        || conv.bias.len() != out_c
    {
        return Err(Error::Invalid(format!("STT {name} weight/bias shape mismatch")));
    }
    Ok(())
}

fn validate_linear(lin: &SttLinearWeights, in_d: usize, out_d: usize, name: &str) -> Result<()> {
    if lin.in_dim != in_d || lin.out_dim != out_d || lin.weight.len() != out_d * in_d {
        return Err(Error::Invalid(format!("STT {name} linear shape mismatch")));
    }
    if let Some(b) = &lin.bias
        && b.len() != out_d
    {
        return Err(Error::Invalid(format!("STT {name} bias shape mismatch")));
    }
    Ok(())
}

fn validate_ln(ln: &SttLayerNormWeights, dim: usize, name: &str) -> Result<()> {
    if ln.weight.len() != dim || ln.bias.len() != dim {
        return Err(Error::Invalid(format!("STT {name} layernorm shape mismatch")));
    }
    Ok(())
}

fn conv1d_out_len(t_in: usize, kernel: usize, stride: usize, padding: usize) -> Result<usize> {
    let padded = t_in + 2 * padding;
    if padded < kernel {
        return Err(Error::Invalid(format!(
            "STT Conv1D input length {t_in} (pad {padding}) smaller than kernel {kernel}"
        )));
    }
    Ok((padded - kernel) / stride + 1)
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

fn is_eot_token(tok: i32, eot_token_id: i32, tokenizer: Option<&WhisperTokenizer>) -> bool {
    if tok == eot_token_id || tok == WhisperTokenizer::EOT as i32 {
        return true;
    }
    if let (Some(tz), Ok(id)) = (tokenizer, u32::try_from(tok))
        && tz.eot_id() == Some(id)
    {
        return true;
    }
    false
}

/// Detects greedy-decoding repetition loops (`a, a, a` or `[... X, X]` for `2 <= |X| <= 10`).
/// When a loop is detected, trims the redundant trailing copy and returns `true` so decoding stops.
fn trim_if_repetition_loop(generated: &mut Vec<i32>) -> bool {
    let n = generated.len();
    if n >= 3 && generated[n - 1] == generated[n - 2] && generated[n - 2] == generated[n - 3] {
        generated.truncate(n - 2);
        return true;
    }
    let max_k = (n / 2).min(10);
    for k in 2..=max_k {
        if generated[n - k..n] == generated[n - 2 * k..n - k] {
            generated.truncate(n - k);
            return true;
        }
    }
    false
}

fn is_non_eot_special_token(
    tok: i32,
    sot_token_id: i32,
    eot_token_id: i32,
    tokenizer: Option<&WhisperTokenizer>,
) -> bool {
    if is_eot_token(tok, eot_token_id, tokenizer) {
        return false;
    }
    if tok == sot_token_id {
        return true;
    }
    if let Ok(id) = u32::try_from(tok) {
        if let Some(tz) = tokenizer {
            return tz.is_special_token(id) || tz.is_timestamp_token(id);
        }
        return id >= WhisperTokenizer::EOT;
    }
    false
}

/// Masks already-emitted non-EOT special/timestamp tokens to `-inf` so greedy decoding cannot
/// get stuck repeating the same special token for all `max_decode_tokens` steps.
fn suppress_repeated_special_logits(
    logits: &mut [f32],
    dec_tokens: &[i32],
    sot_token_id: i32,
    eot_token_id: i32,
    tokenizer: Option<&WhisperTokenizer>,
) {
    if logits.len() <= 1 {
        return;
    }
    for &tok in dec_tokens {
        if is_non_eot_special_token(tok, sot_token_id, eot_token_id, tokenizer)
            && let Ok(idx) = usize::try_from(tok)
            && idx < logits.len()
        {
            logits[idx] = f32::NEG_INFINITY;
        }
    }
}

fn detokenize_tokens(
    tokens: &[i32],
    tokenizer: Option<&WhisperTokenizer>,
    eot_token_id: i32,
) -> String {
    if let Some(tz) = tokenizer {
        let mut ids = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            if is_eot_token(tok, eot_token_id, Some(tz)) {
                break;
            }
            if let Ok(id) = u32::try_from(tok) {
                ids.push(id);
            }
        }
        return tz.decode(&ids);
    }

    let mut out = String::new();
    for &tok in tokens {
        if tok == eot_token_id || tok == WhisperTokenizer::EOT as i32 {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&format!("<tok_{tok}>"));
    }
    out.trim().to_string()
}

fn argmax_f32(slice: &[f32]) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as i32
}

// ---------------------------------------------------------------------------
// CPU Reference & Fallback Engine
// ---------------------------------------------------------------------------

/// FP32 CPU Speech-to-Text engine (reference implementation and 8 GB GPU fallback).
pub struct CpuSttEngine {
    weights: SttWeights,
    tokenizer: Option<WhisperTokenizer>,
}

impl CpuSttEngine {
    pub fn new(weights: SttWeights) -> Result<Self> {
        weights.validate()?;
        let tokenizer = weights.tokenizer();
        Ok(Self { weights, tokenizer })
    }

    pub fn config(&self) -> &SttConfig {
        &self.weights.config
    }

    pub fn tokenizer(&self) -> Option<&WhisperTokenizer> {
        self.tokenizer.as_ref()
    }

    /// Encodes a precomputed log-mel spectrogram `[n_mels, n_frames]` into `[T_enc, d_model]`.
    pub fn encode_mel(
        &self,
        log_mel: &[f32],
        n_frames: usize,
        cancel: &CancelFlag,
    ) -> Result<(Vec<f32>, usize)> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let c = &self.weights.config;
        if n_frames == 0 || log_mel.len() != c.mel.n_mels * n_frames {
            return Err(Error::Invalid(format!(
                "STT log_mel length mismatch: expected {}x{}, got {}",
                c.mel.n_mels,
                n_frames,
                log_mel.len()
            )));
        }

        let (h1, t1) = conv1d_gelu_cpu(log_mel, n_frames, &self.weights.conv1)?;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let (h2, t_enc) = conv1d_gelu_cpu(&h1, t1, &self.weights.conv2)?;
        if t_enc > c.max_source_positions {
            return Err(Error::Invalid(format!(
                "STT encoder frames ({t_enc}) exceed max_source_positions ({})",
                c.max_source_positions
            )));
        }

        // Transpose [d_model, t_enc] -> [t_enc, d_model] and add positional embeddings.
        let d_model = c.d_model;
        let mut hidden = vec![0.0f32; t_enc * d_model];
        for t in 0..t_enc {
            for d in 0..d_model {
                hidden[t * d_model + d] =
                    h2[d * t_enc + t] + self.weights.enc_pos_embd[t * d_model + d];
            }
        }

        let d_head = c.d_head();
        for layer in &self.weights.encoder_layers {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let normed = layer_norm_rows_cpu(&hidden, t_enc, d_model, &layer.self_attn_ln, c.eps);
            let q = linear_cpu(&normed, t_enc, &layer.q_proj);
            let k = linear_cpu(&normed, t_enc, &layer.k_proj);
            let v = linear_cpu(&normed, t_enc, &layer.v_proj);
            let attn = mha_cpu(&q, &k, &v, t_enc, t_enc, c.n_head, d_head, false);
            let proj = linear_cpu(&attn, t_enc, &layer.o_proj);
            add_inplace_cpu(&mut hidden, &proj);

            let normed2 = layer_norm_rows_cpu(&hidden, t_enc, d_model, &layer.ffn_ln, c.eps);
            let mut ff = linear_cpu(&normed2, t_enc, &layer.fc1);
            for v in &mut ff {
                *v = gelu_tanh(*v);
            }
            let ff_out = linear_cpu(&ff, t_enc, &layer.fc2);
            add_inplace_cpu(&mut hidden, &ff_out);
        }

        let encoded = layer_norm_rows_cpu(&hidden, t_enc, d_model, &self.weights.enc_ln_post, c.eps);
        Ok((encoded, t_enc))
    }

    /// Computes log-mel features from `pcm` and runs the encoder.
    pub fn encode_pcm(&self, pcm: &[f32], cancel: &CancelFlag) -> Result<(Vec<f32>, usize)> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let n_frames = mel_frame_count(pcm.len(), &self.weights.config.mel);
        if n_frames == 0 {
            return Err(Error::Invalid("STT input PCM is empty".into()));
        }
        let mel = compute_log_mel(pcm, &self.weights.config.mel);
        self.encode_mel(&mel, n_frames, cancel)
    }

    /// Runs full audio transcription (mel -> encoder -> greedy autoregressive decoder).
    pub fn transcribe(&self, pcm: &[f32], cancel: &CancelFlag) -> Result<SttTranscript> {
        self.transcribe_with_step_hook(pcm, cancel, |_| {})
    }

    /// Same as [`Self::transcribe`], invoking `on_step(step_idx)` before each decode step.
    pub fn transcribe_with_step_hook<F: FnMut(usize)>(
        &self,
        pcm: &[f32],
        cancel: &CancelFlag,
        mut on_step: F,
    ) -> Result<SttTranscript> {
        let (enc_out, t_enc) = self.encode_pcm(pcm, cancel)?;
        let c = &self.weights.config;
        let d_model = c.d_model;
        let d_head = c.d_head();

        // Precompute encoder cross-attention K and V per decoder layer.
        let mut cross_kv = Vec::with_capacity(c.n_decoder_layers);
        for layer in &self.weights.decoder_layers {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let k = linear_cpu(&enc_out, t_enc, &layer.cross_k_proj);
            let v = linear_cpu(&enc_out, t_enc, &layer.cross_v_proj);
            cross_kv.push((k, v));
        }

        let mut dec_tokens = vec![c.sot_token_id];
        let mut generated = Vec::new();
        let max_steps = c
            .max_decode_tokens
            .min(c.max_target_positions.saturating_sub(1));

        for step in 0..max_steps {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            on_step(step);
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }

            let t_dec = dec_tokens.len();
            let mut hidden = vec![0.0f32; t_dec * d_model];
            for (t, &tok) in dec_tokens.iter().enumerate() {
                let tok_u = tok as usize;
                for d in 0..d_model {
                    hidden[t * d_model + d] = self.weights.token_embd[tok_u * d_model + d]
                        + self.weights.dec_pos_embd[t * d_model + d];
                }
            }

            for (il, layer) in self.weights.decoder_layers.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                let ln1 = layer_norm_rows_cpu(&hidden, t_dec, d_model, &layer.self_attn_ln, c.eps);
                let sq = linear_cpu(&ln1, t_dec, &layer.self_q_proj);
                let sk = linear_cpu(&ln1, t_dec, &layer.self_k_proj);
                let sv = linear_cpu(&ln1, t_dec, &layer.self_v_proj);
                let self_attn = mha_cpu(&sq, &sk, &sv, t_dec, t_dec, c.n_head, d_head, true);
                let self_proj = linear_cpu(&self_attn, t_dec, &layer.self_o_proj);
                add_inplace_cpu(&mut hidden, &self_proj);

                let ln2 = layer_norm_rows_cpu(&hidden, t_dec, d_model, &layer.cross_attn_ln, c.eps);
                let cq = linear_cpu(&ln2, t_dec, &layer.cross_q_proj);
                let (ref ck, ref cv) = cross_kv[il];
                let cross_attn = mha_cpu(&cq, ck, cv, t_dec, t_enc, c.n_head, d_head, false);
                let cross_proj = linear_cpu(&cross_attn, t_dec, &layer.cross_o_proj);
                add_inplace_cpu(&mut hidden, &cross_proj);

                let ln3 = layer_norm_rows_cpu(&hidden, t_dec, d_model, &layer.ffn_ln, c.eps);
                let mut ff = linear_cpu(&ln3, t_dec, &layer.fc1);
                for v in &mut ff {
                    *v = gelu_tanh(*v);
                }
                let ff_out = linear_cpu(&ff, t_dec, &layer.fc2);
                add_inplace_cpu(&mut hidden, &ff_out);
            }

            let last_row = &hidden[(t_dec - 1) * d_model..t_dec * d_model];
            let normed_last =
                layer_norm_rows_cpu(last_row, 1, d_model, &self.weights.dec_ln_post, c.eps);

            // Tied LM head: logits[v] = dot(normed_last, token_embd[v]).
            let mut logits = vec![0.0f32; c.vocab_size];
            for (v, logit) in logits.iter_mut().enumerate() {
                let row = &self.weights.token_embd[v * d_model..(v + 1) * d_model];
                let mut acc = 0.0f32;
                for d in 0..d_model {
                    acc += normed_last[d] * row[d];
                }
                *logit = acc;
            }
            suppress_repeated_special_logits(
                &mut logits,
                &dec_tokens,
                c.sot_token_id,
                c.eot_token_id,
                self.tokenizer.as_ref(),
            );
            let next_tok = argmax_f32(&logits);
            generated.push(next_tok);
            dec_tokens.push(next_tok);
            if is_eot_token(next_tok, c.eot_token_id, self.tokenizer.as_ref())
                || trim_if_repetition_loop(&mut generated)
            {
                break;
            }
        }

        let text = detokenize_tokens(&generated, self.tokenizer.as_ref(), c.eot_token_id);
        Ok(SttTranscript {
            text,
            token_ids: generated,
            encoder_frames: t_enc,
        })
    }
}

fn conv1d_gelu_cpu(x: &[f32], t_in: usize, conv: &SttConv1dWeights) -> Result<(Vec<f32>, usize)> {
    let t_out = conv1d_out_len(t_in, conv.kernel_size, conv.stride, conv.padding)?;
    let mut out = vec![0.0f32; conv.out_channels * t_out];
    for oc in 0..conv.out_channels {
        let bias = conv.bias[oc];
        for t in 0..t_out {
            let mut acc = bias;
            let in_start = (t * conv.stride) as isize - conv.padding as isize;
            for ic in 0..conv.in_channels {
                let w_base = (oc * conv.in_channels + ic) * conv.kernel_size;
                let x_base = ic * t_in;
                for k in 0..conv.kernel_size {
                    let ti = in_start + k as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        acc += x[x_base + ti as usize] * conv.weight[w_base + k];
                    }
                }
            }
            out[oc * t_out + t] = gelu_tanh(acc);
        }
    }
    Ok((out, t_out))
}

fn layer_norm_rows_cpu(
    x: &[f32],
    rows: usize,
    cols: usize,
    ln: &SttLayerNormWeights,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let src = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let mean = src.iter().copied().sum::<f32>() / cols as f32;
        let var = src
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / cols as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..cols {
            dst[c] = (src[c] - mean) * inv_std * ln.weight[c] + ln.bias[c];
        }
    }
    out
}

fn linear_cpu(x: &[f32], rows: usize, lin: &SttLinearWeights) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * lin.out_dim];
    for r in 0..rows {
        let xr = &x[r * lin.in_dim..(r + 1) * lin.in_dim];
        let yr = &mut out[r * lin.out_dim..(r + 1) * lin.out_dim];
        for n in 0..lin.out_dim {
            let wn = &lin.weight[n * lin.in_dim..(n + 1) * lin.in_dim];
            let mut acc = lin.bias.as_ref().map_or(0.0, |b| b[n]);
            for k in 0..lin.in_dim {
                acc += xr[k] * wn[k];
            }
            yr[n] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn mha_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_q: usize,
    t_kv: usize,
    n_head: usize,
    d_head: usize,
    causal: bool,
) -> Vec<f32> {
    let d_model = n_head * d_head;
    let scale = 1.0 / (d_head as f32).sqrt();
    let mut out = vec![0.0f32; t_q * d_model];
    let mut scores = vec![0.0f32; t_kv];

    for qi in 0..t_q {
        let k_limit = if causal { (qi + 1).min(t_kv) } else { t_kv };
        for h in 0..n_head {
            let qh = &q[qi * d_model + h * d_head..qi * d_model + (h + 1) * d_head];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate().take(k_limit) {
                let kh = &k[ki * d_model + h * d_head..ki * d_model + (h + 1) * d_head];
                let mut dot = 0.0f32;
                for d in 0..d_head {
                    dot += qh[d] * kh[d];
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                *score = s;
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores[..k_limit] {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let oh = &mut out[qi * d_model + h * d_head..qi * d_model + (h + 1) * d_head];
            for (ki, &w_raw) in scores.iter().enumerate().take(k_limit) {
                let w = w_raw * inv_sum;
                let vh = &v[ki * d_model + h * d_head..ki * d_model + (h + 1) * d_head];
                for d in 0..d_head {
                    oh[d] += w * vh[d];
                }
            }
        }
    }
    out
}

fn add_inplace_cpu(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

// ---------------------------------------------------------------------------
// Native CUDA STT Engine (NVRTC Kernels on GpuRuntime)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
const STT_CUDA_SOURCE: &str = r#"
extern "C" {

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
}

// Conv1D + bias + GELU: x [in_c, t_in], w [out_c, in_c, k_size], b [out_c] -> y [out_c, t_out]
__global__ void stt_conv1d_gelu(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int in_c,
    int out_c,
    int t_in,
    int t_out,
    int k_size,
    int stride,
    int padding
) {
    int t  = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_out || oc >= out_c) return;

    float acc = b[oc];
    int in_start = t * stride - padding;
    for (int ic = 0; ic < in_c; ++ic) {
        int w_base = (oc * in_c + ic) * k_size;
        int x_base = ic * t_in;
        for (int k = 0; k < k_size; ++k) {
            int ti = in_start + k;
            if (ti >= 0 && ti < t_in) {
                acc += x[x_base + ti] * w[w_base + k];
            }
        }
    }
    y[oc * t_out + t] = gelu_tanh(acc);
}

// Transpose [d_model, t_enc] -> [t_enc, d_model] and add positional embeddings [max_pos, d_model].
__global__ void stt_transpose_add_pos(
    const float* __restrict__ x,
    const float* __restrict__ pos_embd,
    float* __restrict__ out,
    int d_model,
    int t_enc
) {
    int total = t_enc * d_model;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / d_model;
    int d = idx % d_model;
    out[idx] = x[d * t_enc + t] + pos_embd[idx];
}

// Row-wise LayerNorm: one block per row, up to 256 threads.
__global__ void stt_layer_norm_rows(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows,
    int cols,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[256];

    int tid = threadIdx.x;
    const float* src = x + row * cols;
    float* dst = y + row * cols;

    float sum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        sum += src[c];
    }
    smem[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float mean = smem[0] / (float)cols;
    __syncthreads();

    float vsum = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float d = src[c] - mean;
        vsum += d * d;
    }
    smem[tid] = vsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(smem[0] / (float)cols + eps);

    for (int c = tid; c < cols; c += blockDim.x) {
        dst[c] = (src[c] - mean) * inv_std * w[c] + b[c];
    }
}

// FP32 GEMM: y[M, N] = x[M, K] @ w[N, K]^T + (has_bias ? b[N] : 0)
__global__ void stt_gemm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int has_bias
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    float acc = has_bias ? b[col] : 0.0f;
    const float* xr = x + row * K;
    const float* wc = w + col * K;
    for (int k = 0; k < K; ++k) {
        acc += xr[k] * wc[k];
    }
    y[row * N + col] = acc;
}

// Online-softmax Multi-Head Attention (supports bidirectional, causal, and cross-attention).
// One warp (32 threads) per (query_pos, head). Supports d_head <= 256.
__global__ void stt_mha(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int t_q,
    int t_kv,
    int n_head,
    int d_head,
    float scale,
    int causal
) {
    int qi = blockIdx.x;
    int h  = blockIdx.y;
    int lane = threadIdx.x;
    if (qi >= t_q || h >= n_head) return;

    int stride = n_head * d_head;
    const float* qh = q + qi * stride + h * d_head;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + r * 32;
        q_reg[r] = (d < d_head) ? qh[d] : 0.0f;
        o_acc[r] = 0.0f;
    }

    int k_limit = causal ? ((qi + 1 < t_kv) ? (qi + 1) : t_kv) : t_kv;
    float m = -1e30f;
    float l = 0.0f;

    for (int ki = 0; ki < k_limit; ++ki) {
        const float* kh = k + ki * stride + h * d_head;
        const float* vh = v + ki * stride + h * d_head;

        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + r * 32;
            if (d < d_head) dot += q_reg[r] * kh[d];
        }
        dot += __shfl_xor_sync(0xffffffff, dot, 16);
        dot += __shfl_xor_sync(0xffffffff, dot, 8);
        dot += __shfl_xor_sync(0xffffffff, dot, 4);
        dot += __shfl_xor_sync(0xffffffff, dot, 2);
        dot += __shfl_xor_sync(0xffffffff, dot, 1);

        float s = dot * scale;
        float m_new = fmaxf(m, s);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float p = expf(s - m_new);
        l = l * alpha + p;
        m = m_new;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + r * 32;
            if (d < d_head) {
                o_acc[r] = o_acc[r] * alpha + p * vh[d];
            }
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + qi * stride + h * d_head;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + r * 32;
        if (d < d_head) {
            oh[d] = o_acc[r] * inv_l;
        }
    }
}

__global__ void stt_gelu_inplace(float* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] = gelu_tanh(x[idx]);
}

__global__ void stt_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

// Decoder token + positional embedding lookup: tokens [t_dec] -> out [t_dec, d_model]
__global__ void stt_embed_tokens(
    const int* __restrict__ tokens,
    const float* __restrict__ token_embd,
    const float* __restrict__ pos_embd,
    float* __restrict__ out,
    int t_dec,
    int d_model
) {
    int total = t_dec * d_model;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / d_model;
    int d = idx % d_model;
    int tok = tokens[t];
    out[idx] = token_embd[tok * d_model + d] + pos_embd[t * d_model + d];
}

} // extern "C"
"#;

#[cfg(feature = "cuda")]
fn cuda_err(err: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA STT: {err}"))
}

#[cfg(feature = "cuda")]
fn to_i32(v: usize, label: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Invalid(format!("CUDA STT {label} ({v}) exceeds i32::MAX")))
}

#[cfg(feature = "cuda")]
fn to_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Invalid(format!("CUDA STT {label} ({v}) exceeds u32::MAX")))
}

#[cfg(feature = "cuda")]
struct SttKernels {
    conv1d_gelu: CudaFunction,
    transpose_add_pos: CudaFunction,
    layer_norm_rows: CudaFunction,
    gemm_f32: CudaFunction,
    mha: CudaFunction,
    gelu_inplace: CudaFunction,
    add_inplace: CudaFunction,
    embed_tokens: CudaFunction,
}

#[cfg(feature = "cuda")]
impl SttKernels {
    fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(cuda_err)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(cuda_err)?;
        let ptx = compile_ptx_with_opts(
            STT_CUDA_SOURCE,
            CompileOptions {
                fmad: Some(true),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(cuda_err)?;
        let module = ctx.load_module(ptx).map_err(cuda_err)?;
        let load = |name: &str| module.load_function(name).map_err(cuda_err);
        Ok(Self {
            conv1d_gelu: load("stt_conv1d_gelu")?,
            transpose_add_pos: load("stt_transpose_add_pos")?,
            layer_norm_rows: load("stt_layer_norm_rows")?,
            gemm_f32: load("stt_gemm_f32")?,
            mha: load("stt_mha")?,
            gelu_inplace: load("stt_gelu_inplace")?,
            add_inplace: load("stt_add_inplace")?,
            embed_tokens: load("stt_embed_tokens")?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevConv1d {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevConv1d {
    fn upload(stream: &Arc<CudaStream>, c: &SttConv1dWeights) -> Result<Self> {
        Ok(Self {
            in_channels: c.in_channels,
            out_channels: c.out_channels,
            kernel_size: c.kernel_size,
            stride: c.stride,
            padding: c.padding,
            weight: stream.clone_htod(&c.weight).map_err(cuda_err)?,
            bias: stream.clone_htod(&c.bias).map_err(cuda_err)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevLinear {
    in_dim: usize,
    out_dim: usize,
    weight: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
}

#[cfg(feature = "cuda")]
impl DevLinear {
    fn upload(stream: &Arc<CudaStream>, l: &SttLinearWeights) -> Result<Self> {
        let bias = match &l.bias {
            Some(b) => Some(stream.clone_htod(b).map_err(cuda_err)?),
            None => None,
        };
        Ok(Self {
            in_dim: l.in_dim,
            out_dim: l.out_dim,
            weight: stream.clone_htod(&l.weight).map_err(cuda_err)?,
            bias,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevLayerNorm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevLayerNorm {
    fn upload(stream: &Arc<CudaStream>, ln: &SttLayerNormWeights) -> Result<Self> {
        Ok(Self {
            weight: stream.clone_htod(&ln.weight).map_err(cuda_err)?,
            bias: stream.clone_htod(&ln.bias).map_err(cuda_err)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevEncoderLayer {
    self_attn_ln: DevLayerNorm,
    q_proj: DevLinear,
    k_proj: DevLinear,
    v_proj: DevLinear,
    o_proj: DevLinear,
    ffn_ln: DevLayerNorm,
    fc1: DevLinear,
    fc2: DevLinear,
}

#[cfg(feature = "cuda")]
struct DevDecoderLayer {
    self_attn_ln: DevLayerNorm,
    self_q_proj: DevLinear,
    self_k_proj: DevLinear,
    self_v_proj: DevLinear,
    self_o_proj: DevLinear,
    cross_attn_ln: DevLayerNorm,
    cross_q_proj: DevLinear,
    cross_k_proj: DevLinear,
    cross_v_proj: DevLinear,
    cross_o_proj: DevLinear,
    ffn_ln: DevLayerNorm,
    fc1: DevLinear,
    fc2: DevLinear,
}

/// Native CUDA Speech-to-Text engine executing on [`GpuRuntime`]'s shared `CudaContext`
/// and a dedicated `CU_STREAM_NON_BLOCKING` stream.
#[cfg(feature = "cuda")]
pub struct CudaSttEngine {
    runtime: Arc<GpuRuntime>,
    stream: Arc<CudaStream>,
    kernels: SttKernels,
    config: SttConfig,
    tokenizer: Option<WhisperTokenizer>,
    dummy_f32: CudaSlice<f32>,
    conv1: DevConv1d,
    conv2: DevConv1d,
    enc_pos_embd: CudaSlice<f32>,
    encoder_layers: Vec<DevEncoderLayer>,
    enc_ln_post: DevLayerNorm,
    token_embd: CudaSlice<f32>,
    dec_pos_embd: CudaSlice<f32>,
    decoder_layers: Vec<DevDecoderLayer>,
    dec_ln_post: DevLayerNorm,
}

#[cfg(feature = "cuda")]
impl CudaSttEngine {
    /// Uploads STT weights to GPU and compiles the NVRTC STT kernels on `runtime`.
    pub fn new(runtime: Arc<GpuRuntime>, weights: &SttWeights) -> Result<Self> {
        weights.validate()?;
        runtime.context().bind_to_thread().map_err(cuda_err)?;
        let stream = runtime.new_non_blocking_stream()?;
        let kernels = SttKernels::compile(runtime.context())?;

        let dummy_f32 = stream.clone_htod(&[0.0f32]).map_err(cuda_err)?;
        let conv1 = DevConv1d::upload(&stream, &weights.conv1)?;
        let conv2 = DevConv1d::upload(&stream, &weights.conv2)?;
        let enc_pos_embd = stream.clone_htod(&weights.enc_pos_embd).map_err(cuda_err)?;

        let mut encoder_layers = Vec::with_capacity(weights.encoder_layers.len());
        for layer in &weights.encoder_layers {
            encoder_layers.push(DevEncoderLayer {
                self_attn_ln: DevLayerNorm::upload(&stream, &layer.self_attn_ln)?,
                q_proj: DevLinear::upload(&stream, &layer.q_proj)?,
                k_proj: DevLinear::upload(&stream, &layer.k_proj)?,
                v_proj: DevLinear::upload(&stream, &layer.v_proj)?,
                o_proj: DevLinear::upload(&stream, &layer.o_proj)?,
                ffn_ln: DevLayerNorm::upload(&stream, &layer.ffn_ln)?,
                fc1: DevLinear::upload(&stream, &layer.fc1)?,
                fc2: DevLinear::upload(&stream, &layer.fc2)?,
            });
        }
        let enc_ln_post = DevLayerNorm::upload(&stream, &weights.enc_ln_post)?;

        let token_embd = stream.clone_htod(&weights.token_embd).map_err(cuda_err)?;
        let dec_pos_embd = stream.clone_htod(&weights.dec_pos_embd).map_err(cuda_err)?;
        let mut decoder_layers = Vec::with_capacity(weights.decoder_layers.len());
        for layer in &weights.decoder_layers {
            decoder_layers.push(DevDecoderLayer {
                self_attn_ln: DevLayerNorm::upload(&stream, &layer.self_attn_ln)?,
                self_q_proj: DevLinear::upload(&stream, &layer.self_q_proj)?,
                self_k_proj: DevLinear::upload(&stream, &layer.self_k_proj)?,
                self_v_proj: DevLinear::upload(&stream, &layer.self_v_proj)?,
                self_o_proj: DevLinear::upload(&stream, &layer.self_o_proj)?,
                cross_attn_ln: DevLayerNorm::upload(&stream, &layer.cross_attn_ln)?,
                cross_q_proj: DevLinear::upload(&stream, &layer.cross_q_proj)?,
                cross_k_proj: DevLinear::upload(&stream, &layer.cross_k_proj)?,
                cross_v_proj: DevLinear::upload(&stream, &layer.cross_v_proj)?,
                cross_o_proj: DevLinear::upload(&stream, &layer.cross_o_proj)?,
                ffn_ln: DevLayerNorm::upload(&stream, &layer.ffn_ln)?,
                fc1: DevLinear::upload(&stream, &layer.fc1)?,
                fc2: DevLinear::upload(&stream, &layer.fc2)?,
            });
        }
        let dec_ln_post = DevLayerNorm::upload(&stream, &weights.dec_ln_post)?;
        stream.synchronize().map_err(cuda_err)?;

        Ok(Self {
            runtime,
            stream,
            kernels,
            config: weights.config.clone(),
            tokenizer: weights.tokenizer(),
            dummy_f32,
            conv1,
            conv2,
            enc_pos_embd,
            encoder_layers,
            enc_ln_post,
            token_embd,
            dec_pos_embd,
            decoder_layers,
            dec_ln_post,
        })
    }

    pub fn config(&self) -> &SttConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> Option<&WhisperTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn runtime(&self) -> &Arc<GpuRuntime> {
        &self.runtime
    }

    /// Encodes a precomputed log-mel spectrogram `[n_mels, n_frames]` on GPU and copies back to host.
    pub fn encode_mel(
        &self,
        log_mel: &[f32],
        n_frames: usize,
        cancel: &CancelFlag,
    ) -> Result<(Vec<f32>, usize)> {
        let (d_enc, t_enc) = self.encode_mel_device(log_mel, n_frames, cancel)?;
        let host = self.stream.clone_dtoh(&d_enc).map_err(cuda_err)?;
        Ok((host, t_enc))
    }

    /// Computes log-mel features from `pcm` and runs the CUDA encoder.
    pub fn encode_pcm(&self, pcm: &[f32], cancel: &CancelFlag) -> Result<(Vec<f32>, usize)> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let n_frames = mel_frame_count(pcm.len(), &self.config.mel);
        if n_frames == 0 {
            return Err(Error::Invalid("CUDA STT input PCM is empty".into()));
        }
        let mel = compute_log_mel(pcm, &self.config.mel);
        self.encode_mel(&mel, n_frames, cancel)
    }

    /// Runs full GPU audio transcription (mel -> CUDA encoder -> CUDA greedy decoder).
    pub fn transcribe(&self, pcm: &[f32], cancel: &CancelFlag) -> Result<SttTranscript> {
        self.transcribe_with_step_hook(pcm, cancel, |_| {})
    }

    /// Same as [`Self::transcribe`], invoking `on_step(step_idx)` before each decode step.
    pub fn transcribe_with_step_hook<F: FnMut(usize)>(
        &self,
        pcm: &[f32],
        cancel: &CancelFlag,
        mut on_step: F,
    ) -> Result<SttTranscript> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.runtime.context().bind_to_thread().map_err(cuda_err)?;
        let n_frames = mel_frame_count(pcm.len(), &self.config.mel);
        if n_frames == 0 {
            return Err(Error::Invalid("CUDA STT input PCM is empty".into()));
        }
        let mel = compute_log_mel(pcm, &self.config.mel);
        let (d_enc, t_enc) = self.encode_mel_device(&mel, n_frames, cancel)?;

        let c = &self.config;
        let d_model = c.d_model;
        let d_head = c.d_head();

        // Precompute cross-attention K and V on GPU for all decoder layers.
        let mut cross_kv = Vec::with_capacity(self.decoder_layers.len());
        for layer in &self.decoder_layers {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            let mut d_ck = self.alloc_f32(t_enc * d_model)?;
            let mut d_cv = self.alloc_f32(t_enc * d_model)?;
            self.launch_linear(&d_enc, t_enc, &layer.cross_k_proj, &mut d_ck)?;
            self.launch_linear(&d_enc, t_enc, &layer.cross_v_proj, &mut d_cv)?;
            cross_kv.push((d_ck, d_cv));
        }

        let mut dec_tokens = vec![c.sot_token_id];
        let mut generated = Vec::new();
        let max_steps = c
            .max_decode_tokens
            .min(c.max_target_positions.saturating_sub(1));

        for step in 0..max_steps {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            on_step(step);
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }

            let t_dec = dec_tokens.len();
            let d_tokens = self.stream.clone_htod(&dec_tokens).map_err(cuda_err)?;
            let mut d_hidden = self.alloc_f32(t_dec * d_model)?;
            self.launch_embed_tokens(&d_tokens, t_dec, &mut d_hidden)?;

            let mut d_norm = self.alloc_f32(t_dec * d_model)?;
            let mut d_q = self.alloc_f32(t_dec * d_model)?;
            let mut d_k = self.alloc_f32(t_dec * d_model)?;
            let mut d_v = self.alloc_f32(t_dec * d_model)?;
            let mut d_attn = self.alloc_f32(t_dec * d_model)?;
            let mut d_proj = self.alloc_f32(t_dec * d_model)?;
            let mut d_ff = self.alloc_f32(t_dec * c.d_ff)?;

            for (il, layer) in self.decoder_layers.iter().enumerate() {
                if cancel.is_cancelled() {
                    let _ = self.stream.synchronize();
                    return Err(Error::Cancelled);
                }
                // Causal self-attention.
                self.launch_layer_norm(&d_hidden, t_dec, &layer.self_attn_ln, &mut d_norm)?;
                self.launch_linear(&d_norm, t_dec, &layer.self_q_proj, &mut d_q)?;
                self.launch_linear(&d_norm, t_dec, &layer.self_k_proj, &mut d_k)?;
                self.launch_linear(&d_norm, t_dec, &layer.self_v_proj, &mut d_v)?;
                self.launch_mha(&d_q, &d_k, &d_v, t_dec, t_dec, c.n_head, d_head, true, &mut d_attn)?;
                self.launch_linear(&d_attn, t_dec, &layer.self_o_proj, &mut d_proj)?;
                self.launch_add_inplace(&mut d_hidden, &d_proj, t_dec * d_model)?;

                // Cross-attention over encoder hidden states.
                self.launch_layer_norm(&d_hidden, t_dec, &layer.cross_attn_ln, &mut d_norm)?;
                self.launch_linear(&d_norm, t_dec, &layer.cross_q_proj, &mut d_q)?;
                let (ref d_ck, ref d_cv) = cross_kv[il];
                self.launch_mha(&d_q, d_ck, d_cv, t_dec, t_enc, c.n_head, d_head, false, &mut d_attn)?;
                self.launch_linear(&d_attn, t_dec, &layer.cross_o_proj, &mut d_proj)?;
                self.launch_add_inplace(&mut d_hidden, &d_proj, t_dec * d_model)?;

                // FFN.
                self.launch_layer_norm(&d_hidden, t_dec, &layer.ffn_ln, &mut d_norm)?;
                self.launch_linear(&d_norm, t_dec, &layer.fc1, &mut d_ff)?;
                self.launch_gelu_inplace(&mut d_ff, t_dec * c.d_ff)?;
                self.launch_linear(&d_ff, t_dec, &layer.fc2, &mut d_proj)?;
                self.launch_add_inplace(&mut d_hidden, &d_proj, t_dec * d_model)?;
            }

            // Final LayerNorm on all decoder rows, then project last row against tied token_embd.
            self.launch_layer_norm(&d_hidden, t_dec, &self.dec_ln_post, &mut d_norm)?;
            let last_offset = (t_dec - 1) * d_model;
            let last_view = d_norm.slice(last_offset..last_offset + d_model);
            let mut d_logits = self.alloc_f32(c.vocab_size)?;
            self.launch_gemm_raw(
                &last_view,
                &self.token_embd,
                None,
                1,
                c.vocab_size,
                d_model,
                &mut d_logits,
            )?;

            let mut logits = self.stream.clone_dtoh(&d_logits).map_err(cuda_err)?;
            suppress_repeated_special_logits(
                &mut logits,
                &dec_tokens,
                c.sot_token_id,
                c.eot_token_id,
                self.tokenizer.as_ref(),
            );
            let next_tok = argmax_f32(&logits);
            generated.push(next_tok);
            dec_tokens.push(next_tok);
            if is_eot_token(next_tok, c.eot_token_id, self.tokenizer.as_ref())
                || trim_if_repetition_loop(&mut generated)
            {
                break;
            }
        }

        let text = detokenize_tokens(&generated, self.tokenizer.as_ref(), c.eot_token_id);
        Ok(SttTranscript {
            text,
            token_ids: generated,
            encoder_frames: t_enc,
        })
    }

    fn encode_mel_device(
        &self,
        log_mel: &[f32],
        n_frames: usize,
        cancel: &CancelFlag,
    ) -> Result<(CudaSlice<f32>, usize)> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.runtime.context().bind_to_thread().map_err(cuda_err)?;
        let c = &self.config;
        if n_frames == 0 || log_mel.len() != c.mel.n_mels * n_frames {
            return Err(Error::Invalid(format!(
                "CUDA STT log_mel length mismatch: expected {}x{}, got {}",
                c.mel.n_mels,
                n_frames,
                log_mel.len()
            )));
        }

        let d_mel = self.stream.clone_htod(log_mel).map_err(cuda_err)?;
        let t1 = conv1d_out_len(
            n_frames,
            self.conv1.kernel_size,
            self.conv1.stride,
            self.conv1.padding,
        )?;
        let mut d_h1 = self.alloc_f32(self.conv1.out_channels * t1)?;
        self.launch_conv1d_gelu(&d_mel, n_frames, &self.conv1, t1, &mut d_h1)?;

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        let t_enc = conv1d_out_len(
            t1,
            self.conv2.kernel_size,
            self.conv2.stride,
            self.conv2.padding,
        )?;
        if t_enc > c.max_source_positions {
            let _ = self.stream.synchronize();
            return Err(Error::Invalid(format!(
                "CUDA STT encoder frames ({t_enc}) exceed max_source_positions ({})",
                c.max_source_positions
            )));
        }
        let mut d_h2 = self.alloc_f32(self.conv2.out_channels * t_enc)?;
        self.launch_conv1d_gelu(&d_h1, t1, &self.conv2, t_enc, &mut d_h2)?;

        let d_model = c.d_model;
        let d_head = c.d_head();
        let mut d_hidden = self.alloc_f32(t_enc * d_model)?;
        self.launch_transpose_add_pos(&d_h2, d_model, t_enc, &mut d_hidden)?;

        let mut d_norm = self.alloc_f32(t_enc * d_model)?;
        let mut d_q = self.alloc_f32(t_enc * d_model)?;
        let mut d_k = self.alloc_f32(t_enc * d_model)?;
        let mut d_v = self.alloc_f32(t_enc * d_model)?;
        let mut d_attn = self.alloc_f32(t_enc * d_model)?;
        let mut d_proj = self.alloc_f32(t_enc * d_model)?;
        let mut d_ff = self.alloc_f32(t_enc * c.d_ff)?;

        for layer in &self.encoder_layers {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            self.launch_layer_norm(&d_hidden, t_enc, &layer.self_attn_ln, &mut d_norm)?;
            self.launch_linear(&d_norm, t_enc, &layer.q_proj, &mut d_q)?;
            self.launch_linear(&d_norm, t_enc, &layer.k_proj, &mut d_k)?;
            self.launch_linear(&d_norm, t_enc, &layer.v_proj, &mut d_v)?;
            self.launch_mha(&d_q, &d_k, &d_v, t_enc, t_enc, c.n_head, d_head, false, &mut d_attn)?;
            self.launch_linear(&d_attn, t_enc, &layer.o_proj, &mut d_proj)?;
            self.launch_add_inplace(&mut d_hidden, &d_proj, t_enc * d_model)?;

            self.launch_layer_norm(&d_hidden, t_enc, &layer.ffn_ln, &mut d_norm)?;
            self.launch_linear(&d_norm, t_enc, &layer.fc1, &mut d_ff)?;
            self.launch_gelu_inplace(&mut d_ff, t_enc * c.d_ff)?;
            self.launch_linear(&d_ff, t_enc, &layer.fc2, &mut d_proj)?;
            self.launch_add_inplace(&mut d_hidden, &d_proj, t_enc * d_model)?;
        }

        let mut d_out = self.alloc_f32(t_enc * d_model)?;
        self.launch_layer_norm(&d_hidden, t_enc, &self.enc_ln_post, &mut d_out)?;
        Ok((d_out, t_enc))
    }

    fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        // SAFETY: Every allocated buffer is fully overwritten by a kernel before being read.
        unsafe { self.stream.alloc::<f32>(len) }.map_err(cuda_err)
    }

    fn launch_conv1d_gelu(
        &self,
        x: &CudaSlice<f32>,
        t_in: usize,
        conv: &DevConv1d,
        t_out: usize,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let in_c = to_i32(conv.in_channels, "conv.in_c")?;
        let out_c = to_i32(conv.out_channels, "conv.out_c")?;
        let t_in_i = to_i32(t_in, "conv.t_in")?;
        let t_out_i = to_i32(t_out, "conv.t_out")?;
        let k_size = to_i32(conv.kernel_size, "conv.k_size")?;
        let stride = to_i32(conv.stride, "conv.stride")?;
        let padding = to_i32(conv.padding, "conv.padding")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_out.div_ceil(16), "conv.grid_x")?,
                to_u32(conv.out_channels.div_ceil(16), "conv.grid_y")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.conv1d_gelu);
        launch
            .arg(x)
            .arg(&conv.weight)
            .arg(&conv.bias)
            .arg(y)
            .arg(&in_c)
            .arg(&out_c)
            .arg(&t_in_i)
            .arg(&t_out_i)
            .arg(&k_size)
            .arg(&stride)
            .arg(&padding);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_transpose_add_pos(
        &self,
        x: &CudaSlice<f32>,
        d_model: usize,
        t_enc: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let total = t_enc * d_model;
        let d_i = to_i32(d_model, "d_model")?;
        let t_i = to_i32(t_enc, "t_enc")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(total.div_ceil(256), "pos.grid_x")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.transpose_add_pos);
        launch
            .arg(x)
            .arg(&self.enc_pos_embd)
            .arg(out)
            .arg(&d_i)
            .arg(&t_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_layer_norm(
        &self,
        x: &CudaSlice<f32>,
        rows: usize,
        ln: &DevLayerNorm,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let cols = self.config.d_model;
        let rows_i = to_i32(rows, "ln.rows")?;
        let cols_i = to_i32(cols, "ln.cols")?;
        let eps = self.config.eps;
        let threads = cols.next_power_of_two().clamp(32, 256) as u32;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(rows, "ln.grid_x")?, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.layer_norm_rows);
        launch
            .arg(x)
            .arg(&ln.weight)
            .arg(&ln.bias)
            .arg(y)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_linear(
        &self,
        x: &CudaSlice<f32>,
        rows: usize,
        lin: &DevLinear,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let view = x.slice(0..rows * lin.in_dim);
        self.launch_gemm_raw(
            &view,
            &lin.weight,
            lin.bias.as_ref(),
            rows,
            lin.out_dim,
            lin.in_dim,
            y,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gemm_raw(
        &self,
        x: &cudarc::driver::CudaView<'_, f32>,
        w: &CudaSlice<f32>,
        b: Option<&CudaSlice<f32>>,
        m: usize,
        n: usize,
        k: usize,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let m_i = to_i32(m, "gemm.M")?;
        let n_i = to_i32(n, "gemm.N")?;
        let k_i = to_i32(k, "gemm.K")?;
        let has_bias: i32 = if b.is_some() { 1 } else { 0 };
        let b_ptr = b.unwrap_or(&self.dummy_f32);
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(n.div_ceil(16), "gemm.grid_x")?,
                to_u32(m.div_ceil(16), "gemm.grid_y")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.gemm_f32);
        launch
            .arg(x)
            .arg(w)
            .arg(b_ptr)
            .arg(y)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&has_bias);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mha(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        t_q: usize,
        t_kv: usize,
        n_head: usize,
        d_head: usize,
        causal: bool,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let t_q_i = to_i32(t_q, "mha.t_q")?;
        let t_kv_i = to_i32(t_kv, "mha.t_kv")?;
        let n_head_i = to_i32(n_head, "mha.n_head")?;
        let d_head_i = to_i32(d_head, "mha.d_head")?;
        let scale = 1.0f32 / (d_head as f32).sqrt();
        let causal_i: i32 = if causal { 1 } else { 0 };
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_q, "mha.grid_x")?,
                to_u32(n_head, "mha.grid_y")?,
                1,
            ),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.mha);
        launch
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(&t_q_i)
            .arg(&t_kv_i)
            .arg(&n_head_i)
            .arg(&d_head_i)
            .arg(&scale)
            .arg(&causal_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_gelu_inplace(&self, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let n_i = to_i32(n, "gelu.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "gelu.grid_x")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.gelu_inplace);
        launch.arg(x).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_add_inplace(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let n_i = to_i32(n, "add.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "add.grid_x")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.add_inplace);
        launch.arg(dst).arg(src).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_embed_tokens(
        &self,
        tokens: &CudaSlice<i32>,
        t_dec: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let d_model = self.config.d_model;
        let total = t_dec * d_model;
        let t_i = to_i32(t_dec, "embed.t_dec")?;
        let d_i = to_i32(d_model, "embed.d_model")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(total.div_ceil(256), "embed.grid_x")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.embed_tokens);
        launch
            .arg(tokens)
            .arg(&self.token_embd)
            .arg(&self.dec_pos_embd)
            .arg(out)
            .arg(&t_i)
            .arg(&d_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }
}
