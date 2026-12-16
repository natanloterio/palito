//! Native CUDA & CPU acoustic + neural vocoder Text-to-Speech (Kokoro / HiFi-GAN-style) kernels.
//!
//! - [`CpuTtsEngine`] provides the exact FP32 CPU reference and 8 GB GPU fallback.
//! - [`CudaTtsEngine`] (enabled with `--features cuda`) compiles NVRTC CUDA C kernels for
//!   token/voice embedding expansion, dilated Conv1D, transposed-Conv1D upsampling,
//!   SiLU & Snake activations, residual blocks, and `tanh` waveform clamping executing on
//!   [`GpuRuntime`]'s shared `CudaContext` and a dedicated `CU_STREAM_NON_BLOCKING` stream.
//! - [`AudioPcmStream`] streams bounded [`AudioFrame`] chunks (`[-1.0, 1.0]`) over a bounded
//!   `sync_channel` with non-blocking backpressure and immediate [`CancelFlag`] barge-in abort.

use std::f32::consts::PI;
use std::sync::{
    Arc,
    mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel},
};
use std::time::Duration;

#[cfg(feature = "cuda")]
use std::sync::Mutex;

use crate::{Error, Result, audio::AudioFrame, slots::CancelFlag};

#[cfg(feature = "cuda")]
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};

#[cfg(feature = "cuda")]
use crate::manager::GpuRuntime;

/// Request parameters for Text-to-Speech synthesis.
#[derive(Clone, Debug, PartialEq)]
pub struct TtsRequest {
    pub text: String,
    pub voice: Option<String>,
    pub speed: f32,
}

impl TtsRequest {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: None,
            speed: 1.0,
        }
    }
}

/// Bounded, cancellation-aware stream of [`AudioFrame`] PCM chunks in `[-1.0, 1.0]`.
///
/// Dropping `AudioPcmStream` early signals cancellation via its [`CancelFlag`] so the
/// producer exits promptly without blocking.
pub struct AudioPcmStream {
    rx: Receiver<Result<AudioFrame>>,
    cancel: CancelFlag,
    sample_rate_hz: u32,
    done: bool,
}

impl AudioPcmStream {
    /// Constructs an [`AudioPcmStream`] from a bounded channel receiver and cancellation flag.
    pub fn from_channel(
        rx: Receiver<Result<AudioFrame>>,
        cancel: CancelFlag,
        sample_rate_hz: u32,
    ) -> Self {
        Self {
            rx,
            cancel,
            sample_rate_hz,
            done: false,
        }
    }

    pub fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Signals cancellation for this synthesis stream.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Receives the next bounded [`AudioFrame`] chunk without blocking past cancellation.
    pub fn next_frame(&mut self) -> Option<Result<AudioFrame>> {
        if self.done {
            return None;
        }
        if self.cancel.is_cancelled() {
            self.done = true;
            return Some(Err(Error::Cancelled));
        }

        loop {
            match self.rx.recv_timeout(Duration::from_millis(2)) {
                Ok(Ok(frame)) => {
                    if self.cancel.is_cancelled() {
                        self.done = true;
                        return Some(Err(Error::Cancelled));
                    }
                    return Some(Ok(frame));
                }
                Ok(Err(err)) => {
                    self.done = true;
                    return Some(Err(err));
                }
                Err(RecvTimeoutError::Timeout) => {
                    if self.cancel.is_cancelled() {
                        self.done = true;
                        return Some(Err(Error::Cancelled));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.done = true;
                    if self.cancel.is_cancelled() {
                        return Some(Err(Error::Cancelled));
                    }
                    return None;
                }
            }
        }
    }

    /// Drains all remaining [`AudioFrame`] chunks into a contiguous mono `f32` PCM buffer.
    pub fn collect_pcm(mut self) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        while let Some(item) = self.next_frame() {
            let frame = item?;
            out.extend_from_slice(&frame.pcm);
        }
        Ok(out)
    }
}

impl Iterator for AudioPcmStream {
    type Item = Result<AudioFrame>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_frame()
    }
}

impl Drop for AudioPcmStream {
    fn drop(&mut self) {
        if !self.done {
            self.cancel.cancel();
        }
    }
}

/// Activation function used inside TTS acoustic and vocoder layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TtsActivation {
    Silu,
    Snake,
}

/// 1D convolution layer weights `[out_channels, in_channels, kernel_size]` + bias `[out_channels]`.
#[derive(Clone, Debug)]
pub struct TtsConv1dWeights {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// 1D transposed convolution (upsampling) weights `[in_channels, out_channels, kernel_size]` + bias `[out_channels]`.
#[derive(Clone, Debug)]
pub struct TtsConvTranspose1dWeights {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Residual block: `x + conv2(act2(conv1(act1(x))))` preserving `[channels, T]`.
#[derive(Clone, Debug)]
pub struct TtsResidualBlockWeights {
    pub channels: usize,
    pub activation: TtsActivation,
    /// Per-channel Snake `alpha` parameters `[channels]` (used when `activation == Snake`).
    pub snake_alpha1: Vec<f32>,
    pub conv1: TtsConv1dWeights,
    /// Per-channel Snake `alpha` parameters `[channels]` (used when `activation == Snake`).
    pub snake_alpha2: Vec<f32>,
    pub conv2: TtsConv1dWeights,
}

/// A single vocoder upsampling stage: activation -> ConvTranspose1d -> residual blocks.
#[derive(Clone, Debug)]
pub struct TtsUpsampleStageWeights {
    pub activation: TtsActivation,
    pub snake_alpha: Vec<f32>,
    pub upsample: TtsConvTranspose1dWeights,
    pub res_blocks: Vec<TtsResidualBlockWeights>,
}

/// Hyperparameters for the native TTS engine.
#[derive(Clone, Debug, PartialEq)]
pub struct TtsConfig {
    pub sample_rate_hz: u32,
    pub vocab_size: usize,
    pub n_voices: usize,
    pub d_acoustic: usize,
    pub mel_channels: usize,
    pub base_frames_per_token: usize,
    pub chunk_samples: usize,
    pub stream_channel_capacity: usize,
}

/// Complete host-side weights for the acoustic + neural vocoder TTS model.
#[derive(Clone, Debug)]
pub struct TtsWeights {
    pub config: TtsConfig,
    /// `[vocab_size, d_acoustic]`
    pub token_embd: Vec<f32>,
    /// `[n_voices, d_acoustic]`
    pub voice_embd: Vec<f32>,
    /// Optional voice name table mapping `TtsRequest.voice` -> voice index.
    pub voice_names: Vec<String>,
    /// Acoustic frontend Conv1D `[d_acoustic -> d_acoustic]`.
    pub acoustic_in_conv: TtsConv1dWeights,
    /// Acoustic residual blocks.
    pub acoustic_blocks: Vec<TtsResidualBlockWeights>,
    /// Acoustic output projection Conv1D `[d_acoustic -> mel_channels]`.
    pub acoustic_out_conv: TtsConv1dWeights,
    /// Vocoder pre-conv `[mel_channels -> initial_vocoder_channels]`.
    pub vocoder_conv_pre: TtsConv1dWeights,
    /// Vocoder upsampling stages (ConvTranspose1d + dilated residual blocks).
    pub vocoder_stages: Vec<TtsUpsampleStageWeights>,
    /// Vocoder post activation.
    pub vocoder_post_activation: TtsActivation,
    pub vocoder_post_snake_alpha: Vec<f32>,
    /// Vocoder output projection `[final_channels -> 1]`.
    pub vocoder_conv_post: TtsConv1dWeights,
}

impl TtsWeights {
    pub fn validate(&self) -> Result<()> {
        let c = &self.config;
        if c.sample_rate_hz == 0
            || c.vocab_size == 0
            || c.n_voices == 0
            || c.d_acoustic == 0
            || c.mel_channels == 0
            || c.base_frames_per_token == 0
            || c.chunk_samples == 0
            || c.stream_channel_capacity == 0
        {
            return Err(Error::Invalid(
                "TTS config dimensions, sample_rate_hz, and chunk parameters must be non-zero"
                    .into(),
            ));
        }
        if self.token_embd.len() != c.vocab_size * c.d_acoustic {
            return Err(Error::Invalid("TTS token_embd shape mismatch".into()));
        }
        if self.voice_embd.len() != c.n_voices * c.d_acoustic {
            return Err(Error::Invalid("TTS voice_embd shape mismatch".into()));
        }

        validate_conv1d(
            &self.acoustic_in_conv,
            c.d_acoustic,
            c.d_acoustic,
            "acoustic_in_conv",
        )?;
        for (i, block) in self.acoustic_blocks.iter().enumerate() {
            validate_res_block(block, c.d_acoustic, &format!("acoustic_blocks[{i}]"))?;
        }
        validate_conv1d(
            &self.acoustic_out_conv,
            c.d_acoustic,
            c.mel_channels,
            "acoustic_out_conv",
        )?;

        let mut cur_ch = self.vocoder_conv_pre.out_channels;
        if cur_ch == 0 {
            return Err(Error::Invalid(
                "TTS vocoder_conv_pre out_channels must be non-zero".into(),
            ));
        }
        validate_conv1d(
            &self.vocoder_conv_pre,
            c.mel_channels,
            cur_ch,
            "vocoder_conv_pre",
        )?;

        for (i, stage) in self.vocoder_stages.iter().enumerate() {
            validate_activation(
                stage.activation,
                &stage.snake_alpha,
                cur_ch,
                &format!("vocoder_stages[{i}].activation"),
            )?;
            let next_ch = stage.upsample.out_channels;
            validate_conv_transpose1d(
                &stage.upsample,
                cur_ch,
                next_ch,
                &format!("vocoder_stages[{i}].upsample"),
            )?;
            cur_ch = next_ch;
            for (j, block) in stage.res_blocks.iter().enumerate() {
                validate_res_block(
                    block,
                    cur_ch,
                    &format!("vocoder_stages[{i}].res_blocks[{j}]"),
                )?;
            }
        }

        validate_activation(
            self.vocoder_post_activation,
            &self.vocoder_post_snake_alpha,
            cur_ch,
            "vocoder_post_activation",
        )?;
        validate_conv1d(&self.vocoder_conv_post, cur_ch, 1, "vocoder_conv_post")?;
        Ok(())
    }
}

fn validate_activation(
    act: TtsActivation,
    snake_alpha: &[f32],
    channels: usize,
    name: &str,
) -> Result<()> {
    if act == TtsActivation::Snake && snake_alpha.len() != channels {
        return Err(Error::Invalid(format!(
            "TTS {name} snake_alpha length ({}) != channels ({channels})",
            snake_alpha.len()
        )));
    }
    Ok(())
}

fn validate_conv1d(
    conv: &TtsConv1dWeights,
    in_c: usize,
    out_c: usize,
    name: &str,
) -> Result<()> {
    if conv.in_channels != in_c
        || conv.out_channels != out_c
        || conv.kernel_size == 0
        || conv.stride == 0
        || conv.dilation == 0
        || conv.weight.len() != out_c * in_c * conv.kernel_size
        || conv.bias.len() != out_c
    {
        return Err(Error::Invalid(format!("TTS {name} Conv1D shape mismatch")));
    }
    Ok(())
}

fn validate_conv_transpose1d(
    conv: &TtsConvTranspose1dWeights,
    in_c: usize,
    out_c: usize,
    name: &str,
) -> Result<()> {
    if conv.in_channels != in_c
        || conv.out_channels != out_c
        || out_c == 0
        || conv.kernel_size == 0
        || conv.stride == 0
        || conv.weight.len() != in_c * out_c * conv.kernel_size
        || conv.bias.len() != out_c
    {
        return Err(Error::Invalid(format!(
            "TTS {name} ConvTranspose1d shape mismatch"
        )));
    }
    Ok(())
}

fn validate_res_block(
    block: &TtsResidualBlockWeights,
    channels: usize,
    name: &str,
) -> Result<()> {
    if block.channels != channels {
        return Err(Error::Invalid(format!(
            "TTS {name} channels ({}) != expected ({channels})",
            block.channels
        )));
    }
    validate_activation(
        block.activation,
        &block.snake_alpha1,
        channels,
        &format!("{name}.act1"),
    )?;
    validate_conv1d(&block.conv1, channels, channels, &format!("{name}.conv1"))?;
    validate_activation(
        block.activation,
        &block.snake_alpha2,
        channels,
        &format!("{name}.act2"),
    )?;
    validate_conv1d(&block.conv2, channels, channels, &format!("{name}.conv2"))?;
    if block.conv1.stride != 1 || block.conv2.stride != 1 {
        return Err(Error::Invalid(format!(
            "TTS {name} residual block convolutions must have stride 1"
        )));
    }
    if 2 * block.conv1.padding != block.conv1.dilation * (block.conv1.kernel_size - 1)
        || 2 * block.conv2.padding != block.conv2.dilation * (block.conv2.kernel_size - 1)
    {
        return Err(Error::Invalid(format!(
            "TTS {name} residual block padding must preserve temporal length"
        )));
    }
    Ok(())
}

fn conv1d_out_len(
    t_in: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Result<usize> {
    let eff_k = dilation * (kernel - 1) + 1;
    let padded = t_in + 2 * padding;
    if padded < eff_k {
        return Err(Error::Invalid(format!(
            "TTS Conv1D input length {t_in} (pad {padding}) smaller than effective kernel {eff_k}"
        )));
    }
    Ok((padded - eff_k) / stride + 1)
}

fn conv_transpose1d_out_len(
    t_in: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
) -> Result<usize> {
    if t_in == 0 {
        return Err(Error::Invalid(
            "TTS ConvTranspose1d input length must be non-zero".into(),
        ));
    }
    let raw = (t_in - 1) * stride + kernel;
    if raw <= 2 * padding {
        return Err(Error::Invalid(format!(
            "TTS ConvTranspose1d output length underflow (t_in={t_in}, k={kernel}, s={stride}, p={padding})"
        )));
    }
    Ok(raw - 2 * padding)
}

fn validate_and_prepare_request(
    req: &TtsRequest,
    config: &TtsConfig,
    voice_names: &[String],
) -> Result<(Vec<i32>, usize, usize)> {
    if req.text.trim().is_empty() {
        return Err(Error::Invalid("TTS request text is empty".into()));
    }
    if !req.speed.is_finite() || req.speed <= 0.0 {
        return Err(Error::Invalid(format!(
            "TTS speed ({}) must be finite and positive",
            req.speed
        )));
    }
    let clamped_speed = req.speed.clamp(0.25, 4.0);
    let frames_per_token = ((config.base_frames_per_token as f32) / clamped_speed)
        .round()
        .max(1.0) as usize;

    let tokens: Vec<i32> = req
        .text
        .as_bytes()
        .iter()
        .map(|&b| (b as usize % config.vocab_size) as i32)
        .collect();

    let voice_idx = match &req.voice {
        None => 0,
        Some(name) => voice_names
            .iter()
            .position(|v| v == name)
            .unwrap_or_else(|| {
                let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in name.as_bytes() {
                    hash ^= u64::from(b);
                    hash = hash.wrapping_mul(0x0100_0000_01b3);
                }
                (hash as usize) % config.n_voices
            }),
    };

    Ok((tokens, voice_idx, frames_per_token))
}

fn send_item_cancellable(
    tx: &SyncSender<Result<AudioFrame>>,
    item: Result<AudioFrame>,
    cancel: &CancelFlag,
) -> bool {
    let mut pending = item;
    loop {
        if cancel.is_cancelled() {
            return false;
        }
        match tx.try_send(pending) {
            Ok(()) => return true,
            Err(TrySendError::Full(returned)) => {
                pending = returned;
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
}

fn stream_pcm_chunks(
    pcm: Vec<f32>,
    sample_rate_hz: u32,
    chunk_samples: usize,
    tx: &SyncSender<Result<AudioFrame>>,
    cancel: &CancelFlag,
) {
    for chunk in pcm.chunks(chunk_samples.max(1)) {
        if cancel.is_cancelled() {
            return;
        }
        let frame = AudioFrame::new(sample_rate_hz, chunk);
        if !send_item_cancellable(tx, Ok(frame), cancel) {
            return;
        }
    }
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn snake_scalar(x: f32, alpha: f32) -> f32 {
    if alpha.abs() < 1e-6 {
        x
    } else {
        let s = (alpha * x).sin();
        x + (s * s) / alpha
    }
}

#[inline]
fn tanh_clamp_scalar(x: f32) -> f32 {
    if x.is_finite() {
        x.tanh().clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

// ---------------------------------------------------------------------------
// CPU Reference & Fallback Engine
// ---------------------------------------------------------------------------

struct CpuTtsInner {
    weights: TtsWeights,
}

impl CpuTtsInner {
    fn synthesize_pcm(&self, req: &TtsRequest, cancel: &CancelFlag) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let c = &self.weights.config;
        let (tokens, voice_idx, frames_per_token) =
            validate_and_prepare_request(req, c, &self.weights.voice_names)?;

        let t_acoustic = tokens.len() * frames_per_token;
        let d_acoustic = c.d_acoustic;

        // 1. Token + voice embedding expansion [d_acoustic, t_acoustic].
        let mut h = vec![0.0f32; d_acoustic * t_acoustic];
        let voice_row = &self.weights.voice_embd[voice_idx * d_acoustic..(voice_idx + 1) * d_acoustic];
        for ch in 0..d_acoustic {
            let v_bias = voice_row[ch];
            let freq = ((ch % 4) + 1) as f32;
            for t in 0..t_acoustic {
                let tok = tokens[t / frames_per_token] as usize;
                let phase = (t % frames_per_token) as f32 / frames_per_token as f32;
                let pos_mod = (2.0 * PI * phase * freq * 0.25).sin() * 0.05;
                h[ch * t_acoustic + t] =
                    self.weights.token_embd[tok * d_acoustic + ch] + v_bias + pos_mod;
            }
        }

        // 2. Acoustic frontend Conv1D + SiLU + residual blocks + output projection.
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let (mut h, mut cur_t) = conv1d_cpu(&h, t_acoustic, &self.weights.acoustic_in_conv)?;
        silu_inplace_cpu(&mut h);

        for block in &self.weights.acoustic_blocks {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            h = res_block_cpu(&h, cur_t, block)?;
        }

        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let (mel, mel_t) = conv1d_cpu(&h, cur_t, &self.weights.acoustic_out_conv)?;

        // 3. Neural vocoder: conv_pre -> upsample stages -> post activation -> conv_post -> tanh.
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let (mut v, vt) = conv1d_cpu(&mel, mel_t, &self.weights.vocoder_conv_pre)?;
        cur_t = vt;
        let mut cur_ch = self.weights.vocoder_conv_pre.out_channels;

        for stage in &self.weights.vocoder_stages {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            v = activation_cpu(&v, cur_ch, cur_t, stage.activation, &stage.snake_alpha);
            let (up, next_t) = conv_transpose1d_cpu(&v, cur_t, &stage.upsample)?;
            v = up;
            cur_t = next_t;
            cur_ch = stage.upsample.out_channels;

            for block in &stage.res_blocks {
                if cancel.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                v = res_block_cpu(&v, cur_t, block)?;
            }
        }

        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        v = activation_cpu(
            &v,
            cur_ch,
            cur_t,
            self.weights.vocoder_post_activation,
            &self.weights.vocoder_post_snake_alpha,
        );
        let (mut pcm, _) = conv1d_cpu(&v, cur_t, &self.weights.vocoder_conv_post)?;
        for s in &mut pcm {
            *s = tanh_clamp_scalar(*s);
        }
        Ok(pcm)
    }
}

/// FP32 CPU Text-to-Speech engine (reference implementation and 8 GB GPU fallback).
#[derive(Clone)]
pub struct CpuTtsEngine {
    inner: Arc<CpuTtsInner>,
}

impl CpuTtsEngine {
    pub fn new(weights: TtsWeights) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            inner: Arc::new(CpuTtsInner { weights }),
        })
    }

    pub fn config(&self) -> &TtsConfig {
        &self.inner.weights.config
    }

    /// Synthesizes full mono `f32` PCM waveform in `[-1.0, 1.0]`.
    pub fn synthesize_pcm(&self, req: &TtsRequest, cancel: &CancelFlag) -> Result<Vec<f32>> {
        self.inner.synthesize_pcm(req, cancel)
    }

    /// Starts bounded streaming synthesis returning an [`AudioPcmStream`].
    pub fn synthesize_stream(
        &self,
        req: TtsRequest,
        cancel: &CancelFlag,
    ) -> Result<AudioPcmStream> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let cfg = &self.inner.weights.config;
        let _ = validate_and_prepare_request(&req, cfg, &self.inner.weights.voice_names)?;

        let (tx, rx) = sync_channel(cfg.stream_channel_capacity.max(1));
        let inner = Arc::clone(&self.inner);
        let worker_cancel = cancel.clone();
        let sample_rate_hz = cfg.sample_rate_hz;
        let chunk_samples = cfg.chunk_samples;

        std::thread::Builder::new()
            .name("palito-cpu-tts".to_string())
            .spawn(move || match inner.synthesize_pcm(&req, &worker_cancel) {
                Ok(pcm) => {
                    stream_pcm_chunks(pcm, sample_rate_hz, chunk_samples, &tx, &worker_cancel);
                }
                Err(Error::Cancelled) => {}
                Err(err) => {
                    let _ = send_item_cancellable(&tx, Err(err), &worker_cancel);
                }
            })
            .map_err(|e| Error::Backend(format!("CPU TTS failed to spawn worker thread: {e}")))?;

        Ok(AudioPcmStream::from_channel(
            rx,
            cancel.clone(),
            sample_rate_hz,
        ))
    }
}

fn conv1d_cpu(x: &[f32], t_in: usize, conv: &TtsConv1dWeights) -> Result<(Vec<f32>, usize)> {
    let t_out = conv1d_out_len(
        t_in,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
    )?;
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
                    let ti = in_start + (k * conv.dilation) as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        acc += x[x_base + ti as usize] * conv.weight[w_base + k];
                    }
                }
            }
            out[oc * t_out + t] = acc;
        }
    }
    Ok((out, t_out))
}

fn conv_transpose1d_cpu(
    x: &[f32],
    t_in: usize,
    conv: &TtsConvTranspose1dWeights,
) -> Result<(Vec<f32>, usize)> {
    let t_out = conv_transpose1d_out_len(t_in, conv.kernel_size, conv.stride, conv.padding)?;
    let mut out = vec![0.0f32; conv.out_channels * t_out];
    let stride = conv.stride as isize;
    let padding = conv.padding as isize;
    for oc in 0..conv.out_channels {
        let bias = conv.bias[oc];
        for to in 0..t_out {
            let mut acc = bias;
            for ic in 0..conv.in_channels {
                let w_base = (ic * conv.out_channels + oc) * conv.kernel_size;
                let x_base = ic * t_in;
                for k in 0..conv.kernel_size {
                    let num = to as isize + padding - k as isize;
                    if num >= 0 && num % stride == 0 {
                        let ti = (num / stride) as usize;
                        if ti < t_in {
                            acc += x[x_base + ti] * conv.weight[w_base + k];
                        }
                    }
                }
            }
            out[oc * t_out + to] = acc;
        }
    }
    Ok((out, t_out))
}

fn silu_inplace_cpu(x: &mut [f32]) {
    for v in x {
        *v = silu_scalar(*v);
    }
}

fn activation_cpu(
    x: &[f32],
    channels: usize,
    t_len: usize,
    act: TtsActivation,
    snake_alpha: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * t_len];
    match act {
        TtsActivation::Silu => {
            for (dst, &src) in out.iter_mut().zip(x.iter()) {
                *dst = silu_scalar(src);
            }
        }
        TtsActivation::Snake => {
            for c in 0..channels {
                let alpha = snake_alpha[c];
                let row_in = &x[c * t_len..(c + 1) * t_len];
                let row_out = &mut out[c * t_len..(c + 1) * t_len];
                for (dst, &src) in row_out.iter_mut().zip(row_in.iter()) {
                    *dst = snake_scalar(src, alpha);
                }
            }
        }
    }
    out
}

fn res_block_cpu(x: &[f32], t_len: usize, block: &TtsResidualBlockWeights) -> Result<Vec<f32>> {
    let h1 = activation_cpu(x, block.channels, t_len, block.activation, &block.snake_alpha1);
    let (h2, t1) = conv1d_cpu(&h1, t_len, &block.conv1)?;
    let h3 = activation_cpu(&h2, block.channels, t1, block.activation, &block.snake_alpha2);
    let (mut out, _) = conv1d_cpu(&h3, t1, &block.conv2)?;
    for (o, &skip) in out.iter_mut().zip(x.iter()) {
        *o += skip;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Native CUDA TTS Engine (NVRTC Kernels on GpuRuntime)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
const TTS_CUDA_SOURCE: &str = r#"
extern "C" {

// Token + voice embedding expansion: tokens [n_tokens] -> out [d_acoustic, t_acoustic]
__global__ void tts_embed_expand(
    const int* __restrict__ tokens,
    const float* __restrict__ token_embd,
    const float* __restrict__ voice_embd,
    float* __restrict__ out,
    int voice_idx,
    int d_acoustic,
    int t_acoustic,
    int frames_per_token
) {
    int t  = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_acoustic || ch >= d_acoustic) return;

    int tok = tokens[t / frames_per_token];
    float phase = (float)(t % frames_per_token) / (float)frames_per_token;
    float freq = (float)((ch % 4) + 1);
    float pos_mod = sinf(6.28318530718f * phase * freq * 0.25f) * 0.05f;
    out[ch * t_acoustic + t] =
        token_embd[tok * d_acoustic + ch] + voice_embd[voice_idx * d_acoustic + ch] + pos_mod;
}

// Dilated Conv1D + bias: x [in_c, t_in], w [out_c, in_c, k_size], b [out_c] -> y [out_c, t_out]
__global__ void tts_conv1d(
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
    int padding,
    int dilation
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
            int ti = in_start + k * dilation;
            if (ti >= 0 && ti < t_in) {
                acc += x[x_base + ti] * w[w_base + k];
            }
        }
    }
    y[oc * t_out + t] = acc;
}

// Gather-form Transposed Conv1D upsampling + bias (race-free, deterministic):
// x [in_c, t_in], w [in_c, out_c, k_size], b [out_c] -> y [out_c, t_out]
__global__ void tts_conv_transpose1d(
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
    int to = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y * blockDim.y + threadIdx.y;
    if (to >= t_out || oc >= out_c) return;

    float acc = b[oc];
    for (int ic = 0; ic < in_c; ++ic) {
        int w_base = (ic * out_c + oc) * k_size;
        int x_base = ic * t_in;
        for (int k = 0; k < k_size; ++k) {
            int num = to + padding - k;
            if (num >= 0 && (num % stride) == 0) {
                int ti = num / stride;
                if (ti < t_in) {
                    acc += x[x_base + ti] * w[w_base + k];
                }
            }
        }
    }
    y[oc * t_out + to] = acc;
}

// SiLU activation: y[i] = x[i] / (1 + exp(-x[i]))
__global__ void tts_silu(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    y[idx] = v / (1.0f + expf(-v));
}

// Channel-wise Snake activation: y[c, t] = x[c, t] + sin^2(alpha[c] * x[c, t]) / alpha[c]
__global__ void tts_snake(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    float* __restrict__ y,
    int channels,
    int t_len
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || c >= channels) return;

    int idx = c * t_len + t;
    float v = x[idx];
    float a = alpha[c];
    if (fabsf(a) < 1e-6f) {
        y[idx] = v;
    } else {
        float s = sinf(a * v);
        y[idx] = v + (s * s) / a;
    }
}

// Residual elementwise add: dst[i] += src[i]
__global__ void tts_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

// Final waveform stabilization: finite tanh clamp into [-1.0, 1.0]
__global__ void tts_tanh_clamp(
    float* __restrict__ x,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    if (!isfinite(v)) {
        x[idx] = 0.0f;
    } else {
        float t = tanhf(v);
        x[idx] = fminf(1.0f, fmaxf(-1.0f, t));
    }
}

} // extern "C"
"#;

#[cfg(feature = "cuda")]
fn cuda_err(err: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA TTS: {err}"))
}

#[cfg(feature = "cuda")]
fn to_i32(v: usize, label: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Invalid(format!("CUDA TTS {label} ({v}) exceeds i32::MAX")))
}

#[cfg(feature = "cuda")]
fn to_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Invalid(format!("CUDA TTS {label} ({v}) exceeds u32::MAX")))
}

#[cfg(feature = "cuda")]
struct TtsKernels {
    embed_expand: CudaFunction,
    conv1d: CudaFunction,
    conv_transpose1d: CudaFunction,
    silu: CudaFunction,
    snake: CudaFunction,
    add_inplace: CudaFunction,
    tanh_clamp: CudaFunction,
}

#[cfg(feature = "cuda")]
impl TtsKernels {
    fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(cuda_err)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(cuda_err)?;
        let ptx = compile_ptx_with_opts(
            TTS_CUDA_SOURCE,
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
            embed_expand: load("tts_embed_expand")?,
            conv1d: load("tts_conv1d")?,
            conv_transpose1d: load("tts_conv_transpose1d")?,
            silu: load("tts_silu")?,
            snake: load("tts_snake")?,
            add_inplace: load("tts_add_inplace")?,
            tanh_clamp: load("tts_tanh_clamp")?,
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
    dilation: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevConv1d {
    fn upload(stream: &Arc<CudaStream>, c: &TtsConv1dWeights) -> Result<Self> {
        Ok(Self {
            in_channels: c.in_channels,
            out_channels: c.out_channels,
            kernel_size: c.kernel_size,
            stride: c.stride,
            padding: c.padding,
            dilation: c.dilation,
            weight: stream.clone_htod(&c.weight).map_err(cuda_err)?,
            bias: stream.clone_htod(&c.bias).map_err(cuda_err)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevConvTranspose1d {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevConvTranspose1d {
    fn upload(stream: &Arc<CudaStream>, c: &TtsConvTranspose1dWeights) -> Result<Self> {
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
struct DevResBlock {
    channels: usize,
    activation: TtsActivation,
    snake_alpha1: Option<CudaSlice<f32>>,
    conv1: DevConv1d,
    snake_alpha2: Option<CudaSlice<f32>>,
    conv2: DevConv1d,
}

#[cfg(feature = "cuda")]
impl DevResBlock {
    fn upload(stream: &Arc<CudaStream>, b: &TtsResidualBlockWeights) -> Result<Self> {
        let snake_alpha1 = if b.activation == TtsActivation::Snake {
            Some(stream.clone_htod(&b.snake_alpha1).map_err(cuda_err)?)
        } else {
            None
        };
        let snake_alpha2 = if b.activation == TtsActivation::Snake {
            Some(stream.clone_htod(&b.snake_alpha2).map_err(cuda_err)?)
        } else {
            None
        };
        Ok(Self {
            channels: b.channels,
            activation: b.activation,
            snake_alpha1,
            conv1: DevConv1d::upload(stream, &b.conv1)?,
            snake_alpha2,
            conv2: DevConv1d::upload(stream, &b.conv2)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevUpsampleStage {
    activation: TtsActivation,
    snake_alpha: Option<CudaSlice<f32>>,
    upsample: DevConvTranspose1d,
    res_blocks: Vec<DevResBlock>,
}

#[cfg(feature = "cuda")]
impl DevUpsampleStage {
    fn upload(stream: &Arc<CudaStream>, s: &TtsUpsampleStageWeights) -> Result<Self> {
        let snake_alpha = if s.activation == TtsActivation::Snake {
            Some(stream.clone_htod(&s.snake_alpha).map_err(cuda_err)?)
        } else {
            None
        };
        let mut res_blocks = Vec::with_capacity(s.res_blocks.len());
        for rb in &s.res_blocks {
            res_blocks.push(DevResBlock::upload(stream, rb)?);
        }
        Ok(Self {
            activation: s.activation,
            snake_alpha,
            upsample: DevConvTranspose1d::upload(stream, &s.upsample)?,
            res_blocks,
        })
    }
}

#[cfg(feature = "cuda")]
struct CudaTtsInner {
    runtime: Arc<GpuRuntime>,
    stream: Arc<CudaStream>,
    stream_lock: Mutex<()>,
    kernels: TtsKernels,
    config: TtsConfig,
    voice_names: Vec<String>,
    token_embd: CudaSlice<f32>,
    voice_embd: CudaSlice<f32>,
    acoustic_in_conv: DevConv1d,
    acoustic_blocks: Vec<DevResBlock>,
    acoustic_out_conv: DevConv1d,
    vocoder_conv_pre: DevConv1d,
    vocoder_stages: Vec<DevUpsampleStage>,
    vocoder_post_activation: TtsActivation,
    vocoder_post_snake_alpha: Option<CudaSlice<f32>>,
    vocoder_conv_post: DevConv1d,
}

#[cfg(feature = "cuda")]
impl CudaTtsInner {
    fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        // SAFETY: Every allocated buffer is fully overwritten by a kernel before being read.
        unsafe { self.stream.alloc::<f32>(len) }.map_err(cuda_err)
    }

    fn synthesize_pcm(&self, req: &TtsRequest, cancel: &CancelFlag) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let _guard = self
            .stream_lock
            .lock()
            .map_err(|_| Error::Backend("CUDA TTS stream lock poisoned".into()))?;
        self.runtime.context().bind_to_thread().map_err(cuda_err)?;

        let (tokens, voice_idx, frames_per_token) =
            validate_and_prepare_request(req, &self.config, &self.voice_names)?;
        let t_acoustic = tokens.len() * frames_per_token;
        let d_acoustic = self.config.d_acoustic;

        let d_tokens = self.stream.clone_htod(&tokens).map_err(cuda_err)?;
        let mut d_embed = self.alloc_f32(d_acoustic * t_acoustic)?;
        self.launch_embed_expand(
            &d_tokens,
            voice_idx,
            d_acoustic,
            t_acoustic,
            frames_per_token,
            &mut d_embed,
        )?;

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        // Acoustic frontend Conv1D + SiLU.
        let mut cur_t = conv1d_out_len(
            t_acoustic,
            self.acoustic_in_conv.kernel_size,
            self.acoustic_in_conv.stride,
            self.acoustic_in_conv.padding,
            self.acoustic_in_conv.dilation,
        )?;
        let mut d_h = self.alloc_f32(d_acoustic * cur_t)?;
        self.launch_conv1d(&d_embed, t_acoustic, &self.acoustic_in_conv, cur_t, &mut d_h)?;
        let mut d_h_act = self.alloc_f32(d_acoustic * cur_t)?;
        self.launch_silu(&d_h, &mut d_h_act, d_acoustic * cur_t)?;
        d_h = d_h_act;

        for block in &self.acoustic_blocks {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            d_h = self.run_res_block(&d_h, cur_t, block)?;
        }

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        let mel_t = conv1d_out_len(
            cur_t,
            self.acoustic_out_conv.kernel_size,
            self.acoustic_out_conv.stride,
            self.acoustic_out_conv.padding,
            self.acoustic_out_conv.dilation,
        )?;
        let mut d_mel = self.alloc_f32(self.config.mel_channels * mel_t)?;
        self.launch_conv1d(&d_h, cur_t, &self.acoustic_out_conv, mel_t, &mut d_mel)?;

        // Vocoder pre-conv.
        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }
        cur_t = conv1d_out_len(
            mel_t,
            self.vocoder_conv_pre.kernel_size,
            self.vocoder_conv_pre.stride,
            self.vocoder_conv_pre.padding,
            self.vocoder_conv_pre.dilation,
        )?;
        let mut cur_ch = self.vocoder_conv_pre.out_channels;
        let mut d_v = self.alloc_f32(cur_ch * cur_t)?;
        self.launch_conv1d(&d_mel, mel_t, &self.vocoder_conv_pre, cur_t, &mut d_v)?;

        // Vocoder upsampling stages + Snake/SiLU residual blocks.
        for stage in &self.vocoder_stages {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            let d_act = self.run_activation(
                &d_v,
                cur_ch,
                cur_t,
                stage.activation,
                stage.snake_alpha.as_ref(),
            )?;
            let next_t = conv_transpose1d_out_len(
                cur_t,
                stage.upsample.kernel_size,
                stage.upsample.stride,
                stage.upsample.padding,
            )?;
            let next_ch = stage.upsample.out_channels;
            let mut d_up = self.alloc_f32(next_ch * next_t)?;
            self.launch_conv_transpose1d(&d_act, cur_t, &stage.upsample, next_t, &mut d_up)?;
            d_v = d_up;
            cur_t = next_t;
            cur_ch = next_ch;

            for block in &stage.res_blocks {
                if cancel.is_cancelled() {
                    let _ = self.stream.synchronize();
                    return Err(Error::Cancelled);
                }
                d_v = self.run_res_block(&d_v, cur_t, block)?;
            }
        }

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        let d_post_act = self.run_activation(
            &d_v,
            cur_ch,
            cur_t,
            self.vocoder_post_activation,
            self.vocoder_post_snake_alpha.as_ref(),
        )?;
        let pcm_len = conv1d_out_len(
            cur_t,
            self.vocoder_conv_post.kernel_size,
            self.vocoder_conv_post.stride,
            self.vocoder_conv_post.padding,
            self.vocoder_conv_post.dilation,
        )?;
        let mut d_pcm = self.alloc_f32(pcm_len)?;
        self.launch_conv1d(&d_post_act, cur_t, &self.vocoder_conv_post, pcm_len, &mut d_pcm)?;
        self.launch_tanh_clamp(&mut d_pcm, pcm_len)?;

        let host_pcm = self.stream.clone_dtoh(&d_pcm).map_err(cuda_err)?;
        Ok(host_pcm)
    }

    fn run_activation(
        &self,
        x: &CudaSlice<f32>,
        channels: usize,
        t_len: usize,
        act: TtsActivation,
        snake_alpha: Option<&CudaSlice<f32>>,
    ) -> Result<CudaSlice<f32>> {
        let mut y = self.alloc_f32(channels * t_len)?;
        match act {
            TtsActivation::Silu => {
                self.launch_silu(x, &mut y, channels * t_len)?;
            }
            TtsActivation::Snake => {
                let alpha = snake_alpha.ok_or_else(|| {
                    Error::Invalid("CUDA TTS missing Snake alpha tensor".into())
                })?;
                self.launch_snake(x, alpha, &mut y, channels, t_len)?;
            }
        }
        Ok(y)
    }

    fn run_res_block(
        &self,
        x: &CudaSlice<f32>,
        t_len: usize,
        block: &DevResBlock,
    ) -> Result<CudaSlice<f32>> {
        let d_a1 = self.run_activation(
            x,
            block.channels,
            t_len,
            block.activation,
            block.snake_alpha1.as_ref(),
        )?;
        let mut d_c1 = self.alloc_f32(block.channels * t_len)?;
        self.launch_conv1d(&d_a1, t_len, &block.conv1, t_len, &mut d_c1)?;

        let d_a2 = self.run_activation(
            &d_c1,
            block.channels,
            t_len,
            block.activation,
            block.snake_alpha2.as_ref(),
        )?;
        let mut d_c2 = self.alloc_f32(block.channels * t_len)?;
        self.launch_conv1d(&d_a2, t_len, &block.conv2, t_len, &mut d_c2)?;
        self.launch_add_inplace(&mut d_c2, x, block.channels * t_len)?;
        Ok(d_c2)
    }

    fn launch_embed_expand(
        &self,
        tokens: &CudaSlice<i32>,
        voice_idx: usize,
        d_acoustic: usize,
        t_acoustic: usize,
        frames_per_token: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let voice_i = to_i32(voice_idx, "embed.voice_idx")?;
        let d_i = to_i32(d_acoustic, "embed.d_acoustic")?;
        let t_i = to_i32(t_acoustic, "embed.t_acoustic")?;
        let fpt_i = to_i32(frames_per_token, "embed.frames_per_token")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_acoustic.div_ceil(16), "embed.grid_x")?,
                to_u32(d_acoustic.div_ceil(16), "embed.grid_y")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.embed_expand);
        launch
            .arg(tokens)
            .arg(&self.token_embd)
            .arg(&self.voice_embd)
            .arg(out)
            .arg(&voice_i)
            .arg(&d_i)
            .arg(&t_i)
            .arg(&fpt_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_conv1d(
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
        let dilation = to_i32(conv.dilation, "conv.dilation")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_out.div_ceil(16), "conv.grid_x")?,
                to_u32(conv.out_channels.div_ceil(16), "conv.grid_y")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.conv1d);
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
            .arg(&padding)
            .arg(&dilation);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_conv_transpose1d(
        &self,
        x: &CudaSlice<f32>,
        t_in: usize,
        conv: &DevConvTranspose1d,
        t_out: usize,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let in_c = to_i32(conv.in_channels, "tconv.in_c")?;
        let out_c = to_i32(conv.out_channels, "tconv.out_c")?;
        let t_in_i = to_i32(t_in, "tconv.t_in")?;
        let t_out_i = to_i32(t_out, "tconv.t_out")?;
        let k_size = to_i32(conv.kernel_size, "tconv.k_size")?;
        let stride = to_i32(conv.stride, "tconv.stride")?;
        let padding = to_i32(conv.padding, "tconv.padding")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_out.div_ceil(16), "tconv.grid_x")?,
                to_u32(conv.out_channels.div_ceil(16), "tconv.grid_y")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.conv_transpose1d);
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

    fn launch_silu(&self, x: &CudaSlice<f32>, y: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let n_i = to_i32(n, "silu.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "silu.grid_x")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.silu);
        launch.arg(x).arg(y).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_snake(
        &self,
        x: &CudaSlice<f32>,
        alpha: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        channels: usize,
        t_len: usize,
    ) -> Result<()> {
        let c_i = to_i32(channels, "snake.channels")?;
        let t_i = to_i32(t_len, "snake.t_len")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "snake.grid_x")?,
                to_u32(channels.div_ceil(16), "snake.grid_y")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.snake);
        launch.arg(x).arg(alpha).arg(y).arg(&c_i).arg(&t_i);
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

    fn launch_tanh_clamp(&self, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let n_i = to_i32(n, "tanh.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "tanh.grid_x")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.tanh_clamp);
        launch.arg(x).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }
}

/// Native CUDA Text-to-Speech engine executing on [`GpuRuntime`]'s shared `CudaContext`
/// and a dedicated `CU_STREAM_NON_BLOCKING` stream.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct CudaTtsEngine {
    inner: Arc<CudaTtsInner>,
}

#[cfg(feature = "cuda")]
impl CudaTtsEngine {
    /// Uploads TTS weights to GPU and compiles the NVRTC TTS kernels on `runtime`.
    pub fn new(runtime: Arc<GpuRuntime>, weights: &TtsWeights) -> Result<Self> {
        weights.validate()?;
        runtime.context().bind_to_thread().map_err(cuda_err)?;
        let stream = runtime.new_non_blocking_stream()?;
        let kernels = TtsKernels::compile(runtime.context())?;

        let token_embd = stream.clone_htod(&weights.token_embd).map_err(cuda_err)?;
        let voice_embd = stream.clone_htod(&weights.voice_embd).map_err(cuda_err)?;
        let acoustic_in_conv = DevConv1d::upload(&stream, &weights.acoustic_in_conv)?;

        let mut acoustic_blocks = Vec::with_capacity(weights.acoustic_blocks.len());
        for block in &weights.acoustic_blocks {
            acoustic_blocks.push(DevResBlock::upload(&stream, block)?);
        }
        let acoustic_out_conv = DevConv1d::upload(&stream, &weights.acoustic_out_conv)?;
        let vocoder_conv_pre = DevConv1d::upload(&stream, &weights.vocoder_conv_pre)?;

        let mut vocoder_stages = Vec::with_capacity(weights.vocoder_stages.len());
        for stage in &weights.vocoder_stages {
            vocoder_stages.push(DevUpsampleStage::upload(&stream, stage)?);
        }
        let vocoder_post_snake_alpha = if weights.vocoder_post_activation == TtsActivation::Snake {
            Some(
                stream
                    .clone_htod(&weights.vocoder_post_snake_alpha)
                    .map_err(cuda_err)?,
            )
        } else {
            None
        };
        let vocoder_conv_post = DevConv1d::upload(&stream, &weights.vocoder_conv_post)?;
        stream.synchronize().map_err(cuda_err)?;

        Ok(Self {
            inner: Arc::new(CudaTtsInner {
                runtime,
                stream,
                stream_lock: Mutex::new(()),
                kernels,
                config: weights.config.clone(),
                voice_names: weights.voice_names.clone(),
                token_embd,
                voice_embd,
                acoustic_in_conv,
                acoustic_blocks,
                acoustic_out_conv,
                vocoder_conv_pre,
                vocoder_stages,
                vocoder_post_activation: weights.vocoder_post_activation,
                vocoder_post_snake_alpha,
                vocoder_conv_post,
            }),
        })
    }

    pub fn config(&self) -> &TtsConfig {
        &self.inner.config
    }

    pub fn runtime(&self) -> &Arc<GpuRuntime> {
        &self.inner.runtime
    }

    /// Synthesizes full mono `f32` PCM waveform in `[-1.0, 1.0]` on GPU.
    pub fn synthesize_pcm(&self, req: &TtsRequest, cancel: &CancelFlag) -> Result<Vec<f32>> {
        self.inner.synthesize_pcm(req, cancel)
    }

    /// Starts bounded streaming GPU synthesis returning an [`AudioPcmStream`].
    pub fn synthesize_stream(
        &self,
        req: TtsRequest,
        cancel: &CancelFlag,
    ) -> Result<AudioPcmStream> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let cfg = &self.inner.config;
        let _ = validate_and_prepare_request(&req, cfg, &self.inner.voice_names)?;

        let (tx, rx) = sync_channel(cfg.stream_channel_capacity.max(1));
        let inner = Arc::clone(&self.inner);
        let worker_cancel = cancel.clone();
        let sample_rate_hz = cfg.sample_rate_hz;
        let chunk_samples = cfg.chunk_samples;

        std::thread::Builder::new()
            .name("palito-cuda-tts".to_string())
            .spawn(move || match inner.synthesize_pcm(&req, &worker_cancel) {
                Ok(pcm) => {
                    stream_pcm_chunks(pcm, sample_rate_hz, chunk_samples, &tx, &worker_cancel);
                }
                Err(Error::Cancelled) => {}
                Err(err) => {
                    let _ = send_item_cancellable(&tx, Err(err), &worker_cancel);
                }
            })
            .map_err(|e| Error::Backend(format!("CUDA TTS failed to spawn worker thread: {e}")))?;

        Ok(AudioPcmStream::from_channel(
            rx,
            cancel.clone(),
            sample_rate_hz,
        ))
    }
}
