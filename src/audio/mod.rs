//! Native audio DSP, local CPU Voice Activity Detection (VAD), and CUDA/CPU STT & TTS kernels.

pub mod cuda_stt;
pub mod cuda_tts;
pub mod g2p;
pub mod loader;
pub mod outetts;
pub mod tokenizer;
pub mod vad;
pub mod wavtokenizer;

use std::f64::consts::PI;
use std::sync::Arc;

pub use cuda_stt::{
    CpuSttEngine, SttConfig, SttConv1dWeights, SttDecoderLayerWeights, SttEncoderLayerWeights,
    SttLayerNormWeights, SttLinearWeights, SttTranscript, SttWeights,
};
#[cfg(feature = "cuda")]
pub use cuda_stt::CudaSttEngine;
pub use cuda_tts::{
    AudioPcmStream, CpuTtsEngine, TtsActivation, TtsConfig, TtsConv1dWeights,
    TtsConvTranspose1dWeights, TtsRequest, TtsResidualBlockWeights, TtsUpsampleStageWeights,
    TtsWeights,
};
#[cfg(feature = "cuda")]
pub use cuda_tts::CudaTtsEngine;
pub use g2p::{G2pLanguage, LocalG2p, ipa_vocab_id};
pub use loader::{load_stt_weights_from_gguf, load_tts_weights_from_gguf};
pub use outetts::{
    OuteTtsVersion, OuteTtsVocabulary, normalize_outetts_text, split_tts_sentences,
};
pub use tokenizer::{
    TOKEN_EOT, TOKEN_NOSPEECH, TOKEN_NOTIMESTAMPS, TOKEN_SOT, TOKEN_TIMESTAMP_BEGIN,
    TOKEN_TRANSCRIBE, TOKEN_TRANSLATE, WhisperTokenizer, is_whisper_special_piece,
    is_whisper_timestamp_piece,
};
pub use vad::{VadConfig, VadDetector, VadEvent};
pub use wavtokenizer::{
    CpuWavTokenizer, WAVTOKENIZER_SAMPLE_RATE_HZ, WavTokenizerConfig, WavTokenizerWeights,
    is_wavtokenizer_gguf,
};
#[cfg(feature = "cuda")]
pub use wavtokenizer::CudaWavTokenizer;

/// A single chunk of mono `f32` PCM audio samples (typically normalized to `[-1.0, 1.0]`).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioFrame {
    pub sample_rate_hz: u32,
    pub pcm: Arc<[f32]>,
}

impl AudioFrame {
    pub fn new(sample_rate_hz: u32, pcm: impl Into<Arc<[f32]>>) -> Self {
        Self {
            sample_rate_hz,
            pcm: pcm.into(),
        }
    }

    pub fn duration_ms(&self) -> f32 {
        if self.sample_rate_hz == 0 {
            return 0.0;
        }
        (self.pcm.len() as f32 * 1000.0) / self.sample_rate_hz as f32
    }
}

/// Configuration for log-mel spectrogram extraction (Whisper-compatible defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct MelConfig {
    pub sample_rate_hz: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub f_min: f32,
    pub f_max: f32,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self::whisper_80()
    }
}

impl MelConfig {
    pub fn whisper_80() -> Self {
        Self {
            sample_rate_hz: 16_000,
            n_fft: 400,
            hop_length: 160,
            n_mels: 80,
            f_min: 0.0,
            f_max: 8_000.0,
        }
    }

    pub fn whisper_128() -> Self {
        Self {
            n_mels: 128,
            ..Self::whisper_80()
        }
    }
}

/// Returns the number of spectrogram time frames produced by [`compute_log_mel`] for `n_samples`.
pub fn mel_frame_count(n_samples: usize, config: &MelConfig) -> usize {
    if n_samples == 0 || config.n_fft == 0 || config.hop_length == 0 || config.n_mels == 0 {
        return 0;
    }
    (n_samples / config.hop_length).max(1)
}

fn hz_to_mel_slaney(freq: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() / logstep
    } else {
        freq / F_SP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Builds a Slaney-normalized triangular mel filterbank of shape `[n_mels, n_freqs]`.
fn build_mel_filterbank(config: &MelConfig) -> Vec<f32> {
    let n_freqs = config.n_fft / 2 + 1;
    let n_mels = config.n_mels;
    let f_min = f64::from(config.f_min.max(0.0));
    let nyquist = f64::from(config.sample_rate_hz) * 0.5;
    let f_max = f64::from(config.f_max).min(nyquist).max(f_min + 1.0);

    let mel_min = hz_to_mel_slaney(f_min);
    let mel_max = hz_to_mel_slaney(f_max);

    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = i as f64 / (n_mels + 1) as f64;
        mel_pts.push(mel_to_hz_slaney(mel_min + frac * (mel_max - mel_min)));
    }

    let mut fft_freqs = Vec::with_capacity(n_freqs);
    for k in 0..n_freqs {
        fft_freqs.push((k as f64) * f64::from(config.sample_rate_hz) / (config.n_fft as f64));
    }

    let mut fb = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let denom_l = (f_center - f_left).max(1e-12);
        let denom_r = (f_right - f_center).max(1e-12);
        let enorm = 2.0 / (f_right - f_left).max(1e-12);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - f_left) / denom_l;
            let upper = (f_right - f) / denom_r;
            let w = lower.min(upper).max(0.0) * enorm;
            fb[m * n_freqs + k] = w as f32;
        }
    }
    fb
}

/// In-place iterative radix-2 Cooley-Tukey FFT on `(re, im)` of power-of-two length `n`.
fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Computes a Whisper-style log-mel spectrogram of shape `[n_mels, n_frames]` (row-major).
///
/// Uses a periodic Hann window, center zero-padding by `n_fft / 2`, power spectrum `|STFT|^2`,
/// Slaney-normalized triangular mel filterbank, `log10` compression with 8.0 dB dynamic-range
/// clamp, and `(x + 4.0) / 4.0` normalization.
pub fn compute_log_mel(pcm: &[f32], config: &MelConfig) -> Vec<f32> {
    let n_frames = mel_frame_count(pcm.len(), config);
    if n_frames == 0 {
        return Vec::new();
    }

    let n_fft = config.n_fft;
    let hop = config.hop_length;
    let n_freqs = n_fft / 2 + 1;
    let n_mels = config.n_mels;
    let pad = n_fft / 2;

    // Periodic Hann window.
    let window: Vec<f64> = (0..n_fft)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos()))
        .collect();

    // Center-pad input signal with zeros (and sanitize non-finite input samples to 0.0).
    let padded_len = (n_frames - 1) * hop + n_fft;
    let mut padded = vec![0.0f64; padded_len.max(pcm.len() + 2 * pad)];
    for (i, &s) in pcm.iter().enumerate() {
        padded[pad + i] = if s.is_finite() { f64::from(s) } else { 0.0 };
    }

    let fb = build_mel_filterbank(config);
    let mut mel = vec![0.0f32; n_mels * n_frames];
    let mut power = vec![0.0f32; n_freqs];

    if n_fft.is_power_of_two() {
        let mut re = vec![0.0f64; n_fft];
        let mut im = vec![0.0f64; n_fft];
        for t in 0..n_frames {
            let start = t * hop;
            for n in 0..n_fft {
                re[n] = padded[start + n] * window[n];
                im[n] = 0.0;
            }
            fft_radix2_inplace(&mut re, &mut im);
            for k in 0..n_freqs {
                power[k] = (re[k] * re[k] + im[k] * im[k]) as f32;
            }
            for m in 0..n_mels {
                let row = &fb[m * n_freqs..(m + 1) * n_freqs];
                let mut acc = 0.0f32;
                for k in 0..n_freqs {
                    acc += row[k] * power[k];
                }
                mel[m * n_frames + t] = acc;
            }
        }
    } else {
        // Precompute real DFT cos/sin tables for exact non-power-of-two `n_fft` (e.g., 400).
        let mut cos_tbl = Vec::with_capacity(n_freqs * n_fft);
        let mut sin_tbl = Vec::with_capacity(n_freqs * n_fft);
        for k in 0..n_freqs {
            let step = -2.0 * PI * (k as f64) / (n_fft as f64);
            for n in 0..n_fft {
                let ang = step * (n as f64);
                cos_tbl.push(ang.cos());
                sin_tbl.push(ang.sin());
            }
        }
        let mut frame = vec![0.0f64; n_fft];
        for t in 0..n_frames {
            let start = t * hop;
            for n in 0..n_fft {
                frame[n] = padded[start + n] * window[n];
            }
            for k in 0..n_freqs {
                let base = k * n_fft;
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for n in 0..n_fft {
                    let x = frame[n];
                    re += x * cos_tbl[base + n];
                    im += x * sin_tbl[base + n];
                }
                power[k] = (re * re + im * im) as f32;
            }
            for m in 0..n_mels {
                let row = &fb[m * n_freqs..(m + 1) * n_freqs];
                let mut acc = 0.0f32;
                for k in 0..n_freqs {
                    acc += row[k] * power[k];
                }
                mel[m * n_frames + t] = acc;
            }
        }
    }

    // Whisper log10 dynamic-range compression and normalization.
    let mut max_val = f32::NEG_INFINITY;
    for v in &mut mel {
        let log_v = v.max(1e-10).log10();
        if log_v > max_val {
            max_val = log_v;
        }
        *v = log_v;
    }
    let floor = max_val - 8.0;
    for v in &mut mel {
        *v = (v.max(floor) + 4.0) * 0.25;
    }

    mel
}
