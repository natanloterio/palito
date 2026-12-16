//! Tests for local CPU VAD, log-mel spectrogram DSP, and native CUDA/CPU STT kernels.

use palito::{
    Error,
    audio::{
        AudioFrame, MelConfig, compute_log_mel,
        cuda_stt::{
            CpuSttEngine, SttConfig, SttConv1dWeights, SttDecoderLayerWeights,
            SttEncoderLayerWeights, SttLayerNormWeights, SttLinearWeights, SttWeights,
        },
        mel_frame_count,
        vad::{VadConfig, VadDetector, VadEvent},
    },
    manager::ResidencyPolicy,
    slots::CancelFlag,
};
use std::f32::consts::PI;
use std::sync::Arc;

/// Deterministic pseudo-random vector in `[-scale, scale]`.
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

fn sine_wave(sample_rate_hz: u32, freq_hz: f32, amplitude: f32, n_samples: usize) -> Vec<f32> {
    (0..n_samples)
        .map(|i| {
            let t = i as f32 / sample_rate_hz as f32;
            amplitude * (2.0 * PI * freq_hz * t).sin()
        })
        .collect()
}

fn synthetic_stt_weights(
    n_encoder_layers: usize,
    n_decoder_layers: usize,
    max_decode_tokens: usize,
) -> SttWeights {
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
        max_decode_tokens,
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

#[test]
fn vad_transitions_silence_speech_silence_and_is_cpu_only() {
    assert_eq!(VadDetector::residency_policy(), ResidencyPolicy::CpuOnly);

    let cfg = VadConfig {
        sample_rate_hz: 16_000,
        energy_threshold: 0.02,
        zcr_min: 0.005,
        zcr_max: 0.5,
        min_speech_frames: 2,
        hangover_frames: 3,
    };
    let mut vad = VadDetector::new(cfg);
    assert!(!vad.is_speech());

    let frame_len = 320; // 20 ms at 16 kHz
    let silent = vec![0.0f32; frame_len];
    let speech = sine_wave(16_000, 440.0, 0.25, frame_len);

    // Leading silence stays Silence.
    for _ in 0..4 {
        assert_eq!(vad.process_frame(&silent), VadEvent::Silence);
    }
    assert!(!vad.is_speech());

    // First active frame builds onset counter; second emits SpeechStart.
    assert_eq!(vad.process_frame(&speech), VadEvent::Silence);
    assert_eq!(vad.process_frame(&speech), VadEvent::SpeechStart);
    assert!(vad.is_speech());

    // Sustained speech emits SpeechContinue.
    for _ in 0..5 {
        assert_eq!(vad.process_frame(&speech), VadEvent::SpeechContinue);
    }

    // Trailing silence stays SpeechContinue through hangover, then emits SpeechEnd.
    assert_eq!(vad.process_frame(&silent), VadEvent::SpeechContinue);
    assert_eq!(vad.process_frame(&silent), VadEvent::SpeechContinue);
    assert_eq!(vad.process_frame(&silent), VadEvent::SpeechEnd);
    assert!(!vad.is_speech());

    // Subsequent silence stays Silence.
    assert_eq!(vad.process_frame(&silent), VadEvent::Silence);
}

#[test]
fn compute_log_mel_shape_finiteness_and_frequency_sensitivity() {
    let cfg = MelConfig::default();
    assert!(compute_log_mel(&[], &cfg).is_empty());

    let n_samples = 16_000; // 1.0 s
    let low_pcm = sine_wave(cfg.sample_rate_hz, 300.0, 0.4, n_samples);
    let high_pcm = sine_wave(cfg.sample_rate_hz, 3_500.0, 0.4, n_samples);

    let frame = AudioFrame {
        sample_rate_hz: cfg.sample_rate_hz,
        pcm: Arc::from(low_pcm.as_slice()),
    };
    assert_eq!(frame.pcm.len(), n_samples);

    let expected_frames = mel_frame_count(n_samples, &cfg);
    assert_eq!(expected_frames, 100);

    let mel_low = compute_log_mel(&low_pcm, &cfg);
    let mel_high = compute_log_mel(&high_pcm, &cfg);

    assert_eq!(mel_low.len(), cfg.n_mels * expected_frames);
    assert_eq!(mel_high.len(), cfg.n_mels * expected_frames);
    assert!(mel_low.iter().all(|v| v.is_finite()));
    assert!(mel_high.iter().all(|v| v.is_finite()));

    // Peak mel bin for 3500 Hz must be strictly higher than peak mel bin for 300 Hz.
    let peak_bin = |mel: &[f32]| -> usize {
        (0..cfg.n_mels)
            .max_by(|&a, &b| {
                let sa: f32 = mel[a * expected_frames..(a + 1) * expected_frames]
                    .iter()
                    .sum();
                let sb: f32 = mel[b * expected_frames..(b + 1) * expected_frames]
                    .iter()
                    .sum();
                sa.total_cmp(&sb)
            })
            .unwrap()
    };
    assert!(
        peak_bin(&mel_high) > peak_bin(&mel_low),
        "expected higher frequency to activate a higher mel bin"
    );
}

#[test]
fn cpu_stt_transcribe_and_cancel_flag_abort() {
    let weights = synthetic_stt_weights(2, 2, 8);
    let engine = CpuSttEngine::new(weights).expect("init CpuSttEngine");
    let pcm = sine_wave(16_000, 440.0, 0.25, 3_200); // 200 ms -> 20 mel frames -> 10 enc frames

    let cancel = CancelFlag::new();
    let transcript = engine.transcribe(&pcm, &cancel).expect("CPU transcribe");
    assert_eq!(transcript.encoder_frames, 10);
    assert!(!transcript.token_ids.is_empty());
    assert!(transcript.token_ids.len() <= 8);

    // Pre-cancelled flag aborts immediately.
    let pre_cancel = CancelFlag::new();
    pre_cancel.cancel();
    let err = engine
        .transcribe(&pcm, &pre_cancel)
        .expect_err("expected cancellation");
    assert!(matches!(err, Error::Cancelled), "got {err:?}");

    // Mid-transcription cancel aborts cleanly.
    let mid_cancel = CancelFlag::new();
    let mut steps = 0usize;
    let err = engine
        .transcribe_with_step_hook(&pcm, &mid_cancel, |_| {
            steps += 1;
            if steps == 2 {
                mid_cancel.cancel();
            }
        })
        .expect_err("expected mid-transcription cancellation");
    assert!(matches!(err, Error::Cancelled), "got {err:?}");
    assert_eq!(steps, 2);
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use super::*;
    use palito::{audio::cuda_stt::CudaSttEngine, manager::GpuRuntime};

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "vector length mismatch");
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
    fn cuda_vs_cpu_stt_encoder_parity_and_identical_greedy_tokens() {
        let weights = synthetic_stt_weights(3, 3, 10);
        let cpu = CpuSttEngine::new(weights.clone()).expect("init CpuSttEngine");
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda = CudaSttEngine::new(runtime, &weights).expect("init CudaSttEngine");

        // Composite audio signal with two frequencies (300 ms -> 30 mel frames -> 15 enc frames).
        let n_samples = 4_800;
        let s1 = sine_wave(16_000, 350.0, 0.25, n_samples);
        let s2 = sine_wave(16_000, 1_100.0, 0.15, n_samples);
        let pcm: Vec<f32> = s1.iter().zip(&s2).map(|(a, b)| a + b).collect();

        let cancel = CancelFlag::new();
        let (cpu_enc, cpu_frames) = cpu.encode_pcm(&pcm, &cancel).expect("CPU encode");
        let (cuda_enc, cuda_frames) = cuda.encode_pcm(&pcm, &cancel).expect("CUDA encode");

        assert_eq!(cuda_frames, cpu_frames);
        assert_eq!(cuda_enc.len(), cpu_enc.len());
        assert!(cuda_enc.iter().all(|v| v.is_finite()));

        let cos = cosine_similarity(&cuda_enc, &cpu_enc);
        assert!(
            cos >= 0.999,
            "CUDA vs CPU STT encoder cosine similarity {cos:.6} < 0.999"
        );

        let cpu_tx = cpu.transcribe(&pcm, &cancel).expect("CPU transcribe");
        let cuda_tx = cuda.transcribe(&pcm, &cancel).expect("CUDA transcribe");

        assert_eq!(cuda_tx.encoder_frames, cpu_tx.encoder_frames);
        assert_eq!(
            cuda_tx.token_ids, cpu_tx.token_ids,
            "CUDA greedy token IDs must match CPU reference"
        );
        assert_eq!(cuda_tx.text, cpu_tx.text);
    }

    #[test]
    fn cuda_stt_cancel_flag_aborts_mid_transcription_and_recovers() {
        let weights = synthetic_stt_weights(4, 4, 12);
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda = CudaSttEngine::new(runtime, &weights).expect("init CudaSttEngine");
        let pcm = sine_wave(16_000, 500.0, 0.3, 3_200);

        // 1. Pre-cancelled abort.
        let pre = CancelFlag::new();
        pre.cancel();
        let err = cuda
            .transcribe(&pcm, &pre)
            .expect_err("expected pre-cancelled error");
        assert!(matches!(err, Error::Cancelled), "got {err:?}");

        // 2. Mid-transcription abort.
        let mid = CancelFlag::new();
        let mut seen = 0usize;
        let err = cuda
            .transcribe_with_step_hook(&pcm, &mid, |_| {
                seen += 1;
                if seen == 3 {
                    mid.cancel();
                }
            })
            .expect_err("expected mid-transcription cancel");
        assert!(matches!(err, Error::Cancelled), "got {err:?}");
        assert_eq!(seen, 3);

        // 3. Subsequent clean transcription succeeds without stream errors.
        let clean = CancelFlag::new();
        let ok = cuda
            .transcribe(&pcm, &clean)
            .expect("subsequent transcription should succeed");
        assert!(!ok.token_ids.is_empty());
    }
}
