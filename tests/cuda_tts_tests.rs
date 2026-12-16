//! Tests for native CUDA and CPU TTS acoustic + vocoder kernels and bounded PCM streaming.

use palito::{
    Error,
    audio::cuda_tts::{
        AudioPcmStream, CpuTtsEngine, TtsActivation, TtsConfig, TtsConv1dWeights,
        TtsConvTranspose1dWeights, TtsRequest, TtsResidualBlockWeights, TtsUpsampleStageWeights,
        TtsWeights,
    },
    slots::CancelFlag,
};
use std::time::{Duration, Instant};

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

/// Deterministic positive vector in `[min_val, max_val]` for Snake activation alpha parameters.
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

fn make_conv1d(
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

fn make_conv_transpose1d(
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

fn make_res_block(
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
        conv1: make_conv1d(channels, channels, kernel_size, 1, pad1, dilation, seed + 10, 0.035),
        snake_alpha2,
        conv2: make_conv1d(channels, channels, kernel_size, 1, pad2, 1, seed + 20, 0.035),
    }
}

fn synthetic_tts_weights(chunk_samples: usize, stream_channel_capacity: usize) -> TtsWeights {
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
        chunk_samples,
        stream_channel_capacity,
    };

    let acoustic_in_conv = make_conv1d(d_acoustic, d_acoustic, 3, 1, 1, 1, 100, 0.05);
    let acoustic_blocks = vec![
        make_res_block(d_acoustic, 3, 1, TtsActivation::Silu, 200),
        make_res_block(d_acoustic, 3, 2, TtsActivation::Silu, 250),
    ];
    let acoustic_out_conv = make_conv1d(d_acoustic, mel_channels, 3, 1, 1, 1, 300, 0.05);

    // Vocoder: 16 -> 32 -> upsample 4x (32 -> 16) -> upsample 4x (16 -> 8) -> post Conv1D (8 -> 1).
    let vocoder_conv_pre = make_conv1d(mel_channels, 32, 3, 1, 1, 1, 400, 0.05);

    let stage0 = TtsUpsampleStageWeights {
        activation: TtsActivation::Silu,
        snake_alpha: Vec::new(),
        upsample: make_conv_transpose1d(32, 16, 8, 4, 2, 500, 0.04),
        res_blocks: vec![
            make_res_block(16, 3, 1, TtsActivation::Snake, 520),
            make_res_block(16, 3, 3, TtsActivation::Snake, 560),
        ],
    };

    let stage1 = TtsUpsampleStageWeights {
        activation: TtsActivation::Snake,
        snake_alpha: det_positive_vec(16, 600, 0.5, 2.0),
        upsample: make_conv_transpose1d(16, 8, 8, 4, 2, 610, 0.04),
        res_blocks: vec![
            make_res_block(8, 3, 1, TtsActivation::Snake, 630),
            make_res_block(8, 5, 2, TtsActivation::Snake, 670),
        ],
    };

    let vocoder_conv_post = make_conv1d(8, 1, 5, 1, 2, 1, 700, 0.06);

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

fn assert_valid_pcm(pcm: &[f32]) {
    assert!(!pcm.is_empty(), "PCM output should not be empty");
    for (i, &s) in pcm.iter().enumerate() {
        assert!(s.is_finite(), "PCM sample[{i}] is not finite: {s}");
        assert!(
            (-1.0..=1.0).contains(&s),
            "PCM sample[{i}] clips outside [-1.0, 1.0]: {s}"
        );
    }
}

#[test]
fn cpu_tts_synthesizes_finite_non_clipping_bounded_pcm_stream() {
    let chunk_samples = 128;
    let weights = synthetic_tts_weights(chunk_samples, 4);
    let engine = CpuTtsEngine::new(weights).expect("init CpuTtsEngine");

    let req = TtsRequest {
        text: "Hello palito voice!".to_string(),
        voice: Some("af_bella".to_string()),
        speed: 1.0,
    };
    let cancel = CancelFlag::new();

    let direct_pcm = engine
        .synthesize_pcm(&req, &cancel)
        .expect("CPU synthesize_pcm");
    assert_valid_pcm(&direct_pcm);

    let stream: AudioPcmStream = engine
        .synthesize_stream(req.clone(), &cancel)
        .expect("CPU synthesize_stream");
    assert_eq!(stream.sample_rate_hz(), 24_000);

    let mut streamed_pcm = Vec::new();
    let mut frame_count = 0usize;
    for item in stream {
        let frame = item.expect("valid AudioFrame");
        assert_eq!(frame.sample_rate_hz, 24_000);
        assert!(!frame.pcm.is_empty());
        assert!(
            frame.pcm.len() <= chunk_samples,
            "chunk {} exceeds bound {}",
            frame.pcm.len(),
            chunk_samples
        );
        assert_valid_pcm(&frame.pcm);
        streamed_pcm.extend_from_slice(&frame.pcm);
        frame_count += 1;
    }

    assert!(frame_count >= 2, "expected multiple streamed chunks");
    assert_eq!(streamed_pcm, direct_pcm);

    // Faster speed produces fewer samples; different voice produces different waveform.
    let fast_req = TtsRequest {
        speed: 2.0,
        ..req.clone()
    };
    let fast_pcm = engine
        .synthesize_pcm(&fast_req, &cancel)
        .expect("fast synthesize_pcm");
    assert!(fast_pcm.len() < direct_pcm.len());

    let other_voice_req = TtsRequest {
        voice: Some("bm_george".to_string()),
        ..req
    };
    let other_voice_pcm = engine
        .synthesize_pcm(&other_voice_req, &cancel)
        .expect("other voice synthesize_pcm");
    assert_eq!(other_voice_pcm.len(), direct_pcm.len());
    assert_ne!(other_voice_pcm, direct_pcm);
}

#[test]
fn cpu_tts_mid_stream_cancel_aborts_without_blocking_under_backpressure() {
    let weights = synthetic_tts_weights(64, 2);
    let engine = CpuTtsEngine::new(weights).expect("init CpuTtsEngine");
    let req = TtsRequest::new("Testing bounded PCM backpressure and instant barge-in cancel.");

    // 1. Pre-cancelled flag aborts immediately.
    let pre_cancel = CancelFlag::new();
    pre_cancel.cancel();
    let err = engine
        .synthesize_stream(req.clone(), &pre_cancel)
        .err()
        .expect("expected pre-cancelled error");
    assert!(matches!(err, Error::Cancelled), "got {err:?}");

    // 2. Mid-stream cancel while consumer pauses reading (bounded channel full).
    let cancel = CancelFlag::new();
    let mut stream = engine
        .synthesize_stream(req.clone(), &cancel)
        .expect("start stream");

    let first = stream
        .next_frame()
        .expect("expected first frame")
        .expect("first frame should succeed");
    assert_valid_pcm(&first.pcm);

    // Pause consumer so producer fills the 2-slot bounded channel.
    std::thread::sleep(Duration::from_millis(15));

    let t0 = Instant::now();
    cancel.cancel();
    let cancelled = stream
        .next_frame()
        .expect("expected Cancelled error after cancel");
    assert!(
        matches!(cancelled, Err(Error::Cancelled)),
        "expected Error::Cancelled, got {cancelled:?}"
    );
    assert!(
        t0.elapsed() < Duration::from_millis(200),
        "cancel took too long: {:?}",
        t0.elapsed()
    );
    assert!(stream.next_frame().is_none());

    // 3. Dropping stream early does not deadlock.
    let drop_cancel = CancelFlag::new();
    let stream_to_drop = engine
        .synthesize_stream(req, &drop_cancel)
        .expect("start drop stream");
    std::thread::sleep(Duration::from_millis(10));
    drop(stream_to_drop);
    assert!(drop_cancel.is_cancelled());
}

#[cfg(feature = "cuda")]
mod cuda_tests {
    use super::*;
    use palito::{audio::cuda_tts::CudaTtsEngine, manager::GpuRuntime};
    use std::sync::Arc;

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
    fn cuda_vs_cpu_tts_acoustic_and_vocoder_parity() {
        let chunk_samples = 160;
        let weights = synthetic_tts_weights(chunk_samples, 4);
        let cpu = CpuTtsEngine::new(weights.clone()).expect("init CpuTtsEngine");
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda = CudaTtsEngine::new(runtime, &weights).expect("init CudaTtsEngine");

        let req = TtsRequest {
            text: "Native CUDA TTS parity check!".to_string(),
            voice: Some("am_adam".to_string()),
            speed: 1.0,
        };
        let cancel = CancelFlag::new();

        let cpu_pcm = cpu.synthesize_pcm(&req, &cancel).expect("CPU synthesize_pcm");
        let cuda_pcm = cuda
            .synthesize_pcm(&req, &cancel)
            .expect("CUDA synthesize_pcm");

        assert_eq!(cuda_pcm.len(), cpu_pcm.len());
        assert_valid_pcm(&cpu_pcm);
        assert_valid_pcm(&cuda_pcm);

        let min_v = cuda_pcm.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = cuda_pcm.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            min_v > -0.999 && max_v < 0.999 && (max_v - min_v) > 0.01,
            "expected non-saturated dynamic waveform, got [{min_v:.4}, {max_v:.4}]"
        );

        let cos = cosine_similarity(&cuda_pcm, &cpu_pcm);
        assert!(
            cos >= 0.999,
            "CUDA vs CPU TTS acoustic+vocoder cosine similarity {cos:.6} < 0.999"
        );

        // Verify streaming output produces bounded, finite, non-clipping AudioFrame chunks
        // matching direct CUDA PCM synthesis.
        let stream = cuda
            .synthesize_stream(req, &cancel)
            .expect("CUDA synthesize_stream");
        let mut streamed_pcm = Vec::new();
        let mut chunks = 0usize;
        for item in stream {
            let frame = item.expect("CUDA AudioFrame");
            assert_eq!(frame.sample_rate_hz, 24_000);
            assert!(!frame.pcm.is_empty());
            assert!(frame.pcm.len() <= chunk_samples);
            assert_valid_pcm(&frame.pcm);
            streamed_pcm.extend_from_slice(&frame.pcm);
            chunks += 1;
        }
        assert!(chunks >= 2, "expected multiple streamed CUDA chunks");
        assert_eq!(streamed_pcm, cuda_pcm);
    }

    #[test]
    fn cuda_tts_mid_stream_cancel_aborts_without_blocking_and_recovers() {
        let weights = synthetic_tts_weights(64, 2);
        let runtime = Arc::new(GpuRuntime::new(0, None).expect("init GpuRuntime"));
        let cuda = CudaTtsEngine::new(runtime, &weights).expect("init CudaTtsEngine");
        let req = TtsRequest::new("Barge-in preemption test for native CUDA TTS streaming.");

        // 1. Pre-cancelled abort.
        let pre = CancelFlag::new();
        pre.cancel();
        let err = cuda
            .synthesize_stream(req.clone(), &pre)
            .err()
            .expect("expected pre-cancelled error");
        assert!(matches!(err, Error::Cancelled), "got {err:?}");

        // 2. Mid-stream abort under bounded channel backpressure.
        let cancel = CancelFlag::new();
        let mut stream = cuda
            .synthesize_stream(req.clone(), &cancel)
            .expect("start CUDA stream");

        let first = stream
            .next_frame()
            .expect("expected first CUDA frame")
            .expect("first CUDA frame should succeed");
        assert_valid_pcm(&first.pcm);

        std::thread::sleep(Duration::from_millis(15));

        let t0 = Instant::now();
        cancel.cancel();
        let cancelled = stream
            .next_frame()
            .expect("expected Cancelled error after cancel");
        assert!(
            matches!(cancelled, Err(Error::Cancelled)),
            "expected Error::Cancelled, got {cancelled:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_millis(200),
            "CUDA cancel took too long: {:?}",
            t0.elapsed()
        );
        assert!(stream.next_frame().is_none());

        // 3. Subsequent clean synthesis recovers without CUDA stream errors.
        let clean = CancelFlag::new();
        let recovered = cuda
            .synthesize_stream(req, &clean)
            .expect("recovery stream")
            .collect_pcm()
            .expect("recovery collect_pcm");
        assert_valid_pcm(&recovered);
    }
}
