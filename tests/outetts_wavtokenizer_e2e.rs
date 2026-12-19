//! End-to-end verification of pinned OuteTTS + WavTokenizer registry artifacts,
//! live `ModelManager::tts` 24 kHz synthesis (with CUDA when enabled), mid-stream
//! `CancelFlag` barge-in, and Whisper STT round-trip intelligibility.

use palito::audio::TtsRequest;
use palito::manager::{HardwareProbe, Manifest, ModelManager, RoleId, Target, verify_file_sha256};
use palito::slots::CancelFlag;
use std::path::Path;
use std::time::Instant;

const REGISTRY_JSON: &str = include_str!("../registry/models.json");

const OUTETTS_500M_PATH: &str = "/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf";
const OUTETTS_1B_PATH: &str = "/tmp/opencode/Llama-OuteTTS-1.0-1B-Q4_K_M.gguf";
const WAVTOKENIZER_PATH: &str = "/tmp/opencode/WavTokenizer-Large-75-F16.gguf";
const WHISPER_SMALL_PATH: &str = "/tmp/opencode/ggml-small-q5_1.bin";

#[test]
fn test_registry_sha256_matches_cached_artifacts_if_present() {
    let raw: serde_json::Value =
        serde_json::from_str(REGISTRY_JSON).expect("registry/models.json must be valid JSON");
    let models = raw["models"]
        .as_array()
        .expect("registry/models.json must have a models array");

    let expected = [
        ("outetts-0.3-500m", OUTETTS_500M_PATH),
        ("outetts-1.0-1b", OUTETTS_1B_PATH),
        ("wavtokenizer-large-75", WAVTOKENIZER_PATH),
    ];

    for (name, local_path) in expected {
        let entry = models
            .iter()
            .find(|m| m["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("registry/models.json is missing entry '{name}'"));

        let sha256 = entry["sha256"]
            .as_str()
            .unwrap_or_else(|| panic!("registry entry '{name}' missing sha256"));
        let size = entry["size"]
            .as_u64()
            .unwrap_or_else(|| panic!("registry entry '{name}' missing size"));

        let path = Path::new(local_path);
        if path.exists() {
            let actual_size = std::fs::metadata(path)
                .expect("stat cached artifact")
                .len();
            assert_eq!(
                actual_size, size,
                "cached artifact {local_path} size mismatch for registry entry '{name}'"
            );
            verify_file_sha256(path, sha256).unwrap_or_else(|err| {
                panic!("cached artifact {local_path} sha256 mismatch for '{name}': {err}")
            });
            println!("[registry-e2e] verified {name}: {local_path} ({size} bytes, sha256 OK)");
        } else {
            println!("[registry-e2e] skipped file check for {name}: {local_path} not present");
        }
    }
}

/// Linearly resamples 24 kHz mono PCM to 16 kHz (`t_24k = i * 1.5`) and peak-normalizes
/// to `0.85` to match Whisper's expected front-end amplitude.
fn resample_24k_to_16k_normalized(pcm_24k: &[f32]) -> Vec<f32> {
    if pcm_24k.is_empty() {
        return Vec::new();
    }
    let out_len = ((pcm_24k.len() as f64) * (16_000.0 / 24_000.0)).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    let last_idx = pcm_24k.len() - 1;
    for i in 0..out_len {
        let t = (i as f64) * 1.5;
        let idx0 = (t.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (t - idx0 as f64) as f32;
        out.push(pcm_24k[idx0] * (1.0 - frac) + pcm_24k[idx1] * frac);
    }

    let peak = out
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    if peak > 1e-6 {
        let scale = 0.85 / peak;
        for sample in &mut out {
            *sample = (*sample * scale).clamp(-1.0, 1.0);
        }
    }
    out
}

#[test]
fn test_model_manager_outetts_cuda_and_whisper_roundtrip() {
    if !Path::new(OUTETTS_500M_PATH).exists() || !Path::new(WAVTOKENIZER_PATH).exists() {
        println!(
            "[outetts-e2e] skipping live synthesis: missing {OUTETTS_500M_PATH} or {WAVTOKENIZER_PATH}"
        );
        return;
    }

    let has_whisper = Path::new(WHISPER_SMALL_PATH).exists();
    let (residency, cpu_fallback) = if cfg!(feature = "cuda") {
        ("pinned_gpu", false)
    } else {
        ("cpu_only", true)
    };

    let stt_model_toml = if has_whisper {
        format!(
            r#"
[models.stt]
kind = "stt"
source = "file:{WHISPER_SMALL_PATH}"
residency = "{residency}"
cpu_fallback = {cpu_fallback}
"#
        )
    } else {
        String::new()
    };

    let stt_role_toml = if has_whisper { "stt = \"stt\"\n" } else { "" };

    let toml_str = format!(
        r#"
manifest_version = 1

[models.tts]
kind = "tts"
source = "file:{OUTETTS_500M_PATH}"
vocoder = "file:{WAVTOKENIZER_PATH}"
residency = "{residency}"
cpu_fallback = {cpu_fallback}
{stt_model_toml}
[roles]
tts = "tts"
{stt_role_toml}"#
    );

    let manifest = Manifest::from_toml_str(&toml_str).expect("parse e2e manifest");
    let hw = HardwareProbe::detect(if cfg!(feature = "cuda") { Some("cuda") } else { Some("cpu") }, 0);
    let resolved = manifest
        .resolve_profile(&hw, None)
        .expect("resolve e2e manifest");
    let manager = ModelManager::from_manifest(resolved).expect("build ModelManager");

    let tts = manager
        .tts(Target::Role(RoleId::new("tts")))
        .expect("acquire TTS client");
    assert_eq!(tts.sample_rate_hz(), 24_000);

    // 1. Live synthesis of "Hello world, system is ready."
    let prompt = "Hello world, system is ready.";
    let t0 = Instant::now();
    let mut stream = tts
        .synthesize_stream(TtsRequest::new(prompt), CancelFlag::new())
        .expect("start TTS stream");
    assert_eq!(stream.sample_rate_hz(), 24_000);

    let mut pcm = Vec::new();
    let mut frame_count = 0usize;
    while let Some(frame_res) = stream.next_frame() {
        let frame = frame_res.expect("TTS audio frame");
        assert_eq!(frame.sample_rate_hz, 24_000);
        for &s in frame.pcm.iter() {
            assert!(s.is_finite(), "non-finite PCM sample: {s}");
            assert!(
                (-1.0..=1.0).contains(&s),
                "PCM sample out of [-1.0, 1.0]: {s}"
            );
        }
        pcm.extend_from_slice(&frame.pcm);
        frame_count += 1;
    }
    let synth_elapsed = t0.elapsed();
    let audio_secs = pcm.len() as f64 / 24_000.0;
    let rtf = synth_elapsed.as_secs_f64() / audio_secs.max(1e-9);
    let rms = (pcm.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
        / pcm.len().max(1) as f64)
        .sqrt();

    println!(
        "[outetts-e2e] prompt={prompt:?} frames={frame_count} samples={} audio={audio_secs:.3}s \
         synth={:.3}s RTF={rtf:.3} rms={rms:.5}",
        pcm.len(),
        synth_elapsed.as_secs_f64()
    );

    assert!(
        pcm.len() > 12_000,
        "expected > 12_000 PCM samples (0.5 s @ 24 kHz), got {}",
        pcm.len()
    );
    assert!(
        rms > 0.005,
        "expected audible speech RMS > 0.005, got {rms:.6}"
    );

    // 2. Mid-stream CancelFlag barge-in test.
    let cancel = CancelFlag::new();
    let mut cancel_stream = tts
        .synthesize_stream(
            TtsRequest::new(
                "This is a longer sentence meant to verify immediate mid-stream cancellation.",
            ),
            cancel.clone(),
        )
        .expect("start cancellable TTS stream");
    let first_frame = cancel_stream
        .next_frame()
        .expect("expected at least one frame before cancel")
        .expect("first frame should succeed before cancel");
    assert_eq!(first_frame.sample_rate_hz, 24_000);
    assert!(!first_frame.pcm.is_empty());

    let cancel_t0 = Instant::now();
    cancel.cancel();
    let mut saw_cancelled = false;
    while let Some(res) = cancel_stream.next_frame() {
        if let Err(palito::Error::Cancelled) = res {
            saw_cancelled = true;
            break;
        }
    }
    let cancel_elapsed = cancel_t0.elapsed();
    println!(
        "[outetts-e2e] barge-in cancel: saw_cancelled={saw_cancelled} elapsed={:.3}ms",
        cancel_elapsed.as_secs_f64() * 1000.0
    );
    assert!(
        saw_cancelled,
        "expected CancelFlag barge-in to terminate stream with Error::Cancelled"
    );

    // 3. Whisper STT round-trip intelligibility check (24 kHz -> 16 kHz).
    if has_whisper {
        let stt = manager
            .stt(Target::Role(RoleId::new("stt")))
            .expect("acquire STT client");
        let mut last_transcript = String::new();
        let mut matched = false;
        let mut current_pcm = pcm;
        for attempt in 1..=2 {
            let pcm_16k = resample_24k_to_16k_normalized(&current_pcm);
            let stt_t0 = Instant::now();
            let transcript = stt
                .transcribe(&pcm_16k, CancelFlag::new())
                .expect("Whisper STT round-trip transcription");
            let stt_elapsed = stt_t0.elapsed();
            let lower = transcript.text.to_lowercase();
            println!(
                "[outetts-e2e] Whisper round-trip attempt {attempt} ({:.3}s): {:?}",
                stt_elapsed.as_secs_f64(),
                transcript.text
            );
            last_transcript = transcript.text;
            if lower.contains("hello") || lower.contains("ready") || lower.contains("system") {
                matched = true;
                break;
            }
            if attempt < 2 {
                current_pcm = tts
                    .synthesize_pcm(TtsRequest::new(prompt), CancelFlag::new())
                    .expect("retry TTS synthesis for Whisper round-trip");
            }
        }
        assert!(
            matched,
            "expected Whisper transcript to contain 'hello', 'ready', or 'system', got {:?}",
            last_transcript
        );
    } else {
        println!("[outetts-e2e] skipped Whisper round-trip: {WHISPER_SMALL_PATH} not present");
    }
}
