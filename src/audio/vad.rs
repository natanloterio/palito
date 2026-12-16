//! Local CPU-only Voice Activity Detection (`ResidencyPolicy::CpuOnly`).
//!
//! Uses short-time RMS energy + zero-crossing rate (ZCR) with onset/hangover hysteresis,
//! plus an optional lightweight neural scorer hook for future Silero-style weights.

use std::sync::Arc;

use crate::manager::ResidencyPolicy;

/// Discrete speech-activity state transition emitted per audio frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadEvent {
    Silence,
    SpeechStart,
    SpeechContinue,
    SpeechEnd,
}

/// Optional neural VAD probability scorer returning a speech probability in `[0.0, 1.0]`.
pub type NeuralVadScorer = Arc<dyn Fn(&[f32]) -> f32 + Send + Sync>;

/// Configuration for [`VadDetector`].
#[derive(Clone, Debug, PartialEq)]
pub struct VadConfig {
    pub sample_rate_hz: u32,
    /// Minimum frame RMS energy to classify a frame as speech-active.
    pub energy_threshold: f32,
    /// Minimum zero-crossing rate (rejects DC offset / sub-audible rumble).
    pub zcr_min: f32,
    /// Maximum zero-crossing rate (rejects high-frequency static impulses).
    pub zcr_max: f32,
    /// Consecutive active frames required to transition from silence to [`VadEvent::SpeechStart`].
    pub min_speech_frames: usize,
    /// Consecutive silent frames required to transition from speech to [`VadEvent::SpeechEnd`].
    pub hangover_frames: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            energy_threshold: 0.015,
            zcr_min: 0.005,
            zcr_max: 0.55,
            min_speech_frames: 2,
            hangover_frames: 4,
        }
    }
}

/// Stateful, zero-allocation CPU-only Voice Activity Detector.
pub struct VadDetector {
    config: VadConfig,
    in_speech: bool,
    speech_run: usize,
    silence_run: usize,
    neural_hook: Option<(NeuralVadScorer, f32)>,
}

impl VadDetector {
    /// VAD always executes on CPU with zero VRAM reservation.
    pub const RESIDENCY: ResidencyPolicy = ResidencyPolicy::CpuOnly;

    pub fn residency_policy() -> ResidencyPolicy {
        Self::RESIDENCY
    }

    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            in_speech: false,
            speech_run: 0,
            silence_run: 0,
            neural_hook: None,
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(VadConfig::default())
    }

    /// Attaches an optional neural probability scorer (`scorer(frame) >= threshold` -> speech).
    pub fn with_neural_scorer(mut self, scorer: NeuralVadScorer, threshold: f32) -> Self {
        self.neural_hook = Some((scorer, threshold));
        self
    }

    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    pub fn is_speech(&self) -> bool {
        self.in_speech
    }

    pub fn reset(&mut self) {
        self.in_speech = false;
        self.speech_run = 0;
        self.silence_run = 0;
    }

    /// Classifies a single mono PCM frame and returns the resulting [`VadEvent`].
    pub fn process_frame(&mut self, frame: &[f32]) -> VadEvent {
        let active = self.is_frame_active(frame);
        let min_speech = self.config.min_speech_frames.max(1);
        let hangover = self.config.hangover_frames.max(1);

        if !self.in_speech {
            if active {
                self.speech_run += 1;
                if self.speech_run >= min_speech {
                    self.in_speech = true;
                    self.silence_run = 0;
                    VadEvent::SpeechStart
                } else {
                    VadEvent::Silence
                }
            } else {
                self.speech_run = 0;
                VadEvent::Silence
            }
        } else if active {
            self.silence_run = 0;
            VadEvent::SpeechContinue
        } else {
            self.silence_run += 1;
            if self.silence_run >= hangover {
                self.in_speech = false;
                self.speech_run = 0;
                self.silence_run = 0;
                VadEvent::SpeechEnd
            } else {
                VadEvent::SpeechContinue
            }
        }
    }

    fn is_frame_active(&self, frame: &[f32]) -> bool {
        if frame.is_empty() {
            return false;
        }
        if let Some((scorer, threshold)) = &self.neural_hook {
            let prob = scorer(frame);
            return prob.is_finite() && prob >= *threshold;
        }
        let (rms, zcr) = frame_energy_and_zcr(frame);
        rms >= self.config.energy_threshold
            && zcr >= self.config.zcr_min
            && zcr <= self.config.zcr_max
    }
}

/// Computes `(rms_energy, zero_crossing_rate)` for a mono PCM frame.
pub fn frame_energy_and_zcr(frame: &[f32]) -> (f32, f32) {
    if frame.is_empty() {
        return (0.0, 0.0);
    }
    let mut sum_sq = 0.0f64;
    let mut crossings = 0usize;
    let mut prev = if frame[0].is_finite() { frame[0] } else { 0.0 };
    sum_sq += f64::from(prev) * f64::from(prev);

    for &raw in &frame[1..] {
        let cur = if raw.is_finite() { raw } else { 0.0 };
        sum_sq += f64::from(cur) * f64::from(cur);
        if (cur >= 0.0 && prev < 0.0) || (cur < 0.0 && prev >= 0.0) {
            crossings += 1;
        }
        prev = cur;
    }

    let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
    let zcr = if frame.len() > 1 {
        crossings as f32 / (frame.len() - 1) as f32
    } else {
        0.0
    };
    (rms, zcr)
}
