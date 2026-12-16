use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use crate::audio::{CudaSttEngine, CudaTtsEngine, CudaWavTokenizer};
use crate::audio::{
    AudioFrame, AudioPcmStream, CpuSttEngine, CpuTtsEngine, CpuWavTokenizer, OuteTtsVocabulary,
    SttTranscript, SttWeights, TtsRequest, TtsWeights, WAVTOKENIZER_SAMPLE_RATE_HZ,
    WavTokenizerWeights, normalize_outetts_text, split_tts_sentences,
};
use crate::backend::Backend;
use crate::chat::{ChatTemplate, Message};
use crate::cpu::{CpuBackend, CpuOptions};
use crate::engine::{Completion, Device, Engine, EngineOptions, FinishReason, GenerationOptions};
#[cfg(feature = "cuda")]
use crate::engine::{ReplyOutput, RunStats, SlotEngine, SlotReply};
use crate::grammar::{JsonDecoder, JsonSchema, LogitConstraint};
use crate::manager::{
    EvictableModel, ManagerError, ManagerResult, ModelCapabilities, ModelId, ModelKind,
    ModelManager, ModelSpec, Priority, ResidencyPolicy, RoleBinding, SourceUri, Target,
};
use crate::sampling::{Sampler, Sampling};
#[cfg(feature = "cuda")]
use crate::slots::{Advance, SlotRun};
use crate::slots::{CancelFlag, INTERACTIVE_PREFILL_CHUNK};
use crate::stop::{self, StopFilter};
use crate::stream::TextStream;
use crate::tokenizer::Tokenizer;
use crate::vision::{ImageData, PromptChunk, VisionArch, VisionProjector};
use crate::{Config, Executor, GenerationMode};

/// Default bounded capacity for per-request LLM token streams (backpressure guard).
pub const DEFAULT_STREAM_CHANNEL_CAPACITY: usize = 64;

/// Default bounded capacity for per-request TTS PCM streams (backpressure guard).
pub const DEFAULT_AUDIO_STREAM_CHANNEL_CAPACITY: usize = 32;

/// Zero-copy image payload passed through [`LlmClient`] and [`LlmRequest`].
///
/// Uses `Arc<[u8]>` so PipeWire / screenshot frames and encoded image bytes can be
/// forwarded across scheduler queues and engine worker threads without copying pixel data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageInput {
    /// Raw row-major 8-bit RGB pixel buffer (`width * height * 3` bytes).
    RawRgb {
        width: u32,
        height: u32,
        data: Arc<[u8]>,
    },
    /// Encoded image bytes (PNG, JPEG, WebP, BMP, GIF).
    Encoded(Arc<[u8]>),
}

impl ImageInput {
    /// Validates image dimensions and payload bounds without decoding or copying.
    pub fn validate(&self) -> crate::Result<()> {
        match self {
            Self::RawRgb {
                width,
                height,
                data,
            } => {
                if *width == 0 || *height == 0 {
                    return Err(crate::Error::Invalid(
                        "ImageInput::RawRgb dimensions must be non-zero".into(),
                    ));
                }
                let expected = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|p| p.checked_mul(3))
                    .ok_or_else(|| {
                        crate::Error::Invalid(
                            "ImageInput::RawRgb dimensions overflow byte size".into(),
                        )
                    })?;
                if data.len() != expected {
                    return Err(crate::Error::Invalid(format!(
                        "ImageInput::RawRgb expected {expected} bytes for {width}x{height}x3, got {}",
                        data.len()
                    )));
                }
                Ok(())
            }
            Self::Encoded(data) => {
                if data.is_empty() {
                    return Err(crate::Error::Invalid(
                        "ImageInput::Encoded payload must not be empty".into(),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Input payload for an LLM/VLM generation request routed through [`LlmClient`].
#[derive(Clone, Debug)]
pub struct LlmRequest {
    /// Plain prompt text (used when `messages` is empty).
    pub prompt: String,
    /// Structured chat messages (when non-empty, rendered through the model's chat template).
    pub messages: Vec<Message>,
    /// Optional priority override; `None` inherits the `RoleBinding`'s `default_priority`
    /// (or `Priority::Standard`).
    pub priority: Option<Priority>,
    /// Optional sampling override; `None` inherits the `RoleBinding`'s `default_sampling`.
    pub sampling: Option<Sampling>,
    /// Optional maximum generated tokens; `None` inherits the `RoleBinding`'s `default_max_tokens`.
    pub max_tokens: Option<u32>,
    /// Optional JSON schema constraint; `None` inherits the `RoleBinding`'s `default_json_schema`.
    pub json_schema: Option<JsonSchema>,
    /// Stop sequences; when empty, inherits the `RoleBinding`'s `default_stop`.
    pub stop: Vec<String>,
    /// Whether to request reasoning (`<think>`) for templates that support it.
    pub enable_thinking: bool,
    /// Optional pre-encoded multimodal chunks (requires `capabilities.vision == true`).
    pub multimodal: Option<Vec<PromptChunk>>,
    /// Zero-copy image inputs (raw RGB frames or encoded image bytes; requires `capabilities.vision == true`).
    pub images: Vec<ImageInput>,
}

impl Default for LlmRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            messages: Vec::new(),
            priority: None,
            sampling: None,
            max_tokens: None,
            json_schema: None,
            stop: Vec::new(),
            enable_thinking: false,
            multimodal: None,
            images: Vec::new(),
        }
    }
}

impl LlmRequest {
    pub fn from_prompt(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }

    pub fn from_messages(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }

    pub fn with_priority(mut self, priority: Priority) -> Self {
        self.priority = Some(priority);
        self
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = Some(sampling);
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_json_schema(mut self, schema: JsonSchema) -> Self {
        self.json_schema = Some(schema);
        self
    }

    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    pub fn with_thinking(mut self, enable_thinking: bool) -> Self {
        self.enable_thinking = enable_thinking;
        self
    }

    pub fn with_multimodal(mut self, chunks: Vec<PromptChunk>) -> Self {
        self.multimodal = Some(chunks);
        self
    }

    pub fn with_image(mut self, image: ImageInput) -> Self {
        self.images.push(image);
        self
    }

    pub fn with_images(mut self, images: Vec<ImageInput>) -> Self {
        self.images = images;
        self
    }

    /// Returns whether this request requires vision capabilities.
    pub fn requires_vision(&self) -> bool {
        self.multimodal.is_some()
            || !self.images.is_empty()
            || self.messages.iter().any(|m| !m.images.is_empty())
    }

    /// Returns the interactive prefill chunk cap when running on an interactive lane.
    pub fn effective_prefill_chunk(&self) -> Option<usize> {
        let priority = self.priority.unwrap_or(Priority::Standard);
        priority
            .is_interactive()
            .then_some(INTERACTIVE_PREFILL_CHUNK)
    }

    /// Applies defaults from `binding` to any unset fields on this request.
    pub fn apply_role_binding(&mut self, binding: &RoleBinding) {
        if self.priority.is_none() {
            self.priority = Some(binding.default_priority);
        }
        if self.sampling.is_none() {
            self.sampling = Some(binding.default_sampling.clone());
        }
        if self.max_tokens.is_none() {
            self.max_tokens = binding.default_max_tokens;
        }
        if self.json_schema.is_none() {
            self.json_schema = binding.default_json_schema.clone();
        }
        if self.stop.is_empty() && !binding.default_stop.is_empty() {
            self.stop = binding.default_stop.clone();
        }
        if let Some(system_prompt) = &binding.system_prompt
            && !self.messages.is_empty()
            && !self.messages.iter().any(|m| m.role == "system")
        {
            self.messages.insert(0, Message::system(system_prompt.clone()));
        }
    }
}

/// A single streamed chunk emitted by [`LlmClient::generate_stream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LlmChunk {
    pub text: String,
    pub token_id: Option<i32>,
}

/// Terminal metadata emitted when an LLM stream completes.
#[derive(Clone, Debug)]
pub struct LlmFinish {
    pub finish_reason: FinishReason,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ns: u64,
    pub tokens_per_second: f64,
}

/// Events sent over the bounded per-request stream channel.
#[derive(Debug)]
pub enum LlmStreamEvent {
    Chunk(LlmChunk),
    Finished(LlmFinish),
    Error(ManagerError),
}

/// Bounded, cancellation-aware sender passed to [`ManagedEngine::generate_llm_stream`].
#[derive(Clone)]
pub struct LlmStreamSender {
    tx: SyncSender<LlmChunk>,
    terminal: Arc<Mutex<Option<LlmStreamEvent>>>,
    cancel: CancelFlag,
}

impl LlmStreamSender {
    pub(crate) fn new(
        tx: SyncSender<LlmChunk>,
        terminal: Arc<Mutex<Option<LlmStreamEvent>>>,
        cancel: CancelFlag,
    ) -> Self {
        Self {
            tx,
            terminal,
            cancel,
        }
    }

    /// Sends a token/text chunk while respecting backpressure and `CancelFlag`.
    ///
    /// Returns `Err(crate::Error::Cancelled)` if the request was cancelled or the
    /// consumer dropped [`LlmStream`].
    pub fn send_chunk(&self, chunk: LlmChunk) -> crate::Result<()> {
        let mut pending = chunk;
        loop {
            if self.cancel.is_cancelled() {
                return Err(crate::Error::Cancelled);
            }
            match self.tx.try_send(pending) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => {
                    pending = returned;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(crate::Error::Cancelled);
                }
            }
        }
    }

    /// Convenience helper to emit a text chunk without a token ID.
    pub fn send_text(&self, text: impl Into<String>) -> crate::Result<()> {
        self.send_chunk(LlmChunk {
            text: text.into(),
            token_id: None,
        })
    }

    /// Records the terminal stream event without ever blocking on a full chunk buffer.
    pub(crate) fn send_terminal(&self, event: LlmStreamEvent) {
        if let Ok(mut guard) = self.terminal.lock() {
            *guard = Some(event);
        }
    }
}

/// Consumer handle for a streaming LLM generation request.
///
/// Dropping `LlmStream` early signals cancellation via its [`CancelFlag`].
pub struct LlmStream {
    rx: Receiver<LlmChunk>,
    terminal: Arc<Mutex<Option<LlmStreamEvent>>>,
    cancel: CancelFlag,
    done: bool,
    finish: Option<LlmFinish>,
}

impl LlmStream {
    pub(crate) fn new(
        rx: Receiver<LlmChunk>,
        terminal: Arc<Mutex<Option<LlmStreamEvent>>>,
        cancel: CancelFlag,
    ) -> Self {
        Self {
            rx,
            terminal,
            cancel,
            done: false,
            finish: None,
        }
    }

    /// Signals cancellation for this stream's request.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Returns the terminal metadata once the stream has completed.
    pub fn finish(&self) -> Option<&LlmFinish> {
        self.finish.as_ref()
    }

    /// Receives the next raw [`LlmStreamEvent`] from the stream.
    pub fn next_event(&mut self) -> Option<LlmStreamEvent> {
        if self.done {
            return None;
        }
        match self.rx.recv() {
            Ok(chunk) => Some(LlmStreamEvent::Chunk(chunk)),
            Err(_) => {
                self.done = true;
                self.terminal
                    .lock()
                    .ok()
                    .and_then(|mut guard| guard.take())
            }
        }
    }

    /// Consumes the stream, concatenating all text chunks and returning terminal metadata.
    pub fn collect_text(mut self) -> ManagerResult<(String, Option<LlmFinish>)> {
        let mut out = String::new();
        while let Some(ev) = self.next_event() {
            match ev {
                LlmStreamEvent::Chunk(chunk) => out.push_str(&chunk.text),
                LlmStreamEvent::Finished(finish) => {
                    self.finish = Some(finish);
                    return Ok((out, self.finish.take()));
                }
                LlmStreamEvent::Error(err) => return Err(err),
            }
        }
        if self.cancel.is_cancelled() {
            return Err(ManagerError::Cancelled);
        }
        Ok((out, self.finish.take()))
    }
}

impl Iterator for LlmStream {
    type Item = ManagerResult<LlmChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_event()? {
            LlmStreamEvent::Chunk(chunk) => Some(Ok(chunk)),
            LlmStreamEvent::Finished(finish) => {
                self.finish = Some(finish);
                None
            }
            LlmStreamEvent::Error(err) => Some(Err(err)),
        }
    }
}

impl Drop for LlmStream {
    fn drop(&mut self) {
        if !self.done {
            self.cancel.cancel();
        }
    }
}

impl std::fmt::Debug for LlmStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmStream")
            .field("done", &self.done)
            .field("cancelled", &self.cancel.is_cancelled())
            .finish()
    }
}

/// Bounded, cancellation-aware sender for streaming [`AudioFrame`] chunks from a TTS engine.
#[derive(Clone)]
pub struct AudioStreamSender {
    tx: SyncSender<crate::Result<AudioFrame>>,
    cancel: CancelFlag,
}

impl AudioStreamSender {
    pub(crate) fn new(tx: SyncSender<crate::Result<AudioFrame>>, cancel: CancelFlag) -> Self {
        Self { tx, cancel }
    }

    /// Sends a bounded [`AudioFrame`] chunk while respecting backpressure and `CancelFlag`.
    ///
    /// Returns `Err(crate::Error::Cancelled)` if the request was cancelled or the
    /// consumer dropped [`AudioPcmStream`].
    pub fn send_frame(&self, frame: AudioFrame) -> crate::Result<()> {
        let mut pending = Ok(frame);
        loop {
            if self.cancel.is_cancelled() {
                return Err(crate::Error::Cancelled);
            }
            match self.tx.try_send(pending) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(returned)) => {
                    pending = returned;
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(TrySendError::Disconnected(_)) => {
                    return Err(crate::Error::Cancelled);
                }
            }
        }
    }

    /// Sends a terminal error without blocking the scheduler worker if the buffer is full.
    pub(crate) fn send_error(&self, err: crate::Error) {
        if matches!(err, crate::Error::Cancelled) {
            self.cancel.cancel();
        }
        let _ = self.tx.try_send(Err(err));
    }
}

/// Minimal modality-agnostic handle to a loaded physical model managed by [`ModelManager`].
pub trait ManagedEngine: EvictableModel + Send + Sync {
    fn model_id(&self) -> &ModelId;
    fn kind(&self) -> ModelKind;
    fn capabilities(&self) -> &ModelCapabilities;

    /// Executes a streaming LLM/VLM generation request.
    ///
    /// Non-LLM/VLM engines inherit this default error; [`ModelManager::llm`] also
    /// rejects incompatible targets up front with [`ManagerError::CapabilityMismatch`].
    fn generate_llm_stream(
        &self,
        _request: LlmRequest,
        _cancel: CancelFlag,
        _tx: &LlmStreamSender,
    ) -> crate::Result<LlmFinish> {
        Err(crate::Error::Invalid(format!(
            "model '{}' ({:?}) does not support LLM generation",
            self.model_id(),
            self.kind()
        )))
    }

    /// Executes a Speech-to-Text transcription pass over mono `f32` PCM samples.
    ///
    /// When `use_cpu` is `true` (e.g., `ResidencyPolicy::CpuOnly` or `VramArbiter`
    /// returning `ModelLease::CpuFallback` under VRAM pressure), GPU-backed engines
    /// must transparently fall back to CPU execution.
    fn transcribe_stt(
        &self,
        _pcm: &[f32],
        _use_cpu: bool,
        _cancel: CancelFlag,
    ) -> crate::Result<SttTranscript> {
        Err(crate::Error::Invalid(format!(
            "model '{}' ({:?}) does not support STT transcription",
            self.model_id(),
            self.kind()
        )))
    }

    /// Executes a Text-to-Speech synthesis request, streaming bounded [`AudioFrame`]
    /// chunks (`[-1.0, 1.0]`) into `tx` while respecting backpressure and `cancel`.
    ///
    /// When `use_cpu` is `true`, GPU-backed engines must transparently fall back to
    /// CPU execution.
    fn synthesize_tts_stream(
        &self,
        _request: TtsRequest,
        _use_cpu: bool,
        _cancel: CancelFlag,
        _tx: &AudioStreamSender,
    ) -> crate::Result<()> {
        Err(crate::Error::Invalid(format!(
            "model '{}' ({:?}) does not support TTS synthesis",
            self.model_id(),
            self.kind()
        )))
    }

    /// Output sample rate in Hz for TTS engines (default: 24 kHz).
    fn tts_sample_rate_hz(&self) -> u32 {
        24_000
    }

    /// Returns the shared [`crate::manager::GpuRuntime`] used by this engine, if CUDA-backed.
    #[cfg(feature = "cuda")]
    fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        None
    }
}

/// Typed client for LLM/VLM inference routed through [`ModelManager`].
#[derive(Clone)]
pub struct LlmClient {
    manager: Arc<ModelManager>,
    target: Target,
    model_id: ModelId,
    role_binding: Option<RoleBinding>,
    capabilities: ModelCapabilities,
    engine: Arc<dyn ManagedEngine>,
}

impl LlmClient {
    pub(crate) fn new(
        manager: Arc<ModelManager>,
        target: Target,
        model_id: ModelId,
        role_binding: Option<RoleBinding>,
        capabilities: ModelCapabilities,
        engine: Arc<dyn ManagedEngine>,
    ) -> Self {
        Self {
            manager,
            target,
            model_id,
            role_binding,
            capabilities,
            engine,
        }
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    pub fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    pub fn role_binding(&self) -> Option<&RoleBinding> {
        self.role_binding.as_ref()
    }

    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    pub fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.engine.gpu_runtime()
    }

    pub fn effective_priority(&self, request: &LlmRequest) -> Priority {
        request.priority.unwrap_or_else(|| {
            self.role_binding
                .as_ref()
                .map_or(Priority::Standard, |b| b.default_priority)
        })
    }

    /// Submits a streaming generation request to [`ModelManager`]'s 4-lane priority scheduler.
    pub fn generate_stream(
        &self,
        mut request: LlmRequest,
        cancel: CancelFlag,
    ) -> ManagerResult<LlmStream> {
        if request.requires_vision() && !self.capabilities.vision {
            return Err(ManagerError::CapabilityMismatch {
                target: self.target.clone(),
                model_id: self.model_id.clone(),
                required: "vision",
                available: self.capabilities.clone(),
            });
        }

        for image in &request.images {
            image.validate()?;
        }

        if let Some(binding) = &self.role_binding {
            request.apply_role_binding(binding);
        }

        let priority = request.priority.unwrap_or(Priority::Standard);
        self.manager.submit_llm(
            self.model_id.clone(),
            Arc::clone(&self.engine),
            request,
            priority,
            cancel,
        )
    }
}

impl std::fmt::Debug for LlmClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmClient")
            .field("target", &self.target)
            .field("model_id", &self.model_id)
            .field("role_binding", &self.role_binding)
            .field("capabilities", &self.capabilities)
            .finish()
    }
}

/// Typed client for Speech-to-Text inference routed through [`ModelManager`]
/// on the `Priority::RealtimeAudio` lane.
#[derive(Clone)]
pub struct SttClient {
    manager: Arc<ModelManager>,
    target: Target,
    model_id: ModelId,
    role_binding: Option<RoleBinding>,
    capabilities: ModelCapabilities,
    engine: Arc<dyn ManagedEngine>,
}

impl SttClient {
    pub(crate) fn new(
        manager: Arc<ModelManager>,
        target: Target,
        model_id: ModelId,
        role_binding: Option<RoleBinding>,
        capabilities: ModelCapabilities,
        engine: Arc<dyn ManagedEngine>,
    ) -> Self {
        Self {
            manager,
            target,
            model_id,
            role_binding,
            capabilities,
            engine,
        }
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    pub fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    pub fn role_binding(&self) -> Option<&RoleBinding> {
        self.role_binding.as_ref()
    }

    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    pub fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.engine.gpu_runtime()
    }

    pub fn effective_priority(&self) -> Priority {
        self.role_binding
            .as_ref()
            .map_or(Priority::RealtimeAudio, |b| b.default_priority)
    }

    /// Transcribes mono `f32` PCM samples using this client's effective priority
    /// (`Priority::RealtimeAudio` by default).
    pub fn transcribe(&self, pcm: &[f32], cancel: CancelFlag) -> ManagerResult<SttTranscript> {
        self.transcribe_with_priority(pcm, self.effective_priority(), cancel)
    }

    /// Zero-copy convenience wrapper accepting an [`AudioFrame`].
    pub fn transcribe_frame(
        &self,
        frame: AudioFrame,
        cancel: CancelFlag,
    ) -> ManagerResult<SttTranscript> {
        self.manager.submit_stt(
            self.model_id.clone(),
            Arc::clone(&self.engine),
            frame.pcm,
            self.effective_priority(),
            cancel,
        )
    }

    /// Transcribes mono `f32` PCM samples with an explicit scheduling [`Priority`].
    pub fn transcribe_with_priority(
        &self,
        pcm: &[f32],
        priority: Priority,
        cancel: CancelFlag,
    ) -> ManagerResult<SttTranscript> {
        let pcm_arc: Arc<[f32]> = Arc::from(pcm);
        self.manager.submit_stt(
            self.model_id.clone(),
            Arc::clone(&self.engine),
            pcm_arc,
            priority,
            cancel,
        )
    }
}

impl std::fmt::Debug for SttClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SttClient")
            .field("target", &self.target)
            .field("model_id", &self.model_id)
            .field("role_binding", &self.role_binding)
            .field("capabilities", &self.capabilities)
            .finish()
    }
}

/// Typed client for Text-to-Speech inference routed through [`ModelManager`]
/// on the `Priority::RealtimeAudio` lane with bounded [`AudioPcmStream`] backpressure.
#[derive(Clone)]
pub struct TtsClient {
    manager: Arc<ModelManager>,
    target: Target,
    model_id: ModelId,
    role_binding: Option<RoleBinding>,
    capabilities: ModelCapabilities,
    engine: Arc<dyn ManagedEngine>,
}

impl TtsClient {
    pub(crate) fn new(
        manager: Arc<ModelManager>,
        target: Target,
        model_id: ModelId,
        role_binding: Option<RoleBinding>,
        capabilities: ModelCapabilities,
        engine: Arc<dyn ManagedEngine>,
    ) -> Self {
        Self {
            manager,
            target,
            model_id,
            role_binding,
            capabilities,
            engine,
        }
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    pub fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    pub fn role_binding(&self) -> Option<&RoleBinding> {
        self.role_binding.as_ref()
    }

    pub fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    pub fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.engine.gpu_runtime()
    }

    pub fn sample_rate_hz(&self) -> u32 {
        self.engine.tts_sample_rate_hz()
    }

    pub fn effective_priority(&self) -> Priority {
        self.role_binding
            .as_ref()
            .map_or(Priority::RealtimeAudio, |b| b.default_priority)
    }

    /// Starts bounded streaming synthesis returning an [`AudioPcmStream`] of finite
    /// `[-1.0, 1.0]` [`AudioFrame`] chunks on `Priority::RealtimeAudio`.
    pub fn synthesize_stream(
        &self,
        request: TtsRequest,
        cancel: CancelFlag,
    ) -> ManagerResult<AudioPcmStream> {
        self.synthesize_stream_with_priority(request, self.effective_priority(), cancel)
    }

    /// Starts bounded streaming synthesis with an explicit scheduling [`Priority`].
    pub fn synthesize_stream_with_priority(
        &self,
        request: TtsRequest,
        priority: Priority,
        cancel: CancelFlag,
    ) -> ManagerResult<AudioPcmStream> {
        self.manager.submit_tts(
            self.model_id.clone(),
            Arc::clone(&self.engine),
            request,
            priority,
            cancel,
        )
    }

    /// Convenience helper that collects all streamed PCM samples into a single `Vec<f32>`.
    pub fn synthesize_pcm(
        &self,
        request: TtsRequest,
        cancel: CancelFlag,
    ) -> ManagerResult<Vec<f32>> {
        let stream = self.synthesize_stream(request, cancel)?;
        stream.collect_pcm().map_err(|err| match err {
            crate::Error::Cancelled => ManagerError::Cancelled,
            other => ManagerError::Core(other),
        })
    }
}

impl std::fmt::Debug for TtsClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TtsClient")
            .field("target", &self.target)
            .field("model_id", &self.model_id)
            .field("role_binding", &self.role_binding)
            .field("capabilities", &self.capabilities)
            .finish()
    }
}

/// Managed Speech-to-Text engine adapter wrapping [`CpuSttEngine`] and optional
/// [`CudaSttEngine`] with `VramArbiter` GPU eviction/reload and automatic CPU fallback.
pub struct SttEngine {
    model_id: ModelId,
    capabilities: ModelCapabilities,
    #[cfg(feature = "cuda")]
    weights: SttWeights,
    cpu: CpuSttEngine,
    #[cfg(feature = "cuda")]
    gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    #[cfg(feature = "cuda")]
    cuda: Mutex<Option<CudaSttEngine>>,
    gpu_resident: AtomicBool,
    cpu_fallback_count: AtomicUsize,
    gpu_exec_count: AtomicUsize,
}

impl SttEngine {
    /// Constructs a CPU-only managed STT engine.
    pub fn new_cpu(model_id: ModelId, weights: SttWeights) -> crate::Result<Self> {
        let cpu = CpuSttEngine::new(weights.clone())?;
        Ok(Self {
            model_id,
            capabilities: ModelKind::Stt.default_capabilities(),
            #[cfg(feature = "cuda")]
            weights,
            cpu,
            #[cfg(feature = "cuda")]
            gpu_runtime: None,
            #[cfg(feature = "cuda")]
            cuda: Mutex::new(None),
            gpu_resident: AtomicBool::new(false),
            cpu_fallback_count: AtomicUsize::new(0),
            gpu_exec_count: AtomicUsize::new(0),
        })
    }

    /// Constructs a CUDA-capable managed STT engine with a CPU fallback always ready.
    ///
    /// When `eager_load` is `true` (e.g., `ResidencyPolicy::PinnedGpu`), GPU weights are
    /// uploaded immediately. When `false` (`ResidencyPolicy::EvictableGpu`), GPU upload is
    /// deferred until `VramArbiter::acquire()` invokes `reload_gpu()`.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(
        model_id: ModelId,
        runtime: Arc<crate::manager::GpuRuntime>,
        weights: SttWeights,
        eager_load: bool,
    ) -> crate::Result<Self> {
        let cpu = CpuSttEngine::new(weights.clone())?;
        let cuda_engine = if eager_load {
            Some(CudaSttEngine::new(Arc::clone(&runtime), &weights)?)
        } else {
            None
        };
        let is_resident = cuda_engine.is_some();
        Ok(Self {
            model_id,
            capabilities: ModelKind::Stt.default_capabilities(),
            weights,
            cpu,
            gpu_runtime: Some(runtime),
            cuda: Mutex::new(cuda_engine),
            gpu_resident: AtomicBool::new(is_resident),
            cpu_fallback_count: AtomicUsize::new(0),
            gpu_exec_count: AtomicUsize::new(0),
        })
    }

    /// Constructs a managed STT engine according to `spec`'s residency policy and backend,
    /// reusing the supplied shared [`crate::manager::GpuRuntime`] when provided.
    #[cfg(feature = "cuda")]
    pub fn from_weights_with_runtime(
        model_id: ModelId,
        spec: &ModelSpec,
        weights: SttWeights,
        runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        let force_cpu = spec.residency == ResidencyPolicy::CpuOnly
            || spec
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        if !force_cpu && let Some(runtime) = runtime {
            let eager = spec.residency == ResidencyPolicy::PinnedGpu;
            return Self::new_cuda(model_id, runtime, weights, eager);
        }
        Self::new_cpu(model_id, weights)
    }

    /// Constructs a managed STT engine according to `spec`'s residency policy and backend.
    pub fn from_weights(
        model_id: ModelId,
        spec: &ModelSpec,
        weights: SttWeights,
        gpu_device: usize,
    ) -> crate::Result<Self> {
        let force_cpu = spec.residency == ResidencyPolicy::CpuOnly
            || spec
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        #[cfg(feature = "cuda")]
        if !force_cpu {
            let runtime = match crate::manager::GpuRuntime::new(gpu_device, None) {
                Ok(rt) => Some(Arc::new(rt)),
                Err(_) if spec.cpu_fallback => None,
                Err(err) => return Err(err),
            };
            return Self::from_weights_with_runtime(model_id, spec, weights, runtime);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (force_cpu, gpu_device);

        Self::new_cpu(model_id, weights)
    }

    #[cfg(feature = "cuda")]
    pub fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    pub fn is_gpu_resident(&self) -> bool {
        self.gpu_resident.load(Ordering::SeqCst)
    }

    pub fn cpu_fallback_count(&self) -> usize {
        self.cpu_fallback_count.load(Ordering::SeqCst)
    }

    pub fn gpu_exec_count(&self) -> usize {
        self.gpu_exec_count.load(Ordering::SeqCst)
    }
}

impl EvictableModel for SttEngine {
    fn evict_gpu(&self) -> crate::Result<()> {
        #[cfg(feature = "cuda")]
        {
            let mut guard = self.cuda.lock().expect("SttEngine cuda mutex poisoned");
            *guard = None;
        }
        self.gpu_resident.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn reload_gpu(&self) -> crate::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(runtime) = &self.gpu_runtime {
            let mut guard = self.cuda.lock().expect("SttEngine cuda mutex poisoned");
            if guard.is_none() {
                let engine = CudaSttEngine::new(Arc::clone(runtime), &self.weights)?;
                *guard = Some(engine);
            }
            self.gpu_resident.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

impl ManagedEngine for SttEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        ModelKind::Stt
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    fn transcribe_stt(
        &self,
        pcm: &[f32],
        use_cpu: bool,
        cancel: CancelFlag,
    ) -> crate::Result<SttTranscript> {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        #[cfg(feature = "cuda")]
        if !use_cpu {
            let guard = self.cuda.lock().expect("SttEngine cuda mutex poisoned");
            if let Some(cuda) = guard.as_ref() {
                self.gpu_exec_count.fetch_add(1, Ordering::SeqCst);
                return cuda.transcribe(pcm, &cancel);
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = use_cpu;

        self.cpu_fallback_count.fetch_add(1, Ordering::SeqCst);
        self.cpu.transcribe(pcm, &cancel)
    }
}

/// Managed Text-to-Speech engine adapter wrapping [`CpuTtsEngine`] and optional
/// [`CudaTtsEngine`] with `VramArbiter` GPU eviction/reload and automatic CPU fallback.
pub struct TtsEngine {
    model_id: ModelId,
    capabilities: ModelCapabilities,
    weights: TtsWeights,
    cpu: CpuTtsEngine,
    #[cfg(feature = "cuda")]
    gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    #[cfg(feature = "cuda")]
    cuda: Mutex<Option<CudaTtsEngine>>,
    gpu_resident: AtomicBool,
    cpu_fallback_count: AtomicUsize,
    gpu_exec_count: AtomicUsize,
}

impl TtsEngine {
    /// Constructs a CPU-only managed TTS engine.
    pub fn new_cpu(model_id: ModelId, weights: TtsWeights) -> crate::Result<Self> {
        let cpu = CpuTtsEngine::new(weights.clone())?;
        Ok(Self {
            model_id,
            capabilities: ModelKind::Tts.default_capabilities(),
            weights,
            cpu,
            #[cfg(feature = "cuda")]
            gpu_runtime: None,
            #[cfg(feature = "cuda")]
            cuda: Mutex::new(None),
            gpu_resident: AtomicBool::new(false),
            cpu_fallback_count: AtomicUsize::new(0),
            gpu_exec_count: AtomicUsize::new(0),
        })
    }

    /// Constructs a CUDA-capable managed TTS engine with a CPU fallback always ready.
    ///
    /// When `eager_load` is `true` (`ResidencyPolicy::PinnedGpu`), GPU weights are uploaded
    /// immediately. When `false` (`ResidencyPolicy::EvictableGpu`), GPU upload is deferred
    /// until `VramArbiter::acquire()` invokes `reload_gpu()`.
    #[cfg(feature = "cuda")]
    pub fn new_cuda(
        model_id: ModelId,
        runtime: Arc<crate::manager::GpuRuntime>,
        weights: TtsWeights,
        eager_load: bool,
    ) -> crate::Result<Self> {
        let cpu = CpuTtsEngine::new(weights.clone())?;
        let cuda_engine = if eager_load {
            Some(CudaTtsEngine::new(Arc::clone(&runtime), &weights)?)
        } else {
            None
        };
        let is_resident = cuda_engine.is_some();
        Ok(Self {
            model_id,
            capabilities: ModelKind::Tts.default_capabilities(),
            weights,
            cpu,
            gpu_runtime: Some(runtime),
            cuda: Mutex::new(cuda_engine),
            gpu_resident: AtomicBool::new(is_resident),
            cpu_fallback_count: AtomicUsize::new(0),
            gpu_exec_count: AtomicUsize::new(0),
        })
    }

    /// Constructs a managed TTS engine according to `spec`'s residency policy and backend,
    /// reusing the supplied shared [`crate::manager::GpuRuntime`] when provided.
    #[cfg(feature = "cuda")]
    pub fn from_weights_with_runtime(
        model_id: ModelId,
        spec: &ModelSpec,
        weights: TtsWeights,
        runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        let force_cpu = spec.residency == ResidencyPolicy::CpuOnly
            || spec
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        if !force_cpu && let Some(runtime) = runtime {
            let eager = spec.residency == ResidencyPolicy::PinnedGpu;
            return Self::new_cuda(model_id, runtime, weights, eager);
        }
        Self::new_cpu(model_id, weights)
    }

    /// Constructs a managed TTS engine according to `spec`'s residency policy and backend.
    pub fn from_weights(
        model_id: ModelId,
        spec: &ModelSpec,
        weights: TtsWeights,
        gpu_device: usize,
    ) -> crate::Result<Self> {
        let force_cpu = spec.residency == ResidencyPolicy::CpuOnly
            || spec
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        #[cfg(feature = "cuda")]
        if !force_cpu {
            let runtime = match crate::manager::GpuRuntime::new(gpu_device, None) {
                Ok(rt) => Some(Arc::new(rt)),
                Err(_) if spec.cpu_fallback => None,
                Err(err) => return Err(err),
            };
            return Self::from_weights_with_runtime(model_id, spec, weights, runtime);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = (force_cpu, gpu_device);

        Self::new_cpu(model_id, weights)
    }

    #[cfg(feature = "cuda")]
    pub fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    pub fn is_gpu_resident(&self) -> bool {
        self.gpu_resident.load(Ordering::SeqCst)
    }

    pub fn cpu_fallback_count(&self) -> usize {
        self.cpu_fallback_count.load(Ordering::SeqCst)
    }

    pub fn gpu_exec_count(&self) -> usize {
        self.gpu_exec_count.load(Ordering::SeqCst)
    }
}

impl EvictableModel for TtsEngine {
    fn evict_gpu(&self) -> crate::Result<()> {
        #[cfg(feature = "cuda")]
        {
            let mut guard = self.cuda.lock().expect("TtsEngine cuda mutex poisoned");
            *guard = None;
        }
        self.gpu_resident.store(false, Ordering::SeqCst);
        Ok(())
    }

    fn reload_gpu(&self) -> crate::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(runtime) = &self.gpu_runtime {
            let mut guard = self.cuda.lock().expect("TtsEngine cuda mutex poisoned");
            if guard.is_none() {
                let engine = CudaTtsEngine::new(Arc::clone(runtime), &self.weights)?;
                *guard = Some(engine);
            }
            self.gpu_resident.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

impl ManagedEngine for TtsEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        ModelKind::Tts
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    fn tts_sample_rate_hz(&self) -> u32 {
        self.weights.config.sample_rate_hz
    }

    fn synthesize_tts_stream(
        &self,
        request: TtsRequest,
        use_cpu: bool,
        cancel: CancelFlag,
        tx: &AudioStreamSender,
    ) -> crate::Result<()> {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        let pcm = {
            #[cfg(feature = "cuda")]
            let gpu_res = if !use_cpu {
                let guard = self.cuda.lock().expect("TtsEngine cuda mutex poisoned");
                if let Some(cuda) = guard.as_ref() {
                    self.gpu_exec_count.fetch_add(1, Ordering::SeqCst);
                    Some(cuda.synthesize_pcm(&request, &cancel))
                } else {
                    None
                }
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let gpu_res: Option<crate::Result<Vec<f32>>> = {
                let _ = use_cpu;
                None
            };

            match gpu_res {
                Some(res) => res?,
                None => {
                    self.cpu_fallback_count.fetch_add(1, Ordering::SeqCst);
                    self.cpu.synthesize_pcm(&request, &cancel)?
                }
            }
        };

        let sample_rate_hz = self.weights.config.sample_rate_hz;
        let chunk_samples = self.weights.config.chunk_samples.max(1);
        for chunk in pcm.chunks(chunk_samples) {
            if cancel.is_cancelled() {
                return Err(crate::Error::Cancelled);
            }
            tx.send_frame(AudioFrame::new(sample_rate_hz, chunk))?;
        }
        Ok(())
    }
}

/// Resolves a model `source` URI into a local filesystem path.
///
/// - `file:///path`, `file:/path`, or bare local paths are verified on disk without network access.
/// - `registry:<name>` and `hf:<org>/<repo>[:<file>]` (or `hf://<org>/<repo>[/<file>]`) check the
///   local Palito hub cache first and automatically pull via [`crate::hub`] when compiled with the
///   `hub` feature; without `hub`, returns a clear [`ManagerError`].
pub fn resolve_model_source(model_id: &ModelId, source: &str) -> ManagerResult<PathBuf> {
    match SourceUri::parse(source)? {
        SourceUri::File { path: raw, sha256 } => {
            let normalized = raw.strip_prefix("file:").unwrap_or(raw.as_str());
            if normalized.is_empty() {
                return Err(ManagerError::Core(crate::Error::Invalid(format!(
                    "model '{model_id}' source '{source}' has an empty local file path"
                ))));
            }
            let path = PathBuf::from(normalized);
            if !path.is_file() {
                return Err(ManagerError::Core(crate::Error::Invalid(format!(
                    "model '{model_id}' source '{source}' is not a local file"
                ))));
            }
            if let Some(expected) = sha256 {
                crate::manager::verify_file_sha256(&path, &expected)?;
            }
            Ok(path)
        }
        SourceUri::Registry { name, sha256 } => {
            resolve_hub_source(model_id, source, &name, sha256.as_deref())
        }
        SourceUri::HuggingFace { repo, file, sha256 } => {
            let hub_ref = match file {
                Some(file) => format!("{repo}:{file}"),
                None => repo,
            };
            resolve_hub_source(model_id, source, &hub_ref, sha256.as_deref())
        }
        _ => Err(ManagerError::Core(crate::Error::Invalid(format!(
            "model '{model_id}' source '{source}' is not a local file"
        )))),
    }
}

#[cfg(feature = "hub")]
fn resolve_hub_source(
    model_id: &ModelId,
    source: &str,
    hub_ref: &str,
    expected_sha256: Option<&str>,
) -> ManagerResult<PathBuf> {
    let path = crate::hub::commands::resolve_and_pull(hub_ref).map_err(|err| {
        ManagerError::EngineLoad {
            model_id: model_id.clone(),
            source: crate::Error::Invalid(format!(
                "failed to resolve model '{model_id}' source '{source}': {err}"
            )),
        }
    })?;
    if let Some(expected) = expected_sha256 {
        crate::manager::verify_file_sha256(&path, expected)?;
    }
    Ok(path)
}

#[cfg(not(feature = "hub"))]
fn resolve_hub_source(
    model_id: &ModelId,
    source: &str,
    _hub_ref: &str,
    _expected_sha256: Option<&str>,
) -> ManagerResult<PathBuf> {
    Err(ManagerError::EngineLoad {
        model_id: model_id.clone(),
        source: crate::Error::Invalid(format!(
            "model '{model_id}' source '{source}' requires the 'hub' feature to auto-pull; \
             rebuild with `--features hub` or provide a local file path"
        )),
    })
}

enum EngineCommand {
    Evict(std::sync::mpsc::Sender<crate::Result<()>>),
    Reload(std::sync::mpsc::Sender<crate::Result<()>>),
    Generate {
        request: LlmRequest,
        cancel: CancelFlag,
        tx: LlmStreamSender,
        done: std::sync::mpsc::Sender<crate::Result<LlmFinish>>,
    },
}

/// Default production [`ManagedEngine`] adapter backed by [`crate::engine::Engine`]
/// pinned to a dedicated worker thread for backend thread-affinity (CUDA/Metal).
pub struct RealLlmEngine {
    model_id: ModelId,
    kind: ModelKind,
    capabilities: ModelCapabilities,
    #[cfg(feature = "cuda")]
    gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    cmd_tx: Mutex<Option<std::sync::mpsc::Sender<EngineCommand>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl RealLlmEngine {
    pub fn open(model_id: ModelId, spec: &ModelSpec, gpu_device: usize) -> crate::Result<Self> {
        Self::open_inner(
            model_id,
            spec,
            gpu_device,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    #[cfg(feature = "cuda")]
    pub fn open_with_runtime(
        model_id: ModelId,
        spec: &ModelSpec,
        gpu_device: usize,
        gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        Self::open_inner(model_id, spec, gpu_device, gpu_runtime)
    }

    fn open_inner(
        model_id: ModelId,
        spec: &ModelSpec,
        gpu_device: usize,
        #[cfg(feature = "cuda")] gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        let path = resolve_model_source(&model_id, &spec.source).map_err(|err| match err {
            ManagerError::Core(core_err) => core_err,
            ManagerError::EngineLoad { source, .. } => source,
            other => crate::Error::Invalid(other.to_string()),
        })?;

        let mut options = EngineOptions {
            gpu_device,
            ..EngineOptions::default()
        };
        if spec.residency == ResidencyPolicy::CpuOnly
            || spec
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("cpu"))
        {
            options.device = Device::Cpu;
        }
        if let Some(kv) = &spec.kv
            && let Some(ctx) = kv.context_tokens
        {
            options.context_tokens = Some(ctx);
        }
        if let Some(mmproj) = &spec.mmproj {
            let mmproj_path = resolve_model_source(&model_id, mmproj).map_err(|err| match err {
                ManagerError::Core(core_err) => core_err,
                ManagerError::EngineLoad { source, .. } => source,
                other => crate::Error::Invalid(other.to_string()),
            })?;
            options.mmproj = Some(mmproj_path);
        }

        #[cfg(feature = "cuda")]
        let gpu_runtime = if options.device == Device::Cpu {
            None
        } else {
            gpu_runtime
        };
        #[cfg(feature = "cuda")]
        let worker_gpu_runtime = gpu_runtime.clone();

        let (init_tx, init_rx) = std::sync::mpsc::channel::<crate::Result<()>>();
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<EngineCommand>();
        let thread_name = format!("palito-engine-{}", model_id.as_str());
        let worker = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let mut state = match WorkerState::open(
                    Path::new(&path),
                    &options,
                    #[cfg(feature = "cuda")]
                    worker_gpu_runtime.as_ref(),
                ) {
                    Ok(state) => {
                        let _ = init_tx.send(Ok(()));
                        Some(state)
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        EngineCommand::Evict(reply) => {
                            state = None;
                            let _ = reply.send(Ok(()));
                        }
                        EngineCommand::Reload(reply) => {
                            let res = if state.is_none() {
                                match WorkerState::open(
                                    Path::new(&path),
                                    &options,
                                    #[cfg(feature = "cuda")]
                                    worker_gpu_runtime.as_ref(),
                                ) {
                                    Ok(s) => {
                                        state = Some(s);
                                        Ok(())
                                    }
                                    Err(err) => Err(err),
                                }
                            } else {
                                Ok(())
                            };
                            let _ = reply.send(res);
                        }
                        EngineCommand::Generate {
                            request,
                            cancel,
                            tx,
                            done,
                        } => {
                            if state.is_none() {
                                match WorkerState::open(
                                    Path::new(&path),
                                    &options,
                                    #[cfg(feature = "cuda")]
                                    worker_gpu_runtime.as_ref(),
                                ) {
                                    Ok(s) => state = Some(s),
                                    Err(err) => {
                                        let _ = done.send(Err(err));
                                        continue;
                                    }
                                }
                            }
                            let worker_state = state.as_mut().expect("worker initialized above");
                            let res = run_worker_request(worker_state, request, cancel, &tx);
                            let _ = done.send(res);
                        }
                    }
                }
            })
            .map_err(|e| crate::Error::Backend(format!("failed to spawn engine thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                model_id,
                kind: spec.kind,
                capabilities: spec.effective_capabilities(),
                #[cfg(feature = "cuda")]
                gpu_runtime,
                cmd_tx: Mutex::new(Some(cmd_tx)),
                worker: Mutex::new(Some(worker)),
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(crate::Error::Backend(
                    "engine worker terminated during initialization".into(),
                ))
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    fn send_command(&self, cmd: EngineCommand) -> crate::Result<()> {
        let guard = self.cmd_tx.lock().expect("RealLlmEngine mutex poisoned");
        let tx = guard
            .as_ref()
            .ok_or_else(|| crate::Error::Backend("engine worker has shut down".into()))?;
        tx.send(cmd)
            .map_err(|_| crate::Error::Backend("engine worker disconnected".into()))
    }
}

impl Drop for RealLlmEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cmd_tx.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

enum VisionEncoderBackend {
    #[cfg(feature = "cuda")]
    Cuda {
        encoder: crate::vision::CudaVitEncoder,
        arch: VisionArch,
    },
    Cpu(VisionProjector),
}

impl VisionEncoderBackend {
    fn open(
        model_path: &Path,
        options: &EngineOptions,
        #[cfg(feature = "cuda")] gpu_runtime: Option<&Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Option<Self>> {
        let vision_path = match options.mmproj.as_deref() {
            Some(p) => Some(p),
            None if crate::gguf::Gguf::has_vision_encoder(model_path) => Some(model_path),
            None => None,
        };
        let Some(path) = vision_path else {
            return Ok(None);
        };
        let projector = VisionProjector::open(path)?;

        #[cfg(feature = "cuda")]
        if options.device == Device::Cuda
            && let Ok(weights) = projector.extract_qwen_vl_weights()
        {
            let runtime = match gpu_runtime {
                Some(rt) => Ok(Arc::clone(rt)),
                None => crate::manager::GpuRuntime::new(options.gpu_device, None).map(Arc::new),
            };
            if let Ok(runtime) = runtime
                && let Ok(encoder) = crate::vision::CudaVitEncoder::new(runtime, &weights)
            {
                return Ok(Some(Self::Cuda {
                    encoder,
                    arch: projector.arch(),
                }));
            }
        }

        Ok(Some(Self::Cpu(projector)))
    }

    fn arch(&self) -> VisionArch {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { arch, .. } => *arch,
            Self::Cpu(projector) => projector.arch(),
        }
    }

    fn encode_image_input(
        &self,
        input: &ImageInput,
        cancel: &CancelFlag,
    ) -> crate::Result<(Vec<f32>, usize)> {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        input.validate()?;
        match (self, input) {
            #[cfg(feature = "cuda")]
            (
                Self::Cuda { encoder, .. },
                ImageInput::RawRgb {
                    width,
                    height,
                    data,
                },
            ) => {
                // Zero-copy host slice directly from Arc<[u8]> to CUDA HtoD upload.
                let embeddings = encoder.encode_rgb(data, *width, *height, cancel)?;
                let proj_dim = encoder.metadata().projection_dim.max(1);
                let n_tokens = embeddings.len() / proj_dim;
                Ok((embeddings, n_tokens))
            }
            #[cfg(feature = "cuda")]
            (Self::Cuda { encoder, .. }, ImageInput::Encoded(bytes)) => {
                let img = crate::vision::preproc::decode_image_bytes(bytes)?;
                if cancel.is_cancelled() {
                    return Err(crate::Error::Cancelled);
                }
                let encoded = encoder.encode_image(&img, cancel)?;
                Ok((encoded.embeddings, encoded.n_tokens))
            }
            (
                Self::Cpu(projector),
                ImageInput::RawRgb {
                    width,
                    height,
                    data,
                },
            ) => {
                let img = ImageData {
                    width: *width,
                    height: *height,
                    rgb: data.to_vec(),
                };
                let encoded = projector.encode_image(&img)?;
                if cancel.is_cancelled() {
                    return Err(crate::Error::Cancelled);
                }
                Ok((encoded.embeddings, encoded.n_tokens))
            }
            (Self::Cpu(projector), ImageInput::Encoded(bytes)) => {
                let img = crate::vision::preproc::decode_image_bytes(bytes)?;
                if cancel.is_cancelled() {
                    return Err(crate::Error::Cancelled);
                }
                let encoded = projector.encode_image(&img)?;
                if cancel.is_cancelled() {
                    return Err(crate::Error::Cancelled);
                }
                Ok((encoded.embeddings, encoded.n_tokens))
            }
        }
    }

    fn encode_legacy_input(
        &self,
        input: &crate::vision::ImageInput,
        cancel: &CancelFlag,
    ) -> crate::Result<(Vec<f32>, usize)> {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        let img = input.decode()?;
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda { encoder, .. } => {
                let encoded = encoder.encode_image(&img, cancel)?;
                Ok((encoded.embeddings, encoded.n_tokens))
            }
            Self::Cpu(projector) => {
                let encoded = projector.encode_image(&img)?;
                if cancel.is_cancelled() {
                    return Err(crate::Error::Cancelled);
                }
                Ok((encoded.embeddings, encoded.n_tokens))
            }
        }
    }
}

struct CpuWorker {
    executor: Executor<Box<dyn Backend>>,
    tokenizer: Arc<Tokenizer>,
    eog: Arc<[i32]>,
    template: Option<Arc<ChatTemplate>>,
    json_decoder: Option<JsonDecoder>,
}

impl CpuWorker {
    fn open(path: &Path, options: &EngineOptions) -> crate::Result<Self> {
        let trained = crate::model_context_tokens(path)?;
        let context = options.context_tokens.unwrap_or(trained);
        let batch = options.batch_tokens.unwrap_or(512.min(context));
        let config = Config {
            context_tokens: context,
            batch_tokens: batch,
            prefill_chunk: options.prefill_chunk.unwrap_or(512.min(batch)),
            threads: options.threads,
        };
        let backend: Box<dyn Backend> = if crate::cpu::has_fast_path(path)? {
            Box::new(CpuBackend::open_with_options(
                path,
                &config,
                CpuOptions {
                    int8_kernels: true,
                    auto_tune: options.auto_tune.clone(),
                    ..CpuOptions::default()
                },
            )?)
        } else {
            Box::new(crate::reference::ReferenceBackend::open(path, &config)?)
        };
        let tokenizer_adds_bos = !backend.tokenize("")?.is_empty();
        let template = match options.chat_template.as_deref() {
            Some(source) => Some(Arc::new(ChatTemplate::from_model(
                path,
                Some(source),
                tokenizer_adds_bos,
            )?)),
            None => ChatTemplate::from_model(path, None, tokenizer_adds_bos)
                .ok()
                .map(Arc::new),
        };
        let executor = Executor::new(backend, config)?;
        executor.detokenize(&[])?;
        let vocab = executor.info().vocab_tokens as i32;
        let eog: Arc<[i32]> = (0..vocab).filter(|&id| executor.is_eog(id)).collect();
        let tokenizer = match executor.shared_tokenizer() {
            Some(tok) => tok,
            None => Arc::new(Tokenizer::open(path)?),
        };
        Ok(Self {
            executor,
            tokenizer,
            eog,
            template,
            json_decoder: None,
        })
    }

    fn json_decoder(&mut self) -> crate::Result<&JsonDecoder> {
        if self.json_decoder.is_none() {
            let vocab = self.executor.info().vocab_tokens as usize;
            let executor = &self.executor;
            let decoder = JsonDecoder::with_tokenizer(vocab, self.tokenizer.clone(), |id| {
                executor.is_eog(id)
            })?;
            self.json_decoder = Some(decoder);
        }
        self.json_decoder
            .as_ref()
            .ok_or_else(|| crate::Error::Backend("JSON decoder missing".into()))
    }
}

enum WorkerBackend {
    #[cfg(feature = "cuda")]
    CudaSlots {
        engine: SlotEngine,
        eog: Arc<[i32]>,
        json_decoder: Option<JsonDecoder>,
    },
    Cpu(CpuWorker),
    Engine(Engine),
}

struct WorkerState {
    backend: WorkerBackend,
    vision: Option<VisionEncoderBackend>,
}

impl WorkerState {
    fn open(
        path: &Path,
        options: &EngineOptions,
        #[cfg(feature = "cuda")] gpu_runtime: Option<&Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        let vision = VisionEncoderBackend::open(
            path,
            options,
            #[cfg(feature = "cuda")]
            gpu_runtime,
        )?;

        #[cfg(feature = "cuda")]
        if options.device == Device::Cuda
            && let Ok(mut engine) = SlotEngine::open_slots(path, options, 1)
        {
            let vocab = engine.vocab_tokens() as i32;
            let eog: Arc<[i32]> = {
                let backend = engine.backend_mut();
                (0..vocab).filter(|&id| backend.is_eog(id)).collect()
            };
            return Ok(Self {
                backend: WorkerBackend::CudaSlots {
                    engine,
                    eog,
                    json_decoder: None,
                },
                vision,
            });
        }

        if options.device == Device::Cpu {
            let cpu = CpuWorker::open(path, options)?;
            return Ok(Self {
                backend: WorkerBackend::Cpu(cpu),
                vision,
            });
        }

        let engine = Engine::open(path, options)?;
        Ok(Self {
            backend: WorkerBackend::Engine(engine),
            vision,
        })
    }
}

#[cfg(feature = "cuda")]
struct StreamReplyOutput {
    tokenizer: Arc<Tokenizer>,
    eog: Arc<[i32]>,
    prompt_tokens: usize,
    budget: u32,
    room: u32,
    text_stream: TextStream,
    stops: StopFilter,
    tx: LlmStreamSender,
    cancel: CancelFlag,
    text: String,
    generated: usize,
    ended_eog: bool,
    cancelled: bool,
    start: Instant,
    first_tok: Option<Instant>,
    last_tok: Option<Instant>,
}

#[cfg(feature = "cuda")]
impl StreamReplyOutput {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tokenizer: Arc<Tokenizer>,
        eog: Arc<[i32]>,
        prompt_tokens: usize,
        budget: u32,
        room: u32,
        stops: &[String],
        tx: LlmStreamSender,
        cancel: CancelFlag,
    ) -> Self {
        Self {
            tokenizer,
            eog,
            prompt_tokens,
            budget,
            room,
            text_stream: TextStream::new(),
            stops: StopFilter::new(stops),
            tx,
            cancel,
            text: String::new(),
            generated: 0,
            ended_eog: false,
            cancelled: false,
            start: Instant::now(),
            first_tok: None,
            last_tok: None,
        }
    }
}

#[cfg(feature = "cuda")]
impl ReplyOutput for StreamReplyOutput {
    fn token(&mut self, token: i32) -> crate::Result<()> {
        if self.cancel.is_cancelled() {
            self.cancelled = true;
            return Err(crate::Error::Cancelled);
        }
        let now = Instant::now();
        self.first_tok.get_or_insert(now);
        self.last_tok = Some(now);
        self.generated += 1;

        if self.eog.contains(&token) {
            self.ended_eog = true;
            return Ok(());
        }

        let piece = self
            .text_stream
            .push(token, |ts| self.tokenizer.detokenize(ts))?;
        let emitted = self.stops.push(&piece);
        if !emitted.is_empty() {
            self.text.push_str(&emitted);
            if self
                .tx
                .send_chunk(LlmChunk {
                    text: emitted,
                    token_id: Some(token),
                })
                .is_err()
            {
                self.cancelled = true;
                return Err(crate::Error::Cancelled);
            }
        }
        if self.stops.stopped() {
            return Err(crate::Error::Cancelled);
        }
        Ok(())
    }

    fn drain(&mut self) -> crate::Result<()> {
        let tail = self
            .text_stream
            .finish(|ts| self.tokenizer.detokenize(ts))?;
        let mut emitted = self.stops.push(&tail);
        emitted.push_str(&self.stops.finish());
        if !emitted.is_empty() {
            self.text.push_str(&emitted);
            let _ = self.tx.send_text(emitted);
        }
        Ok(())
    }

    fn finish(self: Box<Self>, stats: Option<RunStats>) -> crate::Result<SlotReply> {
        let finish_reason = if self.cancelled || self.cancel.is_cancelled() {
            FinishReason::Cancelled
        } else if self.stops.stopped() || self.ended_eog {
            FinishReason::Stop
        } else if self.budget < self.room {
            FinishReason::Length
        } else {
            FinishReason::ContextFull
        };
        let (ttft_ns, tokens_per_second) = match stats {
            Some(s) => (s.ttft_ns, s.tokens_per_second),
            None => match (self.first_tok, self.last_tok) {
                (Some(first), Some(last)) => {
                    let ttft = (first - self.start).as_nanos() as u64;
                    let decode = (last - first).as_secs_f64();
                    let tps = if self.generated > 1 && decode > 0.0 {
                        (self.generated - 1) as f64 / decode
                    } else {
                        0.0
                    };
                    (ttft, tps)
                }
                _ => (0, 0.0),
            },
        };
        Ok(SlotReply::Text(Completion {
            text: self.text,
            finish_reason,
            stop_sequence: self.stops.matched_stop().map(str::to_owned),
            prompt_tokens: self.prompt_tokens,
            cached_tokens: stats.map_or(0, |s| s.cached_tokens),
            generated_tokens: self.generated,
            ttft_ns,
            tokens_per_second,
        }))
    }
}

fn build_multimodal_chunks_from_images(
    vision: &VisionEncoderBackend,
    tokenizer: &Tokenizer,
    template: Option<&ChatTemplate>,
    request: &LlmRequest,
    cancel: &CancelFlag,
) -> crate::Result<(Vec<PromptChunk>, usize)> {
    let use_request_images = !request.images.is_empty();
    let legacy_images: Vec<&crate::vision::ImageInput> = if use_request_images {
        Vec::new()
    } else {
        request
            .messages
            .iter()
            .flat_map(|m| m.images.iter())
            .collect()
    };
    let n_images = if use_request_images {
        request.images.len()
    } else {
        legacy_images.len()
    };

    let rendered = if !request.messages.is_empty() {
        let tmpl = template.ok_or_else(|| {
            crate::Error::Invalid("model has no chat template; use plain completion".into())
        })?;
        let mut msgs = request.messages.clone();
        let has_placeholders = msgs
            .iter()
            .any(|m| !crate::vision::split_prompt_placeholders(&m.content).1.is_empty());
        if !has_placeholders && n_images > 0 {
            let prefix: String = (0..n_images)
                .map(crate::vision::image_placeholder)
                .collect();
            if let Some(last_user) = msgs.iter_mut().rev().find(|m| m.role == "user") {
                last_user.content = format!("{prefix}{}", last_user.content);
            } else if let Some(last) = msgs.last_mut() {
                last.content = format!("{prefix}{}", last.content);
            }
        }
        tmpl.render_thinking(&msgs, true, request.enable_thinking)?
    } else if !crate::vision::split_prompt_placeholders(&request.prompt)
        .1
        .is_empty()
    {
        request.prompt.clone()
    } else {
        let prefix: String = (0..n_images)
            .map(crate::vision::image_placeholder)
            .collect();
        format!("{prefix}{}", request.prompt)
    };

    let (texts, indices) = crate::vision::split_prompt_placeholders(&rendered);
    let (img_beg, img_end) = vision.arch().image_markers();
    let beg_id = tokenizer.special_token_id(img_beg);
    let end_id = tokenizer.special_token_id(img_end);

    let mut chunks: Vec<PromptChunk> = Vec::new();
    let mut total_tokens = 0usize;
    let mut first_text = true;

    for (seg_idx, text) in texts.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        let mut seg_tokens = if !text.is_empty() || first_text {
            if first_text {
                first_text = false;
                tokenizer.tokenize(text)?
            } else {
                tokenizer.tokenize_without_bos(text)?
            }
        } else {
            Vec::new()
        };
        if seg_idx < indices.len() {
            if let Some(id) = beg_id {
                seg_tokens.push(id);
            }
            if !seg_tokens.is_empty() {
                total_tokens += seg_tokens.len();
                chunks.push(PromptChunk::Tokens(seg_tokens));
            }
            let img_idx = indices[seg_idx];
            let (embeddings, count) = if use_request_images {
                let input = request.images.get(img_idx).ok_or_else(|| {
                    crate::Error::Invalid(format!("image placeholder index {img_idx} out of range"))
                })?;
                vision.encode_image_input(input, cancel)?
            } else {
                let input = legacy_images.get(img_idx).ok_or_else(|| {
                    crate::Error::Invalid(format!("image placeholder index {img_idx} out of range"))
                })?;
                vision.encode_legacy_input(input, cancel)?
            };
            total_tokens += count;
            chunks.push(PromptChunk::Embeddings {
                data: embeddings,
                count,
            });
            if let Some(id) = end_id {
                total_tokens += 1;
                chunks.push(PromptChunk::Tokens(vec![id]));
            }
        } else if !seg_tokens.is_empty() {
            total_tokens += seg_tokens.len();
            chunks.push(PromptChunk::Tokens(seg_tokens));
        }
    }

    // Merge adjacent Token chunks for cleaner prefill batches and prefix cache matching.
    let mut merged: Vec<PromptChunk> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        match (merged.last_mut(), chunk) {
            (Some(PromptChunk::Tokens(prev)), PromptChunk::Tokens(next)) => prev.extend(next),
            (_, chunk) => merged.push(chunk),
        }
    }

    Ok((merged, total_tokens))
}

fn completion_to_finish(completion: Completion, cancel: &CancelFlag) -> crate::Result<LlmFinish> {
    if cancel.is_cancelled() || completion.finish_reason == FinishReason::Cancelled {
        return Err(crate::Error::Cancelled);
    }
    Ok(LlmFinish {
        finish_reason: completion.finish_reason,
        prompt_tokens: completion.prompt_tokens,
        cached_tokens: completion.cached_tokens,
        generated_tokens: completion.generated_tokens,
        ttft_ns: completion.ttft_ns,
        tokens_per_second: completion.tokens_per_second,
    })
}

fn run_cpu_worker_request(
    cpu: &mut CpuWorker,
    vision: Option<&VisionEncoderBackend>,
    mut request: LlmRequest,
    cancel: CancelFlag,
    tx: &LlmStreamSender,
) -> crate::Result<LlmFinish> {
    if cancel.is_cancelled() {
        return Err(crate::Error::Cancelled);
    }
    stop::validate(&request.stop)?;
    let mut sampler = Sampler::new(request.sampling.clone().unwrap_or_default())?;
    let mut constraint = match &request.json_schema {
        Some(schema) => Some(cpu.json_decoder()?.constraint(schema)?),
        None => None,
    };

    let has_legacy_images = request.messages.iter().any(|m| !m.images.is_empty());
    let multimodal_chunks = if let Some(chunks) = request.multimodal.take() {
        let total = chunks.iter().map(PromptChunk::token_count).sum();
        Some((chunks, total))
    } else if !request.images.is_empty() || has_legacy_images {
        let vis = vision.ok_or_else(|| {
            crate::Error::Invalid(
                "this model has no vision projector loaded; pass --mmproj <path>".into(),
            )
        })?;
        Some(build_multimodal_chunks_from_images(
            vis,
            &cpu.tokenizer,
            cpu.template.as_deref(),
            &request,
            &cancel,
        )?)
    } else {
        None
    };

    let context = cpu.executor.info().context_tokens as usize;
    let mut text_stream = TextStream::new();
    let mut stops = StopFilter::new(&request.stop);
    let mut generated = 0usize;
    let mut ended_eog = false;
    let mut cancelled_in_cb = false;
    let tokenizer = Arc::clone(&cpu.tokenizer);
    let eog = Arc::clone(&cpu.eog);
    let start = Instant::now();
    let mut first_tok: Option<Instant> = None;
    let mut last_tok: Option<Instant> = None;

    let mut on_token = |token: i32| -> crate::Result<()> {
        if cancel.is_cancelled() {
            cancelled_in_cb = true;
            return Err(crate::Error::Cancelled);
        }
        let now = Instant::now();
        first_tok.get_or_insert(now);
        last_tok = Some(now);
        generated += 1;

        if eog.contains(&token) {
            ended_eog = true;
            return Ok(());
        }
        let piece = text_stream.push(token, |ts| tokenizer.detokenize(ts))?;
        let emitted = stops.push(&piece);
        if !emitted.is_empty()
            && tx
                .send_chunk(LlmChunk {
                    text: emitted,
                    token_id: Some(token),
                })
                .is_err()
        {
            cancelled_in_cb = true;
            return Err(crate::Error::Cancelled);
        }
        if stops.stopped() {
            return Err(crate::Error::Cancelled);
        }
        Ok(())
    };

    let (prompt_tokens, budget, room, result) = if let Some((chunks, prompt_tokens)) =
        multimodal_chunks
    {
        if prompt_tokens == 0 || prompt_tokens >= context {
            return Err(crate::Error::Invalid(format!(
                "multimodal prompt of {prompt_tokens} tokens does not fit in the {context}-token context"
            )));
        }
        let room = (context + 1 - prompt_tokens) as u32;
        let budget = request.max_tokens.map_or(room, |max| max.min(room));
        if budget == 0 {
            return Err(crate::Error::Invalid("max_tokens must be positive".into()));
        }
        let res = if !sampler.needs_host_logits() && constraint.is_none() {
            cpu.executor.generate_multimodal_streaming(
                &chunks,
                budget,
                GenerationMode::UntilEog,
                &mut on_token,
            )
        } else {
            cpu.executor.generate_multimodal_constrained(
                &chunks,
                budget,
                GenerationMode::UntilEog,
                &mut sampler,
                constraint.as_mut().map(|c| c as &mut dyn LogitConstraint),
                &mut on_token,
            )
        };
        (prompt_tokens, budget, room, res)
    } else {
        let rendered = if !request.messages.is_empty() {
            let tmpl = cpu.template.as_deref().ok_or_else(|| {
                crate::Error::Invalid("model has no chat template; use plain completion".into())
            })?;
            tmpl.render_thinking(&request.messages, true, request.enable_thinking)?
        } else {
            request.prompt.clone()
        };
        let tokens = cpu.executor.tokenize(&rendered)?;
        let prompt_tokens = tokens.len();
        if prompt_tokens == 0 || prompt_tokens >= context {
            return Err(crate::Error::Invalid(format!(
                "prompt of {prompt_tokens} tokens does not fit in the {context}-token context"
            )));
        }
        let room = (context + 1 - prompt_tokens) as u32;
        let budget = request.max_tokens.map_or(room, |max| max.min(room));
        if budget == 0 {
            return Err(crate::Error::Invalid("max_tokens must be positive".into()));
        }
        let res = if !sampler.needs_host_logits() && constraint.is_none() {
            cpu.executor
                .generate_streaming(&tokens, budget, GenerationMode::UntilEog, &mut on_token)
        } else {
            cpu.executor.generate_constrained(
                &tokens,
                budget,
                GenerationMode::UntilEog,
                &mut sampler,
                constraint.as_mut().map(|c| c as &mut dyn LogitConstraint),
                &mut on_token,
            )
        };
        (prompt_tokens, budget, room, res)
    };

    let sample = match result {
        Ok(sample) => Some(sample),
        Err(crate::Error::Cancelled) => {
            cpu.executor.on_request_complete()?;
            None
        }
        Err(err) => return Err(err),
    };

    if cancelled_in_cb || cancel.is_cancelled() {
        return Err(crate::Error::Cancelled);
    }

    if sample.is_some() {
        let tail = text_stream.finish(|ts| tokenizer.detokenize(ts))?;
        let mut emitted = stops.push(&tail);
        emitted.push_str(&stops.finish());
        if !emitted.is_empty() {
            let _ = tx.send_text(emitted);
        }
    }

    let finish_reason = if stops.stopped() || ended_eog {
        FinishReason::Stop
    } else if budget < room {
        FinishReason::Length
    } else {
        FinishReason::ContextFull
    };

    let (cached_tokens, ttft_ns, tokens_per_second) = match sample {
        Some(s) => {
            let tps = if s.decode_ns == 0 {
                0.0
            } else {
                s.decode_steps as f64 * 1e9 / s.decode_ns as f64
            };
            (s.cached_prompt_tokens, s.ttft_ns, tps)
        }
        None => match (first_tok, last_tok) {
            (Some(first), Some(last)) => {
                let ttft = (first - start).as_nanos() as u64;
                let decode = (last - first).as_secs_f64();
                let tps = if generated > 1 && decode > 0.0 {
                    (generated - 1) as f64 / decode
                } else {
                    0.0
                };
                (0, ttft, tps)
            }
            _ => (0, 0, 0.0),
        },
    };

    Ok(LlmFinish {
        finish_reason,
        prompt_tokens,
        cached_tokens,
        generated_tokens: generated,
        ttft_ns,
        tokens_per_second,
    })
}

#[cfg(feature = "cuda")]
fn run_cuda_slot_request(
    engine: &mut SlotEngine,
    eog: &Arc<[i32]>,
    json_decoder: &mut Option<JsonDecoder>,
    vision: Option<&VisionEncoderBackend>,
    mut request: LlmRequest,
    cancel: CancelFlag,
    tx: &LlmStreamSender,
) -> crate::Result<LlmFinish> {
    if cancel.is_cancelled() {
        return Err(crate::Error::Cancelled);
    }

    let is_interactive = request
        .priority
        .unwrap_or(Priority::Standard)
        .is_interactive();
    let has_legacy_images = request.messages.iter().any(|m| !m.images.is_empty());

    let mut run = if request.multimodal.is_some() || !request.images.is_empty() || has_legacy_images
    {
        stop::validate(&request.stop)?;
        let sampler = Sampler::new(request.sampling.clone().unwrap_or_default())?;
        let constraint = match &request.json_schema {
            Some(schema) => {
                if json_decoder.is_none() {
                    let vocab = engine.vocab_tokens() as usize;
                    let tok = engine.shared_tokenizer();
                    let eog_ids = Arc::clone(eog);
                    *json_decoder = Some(JsonDecoder::with_tokenizer(vocab, tok, move |id| {
                        eog_ids.contains(&id)
                    })?);
                }
                let dec = json_decoder
                    .as_ref()
                    .ok_or_else(|| crate::Error::Backend("JSON decoder missing".into()))?;
                Some(Box::new(dec.constraint(schema)?) as Box<dyn LogitConstraint>)
            }
            None => None,
        };

        let (chunks, prompt_tokens) = if let Some(chunks) = request.multimodal.take() {
            let total = chunks.iter().map(PromptChunk::token_count).sum();
            (chunks, total)
        } else {
            let vis = vision.ok_or_else(|| {
                crate::Error::Invalid(
                    "this model has no vision projector loaded; pass --mmproj <path>".into(),
                )
            })?;
            build_multimodal_chunks_from_images(
                vis,
                &engine.shared_tokenizer(),
                engine.shared_chat_template().as_deref(),
                &request,
                &cancel,
            )?
        };

        let context = engine.context_tokens() as usize;
        if prompt_tokens == 0 || prompt_tokens >= context {
            return Err(crate::Error::Invalid(format!(
                "multimodal prompt of {prompt_tokens} tokens does not fit in the {context}-token context"
            )));
        }
        let room = (context + 1 - prompt_tokens) as u32;
        let budget = request.max_tokens.map_or(room, |max| max.min(room));
        if budget == 0 {
            return Err(crate::Error::Invalid("max_tokens must be positive".into()));
        }

        let output: Box<dyn ReplyOutput> = Box::new(StreamReplyOutput::new(
            engine.shared_tokenizer(),
            Arc::clone(eog),
            prompt_tokens,
            budget,
            room,
            &request.stop,
            tx.clone(),
            cancel.clone(),
        ));
        SlotRun::new_multimodal(
            chunks,
            prompt_tokens,
            budget,
            sampler,
            constraint,
            output,
            Arc::clone(eog),
        )
    } else {
        let gen_opts = GenerationOptions {
            max_tokens: request.max_tokens,
            enable_thinking: request.enable_thinking,
            sampling: request.sampling.unwrap_or_default(),
            stop: request.stop,
            json_schema: request.json_schema,
        };
        let tx_cb = tx.clone();
        let cancel_cb = cancel.clone();
        let on_text: Box<dyn FnMut(&str) -> bool> = Box::new(move |piece: &str| -> bool {
            if cancel_cb.is_cancelled() {
                return false;
            }
            if !piece.is_empty() && tx_cb.send_text(piece).is_err() {
                return false;
            }
            true
        });
        if !request.messages.is_empty() {
            engine.prepare_chat(&request.messages, &gen_opts, on_text)?
        } else {
            engine.prepare_complete(&request.prompt, &gen_opts, on_text)?
        }
    };

    run = run
        .with_cancel_flag(cancel.clone())
        .with_interactive(is_interactive);

    let backend = engine.backend_mut();
    backend.select_slot(0)?;
    loop {
        match run.advance(backend, true)? {
            Advance::Working | Advance::PausedBackpressure => continue,
            Advance::Finished => break,
        }
    }
    let reply = run.into_reply()?;
    match reply {
        SlotReply::Text(completion) => completion_to_finish(completion, &cancel),
        SlotReply::Tools(tool_completion) => {
            completion_to_finish(tool_completion.completion, &cancel)
        }
    }
}

fn run_engine_fallback_request(
    engine: &mut Engine,
    request: LlmRequest,
    cancel: CancelFlag,
    tx: &LlmStreamSender,
) -> crate::Result<LlmFinish> {
    if cancel.is_cancelled() {
        return Err(crate::Error::Cancelled);
    }
    if request.multimodal.is_some() || !request.images.is_empty() {
        return Err(crate::Error::Invalid(
            "multimodal LlmRequest inputs require the CPU or CUDA backend".into(),
        ));
    }

    let gen_opts = GenerationOptions {
        max_tokens: request.max_tokens,
        enable_thinking: request.enable_thinking,
        sampling: request.sampling.unwrap_or_default(),
        stop: request.stop,
        json_schema: request.json_schema,
    };

    let mut cancelled_in_cb = false;
    let on_text = |piece: &str| -> bool {
        if cancel.is_cancelled() {
            cancelled_in_cb = true;
            return false;
        }
        if !piece.is_empty() && tx.send_text(piece).is_err() {
            cancelled_in_cb = true;
            return false;
        }
        true
    };

    let completion = if !request.messages.is_empty() {
        engine.chat(&request.messages, &gen_opts, on_text)?
    } else {
        engine.complete(&request.prompt, &gen_opts, on_text)?
    };

    if cancelled_in_cb {
        return Err(crate::Error::Cancelled);
    }
    completion_to_finish(completion, &cancel)
}

fn run_worker_request(
    state: &mut WorkerState,
    request: LlmRequest,
    cancel: CancelFlag,
    tx: &LlmStreamSender,
) -> crate::Result<LlmFinish> {
    match &mut state.backend {
        #[cfg(feature = "cuda")]
        WorkerBackend::CudaSlots {
            engine,
            eog,
            json_decoder,
        } => run_cuda_slot_request(
            engine,
            eog,
            json_decoder,
            state.vision.as_ref(),
            request,
            cancel,
            tx,
        ),
        WorkerBackend::Cpu(cpu) => {
            run_cpu_worker_request(cpu, state.vision.as_ref(), request, cancel, tx)
        }
        WorkerBackend::Engine(engine) => run_engine_fallback_request(engine, request, cancel, tx),
    }
}

impl EvictableModel for RealLlmEngine {
    fn evict_gpu(&self) -> crate::Result<()> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.send_command(EngineCommand::Evict(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| crate::Error::Backend("engine worker disconnected during evict".into()))?
    }

    fn reload_gpu(&self) -> crate::Result<()> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.send_command(EngineCommand::Reload(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| crate::Error::Backend("engine worker disconnected during reload".into()))?
    }
}

impl ManagedEngine for RealLlmEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        self.kind
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    fn generate_llm_stream(
        &self,
        request: LlmRequest,
        cancel: CancelFlag,
        tx: &LlmStreamSender,
    ) -> crate::Result<LlmFinish> {
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        self.send_command(EngineCommand::Generate {
            request,
            cancel,
            tx: tx.clone(),
            done: done_tx,
        })?;
        done_rx.recv().map_err(|_| {
            crate::Error::Backend("engine worker disconnected during generation".into())
        })?
    }
}

/// Default registry alias for the paired `WavTokenizer` vocoder when `ModelSpec.vocoder` is omitted.
pub const DEFAULT_OUTETTS_VOCODER_SOURCE: &str = "registry:wavtokenizer-large-75";

/// Number of 24 kHz PCM samples per streamed `AudioFrame` chunk (200 ms).
const OUTETTS_STREAM_CHUNK_SAMPLES: usize = 4_800;

/// Number of 24 kHz PCM samples for the smooth cosine fade-in at `t = 0` (20 ms).
const OUTETTS_FADE_IN_SAMPLES: usize = 480;

enum OuteTtsCommand {
    Evict(std::sync::mpsc::Sender<crate::Result<()>>),
    Reload(std::sync::mpsc::Sender<crate::Result<()>>),
    Synthesize {
        request: TtsRequest,
        use_cpu: bool,
        cancel: CancelFlag,
        tx: AudioStreamSender,
        done: std::sync::mpsc::Sender<crate::Result<()>>,
    },
}

/// Native GGUF Text-to-Speech [`ManagedEngine`] combining an `OuteTTS` v0.2/v0.3 LLM
/// (`Executor` / `SlotEngine`) with a `WavTokenizer` 24 kHz vocoder (`CpuWavTokenizer` /
/// `CudaWavTokenizer`) on a dedicated worker thread.
pub struct OuteTtsEngine {
    model_id: ModelId,
    capabilities: ModelCapabilities,
    #[cfg(feature = "cuda")]
    gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    gpu_resident: Arc<AtomicBool>,
    cmd_tx: Mutex<Option<std::sync::mpsc::Sender<OuteTtsCommand>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl OuteTtsEngine {
    /// Opens an [`OuteTtsEngine`] from `spec.source` and `spec.vocoder` (defaulting to
    /// [`DEFAULT_OUTETTS_VOCODER_SOURCE`]).
    pub fn open(model_id: ModelId, spec: &ModelSpec, gpu_device: usize) -> crate::Result<Self> {
        Self::open_inner(
            model_id,
            spec,
            gpu_device,
            #[cfg(feature = "cuda")]
            None,
        )
    }

    /// Opens an [`OuteTtsEngine`] reusing a shared [`crate::manager::GpuRuntime`] when provided.
    #[cfg(feature = "cuda")]
    pub fn open_with_runtime(
        model_id: ModelId,
        spec: &ModelSpec,
        gpu_device: usize,
        gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        Self::open_inner(model_id, spec, gpu_device, gpu_runtime)
    }

    fn open_inner(
        model_id: ModelId,
        spec: &ModelSpec,
        gpu_device: usize,
        #[cfg(feature = "cuda")] gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        let model_path = resolve_model_source(&model_id, &spec.source).map_err(|err| match err {
            ManagerError::Core(core_err) => core_err,
            ManagerError::EngineLoad { source, .. } => source,
            other => crate::Error::Invalid(other.to_string()),
        })?;
        // Validate OuteTTS vocabulary up front (fails fast on incompatible outetts-1.0 DAC models).
        let vocab = OuteTtsVocabulary::from_gguf_path(&model_path)?;

        let vocoder_source = spec
            .vocoder
            .as_deref()
            .unwrap_or(DEFAULT_OUTETTS_VOCODER_SOURCE);
        let vocoder_path =
            resolve_model_source(&model_id, vocoder_source).map_err(|err| match err {
                ManagerError::Core(core_err) => core_err,
                ManagerError::EngineLoad { source, .. } => source,
                other => crate::Error::Invalid(other.to_string()),
            })?;

        let force_cpu = spec.residency == ResidencyPolicy::CpuOnly
            || spec
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        let eager_gpu = !force_cpu && spec.residency == ResidencyPolicy::PinnedGpu;

        let mut options = EngineOptions {
            gpu_device,
            device: if force_cpu { Device::Cpu } else { Device::Cuda },
            ..EngineOptions::default()
        };
        if let Some(kv) = &spec.kv
            && let Some(ctx) = kv.context_tokens
        {
            options.context_tokens = Some(ctx);
        } else if let Ok(trained) = crate::model_context_tokens(&model_path) {
            options.context_tokens = Some(trained.min(4096));
        }

        #[cfg(feature = "cuda")]
        let gpu_runtime = if force_cpu {
            None
        } else {
            match gpu_runtime {
                Some(rt) => Some(rt),
                None => match crate::manager::GpuRuntime::new(gpu_device, None) {
                    Ok(rt) => Some(Arc::new(rt)),
                    Err(_) if spec.cpu_fallback => None,
                    Err(err) => return Err(err),
                },
            }
        };
        #[cfg(feature = "cuda")]
        let worker_gpu_runtime = gpu_runtime.clone();

        let gpu_resident = Arc::new(AtomicBool::new(false));
        let worker_gpu_resident = Arc::clone(&gpu_resident);
        let (init_tx, init_rx) = std::sync::mpsc::channel::<crate::Result<()>>();
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<OuteTtsCommand>();
        let thread_name = format!("palito-outetts-{}", model_id.as_str());

        let worker = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let mut state = match OuteTtsWorkerState::open(
                    model_path,
                    vocoder_path,
                    vocab,
                    options,
                    force_cpu,
                    eager_gpu,
                    #[cfg(feature = "cuda")]
                    worker_gpu_runtime,
                ) {
                    Ok(s) => {
                        worker_gpu_resident.store(s.is_gpu_resident(), Ordering::SeqCst);
                        let _ = init_tx.send(Ok(()));
                        s
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        OuteTtsCommand::Evict(reply) => {
                            state.evict_gpu();
                            worker_gpu_resident.store(false, Ordering::SeqCst);
                            let _ = reply.send(Ok(()));
                        }
                        OuteTtsCommand::Reload(reply) => {
                            let res = state.reload_gpu();
                            worker_gpu_resident.store(state.is_gpu_resident(), Ordering::SeqCst);
                            let _ = reply.send(res);
                        }
                        OuteTtsCommand::Synthesize {
                            request,
                            use_cpu,
                            cancel,
                            tx,
                            done,
                        } => {
                            let res = state.synthesize(request, use_cpu, cancel, &tx);
                            worker_gpu_resident.store(state.is_gpu_resident(), Ordering::SeqCst);
                            let _ = done.send(res);
                        }
                    }
                }
            })
            .map_err(|e| crate::Error::Backend(format!("failed to spawn outetts thread: {e}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                model_id,
                capabilities: spec.effective_capabilities(),
                #[cfg(feature = "cuda")]
                gpu_runtime,
                gpu_resident,
                cmd_tx: Mutex::new(Some(cmd_tx)),
                worker: Mutex::new(Some(worker)),
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => {
                let _ = worker.join();
                Err(crate::Error::Backend(
                    "outetts worker terminated during initialization".into(),
                ))
            }
        }
    }

    /// Returns whether CUDA weights are currently resident on the GPU.
    pub fn is_gpu_resident(&self) -> bool {
        self.gpu_resident.load(Ordering::SeqCst)
    }

    fn send_command(&self, cmd: OuteTtsCommand) -> crate::Result<()> {
        let guard = self.cmd_tx.lock().expect("OuteTtsEngine mutex poisoned");
        let tx = guard
            .as_ref()
            .ok_or_else(|| crate::Error::Backend("outetts worker has shut down".into()))?;
        tx.send(cmd)
            .map_err(|_| crate::Error::Backend("outetts worker disconnected".into()))
    }
}

impl Drop for OuteTtsEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.cmd_tx.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

impl EvictableModel for OuteTtsEngine {
    fn evict_gpu(&self) -> crate::Result<()> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.send_command(OuteTtsCommand::Evict(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| crate::Error::Backend("outetts worker disconnected during evict".into()))?
    }

    fn reload_gpu(&self) -> crate::Result<()> {
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.send_command(OuteTtsCommand::Reload(reply_tx))?;
        reply_rx.recv().map_err(|_| {
            crate::Error::Backend("outetts worker disconnected during reload".into())
        })?
    }
}

impl ManagedEngine for OuteTtsEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        ModelKind::Tts
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    #[cfg(feature = "cuda")]
    fn gpu_runtime(&self) -> Option<&Arc<crate::manager::GpuRuntime>> {
        self.gpu_runtime.as_ref()
    }

    fn tts_sample_rate_hz(&self) -> u32 {
        WAVTOKENIZER_SAMPLE_RATE_HZ
    }

    fn synthesize_tts_stream(
        &self,
        request: TtsRequest,
        use_cpu: bool,
        cancel: CancelFlag,
        tx: &AudioStreamSender,
    ) -> crate::Result<()> {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        self.send_command(OuteTtsCommand::Synthesize {
            request,
            use_cpu,
            cancel,
            tx: tx.clone(),
            done: done_tx,
        })?;
        done_rx.recv().map_err(|_| {
            crate::Error::Backend("outetts worker disconnected during synthesis".into())
        })?
    }
}

struct OuteTtsWorkerState {
    model_path: PathBuf,
    options: EngineOptions,
    vocab: OuteTtsVocabulary,
    tokenizer: Arc<Tokenizer>,
    cpu_vocoder: CpuWavTokenizer,
    cpu_llm: Option<Box<dyn Backend>>,
    #[cfg(feature = "cuda")]
    gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    #[cfg(feature = "cuda")]
    vocoder_weights: WavTokenizerWeights,
    #[cfg(feature = "cuda")]
    cuda_vocoder: Option<CudaWavTokenizer>,
    #[cfg(feature = "cuda")]
    cuda_llm: Option<SlotEngine>,
}

impl OuteTtsWorkerState {
    fn open(
        model_path: PathBuf,
        vocoder_path: PathBuf,
        vocab: OuteTtsVocabulary,
        options: EngineOptions,
        force_cpu: bool,
        eager_gpu: bool,
        #[cfg(feature = "cuda")] gpu_runtime: Option<Arc<crate::manager::GpuRuntime>>,
    ) -> crate::Result<Self> {
        let vocoder_weights = WavTokenizerWeights::from_gguf(&vocoder_path)?;
        #[cfg(feature = "cuda")]
        let cpu_vocoder = CpuWavTokenizer::new(vocoder_weights.clone())?;
        #[cfg(not(feature = "cuda"))]
        let cpu_vocoder = CpuWavTokenizer::new(vocoder_weights)?;

        let tokenizer = Arc::new(Tokenizer::open(&model_path)?);

        let mut state = Self {
            model_path,
            options,
            vocab,
            tokenizer,
            cpu_vocoder,
            cpu_llm: None,
            #[cfg(feature = "cuda")]
            gpu_runtime,
            #[cfg(feature = "cuda")]
            vocoder_weights,
            #[cfg(feature = "cuda")]
            cuda_vocoder: None,
            #[cfg(feature = "cuda")]
            cuda_llm: None,
        };

        if force_cpu {
            state.ensure_cpu_llm()?;
        } else if eager_gpu {
            state.reload_gpu()?;
        } else {
            #[cfg(not(feature = "cuda"))]
            {
                let _ = eager_gpu;
                state.ensure_cpu_llm()?;
            }
        }

        Ok(state)
    }

    fn is_gpu_resident(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.cuda_llm.is_some() || self.cuda_vocoder.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn evict_gpu(&mut self) {
        #[cfg(feature = "cuda")]
        {
            self.cuda_llm = None;
            self.cuda_vocoder = None;
        }
    }

    fn reload_gpu(&mut self) -> crate::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(runtime) = &self.gpu_runtime {
            if self.cuda_llm.is_none() {
                let mut gpu_opts = self.options.clone();
                gpu_opts.device = Device::Cuda;
                let engine = SlotEngine::open_slots(&self.model_path, &gpu_opts, 1)?;
                self.cuda_llm = Some(engine);
            }
            if self.cuda_vocoder.is_none() {
                let vocoder = CudaWavTokenizer::new(Arc::clone(runtime), &self.vocoder_weights)?;
                self.cuda_vocoder = Some(vocoder);
            }
        }
        Ok(())
    }

    fn ensure_cpu_llm(&mut self) -> crate::Result<()> {
        if self.cpu_llm.is_some() {
            return Ok(());
        }
        let trained = crate::model_context_tokens(&self.model_path)?;
        let context = self.options.context_tokens.unwrap_or(trained.min(4096));
        let batch = self.options.batch_tokens.unwrap_or(512.min(context));
        let config = Config {
            context_tokens: context,
            batch_tokens: batch,
            prefill_chunk: self.options.prefill_chunk.unwrap_or(512.min(batch)),
            threads: self.options.threads,
        };
        let backend: Box<dyn Backend> = if crate::cpu::has_fast_path(&self.model_path)? {
            Box::new(CpuBackend::open_with_options(
                &self.model_path,
                &config,
                CpuOptions {
                    int8_kernels: true,
                    auto_tune: self.options.auto_tune.clone(),
                    ..CpuOptions::default()
                },
            )?)
        } else {
            Box::new(crate::reference::ReferenceBackend::open(
                &self.model_path,
                &config,
            )?)
        };
        self.cpu_llm = Some(backend);
        Ok(())
    }

    fn synthesize(
        &mut self,
        request: TtsRequest,
        use_cpu: bool,
        cancel: CancelFlag,
        tx: &AudioStreamSender,
    ) -> crate::Result<()> {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }

        let sentences = split_tts_sentences(&request.text);
        if sentences.is_empty() {
            // Returns a clean Error::Invalid before touching LLM prefill or WavTokenizer.
            let _ = normalize_outetts_text(&request.text, self.vocab.version())?;
            return Err(crate::Error::Invalid(
                "TTS input text contains no speakable words".into(),
            ));
        }

        let speaker_json = request
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|v| v.starts_with('{'));

        #[cfg(feature = "cuda")]
        let run_on_gpu = !use_cpu && self.gpu_runtime.is_some();
        #[cfg(not(feature = "cuda"))]
        let run_on_gpu = {
            let _ = use_cpu;
            false
        };

        if run_on_gpu {
            self.reload_gpu()?;
        } else {
            self.ensure_cpu_llm()?;
        }

        let mut emitted_any = false;
        let mut is_first_sentence = true;

        for sentence in &sentences {
            if cancel.is_cancelled() {
                return Err(crate::Error::Cancelled);
            }

            let (prompt_tokens, guide_tokens) = match self.vocab.encode_prompt(
                &self.tokenizer,
                sentence,
                speaker_json,
                request.speed,
            ) {
                Ok(pair) => pair,
                Err(_) if sentences.len() > 1 => continue,
                Err(err) => return Err(err),
            };

            let n_words = guide_tokens.len().saturating_sub(1).max(1);
            let max_steps = (n_words * 90).clamp(256, 2048);

            let codes = {
                #[cfg(feature = "cuda")]
                if run_on_gpu
                    && let Some(slot_engine) = self.cuda_llm.as_mut()
                {
                    let backend = slot_engine.backend_mut();
                    backend.select_slot(0)?;
                    generate_outetts_codes(
                        backend,
                        &self.vocab,
                        &prompt_tokens,
                        &guide_tokens,
                        max_steps,
                        &cancel,
                    )?
                } else {
                    let backend = self
                        .cpu_llm
                        .as_deref_mut()
                        .ok_or_else(|| crate::Error::Backend("CPU OuteTTS LLM missing".into()))?;
                    generate_outetts_codes(
                        backend,
                        &self.vocab,
                        &prompt_tokens,
                        &guide_tokens,
                        max_steps,
                        &cancel,
                    )?
                }

                #[cfg(not(feature = "cuda"))]
                {
                    let backend = self
                        .cpu_llm
                        .as_deref_mut()
                        .ok_or_else(|| crate::Error::Backend("CPU OuteTTS LLM missing".into()))?;
                    generate_outetts_codes(
                        backend,
                        &self.vocab,
                        &prompt_tokens,
                        &guide_tokens,
                        max_steps,
                        &cancel,
                    )?
                }
            };

            if cancel.is_cancelled() {
                return Err(crate::Error::Cancelled);
            }
            if codes.is_empty() {
                continue;
            }

            let mut pcm = {
                #[cfg(feature = "cuda")]
                if run_on_gpu
                    && let Some(cuda_voc) = self.cuda_vocoder.as_ref()
                {
                    cuda_voc.decode_codes(&codes, &cancel)?
                } else {
                    self.cpu_vocoder.decode_codes(&codes, &cancel)?
                }

                #[cfg(not(feature = "cuda"))]
                {
                    self.cpu_vocoder.decode_codes(&codes, &cancel)?
                }
            };

            if is_first_sentence {
                let fade_len = pcm.len().min(OUTETTS_FADE_IN_SAMPLES);
                for (i, sample) in pcm.iter_mut().take(fade_len).enumerate() {
                    let gain =
                        0.5 * (1.0 - (std::f32::consts::PI * i as f32 / fade_len as f32).cos());
                    *sample *= gain;
                }
                is_first_sentence = false;
            }

            for sample in &mut pcm {
                *sample = if sample.is_finite() {
                    sample.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
            }

            for chunk in pcm.chunks(OUTETTS_STREAM_CHUNK_SAMPLES) {
                if cancel.is_cancelled() {
                    return Err(crate::Error::Cancelled);
                }
                tx.send_frame(AudioFrame::new(WAVTOKENIZER_SAMPLE_RATE_HZ, chunk))?;
                emitted_any = true;
            }
        }

        if !emitted_any {
            return Err(crate::Error::Backend(
                "OuteTTS generated zero audio codebook tokens".into(),
            ));
        }

        Ok(())
    }
}

/// Runs chunked prefill + OuteTTS guided token-by-token sampling on any [`Backend`],
/// extracting `WavTokenizer` codebook indices (`0..4096`) and checking `cancel` every step.
fn generate_outetts_codes(
    backend: &mut dyn Backend,
    vocab: &OuteTtsVocabulary,
    prompt_tokens: &[i32],
    guide_tokens: &[i32],
    max_steps: usize,
    cancel: &CancelFlag,
) -> crate::Result<Vec<u32>> {
    if cancel.is_cancelled() {
        return Err(crate::Error::Cancelled);
    }

    let info = backend.info();
    let context = info.context_tokens as usize;
    let batch_cap = (info.batch_tokens as usize).clamp(1, 512);
    if prompt_tokens.is_empty() || prompt_tokens.len() >= context {
        return Err(crate::Error::Invalid(format!(
            "OuteTTS prompt of {} tokens does not fit in {context}-token context",
            prompt_tokens.len()
        )));
    }
    let step_budget = max_steps.min(context - prompt_tokens.len());

    backend.reset()?;

    // Chunked prefill with cancellation checks between chunks.
    let mut pos = 0u32;
    for chunk in prompt_tokens.chunks(batch_cap) {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        backend.evaluate(chunk, pos)?;
        pos += chunk.len() as u32;
    }

    let mut sampler = Sampler::new(Sampling {
        temperature: 0.4,
        top_k: 4,
        repeat_penalty: 1.1,
        ..Sampling::GREEDY
    })?;

    let newline_id = vocab.newline_token_id();
    let mut guide_idx = 0usize;
    let mut next_token_uses_guide = true;
    let mut codes = Vec::with_capacity(step_budget / 2);

    for step in 0..step_budget {
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }

        let logits = backend.logits()?;
        let mut tok = sampler.sample(logits)?;

        // Inject word guide token immediately after `\n` (and on the very first token)
        // when the model did not emit a control/stop token, matching llama.cpp `tts.cpp`.
        if guide_idx < guide_tokens.len()
            && next_token_uses_guide
            && !vocab.is_control_token(tok)
            && !vocab.is_stop_token(tok)
            && !backend.is_eog(tok)
        {
            tok = guide_tokens[guide_idx];
            guide_idx += 1;
        }

        next_token_uses_guide = tok == newline_id;
        sampler.accept(tok);

        if vocab.is_stop_token(tok) || backend.is_eog(tok) {
            break;
        }
        if let Some(code) = vocab.audio_code_from_token(tok) {
            codes.push(code);
        }

        if step + 1 < step_budget {
            backend.evaluate(&[tok], pos)?;
            pos += 1;
        }
    }

    Ok(codes)
}
