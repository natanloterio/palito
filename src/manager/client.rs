use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::chat::Message;
use crate::engine::{Device, Engine, EngineOptions, FinishReason, GenerationOptions};
use crate::grammar::JsonSchema;
use crate::manager::{
    EvictableModel, ManagerError, ManagerResult, ModelCapabilities, ModelId, ModelKind,
    ModelManager, ModelSpec, Priority, ResidencyPolicy, RoleBinding, Target,
};
use crate::sampling::Sampling;
use crate::slots::{CancelFlag, INTERACTIVE_PREFILL_CHUNK};
use crate::vision::PromptChunk;

/// Default bounded capacity for per-request LLM token streams (backpressure guard).
pub const DEFAULT_STREAM_CHANNEL_CAPACITY: usize = 64;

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

    /// Returns whether this request requires vision capabilities.
    pub fn requires_vision(&self) -> bool {
        self.multimodal.is_some() || self.messages.iter().any(|m| !m.images.is_empty())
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
    cmd_tx: Mutex<Option<std::sync::mpsc::Sender<EngineCommand>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl RealLlmEngine {
    pub fn open(model_id: ModelId, spec: &ModelSpec, gpu_device: usize) -> crate::Result<Self> {
        let source = spec
            .source
            .strip_prefix("file://")
            .unwrap_or(spec.source.as_str());
        let path = PathBuf::from(source);
        if !path.is_file() {
            return Err(crate::Error::Invalid(format!(
                "model '{}' source '{}' is not a local file",
                model_id, spec.source
            )));
        }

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

        let (init_tx, init_rx) = std::sync::mpsc::channel::<crate::Result<()>>();
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<EngineCommand>();
        let thread_name = format!("palito-engine-{}", model_id.as_str());
        let worker = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let mut engine = match Engine::open(Path::new(&path), &options) {
                    Ok(engine) => {
                        let _ = init_tx.send(Ok(()));
                        Some(engine)
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        EngineCommand::Evict(reply) => {
                            engine = None;
                            let _ = reply.send(Ok(()));
                        }
                        EngineCommand::Reload(reply) => {
                            let res = if engine.is_none() {
                                match Engine::open(Path::new(&path), &options) {
                                    Ok(e) => {
                                        engine = Some(e);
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
                            if engine.is_none() {
                                match Engine::open(Path::new(&path), &options) {
                                    Ok(e) => engine = Some(e),
                                    Err(err) => {
                                        let _ = done.send(Err(err));
                                        continue;
                                    }
                                }
                            }
                            let eng = engine.as_mut().expect("engine initialized above");
                            let res = run_engine_request(eng, request, cancel, &tx);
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

fn run_engine_request(
    engine: &mut Engine,
    request: LlmRequest,
    cancel: CancelFlag,
    tx: &LlmStreamSender,
) -> crate::Result<LlmFinish> {
    if request.multimodal.is_some() {
        return Err(crate::Error::Invalid(
            "multimodal pre-encoded inputs are not yet wired in Phase 1".into(),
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

    if cancelled_in_cb
        || cancel.is_cancelled()
        || completion.finish_reason == FinishReason::Cancelled
    {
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
