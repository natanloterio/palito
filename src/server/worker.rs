//! The model lives on one worker thread; HTTP handlers queue jobs to it.
//!
//! With one slot the engine runs one request at a time; with `--parallel`,
//! `slot_worker` alternates between several. Jobs wait in a bounded FIFO queue.
//! Generated text is sent back as it is produced; when the client goes away its
//! receiver is dropped and generation stops.

use palito::{
    Error,
    backend::Backend,
    chat::{ChatTemplate, Message, ToolFormat},
    engine::{
        Completion, Engine, EngineOptions, FinishReason, GenerationOptions, PreparedSlotRun,
        PromptPreparer, SlotEngine,
    },
    tokenizer::Tokenizer,
    tools::{ToolEvent, ToolSpec},
};
use super::{
    openai,
    reasoning::{self, Part, ReasoningSplitter},
    slot_worker,
};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        mpsc::{SyncSender, TrySendError, sync_channel},
    },
    thread,
};
use tokio::sync::{
    OwnedSemaphorePermit, Semaphore,
    mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel},
};

pub enum Prompt {
    Chat(Vec<Message>),
    ChatTools(Vec<Message>, ToolSpec),
    Text(String),
}

pub enum Event {
    /// Generated text; `reasoning` marks `<think>` content when splitting.
    Text { reasoning: bool, text: String },
    CallStart { index: usize, id: String, name: String },
    CallArguments { index: usize, text: String },
    Done(Result<Reply, String>),
}

pub struct Reply {
    pub completion: Completion,
    /// Reasoning split from the answer (None when not splitting or empty).
    pub reasoning: Option<String>,
    /// The answer (the whole text when not splitting).
    pub content: String,
    pub tool_calls: Vec<ReplyCall>,
}

#[derive(Clone, Debug)]
pub struct ReplyCall {
    pub id: String,
    pub name: String,
    /// JSON text; partial when `complete` is false.
    pub arguments: String,
    pub complete: bool,
}

pub(super) struct Job {
    pub(super) prompt: Prompt,
    pub(super) options: GenerationOptions,
    pub(super) split_reasoning: bool,
    pub(super) events: UnboundedSender<Event>,
    pub(super) permit: Option<OwnedSemaphorePermit>,
}

pub(super) struct PreparedJob {
    pub(super) prepared: PreparedSlotRun,
    pub(super) opened: Option<Option<&'static str>>,
    pub(super) events: UnboundedSender<Event>,
    pub(super) permit: Option<OwnedSemaphorePermit>,
}

pub(super) struct EmbedJob {
    pub(super) inputs: Vec<Vec<i32>>,
    pub(super) reply: tokio::sync::oneshot::Sender<Result<Vec<Vec<f32>>, String>>,
    pub(super) permit: Option<OwnedSemaphorePermit>,
}

pub(super) enum WorkerItem {
    Generate(Job),
    Prepared(PreparedJob),
    Embed(EmbedJob),
}

/// What the worker reports once the model is open.
#[derive(Clone)]
pub struct ModelReport {
    /// Per slot.
    pub context_tokens: u32,
    pub vocab_tokens: u32,
    pub slots: u32,
    pub profile: &'static str,
    pub has_chat_template: bool,
    pub has_vision: bool,
    pub vision_arch: Option<&'static str>,
    /// None when the template has no tool call format Palito can generate.
    pub tool_format: Option<ToolFormat>,
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Option<Arc<ChatTemplate>>,
}

#[derive(Clone)]
pub struct Worker {
    jobs: SyncSender<WorkerItem>,
    /// Caps active + queued requests at `slots + queue` when `--parallel > 1`.
    permits: Option<Arc<Semaphore>>,
    /// Immutable `Send + Sync` preparer for `--parallel > 1` so tokenization,
    /// chat rendering, and `llguidance` grammar compilation run off the GPU thread.
    preparer: Option<Arc<PromptPreparer>>,
}

pub enum SubmitError {
    /// The queue is full; retry later.
    Busy,
    /// The worker thread is gone.
    Stopped,
}

impl Worker {
    /// Opens the model on a new thread; returns once it is ready (or failed).
    pub fn start(
        path: PathBuf,
        options: EngineOptions,
        queue: usize,
        parallel: u32,
    ) -> palito::Result<(Self, ModelReport)> {
        let (capacity, permits) = if parallel > 1 {
            let capacity = (parallel as usize).saturating_add(queue);
            (capacity, Some(Arc::new(Semaphore::new(capacity))))
        } else {
            (queue, None)
        };
        let (jobs, inbox) = sync_channel::<WorkerItem>(capacity);
        let (ready, opened) = sync_channel::<palito::Result<(ModelReport, Option<Arc<PromptPreparer>>)>>(1);
        thread::Builder::new()
            .name("palito-engine".into())
            .spawn(move || {
                if parallel > 1 {
                    let engine = match SlotEngine::open_slots(&path, &options, parallel) {
                        Ok(engine) => engine,
                        Err(error) => {
                            let _ = ready.send(Err(error));
                            return;
                        }
                    };
                    let preparer = engine.prompt_preparer();
                    let _ = ready.send(Ok((report(&engine, parallel), Some(preparer))));
                    return slot_worker::serve_slots(engine, inbox);
                }
                let mut engine = match Engine::open(&path, &options) {
                    Ok(engine) => engine,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let _ = ready.send(Ok((report(&engine, 1), None)));
                for item in inbox {
                    match item {
                        WorkerItem::Generate(job) => run(&mut engine, job),
                        WorkerItem::Prepared(job) => {
                            drop(job.permit);
                            let _ = job.events.send(Event::Done(Err(
                                "prepared jobs require --parallel > 1".into(),
                            )));
                        }
                        WorkerItem::Embed(job) => run_embed(&mut engine, job),
                    }
                }
            })?;
        let (report, preparer) = opened
            .recv()
            .map_err(|_| Error::Backend("engine thread exited while opening".into()))??;
        Ok((Self { jobs, permits, preparer }, report))
    }

    /// `split_reasoning` applies to chat prompts only.
    pub fn submit(
        &self,
        prompt: Prompt,
        options: GenerationOptions,
        split_reasoning: bool,
    ) -> Result<UnboundedReceiver<Event>, SubmitError> {
        let permit = match &self.permits {
            Some(permits) => match permits.clone().try_acquire_owned() {
                Ok(permit) => Some(permit),
                Err(_) => return Err(SubmitError::Busy),
            },
            None => None,
        };
        let (events, receiver) = unbounded_channel();
        if let Some(preparer) = &self.preparer {
            // Run chat-template rendering, tokenization, and grammar compilation OFF the GPU thread.
            let prepared = match &prompt {
                Prompt::Chat(messages) => preparer.prepare_chat(messages, &options),
                Prompt::ChatTools(messages, spec) => {
                    preparer.prepare_chat_tools(messages, spec, &options)
                }
                Prompt::Text(text) => preparer.prepare_complete(text, &options),
            };
            let mut prepared = match prepared {
                Ok(prepared) => prepared,
                Err(error) => {
                    drop(permit);
                    let _ = events.send(Event::Done(Err(error.to_string())));
                    return Ok(receiver);
                }
            };
            let opened = match (&prompt, split_reasoning) {
                (Prompt::Chat(_) | Prompt::ChatTools(_, _), true) => Some(
                    prepared
                        .take_rendered_prompt()
                        .as_deref()
                        .and_then(reasoning::prompt_opened_close_tag),
                ),
                _ => {
                    let _ = prepared.take_rendered_prompt();
                    None
                }
            };
            let job = PreparedJob { prepared, opened, events, permit };
            return match self.jobs.try_send(WorkerItem::Prepared(job)) {
                Ok(()) => Ok(receiver),
                Err(TrySendError::Full(_)) => Err(SubmitError::Busy),
                Err(TrySendError::Disconnected(_)) => Err(SubmitError::Stopped),
            };
        }
        let job = Job {
            prompt,
            options,
            split_reasoning,
            events,
            permit,
        };
        match self.jobs.try_send(WorkerItem::Generate(job)) {
            Ok(()) => Ok(receiver),
            Err(TrySendError::Full(_)) => Err(SubmitError::Busy),
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Stopped),
        }
    }

    pub fn submit_embed(
        &self,
        inputs: Vec<Vec<i32>>,
    ) -> Result<tokio::sync::oneshot::Receiver<Result<Vec<Vec<f32>>, String>>, SubmitError> {
        let permit = match &self.permits {
            Some(permits) => match permits.clone().try_acquire_owned() {
                Ok(permit) => Some(permit),
                Err(_) => return Err(SubmitError::Busy),
            },
            None => None,
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        let job = EmbedJob {
            inputs,
            reply: tx,
            permit,
        };
        match self.jobs.try_send(WorkerItem::Embed(job)) {
            Ok(()) => Ok(rx),
            Err(TrySendError::Full(_)) => Err(SubmitError::Busy),
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Stopped),
        }
    }
}

fn report<B: Backend + ?Sized>(engine: &Engine<B>, slots: u32) -> ModelReport {
    for notice in engine.notices() {
        eprintln!("({notice})");
    }
    ModelReport {
        context_tokens: engine.context_tokens(),
        vocab_tokens: engine.vocab_tokens(),
        slots,
        profile: engine.profile(),
        has_chat_template: engine.has_chat_template(),
        has_vision: engine.has_vision(),
        vision_arch: engine.vision_arch().map(|a| a.as_str()),
        tool_format: engine.tool_format(),
        tokenizer: engine.shared_tokenizer(),
        chat_template: engine.shared_chat_template(),
    }
}

fn run(engine: &mut Engine, job: Job) {
    // A request whose client already left is skipped without touching the GPU.
    if job.events.is_closed() {
        return;
    }
    let events = &job.events;
    let send = |reasoning: bool, text: String| events.send(Event::Text { reasoning, text }).is_ok();
    let opened = match (&job.prompt, job.split_reasoning) {
        (Prompt::Chat(messages), true) => Some(opens_reasoning(engine, messages, &job.options)),
        _ => None,
    };
    let mut splitter = opened.map(ReasoningSplitter::with_open_close);
    let on_text = |piece: &str| match &mut splitter {
        None => send(false, piece.to_owned()),
        Some(splitter) => splitter
            .push(piece)
            .into_iter()
            .all(|(part, text)| send(part == Part::Reasoning, text)),
    };
    let result = match &job.prompt {
        Prompt::Chat(messages) => engine.chat(messages, &job.options, on_text),
        Prompt::ChatTools(messages, spec) => return run_tools(engine, &job, messages, spec),
        Prompt::Text(text) => engine.complete(text, &job.options, on_text),
    };
    if let Some(splitter) = &mut splitter {
        for (part, text) in splitter.finish() {
            send(part == Part::Reasoning, text);
        }
    }
    let reply = result
        .map_err(|e| e.to_string())
        .map(|completion| build_reply(completion, opened, Vec::new()));
    let _ = job.events.send(Event::Done(reply));
}

fn run_embed(engine: &mut Engine, job: EmbedJob) {
    if job.reply.is_closed() {
        return;
    }
    let reply = engine
        .embed_batch(&job.inputs)
        .map_err(|error| error.to_string());
    let _ = job.reply.send(reply);
}

fn run_tools(engine: &mut Engine, job: &Job, messages: &[Message], spec: &ToolSpec) {
    let events = &job.events;
    let opened = job.split_reasoning.then(|| {
        engine
            .render_chat_tools(messages, spec, job.options.enable_thinking)
            .ok()
            .and_then(|prompt| reasoning::prompt_opened_close_tag(&prompt))
    });
    let mut splitter = opened.map(ReasoningSplitter::with_open_close);
    let mut ids = Vec::new();
    let result = engine.chat_tools(messages, spec, &job.options, |event| match event {
        ToolEvent::Text(text) => send_text(events, &mut splitter, &text),
        ToolEvent::CallStart { index, name } => {
            // Text held by the splitter comes before the call.
            let flushed = flush_text(events, &mut splitter);
            let id = openai::response_id("call");
            ids.push(id.clone());
            flushed && events.send(Event::CallStart { index, id, name }).is_ok()
        }
        ToolEvent::CallArguments { index, text } => {
            events.send(Event::CallArguments { index, text }).is_ok()
        }
    });
    flush_text(events, &mut splitter);
    let reply = result.map_err(|e| e.to_string()).map(|done| {
        let calls = done.calls.into_iter().zip(ids).map(|(call, id)| ReplyCall {
            id,
            name: call.name,
            arguments: call.arguments,
            complete: call.complete,
        });
        build_reply(done.completion, opened, calls.collect())
    });
    let _ = events.send(Event::Done(reply));
}

pub(super) fn send_text(
    events: &UnboundedSender<Event>,
    splitter: &mut Option<ReasoningSplitter>,
    piece: &str,
) -> bool {
    match splitter {
        None => send_part(events, Part::Content, piece.to_owned()),
        Some(splitter) => {
            splitter.push(piece).into_iter().all(|(part, text)| send_part(events, part, text))
        }
    }
}

pub(super) fn flush_text(events: &UnboundedSender<Event>, splitter: &mut Option<ReasoningSplitter>) -> bool {
    splitter.as_mut().is_none_or(|splitter| {
        splitter.finish().into_iter().all(|(part, text)| send_part(events, part, text))
    })
}

fn send_part(events: &UnboundedSender<Event>, part: Part, text: String) -> bool {
    events.send(Event::Text { reasoning: part == Part::Reasoning, text }).is_ok()
}

pub(super) fn build_reply(
    completion: Completion,
    opened: Option<Option<&'static str>>,
    tool_calls: Vec<ReplyCall>,
) -> Reply {
    if completion.finish_reason == FinishReason::Cancelled {
        eprintln!(
            "request cancelled by the client after {} tokens",
            completion.generated_tokens
        );
    }
    let (reasoning, content) = match opened {
        Some(opened_close) => {
            let (reasoning, content) = reasoning::split_with_open_close(&completion.text, opened_close);
            ((!reasoning.is_empty()).then_some(reasoning), content)
        }
        None => (None, completion.text.clone()),
    };
    Reply {
        completion,
        reasoning,
        content,
        tool_calls,
    }
}

/// Closing tag if the rendered prompt already opens a reasoning block.
pub(super) fn opens_reasoning<B: Backend + ?Sized>(
    engine: &Engine<B>,
    messages: &[Message],
    options: &GenerationOptions,
) -> Option<&'static str> {
    engine
        .render_chat(messages, options.thinking())
        .ok()
        .and_then(|prompt| reasoning::prompt_opened_close_tag(&prompt))
}
