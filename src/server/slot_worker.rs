//! The worker loop for `--parallel` above 1: one thread owns the device, takes
//! requests from the bounded queue while a slot is free, and gives each active
//! slot a turn. The queue holds only requests that are waiting.

use super::{
    openai,
    reasoning::ReasoningSplitter,
    worker::{
        EmbedJob, Event, Job, Prompt, ReplyCall, WorkerItem, build_reply, flush_text,
        opens_reasoning, send_text,
    },
};
use palito::{
    Result,
    engine::{SlotEngine, SlotReply},
    slots::{
        Advance, BatchOutput, Round, SampledBatchRow, SampledPromptChunk, Scheduler, SlotBackend,
        SlotRun, SlotTask,
    },
    tools::ToolEvent,
};
use std::{
    cell::RefCell,
    rc::Rc,
    sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError},
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, mpsc::UnboundedSender};

const DEVICE_LOST: &str = "the GPU stopped responding; restart the server";

/// Streaming state shared between a run's callback and its completion.
struct JobEvents {
    events: UnboundedSender<Event>,
    splitter: Option<ReasoningSplitter>,
    ids: Vec<String>,
}

struct GenerateTask {
    run: SlotRun,
    shared: Rc<RefCell<JobEvents>>,
    events: UnboundedSender<Event>,
    opened: Option<Option<&'static str>>,
    permit: Option<OwnedSemaphorePermit>,
}

impl GenerateTask {
    fn flush(&self) {
        let mut shared = self.shared.borrow_mut();
        let JobEvents { events, splitter, .. } = &mut *shared;
        flush_text(events, splitter);
    }
}

struct EmbedTask {
    inputs: Vec<Vec<i32>>,
    index: usize,
    vectors: Vec<Vec<f32>>,
    reply: tokio::sync::oneshot::Sender<std::result::Result<Vec<Vec<f32>>, String>>,
    permit: Option<OwnedSemaphorePermit>,
}

enum ServerTask {
    Generate(GenerateTask),
    Embed(EmbedTask),
}

impl SlotTask for ServerTask {
    fn prompt(&self) -> &[i32] {
        match self {
            Self::Generate(task) => task.run.prompt(),
            Self::Embed(_) => &[],
        }
    }

    fn abandoned(&self) -> bool {
        match self {
            Self::Generate(task) => task.events.is_closed(),
            Self::Embed(task) => task.reply.is_closed(),
        }
    }

    fn advance(&mut self, backend: &mut dyn SlotBackend, alone: bool) -> Result<Advance> {
        match self {
            Self::Generate(task) => task.run.advance(backend, alone),
            Self::Embed(task) => {
                if task.index < task.inputs.len() {
                    let rem = task.inputs.len() - task.index;
                    let take = if alone { rem } else { rem.min(32) };
                    let batch = backend.embed_batch(&task.inputs[task.index..task.index + take])?;
                    task.vectors.extend(batch);
                    task.index += take;
                }
                if task.index >= task.inputs.len() {
                    Ok(Advance::Finished)
                } else {
                    Ok(Advance::Working)
                }
            }
        }
    }

    fn batch_token(&self) -> Option<(i32, u32)> {
        match self {
            Self::Generate(task) => task.run.batch_token(),
            Self::Embed(_) => None,
        }
    }

    fn accept_batched(&mut self, token: i32) -> Result<Advance> {
        match self {
            Self::Generate(task) => task.run.accept_batched(token),
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn can_batch_sampled(&self) -> bool {
        match self {
            Self::Generate(task) => task.run.can_batch_sampled(),
            Self::Embed(_) => false,
        }
    }

    fn prepare_sampled_row(
        &mut self,
        slot: usize,
        vocab_tokens: usize,
    ) -> Result<SampledBatchRow<'_>> {
        match self {
            Self::Generate(task) => task.run.prepare_sampled_row(slot, vocab_tokens),
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn accept_sampled_batch(&mut self, output: BatchOutput) -> Result<Advance> {
        match self {
            Self::Generate(task) => task.run.accept_sampled_batch(output),
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn wants_prompt_batch(&self) -> bool {
        match self {
            Self::Generate(task) => task.run.wants_prompt_batch(),
            Self::Embed(_) => false,
        }
    }

    fn prompt_batch_is_greedy(&self) -> bool {
        match self {
            Self::Generate(task) => task.run.prompt_batch_is_greedy(),
            Self::Embed(_) => false,
        }
    }

    fn open_prompt(&mut self, backend: &mut dyn SlotBackend) -> Result<Option<usize>> {
        match self {
            Self::Generate(task) => task.run.open_prompt(backend),
            Self::Embed(_) => Ok(None),
        }
    }

    fn prompt_rest(&self) -> Option<(u32, &[i32])> {
        match self {
            Self::Generate(task) => task.run.prompt_rest(),
            Self::Embed(_) => None,
        }
    }

    fn accept_prompt_batched(
        &mut self,
        backend: &mut dyn SlotBackend,
        token: i32,
    ) -> Result<Advance> {
        match self {
            Self::Generate(task) => task.run.accept_prompt_batched(backend, token),
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn open_prompt_slot(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
    ) -> Result<Option<usize>> {
        match self {
            Self::Generate(task) => task.run.open_prompt_slot(backend, slot, allow_intermediate),
            Self::Embed(_) => Ok(None),
        }
    }

    fn prompt_chunk(&self, allow_intermediate: bool) -> Option<(u32, &[i32], bool)> {
        match self {
            Self::Generate(task) => task.run.prompt_chunk(allow_intermediate),
            Self::Embed(_) => None,
        }
    }

    fn accept_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        token: Option<i32>,
    ) -> Result<Advance> {
        match self {
            Self::Generate(task) => {
                task.run
                    .accept_prompt_chunk(backend, slot, allow_intermediate, token)
            }
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn prepare_sampled_prompt_chunk(
        &mut self,
        slot: usize,
        allow_intermediate: bool,
        vocab_tokens: usize,
    ) -> Result<SampledPromptChunk<'_>> {
        match self {
            Self::Generate(task) => {
                task.run
                    .prepare_sampled_prompt_chunk(slot, allow_intermediate, vocab_tokens)
            }
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn accept_sampled_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        output: Option<BatchOutput>,
    ) -> Result<Advance> {
        match self {
            Self::Generate(task) => {
                task.run
                    .accept_sampled_prompt_chunk(backend, slot, allow_intermediate, output)
            }
            Self::Embed(_) => Err(palito::Error::Backend("embedding tasks are not batched".into())),
        }
    }

    fn embed_inputs(&self) -> Option<&[Vec<i32>]> {
        match self {
            Self::Generate(_) => None,
            Self::Embed(task) if task.index < task.inputs.len() => Some(&task.inputs[task.index..]),
            Self::Embed(_) => None,
        }
    }

    fn accept_embedded(&mut self, vectors: Vec<Vec<f32>>) -> Result<Advance> {
        match self {
            Self::Generate(_) => Err(palito::Error::Backend("generate tasks do not embed".into())),
            Self::Embed(task) => {
                task.index += vectors.len();
                task.vectors.extend(vectors);
                if task.index >= task.inputs.len() {
                    Ok(Advance::Finished)
                } else {
                    Ok(Advance::Working)
                }
            }
        }
    }

    fn complete(self) {
        match self {
            Self::Generate(task) => {
                let GenerateTask { run, shared, events, opened, permit } = task;
                // The reply's last text reaches the splitter here, so it is flushed after.
                let reply = run.into_reply();
                let ids = {
                    let mut state = shared.borrow_mut();
                    let JobEvents { events, splitter, ids } = &mut *state;
                    flush_text(events, splitter);
                    std::mem::take(ids)
                };
                let reply = reply.map_err(|error| error.to_string()).map(|reply| match reply {
                    SlotReply::Text(completion) => build_reply(completion, opened, Vec::new()),
                    SlotReply::Tools(done) => {
                        let calls = done.calls.into_iter().zip(ids).map(|(call, id)| ReplyCall {
                            id,
                            name: call.name,
                            arguments: call.arguments,
                            complete: call.complete,
                        });
                        build_reply(done.completion, opened, calls.collect())
                    }
                });
                drop(permit);
                let _ = events.send(Event::Done(reply));
            }
            Self::Embed(task) => {
                let EmbedTask { vectors, reply, permit, .. } = task;
                drop(permit);
                let _ = reply.send(Ok(vectors));
            }
        }
    }

    fn fail(self, error: String) {
        match self {
            Self::Generate(task) => {
                task.flush();
                let GenerateTask { events, permit, .. } = task;
                drop(permit);
                let _ = events.send(Event::Done(Err(error)));
            }
            Self::Embed(task) => {
                let EmbedTask { reply, permit, .. } = task;
                drop(permit);
                let _ = reply.send(Err(error));
            }
        }
    }
}

fn text_callback(shared: &Rc<RefCell<JobEvents>>) -> Box<dyn FnMut(&str) -> bool> {
    let shared = shared.clone();
    Box::new(move |piece| {
        let mut state = shared.borrow_mut();
        let JobEvents { events, splitter, .. } = &mut *state;
        send_text(events, splitter, piece)
    })
}

fn tool_callback(shared: &Rc<RefCell<JobEvents>>) -> Box<dyn FnMut(ToolEvent) -> bool> {
    let shared = shared.clone();
    Box::new(move |event| {
        let mut state = shared.borrow_mut();
        let JobEvents { events, splitter, ids } = &mut *state;
        match event {
            ToolEvent::Text(text) => send_text(events, splitter, &text),
            ToolEvent::CallStart { index, name } => {
                // Text held by the splitter comes before the call.
                let flushed = flush_text(events, splitter);
                let id = openai::response_id("call");
                ids.push(id.clone());
                flushed && events.send(Event::CallStart { index, id, name }).is_ok()
            }
            ToolEvent::CallArguments { index, text } => {
                events.send(Event::CallArguments { index, text }).is_ok()
            }
        }
    })
}

/// Builds the request's run. A request error is answered here, without a slot.
fn prepare(engine: &mut SlotEngine, item: WorkerItem) -> Option<ServerTask> {
    let job = match item {
        WorkerItem::Generate(job) => job,
        WorkerItem::Embed(EmbedJob { inputs, reply, permit }) => {
            let cap = inputs.len();
            return Some(ServerTask::Embed(EmbedTask {
                inputs,
                index: 0,
                vectors: Vec::with_capacity(cap),
                reply,
                permit,
            }));
        }
    };
    let Job { prompt, options, split_reasoning, events, permit } = job;
    let opened = match (&prompt, split_reasoning) {
        (Prompt::Chat(messages), true) => Some(opens_reasoning(engine, messages, &options)),
        (Prompt::ChatTools(messages, spec), true) => Some(
            engine
                .render_chat_tools(messages, spec, options.enable_thinking)
                .ok()
                .and_then(|text| super::reasoning::prompt_opened_close_tag(&text)),
        ),
        _ => None,
    };
    let shared = Rc::new(RefCell::new(JobEvents {
        events: events.clone(),
        splitter: opened.map(ReasoningSplitter::with_open_close),
        ids: Vec::new(),
    }));
    let run = match &prompt {
        Prompt::Chat(messages) => engine.prepare_chat(messages, &options, text_callback(&shared)),
        Prompt::ChatTools(messages, spec) => {
            engine.prepare_chat_tools(messages, spec, &options, tool_callback(&shared))
        }
        Prompt::Text(text) => engine.prepare_complete(text, &options, text_callback(&shared)),
    };
    match run {
        Ok(run) => Some(ServerTask::Generate(GenerateTask { run, shared, events, opened, permit })),
        Err(error) => {
            drop(permit);
            let _ = events.send(Event::Done(Err(error.to_string())));
            None
        }
    }
}

enum Next {
    Job(Box<WorkerItem>),
    Empty,
    Closed,
}

/// The next waiting request whose client is still there.
fn next_job(inbox: &Receiver<WorkerItem>, block: bool) -> Next {
    loop {
        let item = if block {
            match inbox.recv() {
                Ok(item) => item,
                Err(_) => return Next::Closed,
            }
        } else {
            match inbox.try_recv() {
                Ok(item) => item,
                Err(TryRecvError::Empty) => return Next::Empty,
                Err(TryRecvError::Disconnected) => return Next::Closed,
            }
        };
        let closed = match &item {
            WorkerItem::Generate(job) => job.events.is_closed(),
            WorkerItem::Embed(job) => job.reply.is_closed(),
        };
        if !closed {
            return Next::Job(Box::new(item));
        }
    }
}

/// Waits up to `timeout` for the next live request during a concurrent arrival burst.
fn next_job_timeout(inbox: &Receiver<WorkerItem>, deadline: Instant) -> Next {
    loop {
        let now = Instant::now();
        let Some(remaining) = deadline.checked_duration_since(now) else {
            return Next::Empty;
        };
        let item = match inbox.recv_timeout(remaining) {
            Ok(item) => item,
            Err(RecvTimeoutError::Timeout) => return Next::Empty,
            Err(RecvTimeoutError::Disconnected) => return Next::Closed,
        };
        let closed = match &item {
            WorkerItem::Generate(job) => job.events.is_closed(),
            WorkerItem::Embed(job) => job.reply.is_closed(),
        };
        if !closed {
            return Next::Job(Box::new(item));
        }
    }
}

pub(super) fn serve_slots(mut engine: SlotEngine, inbox: Receiver<WorkerItem>) {
    const FIRST_COALESCE: Duration = Duration::from_micros(2000);
    const BURST_COALESCE: Duration = Duration::from_micros(1600);
    const MAX_COALESCE: Duration = Duration::from_millis(20);

    let coalesce_enabled = std::env::var_os("PALITO_NO_SLOT_COALESCE").is_none();
    let mut scheduler = Scheduler::new(engine.slots());
    loop {
        let woke_from_idle = scheduler.is_idle();
        let mut admitted = 0usize;
        let mut burst_cap: Option<Instant> = None;
        while scheduler.has_free_slot() {
            let next = if scheduler.is_idle() {
                next_job(&inbox, true)
            } else if woke_from_idle && coalesce_enabled && admitted > 0 {
                // Fast path: check non-blocking first before computing deadlines.
                match next_job(&inbox, false) {
                    Next::Empty => {
                        let cap = *burst_cap.get_or_insert_with(|| Instant::now() + MAX_COALESCE);
                        let gap = if admitted == 1 {
                            FIRST_COALESCE
                        } else {
                            BURST_COALESCE
                        };
                        let deadline = (Instant::now() + gap).min(cap);
                        next_job_timeout(&inbox, deadline)
                    }
                    other => other,
                }
            } else {
                next_job(&inbox, false)
            };
            match next {
                Next::Job(item) => {
                    if let Some(task) = prepare(&mut engine, *item) {
                        scheduler.admit(engine.backend_mut(), task);
                        admitted += 1;
                    }
                }
                Next::Empty => break,
                Next::Closed if scheduler.is_idle() => return,
                Next::Closed => break,
            }
        }
        if scheduler.round(engine.backend_mut()) == Round::DeviceLost {
            scheduler.fail_all(DEVICE_LOST);
            for item in inbox {
                match item {
                    WorkerItem::Generate(job) => {
                        drop(job.permit);
                        let _ = job.events.send(Event::Done(Err(DEVICE_LOST.into())));
                    }
                    WorkerItem::Embed(job) => {
                        drop(job.permit);
                        let _ = job.reply.send(Err(DEVICE_LOST.into()));
                    }
                }
            }
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use palito::engine::GenerationOptions;
    use std::sync::mpsc::sync_channel;
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    fn job(text: &str) -> (WorkerItem, UnboundedReceiver<Event>) {
        let (events, receiver) = unbounded_channel();
        let job = Job {
            prompt: Prompt::Text(text.into()),
            options: GenerationOptions::default(),
            split_reasoning: false,
            events,
            permit: None,
        };
        (WorkerItem::Generate(job), receiver)
    }

    #[test]
    fn queued_request_of_a_gone_client_is_skipped() {
        let (sender, inbox) = sync_channel(2);
        let (gone, receiver) = job("gone");
        drop(receiver);
        let (live, _keep) = job("live");
        sender.send(gone).ok().unwrap();
        sender.send(live).ok().unwrap();
        match next_job(&inbox, false) {
            Next::Job(item) => {
                assert!(matches!(&*item, WorkerItem::Generate(job)
                    if matches!(&job.prompt, Prompt::Text(text) if text == "live")));
            }
            _ => panic!("expected the live request"),
        }
        assert!(matches!(next_job(&inbox, false), Next::Empty));
        drop(sender);
        assert!(matches!(next_job(&inbox, true), Next::Closed));
    }
}
