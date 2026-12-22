//! The worker loop for `--parallel` above 1: one thread owns the device, takes
//! requests from the bounded queue while a slot is free, and gives each active
//! slot a turn. The queue holds only requests that are waiting.

use super::{
    openai,
    reasoning::ReasoningSplitter,
    worker::{
        EmbedJob, Event, Job, PreparedJob, Prompt, ReplyCall, WorkerItem, build_reply, flush_text,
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
    cmp::Reverse,
    rc::Rc,
    sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError},
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, mpsc::UnboundedSender};

const DEVICE_LOST: &str = "the GPU stopped responding; restart the server";
/// Maximum time a request may wait behind higher-prefix requests before LPM
/// promotes it ahead of non-starved arrivals (anti-starvation aging cap).
pub(super) const MAX_LPM_WAIT_MS: u64 = 250;
const MAX_LPM_WAIT: Duration = Duration::from_millis(MAX_LPM_WAIT_MS);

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

    fn can_overlap_decode(&self) -> bool {
        match self {
            Self::Generate(task) => task.run.can_overlap_decode(),
            Self::Embed(_) => false,
        }
    }

    fn overlap_token(&self) -> Option<(i32, u32)> {
        match self {
            Self::Generate(task) => task.run.overlap_token(),
            Self::Embed(_) => None,
        }
    }

    fn prepare_overlap_row(
        &mut self,
        slot: usize,
        position: u32,
    ) -> Result<SampledBatchRow<'_>> {
        match self {
            Self::Generate(task) => task.run.prepare_overlap_row(slot, position),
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

/// Attaches streaming callbacks to an off-thread `PreparedJob` in O(1) on the GPU thread.
fn attach_prepared(job: PreparedJob) -> ServerTask {
    let PreparedJob { prepared, opened, events, permit } = job;
    let shared = Rc::new(RefCell::new(JobEvents {
        events: events.clone(),
        splitter: opened.map(ReasoningSplitter::with_open_close),
        ids: Vec::new(),
    }));
    let run = if prepared.is_tools() {
        prepared.into_tool_run(tool_callback(&shared))
    } else {
        prepared.into_text_run(text_callback(&shared))
    };
    ServerTask::Generate(GenerateTask { run, shared, events, opened, permit })
}

/// Builds the request's run. A request error is answered here, without a slot.
fn prepare(engine: &mut SlotEngine, item: WorkerItem) -> Option<ServerTask> {
    let job = match item {
        WorkerItem::Prepared(prepared) => return Some(attach_prepared(prepared)),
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

fn item_is_closed(item: &WorkerItem) -> bool {
    match item {
        WorkerItem::Generate(job) => job.events.is_closed(),
        WorkerItem::Prepared(job) => job.events.is_closed(),
        WorkerItem::Embed(job) => job.reply.is_closed(),
    }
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
        if !item_is_closed(&item) {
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
        if !item_is_closed(&item) {
            return Next::Job(Box::new(item));
        }
    }
}

struct PendingTask<T> {
    task: T,
    enqueued_at: Instant,
    seq: u64,
}

/// Bounded Longest-Prefix-Match (LPM) admission buffer with anti-starvation aging.
///
/// Requests waiting `>= MAX_LPM_WAIT_MS` are promoted ahead of newer high-prefix
/// arrivals (oldest first). Non-starved requests are ordered by read-only
/// `backend.peek_prefix_len(prompt)` descending, breaking ties in FIFO arrival order.
struct LpmQueue<T: SlotTask> {
    pending: Vec<PendingTask<T>>,
    next_seq: u64,
}

impl<T: SlotTask> LpmQueue<T> {
    fn new() -> Self {
        Self { pending: Vec::new(), next_seq: 0 }
    }

    fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn len(&self) -> usize {
        self.pending.len()
    }

    fn push(&mut self, task: T, now: Instant) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.pending.push(PendingTask { task, enqueued_at: now, seq });
    }

    fn pop_best(&mut self, backend: &dyn SlotBackend, now: Instant) -> Option<T> {
        self.pending.retain(|entry| !entry.task.abandoned());
        if self.pending.is_empty() {
            return None;
        }
        let best_idx = self
            .pending
            .iter()
            .enumerate()
            .max_by_key(|(_, entry)| {
                let wait = now.saturating_duration_since(entry.enqueued_at);
                let starved = wait >= MAX_LPM_WAIT;
                let prefix = if starved {
                    0
                } else {
                    backend.peek_prefix_len(entry.task.prompt())
                };
                (starved, prefix, Reverse(entry.seq))
            })
            .map(|(idx, _)| idx)?;
        Some(self.pending.swap_remove(best_idx).task)
    }

    fn fail_all(&mut self, error: &str) {
        for entry in self.pending.drain(..) {
            entry.task.fail(error.to_owned());
        }
    }
}

/// Default cap on concurrently active decode slots when expert offloading is
/// active (avoids lazy-slot VRAM reclaim and multi-prompt cache thrash).
const AUTO_OFFLOAD_MAX_ACTIVE_DECODE: usize = 1;

fn expert_cache_is_partial() -> bool {
    #[cfg(feature = "cuda")]
    {
        palito::cuda::has_partial_expert_cache()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

fn parse_max_active_decode_env(
    raw: Option<&str>,
    partial_expert_cache: bool,
    max_slots: usize,
) -> (Option<usize>, &'static str) {
    let auto = || {
        if partial_expert_cache && max_slots > AUTO_OFFLOAD_MAX_ACTIVE_DECODE {
            (
                Some(AUTO_OFFLOAD_MAX_ACTIVE_DECODE),
                "auto: partial expert cache",
            )
        } else {
            (None, "unlimited")
        }
    };
    match raw.map(str::trim) {
        None | Some("") | Some("auto") | Some("AUTO") => auto(),
        Some("0") => (None, "PALITO_MAX_ACTIVE_DECODE=0"),
        Some(val) => match val.parse::<usize>() {
            Ok(n) if n > 0 => (Some(n.min(max_slots)), "PALITO_MAX_ACTIVE_DECODE"),
            _ => {
                eprintln!(
                    "palito: ignoring invalid PALITO_MAX_ACTIVE_DECODE={val:?}; \
                     expected non-negative integer or 'auto'"
                );
                auto()
            }
        },
    }
}

pub(super) fn serve_slots(mut engine: SlotEngine, inbox: Receiver<WorkerItem>) {
    const FIRST_COALESCE: Duration = Duration::from_micros(2000);
    const BURST_COALESCE: Duration = Duration::from_micros(1600);
    const MAX_COALESCE: Duration = Duration::from_millis(20);

    let coalesce_enabled = std::env::var_os("PALITO_NO_SLOT_COALESCE").is_none();
    let max_slots = engine.slots();
    let env_cap = std::env::var("PALITO_MAX_ACTIVE_DECODE").ok();
    let (max_active_decode, cap_reason) =
        parse_max_active_decode_env(env_cap.as_deref(), expert_cache_is_partial(), max_slots);
    if let Some(cap) = max_active_decode {
        eprintln!("palito: capping active decode slots to {cap} of {max_slots} ({cap_reason})");
    }
    let mut scheduler = Scheduler::new(max_slots).with_max_active_decode(max_active_decode);
    let admit_cap = scheduler.max_active_slots();
    let mut pending: LpmQueue<ServerTask> = LpmQueue::new();
    let mut inbox_closed = false;

    loop {
        let woke_from_idle = scheduler.is_idle() && pending.is_empty();

        // If completely idle and nothing is pending, block for the first live request.
        if scheduler.is_idle() && pending.is_empty() {
            if inbox_closed {
                return;
            }
            match next_job(&inbox, true) {
                Next::Job(item) => {
                    if let Some(task) = prepare(&mut engine, *item) {
                        pending.push(task, Instant::now());
                    }
                }
                Next::Empty => continue,
                Next::Closed => return,
            }
        }

        // Drain all immediately available items from `inbox` into `pending` so LPM
        // scores across the full waiting queue rather than strict FIFO head.
        if !inbox_closed {
            loop {
                match next_job(&inbox, false) {
                    Next::Job(item) => {
                        if let Some(task) = prepare(&mut engine, *item) {
                            pending.push(task, Instant::now());
                        }
                    }
                    Next::Empty => break,
                    Next::Closed => {
                        inbox_closed = true;
                        break;
                    }
                }
            }
        }

        // Arrival coalescing on idle wakeup: wait briefly for burst peers (including
        // bursts sharing an uncached prefix) so they enter the same batched prefill round.
        if woke_from_idle && coalesce_enabled && !inbox_closed && !pending.is_empty() {
            let mut burst_cap: Option<Instant> = None;
            while pending.len() < admit_cap {
                let next = match next_job(&inbox, false) {
                    Next::Empty => {
                        let cap = *burst_cap.get_or_insert_with(|| Instant::now() + MAX_COALESCE);
                        let gap = if pending.len() == 1 {
                            FIRST_COALESCE
                        } else {
                            BURST_COALESCE
                        };
                        let deadline = (Instant::now() + gap).min(cap);
                        next_job_timeout(&inbox, deadline)
                    }
                    other => other,
                };
                match next {
                    Next::Job(item) => {
                        if let Some(task) = prepare(&mut engine, *item) {
                            pending.push(task, Instant::now());
                        }
                    }
                    Next::Empty => break,
                    Next::Closed => {
                        inbox_closed = true;
                        break;
                    }
                }
            }
        }

        // Admit into free slots in LPM + aging order.
        let admit_now = Instant::now();
        while scheduler.has_free_slot() {
            let Some(task) = pending.pop_best(engine.backend_mut(), admit_now) else {
                break;
            };
            scheduler.admit(engine.backend_mut(), task);
        }

        if scheduler.is_idle() {
            if inbox_closed && pending.is_empty() {
                return;
            }
            continue;
        }

        if scheduler.round(engine.backend_mut()) == Round::DeviceLost {
            scheduler.fail_all(DEVICE_LOST);
            pending.fail_all(DEVICE_LOST);
            for item in inbox {
                match item {
                    WorkerItem::Generate(job) => {
                        drop(job.permit);
                        let _ = job.events.send(Event::Done(Err(DEVICE_LOST.into())));
                    }
                    WorkerItem::Prepared(job) => {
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

    struct MockPrefixBackend {
        prefixes: Vec<(Vec<i32>, usize)>,
        info: palito::backend::ModelInfo,
    }

    impl MockPrefixBackend {
        fn new(prefixes: Vec<(Vec<i32>, usize)>) -> Self {
            Self {
                prefixes,
                info: palito::backend::ModelInfo {
                    backend: "mock".into(),
                    revision: "0".into(),
                    architecture: "mock".into(),
                    tensor_types: Vec::new(),
                    weight_bytes: 0,
                    parameters: 0,
                    context_tokens: 1024,
                    batch_tokens: 256,
                    vocab_tokens: 128,
                    capabilities: palito::backend::Capabilities {
                        token_step: true,
                        chunked_prefill: true,
                    },
                },
            }
        }
    }

    impl palito::backend::Backend for MockPrefixBackend {
        fn info(&self) -> &palito::backend::ModelInfo {
            &self.info
        }
        fn tokenize(&self, _: &str) -> Result<Vec<i32>> {
            Ok(Vec::new())
        }
        fn detokenize(&self, _: &[i32]) -> Result<String> {
            Ok(String::new())
        }
        fn is_eog(&self, id: i32) -> bool {
            id == 0
        }
        fn reset(&mut self) -> Result<()> {
            Ok(())
        }
        fn evaluate(&mut self, _: &[i32], _: u32) -> Result<()> {
            Ok(())
        }
        fn logits(&self) -> Result<&[f32]> {
            Ok(&[])
        }
        fn sample_greedy(&mut self) -> Result<i32> {
            Ok(0)
        }
    }

    impl SlotBackend for MockPrefixBackend {
        fn slot_count(&self) -> usize {
            2
        }
        fn select_slot(&mut self, _: usize) -> Result<()> {
            Ok(())
        }
        fn restorable(&self, _: usize, _: &[i32]) -> usize {
            0
        }
        fn abandon_slot(&mut self, _: usize) -> Result<()> {
            Ok(())
        }
        fn device_alive(&mut self) -> Result<()> {
            Ok(())
        }
        fn peek_prefix_len(&self, prompt: &[i32]) -> usize {
            self.prefixes
                .iter()
                .filter_map(|(prefix, score)| prompt.starts_with(prefix).then_some(*score))
                .max()
                .unwrap_or(0)
        }
    }

    struct DummyLpmTask {
        id: &'static str,
        prompt: Vec<i32>,
        gone: bool,
    }

    impl SlotTask for DummyLpmTask {
        fn prompt(&self) -> &[i32] {
            &self.prompt
        }
        fn abandoned(&self) -> bool {
            self.gone
        }
        fn advance(&mut self, _: &mut dyn SlotBackend, _: bool) -> Result<Advance> {
            Ok(Advance::Finished)
        }
        fn complete(self) {}
        fn fail(self, _: String) {}
    }

    #[test]
    fn lpm_queue_orders_by_longest_prefix_with_fifo_tiebreak() {
        let backend = MockPrefixBackend::new(vec![
            (vec![10, 11], 32),
            (vec![20, 21], 128),
            (vec![30, 31], 64),
        ]);
        let mut queue = LpmQueue::new();
        let t0 = Instant::now();
        queue.push(DummyLpmTask { id: "miss_a", prompt: vec![99, 1], gone: false }, t0);
        queue.push(DummyLpmTask { id: "p32", prompt: vec![10, 11, 12], gone: false }, t0);
        queue.push(DummyLpmTask { id: "p128_first", prompt: vec![20, 21, 1], gone: false }, t0);
        queue.push(DummyLpmTask { id: "p64", prompt: vec![30, 31, 1], gone: false }, t0);
        queue.push(DummyLpmTask { id: "p128_second", prompt: vec![20, 21, 2], gone: false }, t0);
        queue.push(DummyLpmTask { id: "gone", prompt: vec![20, 21, 3], gone: true }, t0);
        queue.push(DummyLpmTask { id: "miss_b", prompt: vec![99, 2], gone: false }, t0);

        let now = t0 + Duration::from_millis(10);
        let mut order = Vec::new();
        while let Some(task) = queue.pop_best(&backend, now) {
            order.push(task.id);
        }
        assert_eq!(
            order,
            ["p128_first", "p128_second", "p64", "p32", "miss_a", "miss_b"]
        );
    }

    #[test]
    fn lpm_queue_promotes_starved_requests_after_max_lpm_wait_ms() {
        let backend = MockPrefixBackend::new(vec![(vec![20, 21], 512)]);
        let mut queue = LpmQueue::new();
        let t0 = Instant::now();
        // Low-prefix task arrives at t0.
        queue.push(DummyLpmTask { id: "old_miss", prompt: vec![1, 2, 3], gone: false }, t0);
        // Second low-prefix task arrives 10ms later.
        queue.push(
            DummyLpmTask { id: "second_old_miss", prompt: vec![4, 5, 6], gone: false },
            t0 + Duration::from_millis(10),
        );
        // Fresh high-prefix task arrives at t0 + 240ms.
        queue.push(
            DummyLpmTask { id: "fresh_hit", prompt: vec![20, 21, 22], gone: false },
            t0 + Duration::from_millis(240),
        );

        // At t0 + 200ms (< 250ms), fresh_hit has not arrived yet or if checked at 245ms it wins.
        let before_cap = t0 + Duration::from_millis(MAX_LPM_WAIT_MS - 1);
        // Peek behavior at 249ms: fresh_hit would win. Let's test exact promotion at 250ms!
        let at_cap = t0 + Duration::from_millis(MAX_LPM_WAIT_MS);
        // old_miss has waited 250ms (>= MAX_LPM_WAIT_MS) -> promoted ahead of fresh_hit (512)!
        assert_eq!(queue.pop_best(&backend, at_cap).unwrap().id, "old_miss");
        // second_old_miss has waited only 240ms (< 250ms) -> fresh_hit (512) wins next!
        assert_eq!(queue.pop_best(&backend, at_cap).unwrap().id, "fresh_hit");
        // Finally second_old_miss is popped.
        assert_eq!(queue.pop_best(&backend, before_cap).unwrap().id, "second_old_miss");
        assert!(queue.pop_best(&backend, at_cap).is_none());
    }

    #[test]
    fn parse_max_active_decode_respects_auto_override_and_zero() {
        // Offloaded model defaults to 1 when max_slots > 1; cached model stays unlimited.
        assert_eq!(parse_max_active_decode_env(None, true, 8).0, Some(1));
        assert_eq!(parse_max_active_decode_env(Some(""), true, 8).0, Some(1));
        assert_eq!(parse_max_active_decode_env(Some("auto"), true, 8).0, Some(1));
        assert_eq!(parse_max_active_decode_env(None, true, 2).0, Some(1));
        assert_eq!(parse_max_active_decode_env(None, true, 1).0, None);
        assert_eq!(parse_max_active_decode_env(None, false, 8).0, None);
        // Explicit 0 disables the cap even when offloaded.
        assert_eq!(parse_max_active_decode_env(Some("0"), true, 8).0, None);
        // Explicit positive integer overrides auto and clamps to max_slots.
        assert_eq!(parse_max_active_decode_env(Some("4"), false, 8).0, Some(4));
        assert_eq!(parse_max_active_decode_env(Some("16"), true, 8).0, Some(8));
        // Invalid values fall back to auto.
        assert_eq!(parse_max_active_decode_env(Some("bogus"), true, 8).0, Some(1));
        assert_eq!(parse_max_active_decode_env(Some("bogus"), false, 8).0, None);
    }
}
