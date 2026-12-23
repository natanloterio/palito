use super::*;
use crate::{
    Error,
    backend::{Backend, Capabilities, ModelInfo},
};
use std::{cell::RefCell, rc::Rc};

#[derive(Default)]
struct FakeDevice {
    selected: Vec<usize>,
    abandoned: Vec<usize>,
    restorable: Vec<usize>,
    dead: bool,
    batch_capacity: usize,
    batches: Vec<Vec<BatchRow>>,
    batch_fails: bool,
    prompt_capacity: usize,
    /// Per batched prompt step: (slot, position, tokens) of each row.
    prompt_batches: Vec<Vec<(usize, u32, usize)>>,
}

struct FakeBackend {
    info: ModelInfo,
    device: FakeDevice,
    slots: usize,
}

fn backend(slots: usize) -> FakeBackend {
    FakeBackend {
        info: ModelInfo {
            backend: "test".into(),
            revision: "test".into(),
            architecture: "test".into(),
            tensor_types: vec![],
            weight_bytes: 0,
            parameters: 0,
            context_tokens: 64,
            batch_tokens: 8,
            vocab_tokens: 32,
            capabilities: Capabilities { token_step: true, chunked_prefill: true },
        },
        device: FakeDevice { restorable: vec![0; slots], ..FakeDevice::default() },
        slots,
    }
}

impl Backend for FakeBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn tokenize(&self, _: &str) -> Result<Vec<i32>> {
        Ok(vec![])
    }
    fn detokenize(&self, _: &[i32]) -> Result<String> {
        Ok(String::new())
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn evaluate(&mut self, _: &[i32], _: u32) -> Result<()> {
        Ok(())
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        Ok(0)
    }
    fn is_eog(&self, _: i32) -> bool {
        false
    }
}

impl SlotBackend for FakeBackend {
    fn slot_count(&self) -> usize {
        self.slots
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.device.selected.push(slot);
        Ok(())
    }
    fn restorable(&self, slot: usize, _: &[i32]) -> usize {
        self.device.restorable[slot]
    }
    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        self.device.abandoned.push(slot);
        Ok(())
    }
    fn device_alive(&mut self) -> Result<()> {
        if self.device.dead {
            Err(Error::Backend("device lost".into()))
        } else {
            Ok(())
        }
    }
    fn batch_capacity(&self) -> usize {
        self.device.batch_capacity
    }
    fn decode_batch(&mut self, rows: &[BatchRow]) -> Result<Vec<i32>> {
        self.device.batches.push(rows.to_vec());
        if self.device.batch_fails {
            return Err(Error::Backend("batch failed".into()));
        }
        Ok(rows.iter().map(|row| row.token + 1).collect())
    }
    fn prompt_batch_capacity(&self) -> usize {
        self.device.prompt_capacity
    }
    fn prefill_batch(&mut self, rows: &[PromptRow]) -> Result<Vec<i32>> {
        self.device
            .prompt_batches
            .push(rows.iter().map(|r| (r.slot, r.position, r.tokens.len())).collect());
        Ok(rows.iter().map(|r| r.tokens.len() as i32).collect())
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Seen {
    Advanced(&'static str, bool),
    Completed(&'static str),
    Failed(&'static str),
    Batched(&'static str, i32),
    Prompted(&'static str, i32),
}

type Log = Rc<RefCell<Vec<Seen>>>;

struct Task {
    name: &'static str,
    steps: usize,
    gone: Rc<RefCell<bool>>,
    error: Option<fn() -> Error>,
    log: Log,
    /// The token a batched step would evaluate; None when the task never batches.
    batch: Option<i32>,
    /// The last prompt chunk a batched prompt step would evaluate (at position 5).
    chunk: Option<Vec<i32>>,
}

impl Task {
    fn new(name: &'static str, steps: usize, log: &Log) -> Self {
        Self {
            name,
            steps,
            gone: Rc::default(),
            error: None,
            log: log.clone(),
            batch: None,
            chunk: None,
        }
    }

    fn prompting(name: &'static str, steps: usize, chunk: usize, log: &Log) -> Self {
        Self { chunk: Some(vec![1; chunk]), ..Self::new(name, steps, log) }
    }

    fn batching(name: &'static str, steps: usize, token: i32, log: &Log) -> Self {
        Self { batch: Some(token), ..Self::new(name, steps, log) }
    }
}

impl SlotTask for Task {
    fn prompt(&self) -> &[i32] {
        &[]
    }
    fn abandoned(&self) -> bool {
        *self.gone.borrow()
    }
    fn advance(&mut self, _: &mut dyn SlotBackend, alone: bool) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Advanced(self.name, alone));
        if let Some(error) = self.error {
            return Err(error());
        }
        self.steps -= 1;
        Ok(if self.steps == 0 { Advance::Finished } else { Advance::Working })
    }
    fn complete(self) {
        self.log.borrow_mut().push(Seen::Completed(self.name));
    }
    fn fail(self, _: String) {
        self.log.borrow_mut().push(Seen::Failed(self.name));
    }
    fn batch_token(&self) -> Option<(i32, u32)> {
        self.batch.map(|token| (token, 10))
    }
    fn wants_prompt_batch(&self) -> bool {
        self.chunk.is_some()
    }
    fn open_prompt(&mut self, _: &mut dyn SlotBackend) -> Result<Option<usize>> {
        Ok(self.chunk.as_ref().map(Vec::len))
    }
    fn prompt_rest(&self) -> Option<(u32, &[i32])> {
        self.chunk.as_deref().map(|chunk| (5, chunk))
    }
    fn accept_prompt_batched(&mut self, _: &mut dyn SlotBackend, token: i32) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Prompted(self.name, token));
        self.chunk = None;
        self.steps -= 1;
        Ok(if self.steps == 0 { Advance::Finished } else { Advance::Working })
    }
    fn accept_batched(&mut self, token: i32) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Batched(self.name, token));
        self.batch = Some(token);
        self.steps -= 1;
        Ok(if self.steps == 0 { Advance::Finished } else { Advance::Working })
    }
}

fn outcomes(log: &Log) -> Vec<Seen> {
    log.borrow()
        .iter()
        .filter(|seen| !matches!(seen, Seen::Advanced(..) | Seen::Batched(..) | Seen::Prompted(..)))
        .cloned()
        .collect()
}

#[test]
fn gives_one_turn_per_active_slot_in_order() {
    let log = Log::default();
    let mut device = backend(3);
    let mut scheduler = Scheduler::new(3);
    for name in ["a", "b", "c"] {
        scheduler.admit(&device, Task::new(name, 9, &log));
    }
    scheduler.round(&mut device);
    scheduler.round(&mut device);
    assert_eq!(device.device.selected, [0, 1, 2, 0, 1, 2]);
}

#[test]
fn short_task_finishes_before_a_long_one() {
    let log = Log::default();
    let mut device = backend(2);
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::new("long", 100, &log));
    scheduler.admit(&device, Task::new("short", 4, &log));
    while !scheduler.is_idle() {
        scheduler.round(&mut device);
    }
    assert_eq!(outcomes(&log), [Seen::Completed("short"), Seen::Completed("long")]);
}

#[test]
fn lone_task_runs_with_alone_true() {
    let log = Log::default();
    let mut device = backend(2);
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::new("a", 9, &log));
    scheduler.round(&mut device);
    scheduler.admit(&device, Task::new("b", 9, &log));
    scheduler.round(&mut device);
    assert_eq!(
        *log.borrow(),
        [
            Seen::Advanced("a", true),
            Seen::Advanced("a", false),
            Seen::Advanced("b", false)
        ]
    );
}

#[test]
fn admit_prefers_the_slot_with_the_longest_prefix() {
    let log = Log::default();
    let mut device = backend(3);
    device.device.restorable = vec![0, 512, 0];
    let mut scheduler = Scheduler::new(3);
    scheduler.admit(&device, Task::new("a", 9, &log));
    scheduler.round(&mut device);
    assert_eq!(device.device.selected, [1]);
}

#[test]
fn a_tie_goes_to_the_least_recently_used_slot() {
    let log = Log::default();
    let mut device = backend(2);
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::new("first", 1, &log));
    scheduler.round(&mut device);
    device.device.selected.clear();
    scheduler.admit(&device, Task::new("second", 1, &log));
    scheduler.round(&mut device);
    assert_eq!(device.device.selected, [1]);
}

#[test]
fn abandoned_task_frees_its_slot_without_advancing() {
    let log = Log::default();
    let mut device = backend(1);
    let mut scheduler = Scheduler::new(1);
    let task = Task::new("a", 9, &log);
    let gone = task.gone.clone();
    scheduler.admit(&device, task);
    assert!(!scheduler.has_free_slot());
    *gone.borrow_mut() = true;
    scheduler.round(&mut device);
    assert!(scheduler.has_free_slot());
    assert!(log.borrow().is_empty());
    assert!(device.device.selected.is_empty());
    assert!(device.device.abandoned.is_empty(), "its prefix stays reusable");
}

#[test]
fn request_error_ends_only_that_task() {
    let log = Log::default();
    let mut device = backend(2);
    let mut scheduler = Scheduler::new(2);
    let mut bad = Task::new("bad", 9, &log);
    bad.error = Some(|| Error::Invalid("no token allowed".into()));
    scheduler.admit(&device, bad);
    scheduler.admit(&device, Task::new("good", 2, &log));
    assert!(matches!(scheduler.round(&mut device), Round::Ran));
    assert_eq!(device.device.abandoned, [0]);
    while !scheduler.is_idle() {
        scheduler.round(&mut device);
    }
    assert_eq!(outcomes(&log), [Seen::Failed("bad"), Seen::Completed("good")]);
}

#[test]
fn backend_error_with_a_live_device_keeps_the_others() {
    let log = Log::default();
    let mut device = backend(2);
    let mut scheduler = Scheduler::new(2);
    let mut bad = Task::new("bad", 9, &log);
    bad.error = Some(|| Error::Backend("nonfinite logits".into()));
    scheduler.admit(&device, bad);
    scheduler.admit(&device, Task::new("good", 1, &log));
    assert!(matches!(scheduler.round(&mut device), Round::Ran));
    assert_eq!(outcomes(&log), [Seen::Failed("bad"), Seen::Completed("good")]);
}

#[test]
fn lost_device_is_reported() {
    let log = Log::default();
    let mut device = backend(2);
    device.device.dead = true;
    let mut scheduler = Scheduler::new(2);
    let mut bad = Task::new("bad", 9, &log);
    bad.error = Some(|| Error::Backend("device lost".into()));
    scheduler.admit(&device, bad);
    scheduler.admit(&device, Task::new("other", 9, &log));
    assert!(matches!(scheduler.round(&mut device), Round::DeviceLost));
}

#[test]
fn fail_all_reaches_every_active_task() {
    let log = Log::default();
    let device = backend(2);
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::new("a", 9, &log));
    scheduler.admit(&device, Task::new("b", 9, &log));
    scheduler.fail_all("device lost");
    assert!(scheduler.is_idle());
    assert_eq!(outcomes(&log), [Seen::Failed("a"), Seen::Failed("b")]);
}

#[test]
fn an_idle_scheduler_reports_idle() {
    let mut device = backend(1);
    let mut scheduler = Scheduler::<Task>::new(1);
    assert!(matches!(scheduler.round(&mut device), Round::Idle));
}

#[test]
fn batchable_tasks_share_one_step_and_skip_their_turns() {
    let log = Log::default();
    let mut device = backend(4);
    device.device.batch_capacity = 2;
    let mut scheduler = Scheduler::new(4);
    scheduler.admit(&device, Task::batching("a", 9, 1, &log));
    scheduler.admit(&device, Task::batching("b", 9, 5, &log));
    scheduler.admit(&device, Task::batching("c", 9, 7, &log));
    scheduler.admit(&device, Task::new("d", 9, &log));
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    let row = |slot, token| BatchRow { slot, token, position: 10 };
    // Capacity 2: a and b batch; c, alone in its chunk, takes a turn like d.
    assert_eq!(device.device.batches, [vec![row(0, 1), row(1, 5)]]);
    assert_eq!(device.device.selected, [2, 3]);
    assert_eq!(
        *log.borrow(),
        [
            Seen::Batched("a", 2),
            Seen::Batched("b", 6),
            Seen::Advanced("c", false),
            Seen::Advanced("d", false)
        ]
    );
    // The next step continues from the batched tokens.
    scheduler.round(&mut device);
    assert_eq!(device.device.batches[1], [row(0, 2), row(1, 6)]);
}

#[test]
fn a_batched_task_completes_when_its_steps_run_out() {
    let log = Log::default();
    let mut device = backend(2);
    device.device.batch_capacity = 4;
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::batching("a", 1, 0, &log));
    scheduler.admit(&device, Task::batching("b", 2, 0, &log));
    scheduler.round(&mut device);
    assert_eq!(outcomes(&log), [Seen::Completed("a")]);
    scheduler.round(&mut device);
    assert_eq!(outcomes(&log), [Seen::Completed("a"), Seen::Completed("b")]);
    assert!(scheduler.is_idle());
    // b ran its second step alone: a single task is never batched.
    assert_eq!(device.device.batches.len(), 1);
    assert_eq!(device.device.selected, [1]);
}

#[test]
fn a_failed_batch_fails_and_resets_its_tasks_only() {
    let log = Log::default();
    let mut device = backend(3);
    device.device.batch_capacity = 4;
    device.device.batch_fails = true;
    let mut scheduler = Scheduler::new(3);
    scheduler.admit(&device, Task::batching("a", 9, 0, &log));
    scheduler.admit(&device, Task::new("b", 9, &log));
    scheduler.admit(&device, Task::batching("c", 9, 0, &log));
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(outcomes(&log), [Seen::Failed("a"), Seen::Failed("c")]);
    assert_eq!(device.device.abandoned, [0, 2]);
    assert_eq!(device.device.selected, [1]);
}

#[test]
fn a_failed_batch_on_a_lost_device_stops_the_round() {
    let log = Log::default();
    let mut device = backend(2);
    device.device.batch_capacity = 2;
    device.device.batch_fails = true;
    device.device.dead = true;
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::batching("a", 9, 0, &log));
    scheduler.admit(&device, Task::batching("b", 9, 0, &log));
    assert_eq!(scheduler.round(&mut device), Round::DeviceLost);
}

#[test]
fn without_batch_capacity_every_task_takes_its_turn() {
    let log = Log::default();
    let mut device = backend(2);
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::batching("a", 9, 0, &log));
    scheduler.admit(&device, Task::batching("b", 9, 0, &log));
    scheduler.round(&mut device);
    assert!(device.device.batches.is_empty());
    assert_eq!(device.device.selected, [0, 1]);
}

#[test]
fn last_prompt_chunks_share_one_batched_step() {
    let log = Log::default();
    let mut device = backend(3);
    device.device.prompt_capacity = 8;
    let mut scheduler = Scheduler::new(3);
    scheduler.admit(&device, Task::prompting("a", 9, 3, &log));
    scheduler.admit(&device, Task::new("b", 9, &log));
    scheduler.admit(&device, Task::prompting("c", 9, 4, &log));
    scheduler.round(&mut device);
    assert_eq!(device.device.prompt_batches, [vec![(0, 5, 3), (2, 5, 4)]]);
    let log = log.borrow();
    assert!(log.contains(&Seen::Prompted("a", 3)) && log.contains(&Seen::Prompted("c", 4)));
    // The prompted tasks had their turn; only b advanced alone.
    assert_eq!(log.iter().filter(|s| matches!(s, Seen::Advanced(..))).count(), 1);
}

#[test]
fn prompt_chunks_past_the_capacity_take_their_own_turns() {
    let log = Log::default();
    let mut device = backend(2);
    device.device.prompt_capacity = 4;
    let mut scheduler = Scheduler::new(2);
    scheduler.admit(&device, Task::prompting("a", 9, 3, &log));
    scheduler.admit(&device, Task::prompting("b", 9, 3, &log));
    scheduler.round(&mut device);
    assert!(device.device.prompt_batches.is_empty());
    assert_eq!(log.borrow().iter().filter(|s| matches!(s, Seen::Advanced(..))).count(), 2);
}

struct ChunkDevice {
    inner: FakeBackend,
    chunk_batches: Vec<Vec<(usize, u32, usize, bool)>>,
    embed_batches: Vec<usize>,
}

impl ChunkDevice {
    fn new(slots: usize, prompt_capacity: usize, batch_capacity: usize) -> Self {
        let mut inner = backend(slots);
        inner.device.prompt_capacity = prompt_capacity;
        inner.device.batch_capacity = batch_capacity;
        Self {
            inner,
            chunk_batches: Vec::new(),
            embed_batches: Vec::new(),
        }
    }
}

impl Backend for ChunkDevice {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }
    fn tokenize(&self, s: &str) -> Result<Vec<i32>> {
        self.inner.tokenize(s)
    }
    fn detokenize(&self, t: &[i32]) -> Result<String> {
        self.inner.detokenize(t)
    }
    fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }
    fn evaluate(&mut self, t: &[i32], p: u32) -> Result<()> {
        self.inner.evaluate(t, p)
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        self.inner.sample_greedy()
    }
    fn is_eog(&self, t: i32) -> bool {
        self.inner.is_eog(t)
    }
    fn embed_batch(&mut self, inputs: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        self.embed_batches.push(inputs.len());
        Ok(inputs.iter().map(|inp| vec![inp.len() as f32]).collect())
    }
}

impl SlotBackend for ChunkDevice {
    fn slot_count(&self) -> usize {
        self.inner.slot_count()
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.inner.select_slot(slot)
    }
    fn restorable(&self, slot: usize, p: &[i32]) -> usize {
        self.inner.restorable(slot, p)
    }
    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        self.inner.abandon_slot(slot)
    }
    fn device_alive(&mut self) -> Result<()> {
        self.inner.device_alive()
    }
    fn batch_capacity(&self) -> usize {
        self.inner.batch_capacity()
    }
    fn decode_batch(&mut self, rows: &[BatchRow]) -> Result<Vec<i32>> {
        self.inner.decode_batch(rows)
    }
    fn prompt_batch_capacity(&self) -> usize {
        self.inner.prompt_batch_capacity()
    }
    fn supports_prompt_chunks(&self) -> bool {
        true
    }
    fn prefill_chunks(&mut self, chunks: &[PromptChunk]) -> Result<Vec<Option<i32>>> {
        self.chunk_batches.push(
            chunks
                .iter()
                .map(|c| (c.slot, c.position, c.tokens.len(), c.sample))
                .collect(),
        );
        Ok(chunks
            .iter()
            .map(|c| c.sample.then_some(c.tokens.len() as i32))
            .collect())
    }
}

struct MultiChunkTask {
    name: &'static str,
    chunks: Vec<Vec<i32>>,
    cursor: usize,
    decode_tok: Option<i32>,
    decode_left: usize,
    embeds: Option<Vec<Vec<i32>>>,
    log: Log,
}

impl SlotTask for MultiChunkTask {
    fn prompt(&self) -> &[i32] {
        &[]
    }
    fn abandoned(&self) -> bool {
        false
    }
    fn advance(&mut self, _: &mut dyn SlotBackend, alone: bool) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Advanced(self.name, alone));
        Ok(Advance::Finished)
    }
    fn complete(self) {
        self.log.borrow_mut().push(Seen::Completed(self.name));
    }
    fn fail(self, _: String) {
        self.log.borrow_mut().push(Seen::Failed(self.name));
    }
    fn batch_token(&self) -> Option<(i32, u32)> {
        self.decode_tok.map(|t| (t, 16))
    }
    fn accept_batched(&mut self, token: i32) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Batched(self.name, token));
        self.decode_tok = Some(token);
        self.decode_left -= 1;
        Ok(if self.decode_left == 0 { Advance::Finished } else { Advance::Working })
    }
    fn wants_prompt_batch(&self) -> bool {
        self.cursor < self.chunks.len()
    }
    fn open_prompt_slot(&mut self, _: &mut dyn SlotBackend, _: usize, _: bool) -> Result<Option<usize>> {
        Ok(self.chunks.get(self.cursor).map(Vec::len))
    }
    fn prompt_chunk(&self, _: bool) -> Option<(u32, &[i32], bool)> {
        let chunk = self.chunks.get(self.cursor)?;
        let pos = (self.cursor * 4) as u32;
        let last = self.cursor + 1 == self.chunks.len();
        Some((pos, chunk, last))
    }
    fn accept_prompt_chunk(
        &mut self,
        _: &mut dyn SlotBackend,
        _: usize,
        _: bool,
        token: Option<i32>,
    ) -> Result<Advance> {
        self.cursor += 1;
        if let Some(tok) = token {
            self.log.borrow_mut().push(Seen::Prompted(self.name, tok));
            self.decode_tok = Some(tok);
        }
        Ok(Advance::Working)
    }
    fn embed_inputs(&self) -> Option<&[Vec<i32>]> {
        self.embeds.as_deref()
    }
    fn accept_embedded(&mut self, vectors: Vec<Vec<f32>>) -> Result<Advance> {
        assert_eq!(vectors.len(), self.embeds.as_ref().unwrap().len());
        self.embeds = None;
        Ok(Advance::Finished)
    }
}

#[test]
fn intermediate_and_multi_group_prompt_chunks_interleave_with_batched_decode() {
    let log = Log::default();
    let mut device = ChunkDevice::new(4, 8, 4);
    let mut scheduler = Scheduler::new(4);
    for name in ["a", "b", "c", "d"] {
        scheduler.admit(
            &device,
            MultiChunkTask {
                name,
                chunks: vec![vec![1; 4], vec![2; 3]],
                cursor: 0,
                decode_tok: None,
                decode_left: 1,
                embeds: None,
                log: log.clone(),
            },
        );
    }
    while !scheduler.is_idle() {
        assert_eq!(scheduler.round(&mut device), Round::Ran);
    }
    // Every chunk (both sample=false intermediate and sample=true final) batched via prefill_chunks;
    // zero fallback single-slot turns.
    assert!(!log.borrow().iter().any(|s| matches!(s, Seen::Advanced(..))));
    assert!(device.chunk_batches.iter().any(|b| b.iter().any(|r| !r.3)));
    assert!(device.chunk_batches.iter().any(|b| b.iter().any(|r| r.3)));
    assert_eq!(outcomes(&log).len(), 4);
}

#[test]
fn concurrent_embedding_tasks_share_one_embed_batch_pass() {
    let log = Log::default();
    let mut device = ChunkDevice::new(3, 8, 4);
    let mut scheduler = Scheduler::new(3);
    scheduler.admit(
        &device,
        MultiChunkTask {
            name: "e1",
            chunks: vec![],
            cursor: 0,
            decode_tok: None,
            decode_left: 0,
            embeds: Some(vec![vec![1, 2], vec![3, 4, 5]]),
            log: log.clone(),
        },
    );
    scheduler.admit(
        &device,
        MultiChunkTask {
            name: "e2",
            chunks: vec![],
            cursor: 0,
            decode_tok: None,
            decode_left: 0,
            embeds: Some(vec![vec![6]]),
            log: log.clone(),
        },
    );
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert!(scheduler.is_idle());
    assert_eq!(device.embed_batches, [3]);
    assert_eq!(outcomes(&log), [Seen::Completed("e1"), Seen::Completed("e2")]);
}

#[derive(Clone, Debug, PartialEq)]
enum RecordedSampleKind {
    Greedy,
    DeviceNoMask,
    DeviceWithMask(Vec<u32>),
    HostLogits,
}

struct SampledDevice {
    inner: FakeBackend,
    supports_sampled: bool,
    supports_chunks: bool,
    sampled_batches: Vec<Vec<(usize, i32, u32, RecordedSampleKind)>>,
    greedy_prompt_chunks: Vec<Vec<(usize, u32, usize, bool)>>,
    sampled_prompt_chunks: Vec<Vec<(usize, u32, usize, Option<RecordedSampleKind>)>>,
}

impl SampledDevice {
    fn new(slots: usize, batch_capacity: usize) -> Self {
        let mut inner = backend(slots);
        inner.device.batch_capacity = batch_capacity;
        Self {
            inner,
            supports_sampled: true,
            supports_chunks: false,
            sampled_batches: Vec::new(),
            greedy_prompt_chunks: Vec::new(),
            sampled_prompt_chunks: Vec::new(),
        }
    }

    fn with_prompt_chunks(slots: usize, batch_capacity: usize, prompt_capacity: usize) -> Self {
        let mut dev = Self::new(slots, batch_capacity);
        dev.inner.device.prompt_capacity = prompt_capacity;
        dev.supports_chunks = true;
        dev
    }
}

impl Backend for SampledDevice {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }
    fn logits(&self) -> Result<&[f32]> {
        Ok(&[0.0; 32])
    }
    fn tokenize(&self, s: &str) -> Result<Vec<i32>> {
        self.inner.tokenize(s)
    }
    fn detokenize(&self, t: &[i32]) -> Result<String> {
        self.inner.detokenize(t)
    }
    fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }
    fn evaluate(&mut self, t: &[i32], p: u32) -> Result<()> {
        self.inner.evaluate(t, p)
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        Ok(2)
    }
    fn is_eog(&self, t: i32) -> bool {
        self.inner.is_eog(t)
    }
}

impl SlotBackend for SampledDevice {
    fn slot_count(&self) -> usize {
        self.inner.slot_count()
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.inner.select_slot(slot)
    }
    fn restorable(&self, slot: usize, p: &[i32]) -> usize {
        self.inner.restorable(slot, p)
    }
    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        self.inner.abandon_slot(slot)
    }
    fn device_alive(&mut self) -> Result<()> {
        self.inner.device_alive()
    }
    fn batch_capacity(&self) -> usize {
        self.inner.batch_capacity()
    }
    fn decode_batch(&mut self, rows: &[BatchRow]) -> Result<Vec<i32>> {
        self.inner.decode_batch(rows)
    }
    fn supports_sampled_batch(&self) -> bool {
        self.supports_sampled
    }
    fn decode_batch_sampled(&mut self, rows: &[SampledBatchRow<'_>]) -> Result<Vec<BatchOutput>> {
        let mut recorded = Vec::with_capacity(rows.len());
        let mut outputs = Vec::with_capacity(rows.len());
        for row in rows {
            let kind = match row.sample {
                RowSample::Greedy => RecordedSampleKind::Greedy,
                RowSample::Device { mask: None, .. } => RecordedSampleKind::DeviceNoMask,
                RowSample::Device { mask: Some(m), .. } => {
                    RecordedSampleKind::DeviceWithMask(m.to_vec())
                }
                RowSample::HostLogits => RecordedSampleKind::HostLogits,
            };
            recorded.push((row.slot, row.token, row.position, kind));
            match row.sample {
                RowSample::HostLogits => {
                    let mut logits = vec![0.0f32; self.inner.info.vocab_tokens as usize];
                    logits[11] = 10.0;
                    outputs.push(BatchOutput::Logits(logits));
                }
                RowSample::Greedy | RowSample::Device { .. } => {
                    outputs.push(BatchOutput::Token(row.token + 1));
                }
            }
        }
        self.sampled_batches.push(recorded);
        Ok(outputs)
    }
    fn prompt_batch_capacity(&self) -> usize {
        self.inner.prompt_batch_capacity()
    }
    fn supports_prompt_chunks(&self) -> bool {
        self.supports_chunks
    }
    fn prefill_chunks(&mut self, chunks: &[PromptChunk]) -> Result<Vec<Option<i32>>> {
        self.greedy_prompt_chunks.push(
            chunks
                .iter()
                .map(|c| (c.slot, c.position, c.tokens.len(), c.sample))
                .collect(),
        );
        Ok(chunks
            .iter()
            .map(|c| c.sample.then_some(*c.tokens.last().unwrap() + 1))
            .collect())
    }
    fn prefill_chunks_sampled(
        &mut self,
        chunks: &[super::super::SampledPromptChunk<'_>],
    ) -> Result<Vec<Option<BatchOutput>>> {
        let mut recorded = Vec::with_capacity(chunks.len());
        let mut outputs = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let kind = chunk.sample.map(|s| match s {
                RowSample::Greedy => RecordedSampleKind::Greedy,
                RowSample::Device { mask: None, .. } => RecordedSampleKind::DeviceNoMask,
                RowSample::Device { mask: Some(m), .. } => {
                    RecordedSampleKind::DeviceWithMask(m.to_vec())
                }
                RowSample::HostLogits => RecordedSampleKind::HostLogits,
            });
            recorded.push((chunk.slot, chunk.position, chunk.tokens.len(), kind));
            match chunk.sample {
                None => outputs.push(None),
                Some(RowSample::HostLogits) => {
                    let mut logits = vec![0.0f32; self.inner.info.vocab_tokens as usize];
                    logits[11] = 10.0;
                    outputs.push(Some(BatchOutput::Logits(logits)));
                }
                Some(RowSample::Greedy | RowSample::Device { .. }) => {
                    outputs.push(Some(BatchOutput::Token(*chunk.tokens.last().unwrap() + 1)));
                }
            }
        }
        self.sampled_prompt_chunks.push(recorded);
        Ok(outputs)
    }
}

struct RunTask {
    name: &'static str,
    run: super::super::SlotRun,
    gone: Rc<RefCell<bool>>,
    log: Log,
}

impl SlotTask for RunTask {
    fn prompt(&self) -> &[i32] {
        self.run.prompt()
    }
    fn abandoned(&self) -> bool {
        *self.gone.borrow()
    }
    fn advance(&mut self, backend: &mut dyn SlotBackend, alone: bool) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Advanced(self.name, alone));
        self.run.advance(backend, alone)
    }
    fn batch_token(&self) -> Option<(i32, u32)> {
        self.run.batch_token()
    }
    fn accept_batched(&mut self, token: i32) -> Result<Advance> {
        self.log.borrow_mut().push(Seen::Batched(self.name, token));
        self.run.accept_batched(token)
    }
    fn can_batch_sampled(&self) -> bool {
        self.run.can_batch_sampled()
    }
    fn prepare_sampled_row(
        &mut self,
        slot: usize,
        vocab_tokens: usize,
    ) -> Result<SampledBatchRow<'_>> {
        self.run.prepare_sampled_row(slot, vocab_tokens)
    }
    fn accept_sampled_batch(&mut self, output: BatchOutput) -> Result<Advance> {
        let tok = match &output {
            BatchOutput::Token(t) => *t,
            BatchOutput::Logits(_) => -1,
        };
        self.log.borrow_mut().push(Seen::Batched(self.name, tok));
        self.run.accept_sampled_batch(output)
    }
    fn can_overlap_decode(&self) -> bool {
        self.run.can_overlap_decode()
    }
    fn overlap_token(&self) -> Option<(i32, u32)> {
        self.run.overlap_token()
    }
    fn prepare_overlap_row(&mut self, slot: usize, position: u32) -> Result<SampledBatchRow<'_>> {
        self.run.prepare_overlap_row(slot, position)
    }
    fn wants_prompt_batch(&self) -> bool {
        self.run.wants_prompt_batch()
    }
    fn prompt_batch_is_greedy(&self) -> bool {
        self.run.prompt_batch_is_greedy()
    }
    fn open_prompt_slot(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
    ) -> Result<Option<usize>> {
        self.run.open_prompt_slot(backend, slot, allow_intermediate)
    }
    fn prompt_chunk(&self, allow_intermediate: bool) -> Option<(u32, &[i32], bool)> {
        self.run.prompt_chunk(allow_intermediate)
    }
    fn accept_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        token: Option<i32>,
    ) -> Result<Advance> {
        if let Some(t) = token {
            self.log.borrow_mut().push(Seen::Prompted(self.name, t));
        }
        self.run.accept_prompt_chunk(backend, slot, allow_intermediate, token)
    }
    fn prepare_sampled_prompt_chunk(
        &mut self,
        slot: usize,
        allow_intermediate: bool,
        vocab_tokens: usize,
    ) -> Result<SampledPromptChunk<'_>> {
        self.run
            .prepare_sampled_prompt_chunk(slot, allow_intermediate, vocab_tokens)
    }
    fn accept_sampled_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        output: Option<BatchOutput>,
    ) -> Result<Advance> {
        if let Some(ref out) = output {
            let tok = match out {
                BatchOutput::Token(t) => *t,
                BatchOutput::Logits(_) => -1,
            };
            self.log.borrow_mut().push(Seen::Prompted(self.name, tok));
        }
        self.run
            .accept_sampled_prompt_chunk(backend, slot, allow_intermediate, output)
    }
    fn complete(self) {
        self.log.borrow_mut().push(Seen::Completed(self.name));
    }
    fn fail(self, _: String) {
        self.log.borrow_mut().push(Seen::Failed(self.name));
    }
}

struct TestReplyOutput {
    tokens: Rc<RefCell<Vec<i32>>>,
}

impl crate::engine::ReplyOutput for TestReplyOutput {
    fn token(&mut self, token: i32) -> Result<()> {
        self.tokens.borrow_mut().push(token);
        Ok(())
    }
    fn drain(&mut self) -> Result<()> {
        Ok(())
    }
    fn finish(self: Box<Self>, _: Option<crate::engine::RunStats>) -> Result<crate::engine::SlotReply> {
        Ok(crate::engine::SlotReply::Text(crate::engine::Completion {
            text: String::new(),
            finish_reason: crate::engine::FinishReason::Stop,
            stop_sequence: None,
            prompt_tokens: 0,
            cached_tokens: 0,
            generated_tokens: self.tokens.borrow().len(),
            ttft_ns: 0,
            tokens_per_second: 0.0,
        }))
    }
}

struct FakeGrammarConstraint {
    mask: Vec<u32>,
    forced: std::collections::VecDeque<Option<i32>>,
    accepted: Rc<RefCell<Vec<i32>>>,
}

impl crate::grammar::LogitConstraint for FakeGrammarConstraint {
    fn sample(
        &mut self,
        logits: &[f32],
        pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
    ) -> Result<i32> {
        let tok = pick(logits)?;
        self.accepted.borrow_mut().push(tok);
        Ok(tok)
    }
    fn forced_next(&mut self) -> Result<Option<i32>> {
        Ok(self.forced.pop_front().flatten())
    }
    fn next_mask_words(&mut self, _vocab_tokens: usize) -> Result<Option<&[u32]>> {
        Ok(Some(&self.mask))
    }
    fn accept_token(&mut self, token: i32) -> Result<()> {
        self.accepted.borrow_mut().push(token);
        Ok(())
    }
}

fn make_run_task(
    name: &'static str,
    sampling: crate::sampling::Sampling,
    constraint: Option<Box<dyn crate::grammar::LogitConstraint>>,
    budget: u32,
    log: &Log,
) -> (RunTask, Rc<RefCell<Vec<i32>>>, Rc<RefCell<bool>>) {
    let tokens = Rc::new(RefCell::new(Vec::new()));
    let gone = Rc::new(RefCell::new(false));
    let run = super::super::SlotRun::new(
        vec![2, 3, 4],
        budget,
        crate::sampling::Sampler::new(sampling).unwrap(),
        constraint,
        Box::new(TestReplyOutput { tokens: tokens.clone() }),
        std::sync::Arc::from([1]),
    );
    (
        RunTask { name, run, gone: gone.clone(), log: log.clone() },
        tokens,
        gone,
    )
}

#[test]
fn scheduler_batches_mixed_greedy_sampled_and_constrained_slots() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::new(4, 4);
    let mut scheduler = Scheduler::new(4);

    // Slot 0: plain greedy
    let (t0, _, _) = make_run_task("greedy", Sampling::GREEDY, None, 5, &log);
    // Slot 1: sampled without mask
    let (t1, _, _) = make_run_task(
        "sampled",
        Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, seed: Some(1), ..Sampling::GREEDY },
        None,
        5,
        &log,
    );
    // Slot 2: constrained with mask
    let accepted = Rc::new(RefCell::new(Vec::new()));
    let (t2, _, _) = make_run_task(
        "constrained",
        Sampling { temperature: 0.7, seed: Some(2), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0x00ff_00ff],
            forced: std::collections::VecDeque::new(),
            accepted: accepted.clone(),
        })),
        5,
        &log,
    );
    // Slot 3: penalized -> HostLogits
    let (t3, tok3, _) = make_run_task(
        "penalized",
        Sampling { repeat_penalty: 1.1, repeat_last_n: 8, ..Sampling::GREEDY },
        None,
        5,
        &log,
    );

    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);
    scheduler.admit(&device, t2);
    scheduler.admit(&device, t3);

    // Round 1: prompt turns for all 4 slots.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert!(device.sampled_batches.is_empty());

    // Round 2: all 4 generating slots join ONE decode_batch_sampled call.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_batches.len(), 1);
    assert!(device.inner.device.batches.is_empty(), "mixed batch uses decode_batch_sampled");
    let kinds: Vec<_> = device.sampled_batches[0].iter().map(|r| r.3.clone()).collect();
    assert_eq!(
        kinds,
        vec![
            RecordedSampleKind::Greedy,
            RecordedSampleKind::DeviceNoMask,
            RecordedSampleKind::DeviceWithMask(vec![0x00ff_00ff]),
            RecordedSampleKind::HostLogits,
        ]
    );
    // HostLogits row picked argmax token 11 from logits.
    assert_eq!(*tok3.borrow().last().unwrap(), 11);
    // Constrained row called accept_token on the device-sampled token.
    assert_eq!(accepted.borrow().len(), 2);
}

#[test]
fn constrained_slot_advances_forced_token_one_per_batch_step() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::new(2, 4);
    let mut scheduler = Scheduler::new(2);

    let accepted = Rc::new(RefCell::new(Vec::new()));
    // First None is for prompt's first token; then two forced tokens 14, 15; then None (normal masked step).
    let (t0, tok0, _) = make_run_task(
        "forced",
        Sampling { temperature: 0.7, seed: Some(1), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0x0000_ffff],
            forced: [None, Some(14), Some(15), None].into(),
            accepted: accepted.clone(),
        })),
        6,
        &log,
    );
    let (t1, tok1, _) = make_run_task(
        "peer",
        Sampling { temperature: 0.7, seed: Some(2), ..Sampling::GREEDY },
        None,
        6,
        &log,
    );

    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);

    // Round 1: prompts.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(tok0.borrow().len(), 1);
    assert_eq!(tok1.borrow().len(), 1);

    // Round 2: slot 0 has forced_next() == Some(14) -> passes Greedy in batch, emits 14, advances KV pos 3->4.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_batches.len(), 1);
    assert_eq!(device.sampled_batches[0][0].2, 3);
    assert_eq!(device.sampled_batches[0][0].3, RecordedSampleKind::Greedy);
    assert_eq!(device.sampled_batches[0][1].3, RecordedSampleKind::DeviceNoMask);
    assert_eq!(*tok0.borrow().last().unwrap(), 14);
    assert_eq!(accepted.borrow().len(), 1, "forced token must not be double-accepted");

    // Round 3: slot 0 evaluates token 14 at position 4, emits second forced token 15.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_batches.len(), 2);
    assert_eq!(device.sampled_batches[1][0].1, 14);
    assert_eq!(device.sampled_batches[1][0].2, 4);
    assert_eq!(device.sampled_batches[1][0].3, RecordedSampleKind::Greedy);
    assert_eq!(*tok0.borrow().last().unwrap(), 15);
    assert_eq!(accepted.borrow().len(), 1, "second forced token must not be double-accepted");

    // Round 4: slot 0 evaluates token 15 at position 5 with DeviceWithMask, accepts sampled token 16.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_batches.len(), 3);
    assert_eq!(device.sampled_batches[2][0].1, 15);
    assert_eq!(device.sampled_batches[2][0].2, 5);
    assert_eq!(
        device.sampled_batches[2][0].3,
        RecordedSampleKind::DeviceWithMask(vec![0x0000_ffff])
    );
    assert_eq!(*tok0.borrow().last().unwrap(), 16);
    assert_eq!(*accepted.borrow().last().unwrap(), 16);
}

#[test]
fn abandoned_sampled_slot_releases_without_affecting_peers() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::new(3, 4);
    let mut scheduler = Scheduler::new(3);

    let (t0, _, gone0) = make_run_task(
        "drop_me",
        Sampling { temperature: 0.7, seed: Some(1), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0xffff_ffff],
            forced: std::collections::VecDeque::new(),
            accepted: Rc::new(RefCell::new(Vec::new())),
        })),
        5,
        &log,
    );
    let (t1, tok1, _) = make_run_task(
        "peer1",
        Sampling { temperature: 0.7, seed: Some(2), ..Sampling::GREEDY },
        None,
        3,
        &log,
    );
    let (t2, tok2, _) = make_run_task("peer2", Sampling::GREEDY, None, 3, &log);

    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);
    scheduler.admit(&device, t2);

    // Round 1: prompts.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    // Round 2: all 3 batched together.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_batches.len(), 1);
    assert_eq!(device.sampled_batches[0].len(), 3);

    // Client 0 disconnects mid-batch.
    *gone0.borrow_mut() = true;

    // Round 3: slot 0 is released without error; slots 1 and 2 finish cleanly in one batch.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert!(scheduler.has_free_slot());
    assert!(scheduler.is_idle());
    assert_eq!(device.sampled_batches.len(), 2);
    assert_eq!(device.sampled_batches[1].len(), 2);
    assert_eq!(tok1.borrow().len(), 3);
    assert_eq!(tok2.borrow().len(), 3);
    assert_eq!(outcomes(&log), [Seen::Completed("peer1"), Seen::Completed("peer2")]);
}

#[test]
fn all_greedy_batch_keeps_decode_batch_fast_path_even_when_sampled_supported() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::new(2, 4);
    let mut scheduler = Scheduler::new(2);

    let (t0, _, _) = make_run_task("g0", Sampling::GREEDY, None, 3, &log);
    let (t1, _, _) = make_run_task("g1", Sampling::GREEDY, None, 3, &log);
    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);

    // Round 1: prompts.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    // Round 2: both plain greedy -> must call decode_batch, not decode_batch_sampled.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.inner.device.batches.len(), 1);
    assert!(device.sampled_batches.is_empty());
}

fn make_run_task_with_prompt(
    name: &'static str,
    prompt: Vec<i32>,
    sampling: crate::sampling::Sampling,
    constraint: Option<Box<dyn crate::grammar::LogitConstraint>>,
    budget: u32,
    log: &Log,
) -> (RunTask, Rc<RefCell<Vec<i32>>>, Rc<RefCell<bool>>) {
    let tokens = Rc::new(RefCell::new(Vec::new()));
    let gone = Rc::new(RefCell::new(false));
    let run = super::super::SlotRun::new(
        prompt,
        budget,
        crate::sampling::Sampler::new(sampling).unwrap(),
        constraint,
        Box::new(TestReplyOutput { tokens: tokens.clone() }),
        std::sync::Arc::from([1]),
    );
    (
        RunTask { name, run, gone: gone.clone(), log: log.clone() },
        tokens,
        gone,
    )
}

#[test]
fn prompt_batch_turn_batches_non_greedy_and_constrained_prompts() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::with_prompt_chunks(4, 4, 32);
    let mut scheduler = Scheduler::new(4);

    // Slot 0: temperature=0.7 sampled (DeviceNoMask)
    let (t0, tok0, _) = make_run_task_with_prompt(
        "sampled",
        vec![2, 3, 4],
        Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, seed: Some(1), ..Sampling::GREEDY },
        None,
        4,
        &log,
    );
    // Slot 1: temperature=0.7 + JSON grammar mask (DeviceWithMask)
    let accepted1 = Rc::new(RefCell::new(Vec::new()));
    let (t1, tok1, _) = make_run_task_with_prompt(
        "json_masked",
        vec![5, 6, 7],
        Sampling { temperature: 0.7, seed: Some(2), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0x00ff_00ff],
            forced: std::collections::VecDeque::new(),
            accepted: accepted1.clone(),
        })),
        4,
        &log,
    );
    // Slot 2: constrained with forced_next() == Some(19) on prompt completion (Greedy, zero mask compute)
    let accepted2 = Rc::new(RefCell::new(Vec::new()));
    let (t2, tok2, _) = make_run_task_with_prompt(
        "json_forced",
        vec![8, 9, 10],
        Sampling { temperature: 0.7, seed: Some(3), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0x0000_ffff],
            forced: [Some(19), None].into(),
            accepted: accepted2.clone(),
        })),
        4,
        &log,
    );
    // Slot 3: repeat_penalty -> HostLogits
    let (t3, tok3, _) = make_run_task_with_prompt(
        "penalized",
        vec![12, 13, 14],
        Sampling { repeat_penalty: 1.1, repeat_last_n: 8, ..Sampling::GREEDY },
        None,
        4,
        &log,
    );

    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);
    scheduler.admit(&device, t2);
    scheduler.admit(&device, t3);

    // Round 1: all 4 prompts must be evaluated in a SINGLE prefill_chunks_sampled call.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(
        device.sampled_prompt_chunks.len(),
        1,
        "all 4 non-greedy/constrained prompts must share one prefill_chunks_sampled call"
    );
    assert!(device.greedy_prompt_chunks.is_empty());
    assert!(
        !log.borrow().iter().any(|s| matches!(s, Seen::Advanced(..))),
        "no prompt should fall back to serial prompt_turn"
    );
    assert_eq!(
        device.sampled_prompt_chunks[0],
        vec![
            (0, 0, 3, Some(RecordedSampleKind::DeviceNoMask)),
            (1, 0, 3, Some(RecordedSampleKind::DeviceWithMask(vec![0x00ff_00ff]))),
            (2, 0, 3, Some(RecordedSampleKind::Greedy)),
            (3, 0, 3, Some(RecordedSampleKind::HostLogits)),
        ]
    );
    assert_eq!(*tok0.borrow(), vec![5]);
    assert_eq!(*tok1.borrow(), vec![8]);
    assert_eq!(*accepted1.borrow(), vec![8]);
    assert_eq!(*tok2.borrow(), vec![19]);
    assert!(
        accepted2.borrow().is_empty(),
        "forced prompt completion token must not be double-accepted"
    );
    assert_eq!(*tok3.borrow(), vec![11]);

    // Round 2: all 4 slots seamlessly transition to decode_batch_sampled.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_batches.len(), 1);
    assert_eq!(device.sampled_batches[0].len(), 4);
    assert_eq!(device.sampled_batches[0][2].1, 19);
    assert_eq!(device.sampled_batches[0][2].2, 3);
}

#[test]
fn prompt_batch_turn_keeps_greedy_fast_path_for_all_greedy_prompts() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::with_prompt_chunks(2, 4, 32);
    let mut scheduler = Scheduler::new(2);

    let (t0, tok0, _) =
        make_run_task_with_prompt("g0", vec![2, 3, 4], Sampling::GREEDY, None, 3, &log);
    let (t1, tok1, _) =
        make_run_task_with_prompt("g1", vec![5, 6, 7], Sampling::GREEDY, None, 3, &log);
    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);

    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.greedy_prompt_chunks.len(), 1);
    assert!(device.sampled_prompt_chunks.is_empty());
    assert_eq!(*tok0.borrow(), vec![5]);
    assert_eq!(*tok1.borrow(), vec![8]);
}

#[test]
fn prompt_batch_turn_skips_sampling_on_intermediate_non_greedy_chunks() {
    use crate::sampling::Sampling;

    let log = Log::default();
    // batch_tokens is 8 on FakeBackend, so a 12-token prompt splits into 8 (intermediate) + 4 (final).
    let mut device = SampledDevice::with_prompt_chunks(2, 4, 32);
    let mut scheduler = Scheduler::new(2);

    let accepted = Rc::new(RefCell::new(Vec::new()));
    let (t0, tok0, _) = make_run_task_with_prompt(
        "long_sampled",
        vec![2; 12],
        Sampling { temperature: 0.7, seed: Some(1), ..Sampling::GREEDY },
        None,
        3,
        &log,
    );
    let (t1, tok1, _) = make_run_task_with_prompt(
        "long_forced",
        vec![3; 12],
        Sampling { temperature: 0.7, seed: Some(2), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0x00ff_00ff],
            forced: [Some(21)].into(),
            accepted: accepted.clone(),
        })),
        3,
        &log,
    );
    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);

    // Round 1: both chunks are intermediate (len 8, sample = None); forced_next() NOT consumed yet!
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_prompt_chunks.len(), 1);
    assert_eq!(
        device.sampled_prompt_chunks[0],
        vec![(0, 0, 8, None), (1, 0, 8, None)]
    );
    assert!(tok0.borrow().is_empty());
    assert!(tok1.borrow().is_empty());

    // Round 2: both chunks are final (pos 8, len 4); slot 0 samples, slot 1 emits forced token 21.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.sampled_prompt_chunks.len(), 2);
    assert_eq!(
        device.sampled_prompt_chunks[1],
        vec![
            (0, 8, 4, Some(RecordedSampleKind::DeviceNoMask)),
            (1, 8, 4, Some(RecordedSampleKind::Greedy)),
        ]
    );
    assert_eq!(*tok0.borrow(), vec![3]);
    assert_eq!(*tok1.borrow(), vec![21]);
}

#[test]
fn prompt_batch_turn_falls_back_when_sampled_batch_disabled() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::with_prompt_chunks(2, 4, 32);
    device.supports_sampled = false;
    let mut scheduler = Scheduler::new(2);

    let (t0, _, _) = make_run_task_with_prompt(
        "greedy",
        vec![2, 3, 4],
        Sampling::GREEDY,
        None,
        3,
        &log,
    );
    let (t1, _, _) = make_run_task_with_prompt(
        "sampled",
        vec![5, 6, 7],
        Sampling { temperature: 0.7, seed: Some(1), ..Sampling::GREEDY },
        None,
        3,
        &log,
    );
    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);

    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(device.greedy_prompt_chunks.len(), 1);
    assert_eq!(device.greedy_prompt_chunks[0], vec![(0, 0, 3, true)]);
    assert!(device.sampled_prompt_chunks.is_empty());
    assert_eq!(
        log.borrow()
            .iter()
            .filter(|s| matches!(s, Seen::Advanced("sampled", _)))
            .count(),
        1
    );
}

/// Mock `SlotBackend` implementing the 2-slot device ring buffer overlap protocol
/// and tracking exact per-slot KV positions + rollbacks.
struct OverlapDevice {
    inner: SampledDevice,
    active_slot: usize,
    slot_positions: Vec<usize>,
    last_eval_tokens: Vec<i32>,
    ring_tokens: [Vec<i32>; 2],
    next_ring: usize,
    overlap_launches: usize,
    overlap_from_device: usize,
    overlap_collects: usize,
    rollbacks: Vec<(usize, usize)>,
    /// Optional EOS trigger: if `(slot, pos)` matches, emit token 0 (EOG).
    eos_at: Vec<(usize, u32)>,
}

impl OverlapDevice {
    fn new(slots: usize, batch_capacity: usize) -> Self {
        Self {
            inner: SampledDevice::with_prompt_chunks(slots, batch_capacity, 64),
            active_slot: 0,
            slot_positions: vec![0; slots],
            last_eval_tokens: vec![1; slots],
            ring_tokens: [Vec::new(), Vec::new()],
            next_ring: 0,
            overlap_launches: 0,
            overlap_from_device: 0,
            overlap_collects: 0,
            rollbacks: Vec::new(),
            eos_at: Vec::new(),
        }
    }

    fn next_token_for(&self, slot: usize, input_tok: i32, pos: u32) -> i32 {
        if self.eos_at.contains(&(slot, pos)) {
            return 0; // EOG
        }
        let vocab = self.inner.inner.info.vocab_tokens as i32;
        ((input_tok + 1) % (vocab - 1)).max(1)
    }
}

impl Backend for OverlapDevice {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }
    fn tokenize(&self, s: &str) -> Result<Vec<i32>> {
        self.inner.tokenize(s)
    }
    fn detokenize(&self, ts: &[i32]) -> Result<String> {
        self.inner.detokenize(ts)
    }
    fn is_eog(&self, id: i32) -> bool {
        id == 0
    }
    fn reset(&mut self) -> Result<()> {
        self.slot_positions[self.active_slot] = 0;
        self.inner.reset()
    }
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.slot_positions[self.active_slot] = position as usize + tokens.len();
        if let Some(&t) = tokens.last() {
            self.last_eval_tokens[self.active_slot] = t;
        }
        self.inner.evaluate(tokens, position)
    }
    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.slot_positions[self.active_slot] = position as usize + tokens.len();
        if let Some(&t) = tokens.last() {
            self.last_eval_tokens[self.active_slot] = t;
        }
        self.inner.evaluate_for_sampling(tokens, position)
    }
    fn logits(&self) -> Result<&[f32]> {
        self.inner.logits()
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        let slot = self.active_slot;
        let pos = self.slot_positions[slot].saturating_sub(1) as u32;
        let tok = self.next_token_for(slot, self.last_eval_tokens[slot], pos);
        self.last_eval_tokens[slot] = tok;
        Ok(tok)
    }
}

impl SlotBackend for OverlapDevice {
    fn slot_count(&self) -> usize {
        self.inner.slot_count()
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.active_slot = slot;
        self.inner.select_slot(slot)
    }
    fn restorable(&self, slot: usize, prompt: &[i32]) -> usize {
        self.inner.restorable(slot, prompt)
    }
    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        self.slot_positions[slot] = 0;
        self.inner.abandon_slot(slot)
    }
    fn device_alive(&mut self) -> Result<()> {
        self.inner.device_alive()
    }
    fn batch_capacity(&self) -> usize {
        self.inner.batch_capacity()
    }
    fn decode_batch(&mut self, rows: &[BatchRow]) -> Result<Vec<i32>> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            assert_eq!(self.slot_positions[row.slot], row.position as usize);
            self.slot_positions[row.slot] += 1;
            out.push(self.next_token_for(row.slot, row.token, row.position));
        }
        self.inner.inner.device.batches.push(rows.to_vec());
        Ok(out)
    }
    fn supports_sampled_batch(&self) -> bool {
        true
    }
    fn decode_batch_sampled(&mut self, rows: &[SampledBatchRow<'_>]) -> Result<Vec<BatchOutput>> {
        for row in rows {
            assert_eq!(self.slot_positions[row.slot], row.position as usize);
            self.slot_positions[row.slot] += 1;
        }
        let mut outputs = self.inner.decode_batch_sampled(rows)?;
        for (row, out) in rows.iter().zip(&mut outputs) {
            if let BatchOutput::Token(tok) = out {
                *tok = self.next_token_for(row.slot, row.token, row.position);
            }
        }
        Ok(outputs)
    }
    fn prompt_batch_capacity(&self) -> usize {
        self.inner.prompt_batch_capacity()
    }
    fn supports_prompt_chunks(&self) -> bool {
        self.inner.supports_prompt_chunks()
    }
    fn restore_slot_prompt(&mut self, slot: usize, prompt: &[i32]) -> Result<usize> {
        self.slot_positions[slot] = 0;
        self.inner.restore_slot_prompt(slot, prompt)
    }
    fn finish_slot_prompt(&mut self, slot: usize, prompt: &[i32]) -> Result<()> {
        self.inner.finish_slot_prompt(slot, prompt)
    }
    fn prefill_chunks(&mut self, chunks: &[PromptChunk]) -> Result<Vec<Option<i32>>> {
        for c in chunks {
            self.slot_positions[c.slot] = c.position as usize + c.tokens.len();
        }
        self.inner.prefill_chunks(chunks)
    }
    fn prefill_chunks_sampled(
        &mut self,
        chunks: &[super::super::SampledPromptChunk<'_>],
    ) -> Result<Vec<Option<BatchOutput>>> {
        for c in chunks {
            self.slot_positions[c.slot] = c.position as usize + c.tokens.len();
        }
        self.inner.prefill_chunks_sampled(chunks)
    }
    fn supports_overlap_decode(&self) -> bool {
        true
    }
    fn launch_decode_batch_overlap(
        &mut self,
        rows: &[SampledBatchRow<'_>],
        from_prev_ring: Option<usize>,
    ) -> Result<super::super::OverlapStep> {
        self.overlap_launches += 1;
        let ring = match from_prev_ring {
            Some(prev) => {
                self.overlap_from_device += 1;
                (prev & 1) ^ 1
            }
            None => self.next_ring & 1,
        };
        self.next_ring = ring ^ 1;
        let mut out = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(
                self.slot_positions[row.slot], row.position as usize,
                "overlap launch slot {} position mismatch",
                row.slot
            );
            assert!(
                matches!(row.sample, RowSample::Greedy | RowSample::Device { mask: None, .. }),
                "overlap launch must only receive unconstrained rows"
            );
            let input_tok = match from_prev_ring {
                Some(prev) => self.ring_tokens[prev & 1][i],
                None => row.token,
            };
            self.slot_positions[row.slot] += 1;
            out.push(self.next_token_for(row.slot, input_tok, row.position));
        }
        self.ring_tokens[ring] = out;
        Ok(super::super::OverlapStep { ring, rows: rows.len() })
    }
    fn collect_decode_batch_overlap(
        &mut self,
        step: super::super::OverlapStep,
    ) -> Result<Vec<i32>> {
        self.overlap_collects += 1;
        Ok(self.ring_tokens[step.ring & 1][..step.rows].to_vec())
    }
    fn rollback_slot_position(&mut self, slot: usize, steps: usize) -> Result<()> {
        self.rollbacks.push((slot, steps));
        self.slot_positions[slot] = self.slot_positions[slot].saturating_sub(steps);
        Ok(())
    }
}

#[test]
fn overlap_scheduler_matches_sync_tokens_for_greedy_and_device_sampled() {
    use crate::sampling::Sampling;

    let run_all = |overlap_enabled: bool| -> (Vec<i32>, Vec<i32>, Vec<usize>, usize, usize) {
        let log = Log::default();
        let mut device = OverlapDevice::new(2, 4);
        let mut scheduler = Scheduler::with_overlap(2, overlap_enabled);
        let (t0, tok0, _) = make_run_task_with_prompt(
            "g0",
            vec![2, 3, 4],
            Sampling::GREEDY,
            None,
            6,
            &log,
        );
        let (t1, tok1, _) = make_run_task_with_prompt(
            "s1",
            vec![5, 6, 7],
            Sampling { temperature: 0.7, seed: Some(42), ..Sampling::GREEDY },
            None,
            6,
            &log,
        );
        scheduler.admit(&device, t0);
        scheduler.admit(&device, t1);
        while !scheduler.is_idle() {
            assert_eq!(scheduler.round(&mut device), Round::Ran);
        }
        assert_eq!(scheduler.round(&mut device), Round::Idle);
        (
            tok0.borrow().clone(),
            tok1.borrow().clone(),
            device.slot_positions,
            device.overlap_launches,
            device.overlap_from_device,
        )
    };

    let (sync0, sync1, sync_pos, sync_launches, _) = run_all(false);
    let (ov0, ov1, ov_pos, ov_launches, ov_from_dev) = run_all(true);

    assert_eq!(sync_launches, 0, "sync mode must never call overlap launch");
    assert!(ov_launches >= 4, "overlap mode must launch overlapped steps");
    assert!(ov_from_dev >= 2, "overlap mode must chain device-to-device tokens");
    assert_eq!(ov0, sync0, "slot 0 tokens must match sync bit-for-bit");
    assert_eq!(ov1, sync1, "slot 1 tokens must match sync bit-for-bit");
    assert_eq!(ov_pos, sync_pos, "final KV positions must match sync after rollback");
}

#[test]
fn overlap_scheduler_discards_speculative_token_and_rolls_back_kv_on_eos() {
    use crate::sampling::Sampling;

    let run_with_eos = |overlap_enabled: bool| -> (Vec<i32>, Vec<i32>, Vec<usize>, Vec<(usize, usize)>) {
        let log = Log::default();
        let mut device = OverlapDevice::new(2, 4);
        // Slot 0 hits EOG at position 4 (2nd generated token), while slot 1 runs to budget 6!
        device.eos_at.push((0, 4));
        let mut scheduler = Scheduler::with_overlap(2, overlap_enabled);
        let (t0, tok0, _) = make_run_task_with_prompt(
            "short_eos",
            vec![2, 3, 4],
            Sampling::GREEDY,
            None,
            6,
            &log,
        );
        let (t1, tok1, _) = make_run_task_with_prompt(
            "long_peer",
            vec![5, 6, 7],
            Sampling::GREEDY,
            None,
            6,
            &log,
        );
        scheduler.admit(&device, t0);
        scheduler.admit(&device, t1);
        while !scheduler.is_idle() {
            assert_eq!(scheduler.round(&mut device), Round::Ran);
        }
        (
            tok0.borrow().clone(),
            tok1.borrow().clone(),
            device.slot_positions,
            device.rollbacks,
        )
    };

    let (sync0, sync1, sync_pos, _) = run_with_eos(false);
    let (ov0, ov1, ov_pos, rollbacks) = run_with_eos(true);

    assert_eq!(ov0, sync0, "EOS slot must not receive discarded speculative token");
    assert_eq!(ov1, sync1, "peer slot must continue cleanly after EOS slot exits");
    assert_eq!(ov_pos, sync_pos, "KV position must roll back cleanly on EOS discard");
    assert!(
        rollbacks.contains(&(0, 1)),
        "expected 1-step KV rollback for slot 0 after EOS, got {rollbacks:?}"
    );
}

#[test]
fn overlap_scheduler_falls_back_to_sync_when_any_row_is_constrained() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = OverlapDevice::new(2, 4);
    let mut scheduler = Scheduler::with_overlap(2, true);

    let (t0, tok0, _) = make_run_task_with_prompt(
        "constrained",
        vec![2, 3, 4],
        Sampling { temperature: 0.7, seed: Some(1), ..Sampling::GREEDY },
        Some(Box::new(FakeGrammarConstraint {
            mask: vec![0x00ff_ffff],
            forced: std::collections::VecDeque::new(),
            accepted: Rc::new(RefCell::new(Vec::new())),
        })),
        5,
        &log,
    );
    let (t1, tok1, _) = make_run_task_with_prompt(
        "unconstrained",
        vec![5, 6, 7],
        Sampling::GREEDY,
        None,
        5,
        &log,
    );
    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);
    while !scheduler.is_idle() {
        assert_eq!(scheduler.round(&mut device), Round::Ran);
    }

    assert_eq!(
        device.overlap_launches, 0,
        "mixed constrained batch MUST fall back to synchronous stepping"
    );
    assert_eq!(tok0.borrow().len(), 5);
    assert_eq!(tok1.borrow().len(), 5);
}

#[test]
fn overlap_scheduler_falls_back_to_sync_when_any_row_needs_host_logits() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = OverlapDevice::new(2, 4);
    let mut scheduler = Scheduler::with_overlap(2, true);

    let (t0, tok0, _) = make_run_task_with_prompt(
        "penalized",
        vec![2, 3, 4],
        Sampling { repeat_penalty: 1.15, repeat_last_n: 8, ..Sampling::GREEDY },
        None,
        4,
        &log,
    );
    let (t1, tok1, _) = make_run_task_with_prompt(
        "greedy",
        vec![5, 6, 7],
        Sampling::GREEDY,
        None,
        4,
        &log,
    );
    scheduler.admit(&device, t0);
    scheduler.admit(&device, t1);
    while !scheduler.is_idle() {
        assert_eq!(scheduler.round(&mut device), Round::Ran);
    }

    assert_eq!(
        device.overlap_launches, 0,
        "batch with HostLogits row MUST fall back to synchronous stepping"
    );
    assert_eq!(tok0.borrow().len(), 4);
    assert_eq!(tok1.borrow().len(), 4);
}

#[test]
fn overlap_scheduler_guards_high_concurrency_batches_above_16_rows() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = OverlapDevice::new(20, 32);
    let mut scheduler = Scheduler::with_overlap(20, true);
    let mut outputs = Vec::new();
    for _ in 0..20 {
        let (task, toks, _) = make_run_task_with_prompt(
            "hi_c",
            vec![2, 3, 4],
            Sampling::GREEDY,
            None,
            4,
            &log,
        );
        scheduler.admit(&device, task);
        outputs.push(toks);
    }

    // Round 1: prompts for all 20 slots.
    assert_eq!(scheduler.round(&mut device), Round::Ran);
    // Remaining rounds: 20 active decode slots (> MAX_OVERLAP_BATCH_ROWS = 16) MUST NOT
    // call launch_decode_batch_overlap; they run synchronously via decode_batch.
    while !scheduler.is_idle() {
        assert_eq!(scheduler.round(&mut device), Round::Ran);
    }
    assert_eq!(
        device.overlap_launches, 0,
        "batches > 16 rows must bypass 16-row overlap ring and use tiled sync decode"
    );
    assert_eq!(device.inner.inner.device.batches.len(), 3);
    assert!(device.inner.inner.device.batches.iter().all(|b| b.len() == 20));
    for toks in outputs {
        assert_eq!(toks.borrow().len(), 4);
    }
}

#[test]
fn bounded_prefill_interleaves_with_active_decode_and_matches_uncapped_tokens() {
    use crate::sampling::Sampling;

    let run_scenario = |budget: usize| -> (Vec<Vec<i32>>, Vec<usize>, Vec<usize>) {
        let log = Log::default();
        // batch_tokens = 8 -> each 24-token prompt splits into three 8-token chunks.
        // prompt_capacity = 64 -> uncapped would evaluate all 4 arriving prompts (32 tokens) at once.
        let mut device = SampledDevice::with_prompt_chunks(6, 16, 64);
        let mut scheduler = Scheduler::with_overlap(6, false)
            .with_prefill_interleave_budget(budget);

        // Admit 2 decode slots with short 3-token prompts and 8-token output budgets.
        let (d0, tok_d0, _) = make_run_task_with_prompt(
            "dec0",
            vec![2, 3, 4],
            Sampling::GREEDY,
            None,
            8,
            &log,
        );
        let (d1, tok_d1, _) = make_run_task_with_prompt(
            "dec1",
            vec![5, 6, 7],
            Sampling::GREEDY,
            None,
            8,
            &log,
        );
        scheduler.admit(&device, d0);
        scheduler.admit(&device, d1);

        // Round 1: finish short prompts so slots 0 and 1 are actively decoding.
        assert_eq!(scheduler.round(&mut device), Round::Ran);
        assert_eq!(tok_d0.borrow().len(), 1);
        assert_eq!(tok_d1.borrow().len(), 1);

        // Now admit 4 long arriving prompts (24 tokens each = 3 chunks of 8 tokens each).
        let mut prompt_toks = Vec::new();
        for i in 0..4 {
            let (p, toks, _) = make_run_task_with_prompt(
                "arriving",
                vec![10 + i as i32; 24],
                Sampling::GREEDY,
                None,
                4,
                &log,
            );
            scheduler.admit(&device, p);
            prompt_toks.push(toks);
        }

        let mut prefill_tokens_per_round = Vec::new();
        let mut decode_batches_per_round = Vec::new();
        while !scheduler.is_idle() {
            let pre_p = device.greedy_prompt_chunks.len();
            let pre_d = device.inner.device.batches.len();
            assert_eq!(scheduler.round(&mut device), Round::Ran);
            let round_prefill_tokens: usize = device.greedy_prompt_chunks[pre_p..]
                .iter()
                .flat_map(|g| g.iter())
                .map(|&(_, _, len, _)| len)
                .sum();
            let round_decode_batches = device.inner.device.batches.len() - pre_d;
            prefill_tokens_per_round.push(round_prefill_tokens);
            decode_batches_per_round.push(round_decode_batches);
        }

        let mut all_tokens = vec![tok_d0.borrow().clone(), tok_d1.borrow().clone()];
        for t in prompt_toks {
            all_tokens.push(t.borrow().clone());
        }
        (all_tokens, prefill_tokens_per_round, decode_batches_per_round)
    };

    // Budget = 16 tokens: while decode slots are active, at most 16 prefill tokens (2 chunks of 8)
    // run per round, and decode slots get a step on EVERY round!
    let (capped_tokens, capped_prefill, capped_decode) = run_scenario(16);
    let (uncapped_tokens, uncapped_prefill, _) = run_scenario(0);

    // Bit-for-bit identical output tokens across all 6 requests.
    assert_eq!(
        capped_tokens, uncapped_tokens,
        "bounded prefill-decode interleaving must produce bit-for-bit identical tokens"
    );
    // Every round with active decode evaluated <= 16 prefill tokens.
    assert!(
        capped_prefill.iter().all(|&toks| toks <= 16),
        "capped prefill exceeded budget 16: {capped_prefill:?}"
    );
    // Uncapped ran 32 prefill tokens in a single round.
    assert!(
        uncapped_prefill.iter().any(|&toks| toks == 32),
        "uncapped prefill should pack all 32 tokens in one round: {uncapped_prefill:?}"
    );
    // While prompts were prefilling, decode interleaved on every single round.
    for (r, (&p_toks, &d_cnt)) in capped_prefill.iter().zip(&capped_decode).enumerate() {
        if p_toks > 0 {
            assert_eq!(
                d_cnt, 1,
                "round {r} prefilled {p_toks} tokens without interleaving active decode"
            );
        }
    }
}

#[test]
fn prefill_runs_uncapped_when_no_decode_slots_are_active() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let mut device = SampledDevice::with_prompt_chunks(4, 16, 64);
    // Small interleave budget (8), but NO decode slots are active -> must run uncapped!
    let mut scheduler = Scheduler::with_overlap(4, false).with_prefill_interleave_budget(8);
    for i in 0..4 {
        let (p, _, _) = make_run_task_with_prompt(
            "cold_burst",
            vec![2 + i as i32; 8],
            Sampling::GREEDY,
            None,
            2,
            &log,
        );
        scheduler.admit(&device, p);
    }

    assert_eq!(scheduler.round(&mut device), Round::Ran);
    assert_eq!(
        device.greedy_prompt_chunks.len(),
        1,
        "cold burst with no active decode must batch all 4 prompts (32 tokens) in one pass"
    );
    let total_tokens: usize = device.greedy_prompt_chunks[0]
        .iter()
        .map(|&(_, _, len, _)| len)
        .sum();
    assert_eq!(total_tokens, 32);
}

#[test]
fn bounded_prefill_guarantees_forward_progress_when_single_chunk_exceeds_budget() {
    use crate::sampling::Sampling;

    let log = Log::default();
    // batch_tokens = 8 -> prompt chunk is 8 tokens, which exceeds budget = 4.
    let mut device = SampledDevice::with_prompt_chunks(3, 16, 64);
    let mut scheduler = Scheduler::with_overlap(3, false).with_prefill_interleave_budget(4);

    let (d0, _, _) = make_run_task_with_prompt("d0", vec![2, 3], Sampling::GREEDY, None, 6, &log);
    let (d1, _, _) = make_run_task_with_prompt("d1", vec![4, 5], Sampling::GREEDY, None, 6, &log);
    scheduler.admit(&device, d0);
    scheduler.admit(&device, d1);
    assert_eq!(scheduler.round(&mut device), Round::Ran);

    // Admit an 8-token prompt (chunk size 8 > budget 4) while d0 & d1 are decoding.
    let (p, tok_p, _) =
        make_run_task_with_prompt("big_chunk", vec![9; 8], Sampling::GREEDY, None, 3, &log);
    scheduler.admit(&device, p);

    let mut rounds = 0;
    while !scheduler.is_idle() {
        assert_eq!(scheduler.round(&mut device), Round::Ran);
        rounds += 1;
        assert!(rounds < 32, "scheduler deadlocked on chunk > interleave budget");
    }
    assert_eq!(tok_p.borrow().len(), 3);
}

#[test]
fn max_active_decode_caps_concurrent_slots_and_zero_disables_cap() {
    use crate::sampling::Sampling;

    let log = Log::default();
    let device = SampledDevice::with_prompt_chunks(8, 16, 64);

    let mut capped = Scheduler::with_overlap(8, false).with_max_active_decode(Some(2));
    assert_eq!(capped.max_active_slots(), 2);
    assert!(capped.has_free_slot());

    let (t0, _, _) = make_run_task_with_prompt("t0", vec![1, 2], Sampling::GREEDY, None, 2, &log);
    let (t1, _, _) = make_run_task_with_prompt("t1", vec![3, 4], Sampling::GREEDY, None, 2, &log);
    capped.admit(&device, t0);
    assert_eq!(capped.active_count(), 1);
    assert!(capped.has_free_slot());
    capped.admit(&device, t1);
    assert_eq!(capped.active_count(), 2);
    assert!(!capped.has_free_slot());

    // Direct admit past the cap fails cleanly instead of occupying slot 2.
    let (t2, _, _) = make_run_task_with_prompt("t2", vec![5, 6], Sampling::GREEDY, None, 2, &log);
    capped.admit(&device, t2);
    assert_eq!(capped.active_count(), 2);
    assert_eq!(capped.slot_state(2), Some(SlotState::Empty));
    assert!(log.borrow().contains(&Seen::Failed("t2")));

    // Some(0) and None disable the cap (all 8 slots usable).
    let uncapped_zero = Scheduler::<RunTask>::with_overlap(8, false)
        .with_max_active_decode(Some(0));
    assert_eq!(uncapped_zero.max_active_slots(), 8);
    let uncapped_none = Scheduler::<RunTask>::with_overlap(8, false)
        .with_max_active_decode(None);
    assert_eq!(uncapped_none.max_active_slots(), 8);
}
