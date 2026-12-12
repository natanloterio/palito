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
