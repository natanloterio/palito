use palito::{
    GenerationMode, Result,
    backend::{Backend, Capabilities, ModelInfo},
    engine::{FinishReason, SlotReply},
    sampling::{Sampler, Sampling},
    slots::{
        Advance, CancelFlag, INTERACTIVE_PREFILL_CHUNK, Round, Scheduler, SlotBackend, SlotRun,
        SlotState, SlotTask,
    },
};
use std::sync::{
    Arc,
    mpsc::{self, SyncSender, TrySendError},
};

const EOG: i32 = 1;
const VOCABULARY: usize = 32;

struct FakeSlots {
    info: ModelInfo,
    slots: usize,
    position: u32,
    evaluated: Vec<(usize, u32)>,
    selected: Vec<usize>,
    logits: Vec<f32>,
    chunk_invariant: bool,
}

impl FakeSlots {
    fn new(slots: usize) -> Self {
        Self {
            info: ModelInfo {
                backend: "test".into(),
                revision: "test".into(),
                architecture: "test".into(),
                tensor_types: vec![],
                weight_bytes: 0,
                parameters: 0,
                context_tokens: 4096,
                batch_tokens: 2048,
                vocab_tokens: VOCABULARY as u32,
                capabilities: Capabilities { token_step: true, chunked_prefill: true },
            },
            slots,
            position: 0,
            evaluated: vec![],
            selected: vec![],
            logits: vec![0.0; VOCABULARY],
            chunk_invariant: true,
        }
    }

    fn token_at(&self, position: u32) -> i32 {
        (position % 29) as i32 + 2
    }

    fn evaluated_prompt(&self) -> Vec<(usize, u32)> {
        self.evaluated.iter().copied().filter(|&(count, _)| count > 1).collect()
    }
}

impl Backend for FakeSlots {
    fn info(&self) -> &ModelInfo {
        &self.info
    }
    fn logits(&self) -> Result<&[f32]> {
        Ok(&self.logits)
    }
    fn tokenize(&self, _: &str) -> Result<Vec<i32>> {
        Ok(vec![2])
    }
    fn detokenize(&self, _: &[i32]) -> Result<String> {
        Ok(String::new())
    }
    fn reset(&mut self) -> Result<()> {
        self.position = 0;
        Ok(())
    }
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.evaluated.push((tokens.len(), position));
        self.position = position + tokens.len() as u32;
        let next = self.token_at(self.position) as usize;
        self.logits = vec![0.0; VOCABULARY];
        self.logits[next] = 1.0;
        Ok(())
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        Ok(self.token_at(self.position))
    }
    fn is_eog(&self, token: i32) -> bool {
        token == EOG
    }
    fn sample_tokens_streaming(
        &mut self,
        maximum: usize,
        mode: GenerationMode,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        let mut tokens = vec![];
        loop {
            let token = self.token_at(self.position);
            tokens.push(token);
            sink(token)?;
            if tokens.len() == maximum || (mode == GenerationMode::UntilEog && token == EOG) {
                return Ok(tokens);
            }
            self.position += 1;
        }
    }
}

impl SlotBackend for FakeSlots {
    fn slot_count(&self) -> usize {
        self.slots
    }
    fn select_slot(&mut self, slot: usize) -> Result<()> {
        self.selected.push(slot);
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
    fn prompt_chunk_invariant_slots(&self) -> bool {
        self.chunk_invariant
    }
}

fn prompt_of(count: usize) -> Vec<i32> {
    (0..count).map(|i| (i % 29) as i32 + 2).collect()
}

#[test]
fn test_cancel_flag_aborts_between_prefill_chunks() {
    assert_eq!(INTERACTIVE_PREFILL_CHUNK, 512);

    let mut fake = FakeSlots::new(1);
    let cancel_flag = CancelFlag::new();
    assert!(!cancel_flag.is_cancelled());

    let mut run = SlotRun::from_token_sink(
        prompt_of(1300),
        16,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    )
    .with_cancel_flag(cancel_flag.clone());

    // First prefill turn must be capped at INTERACTIVE_PREFILL_CHUNK (512),
    // even when the backend has batch_tokens=2048 and chunk-invariant slots.
    assert_eq!(run.advance(&mut fake, false).unwrap(), Advance::Working);
    assert_eq!(fake.evaluated_prompt(), [(512, 0)]);

    // Flip CancelFlag after the first chunk.
    cancel_flag.cancel();
    assert!(cancel_flag.is_cancelled());

    // Next advance must terminate immediately without evaluating remaining chunks.
    assert_eq!(run.advance(&mut fake, false).unwrap(), Advance::Finished);
    assert_eq!(
        fake.evaluated_prompt(),
        [(512, 0)],
        "remaining prefill chunks must not be evaluated after CancelFlag is set"
    );

    let SlotReply::Text(completion) = run.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(completion.finish_reason, FinishReason::Cancelled);
}

#[test]
fn test_cancel_flag_aborts_before_decode_step() {
    let mut fake = FakeSlots::new(1);
    let cancel_flag = CancelFlag::new();

    let mut run = SlotRun::from_token_sink(
        prompt_of(8),
        16,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    )
    .with_cancel_flag(cancel_flag.clone());

    // Evaluate the short prompt (produces 1st token).
    assert_eq!(run.advance(&mut fake, false).unwrap(), Advance::Working);
    let evals_after_prompt = fake.evaluated.len();

    // Cancel before the next decode step.
    cancel_flag.cancel();
    assert_eq!(run.advance(&mut fake, false).unwrap(), Advance::Finished);
    assert_eq!(
        fake.evaluated.len(),
        evals_after_prompt,
        "decode step must not run after CancelFlag is set"
    );

    let SlotReply::Text(completion) = run.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(completion.finish_reason, FinishReason::Cancelled);
}

struct BoundedChannelTask {
    tx: SyncSender<i32>,
    pending: Option<i32>,
    remaining: usize,
    next_token: i32,
    abandoned: bool,
    completed: Arc<std::sync::atomic::AtomicBool>,
}

impl BoundedChannelTask {
    fn new(tx: SyncSender<i32>, steps: usize, start_token: i32) -> (Self, Arc<std::sync::atomic::AtomicBool>) {
        let completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        (
            Self {
                tx,
                pending: None,
                remaining: steps,
                next_token: start_token,
                abandoned: false,
                completed: completed.clone(),
            },
            completed,
        )
    }
}

impl SlotTask for BoundedChannelTask {
    fn prompt(&self) -> &[i32] {
        &[]
    }

    fn abandoned(&self) -> bool {
        self.abandoned
    }

    fn poll_backpressure(&mut self) -> bool {
        if let Some(tok) = self.pending.take() {
            match self.tx.try_send(tok) {
                Ok(()) => false,
                Err(TrySendError::Full(tok)) => {
                    self.pending = Some(tok);
                    true
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.abandoned = true;
                    false
                }
            }
        } else {
            false
        }
    }

    fn advance(&mut self, _: &mut dyn SlotBackend, _: bool) -> Result<Advance> {
        if self.remaining == 0 {
            return Ok(Advance::Finished);
        }
        let tok = self.next_token;
        match self.tx.try_send(tok) {
            Ok(()) => {
                self.next_token += 1;
                self.remaining -= 1;
                if self.remaining == 0 {
                    Ok(Advance::Finished)
                } else {
                    Ok(Advance::Working)
                }
            }
            Err(TrySendError::Full(tok)) => {
                self.pending = Some(tok);
                self.next_token += 1;
                self.remaining -= 1;
                Ok(Advance::PausedBackpressure)
            }
            Err(TrySendError::Disconnected(_)) => {
                self.abandoned = true;
                Ok(Advance::Finished)
            }
        }
    }

    fn complete(self) {
        self.completed
            .store(true, std::sync::atomic::Ordering::Release);
    }

    fn fail(self, error: String) {
        panic!("unexpected task failure: {error}");
    }
}

#[test]
fn test_full_bounded_channel_pauses_slot_without_blocking_other_slots() {
    let mut backend = FakeSlots::new(2);
    let mut scheduler = Scheduler::new(2);

    // Slot 0 has a bounded channel of capacity 1, pre-filled so try_send returns Full.
    let (tx0, rx0) = mpsc::sync_channel::<i32>(1);
    tx0.try_send(999).unwrap();

    // Slot 1 has a bounded channel with plenty of room.
    let (tx1, rx1) = mpsc::sync_channel::<i32>(8);

    let (task0, completed0) = BoundedChannelTask::new(tx0, 2, 100);
    let (task1, completed1) = BoundedChannelTask::new(tx1, 3, 200);

    scheduler.admit(&backend, task0);
    scheduler.admit(&backend, task1);
    assert_eq!(scheduler.slot_state(0), Some(SlotState::Active));
    assert_eq!(scheduler.slot_state(1), Some(SlotState::Active));

    // Round 1: slot 0 hits try_send Full -> PausedBackpressure; slot 1 advances normally.
    assert_eq!(scheduler.round(&mut backend), Round::Ran);
    assert_eq!(scheduler.slot_state(0), Some(SlotState::PausedBackpressure));
    assert_eq!(scheduler.slot_state(1), Some(SlotState::Active));
    assert_eq!(rx1.try_recv().unwrap(), 200);

    // Round 2: slot 0 is still full -> skipped without selecting slot 0; slot 1 advances again.
    backend.selected.clear();
    assert_eq!(scheduler.round(&mut backend), Round::Ran);
    assert_eq!(scheduler.slot_state(0), Some(SlotState::PausedBackpressure));
    assert_eq!(
        backend.selected,
        vec![1],
        "paused slot 0 must not consume device turns while backpressured"
    );
    assert_eq!(rx1.try_recv().unwrap(), 201);

    // Drain slot 0's channel -> slot 0 resumes on Round 3, flushes pending (100),
    // hits Full again on 101 (capacity 1), while slot 1 finishes (202).
    assert_eq!(rx0.try_recv().unwrap(), 999);
    assert_eq!(scheduler.round(&mut backend), Round::Ran);
    assert_eq!(rx0.try_recv().unwrap(), 100);
    assert_eq!(scheduler.slot_state(0), Some(SlotState::PausedBackpressure));
    assert_eq!(rx1.try_recv().unwrap(), 202);
    assert!(completed1.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(scheduler.slot_state(1), Some(SlotState::Empty));

    // Round 4: slot 0 flushes 101 and completes.
    assert_eq!(scheduler.round(&mut backend), Round::Ran);
    assert_eq!(rx0.try_recv().unwrap(), 101);
    assert!(completed0.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(scheduler.slot_state(0), Some(SlotState::Empty));
    assert_eq!(scheduler.slot_state(1), Some(SlotState::Empty));
}
