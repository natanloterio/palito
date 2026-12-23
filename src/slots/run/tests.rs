use super::*;
use crate::{
    Config, Error, Executor, GenerationMode,
    backend::{Backend, Capabilities, ModelInfo},
    engine::{Completion, FinishReason, ReplyOutput, RunStats, SlotReply},
    sampling::{Sampler, Sampling},
};
use std::{cell::RefCell, rc::Rc, sync::Arc};

const EOG: i32 = 1;
const VOCABULARY: usize = 32;

/// Deterministic backend: the next token depends only on the position.
struct FakeSlots {
    info: ModelInfo,
    position: u32,
    restore: usize,
    eog_at: Option<u32>,
    evaluated: Vec<(usize, u32)>,
    sample_maximums: Vec<usize>,
    shared_burst: usize,
    logits: Vec<f32>,
}

impl FakeSlots {
    fn new() -> Self {
        Self {
            info: ModelInfo {
                backend: "test".into(),
                revision: "test".into(),
                architecture: "test".into(),
                tensor_types: vec![],
                weight_bytes: 0,
                parameters: 0,
                context_tokens: 4096,
                batch_tokens: 512,
                vocab_tokens: VOCABULARY as u32,
                capabilities: Capabilities { token_step: true, chunked_prefill: true },
            },
            position: 0,
            restore: 0,
            eog_at: None,
            evaluated: vec![],
            sample_maximums: vec![],
            shared_burst: 1,
            logits: vec![0.0; VOCABULARY],
        }
    }

    fn token_at(&self, position: u32) -> i32 {
        if self.eog_at == Some(position) { EOG } else { (position % 29) as i32 + 2 }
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
        assert_eq!(position, self.position, "evaluation out of order");
        self.evaluated.push((tokens.len(), position));
        self.position += tokens.len() as u32;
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
    fn restore_prefix(&mut self, _: &[i32]) -> Result<usize> {
        self.position = self.restore as u32;
        Ok(self.restore)
    }
    fn sample_tokens_streaming(
        &mut self,
        maximum: usize,
        mode: GenerationMode,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        self.sample_maximums.push(maximum);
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
        1
    }
    fn shared_burst_tokens(&self) -> usize {
        self.shared_burst
    }
    fn select_slot(&mut self, _: usize) -> Result<()> {
        Ok(())
    }
    fn restorable(&self, _: usize, _: &[i32]) -> usize {
        self.restore
    }
    fn abandon_slot(&mut self, _: usize) -> Result<()> {
        Ok(())
    }
    fn device_alive(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Record {
    tokens: Rc<RefCell<Vec<i32>>>,
    drained: Rc<RefCell<bool>>,
}

struct RecordOutput {
    record: Record,
    cancel_at: Option<usize>,
}

impl ReplyOutput for RecordOutput {
    fn token(&mut self, token: i32) -> Result<()> {
        self.record.tokens.borrow_mut().push(token);
        if self.cancel_at == Some(self.record.tokens.borrow().len()) {
            return Err(Error::Cancelled);
        }
        Ok(())
    }
    fn drain(&mut self) -> Result<()> {
        *self.record.drained.borrow_mut() = true;
        Ok(())
    }
    fn finish(self: Box<Self>, stats: Option<RunStats>) -> Result<SlotReply> {
        Ok(SlotReply::Text(Completion {
            text: String::new(),
            finish_reason: FinishReason::Stop,
            stop_sequence: None,
            prompt_tokens: 0,
            cached_tokens: stats.map_or(0, |stats| stats.cached_tokens),
            generated_tokens: self.record.tokens.borrow().len(),
            ttft_ns: 0,
            tokens_per_second: 0.0,
        }))
    }
}

fn prompt_of(count: usize) -> Vec<i32> {
    (0..count).map(|i| (i % 29) as i32 + 2).collect()
}

fn run_with(
    prompt: Vec<i32>,
    budget: u32,
    sampling: Sampling,
    cancel_at: Option<usize>,
) -> (SlotRun, Record) {
    let record = Record::default();
    let output = RecordOutput { record: record.clone(), cancel_at };
    let eog: Arc<[i32]> = Arc::from([EOG]);
    let run = SlotRun::new(prompt, budget, Sampler::new(sampling).unwrap(), None, Box::new(output), eog);
    (run, record)
}

fn setup(prompt: usize, budget: u32) -> (FakeSlots, SlotRun, Record) {
    let (run, record) = run_with(prompt_of(prompt), budget, Sampling::GREEDY, None);
    (FakeSlots::new(), run, record)
}

fn drive(fake: &mut FakeSlots, run: &mut SlotRun, alone: bool) {
    for _ in 0..1000 {
        if matches!(run.advance(fake, alone).unwrap(), Advance::Finished) {
            return;
        }
    }
    panic!("run did not finish");
}

/// Evaluates the prompt, leaving the run about to generate.
fn ready_to_generate(budget: u32) -> (FakeSlots, SlotRun, Record) {
    let (mut fake, mut run, record) = setup(4, budget);
    assert!(matches!(run.advance(&mut fake, false).unwrap(), Advance::Working));
    (fake, run, record)
}

#[test]
fn prompt_is_evaluated_in_512_token_turns_from_zero() {
    let (mut fake, mut run, _) = setup(1300, 2);
    for _ in 0..3 {
        run.advance(&mut fake, false).unwrap();
    }
    assert_eq!(fake.evaluated_prompt(), [(512, 0), (512, 512), (276, 1024)]);
}

#[test]
fn exact_multiple_of_512_has_no_empty_turn() {
    let (mut fake, mut run, _) = setup(1024, 2);
    run.advance(&mut fake, false).unwrap();
    run.advance(&mut fake, false).unwrap();
    assert_eq!(fake.evaluated_prompt(), [(512, 0), (512, 512)]);
    assert_eq!(run.generated, 1, "the last prompt turn draws the first token");
}

#[test]
fn restored_prefix_keeps_the_alignment() {
    let (mut cold, mut cold_run, cold_record) = setup(1300, 6);
    drive(&mut cold, &mut cold_run, false);
    let (mut fake, mut run, record) = setup(1300, 6);
    fake.restore = 512;
    drive(&mut fake, &mut run, false);
    assert_eq!(fake.evaluated_prompt(), [(512, 512), (276, 1024)]);
    assert_eq!(*record.tokens.borrow(), *cold_record.tokens.borrow());
}

#[test]
fn generates_one_token_per_turn_when_shared() {
    let (mut fake, mut run, _) = ready_to_generate(16);
    run.advance(&mut fake, false).unwrap();
    assert_eq!(fake.sample_maximums, [1]);
}

#[test]
fn honors_backend_shared_burst_tokens_when_shared() {
    let (mut fake, mut run, _) = ready_to_generate(16);
    fake.shared_burst = 4;
    run.advance(&mut fake, false).unwrap();
    assert_eq!(fake.sample_maximums, [4]);

    let (mut fake, mut run, _) = ready_to_generate(3);
    fake.shared_burst = 4;
    run.advance(&mut fake, false).unwrap();
    assert_eq!(fake.sample_maximums, [2]);
}

#[test]
fn bursts_at_most_8_tokens_when_alone() {
    let (mut fake, mut run, _) = ready_to_generate(32);
    run.advance(&mut fake, true).unwrap();
    assert_eq!(fake.sample_maximums, [8]);
}

#[test]
fn burst_never_exceeds_the_budget() {
    let (mut fake, mut run, _) = ready_to_generate(4);
    run.advance(&mut fake, true).unwrap();
    assert_eq!(fake.sample_maximums, [3]);
}

#[test]
fn sampling_uses_host_logits_one_token_at_a_time() {
    let sampling = Sampling { temperature: 0.7, seed: Some(7), ..Sampling::GREEDY };
    let (mut run, record) = run_with(prompt_of(4), 5, sampling, None);
    let mut fake = FakeSlots::new();
    drive(&mut fake, &mut run, true);
    assert!(fake.sample_maximums.is_empty());
    assert_eq!(record.tokens.borrow().len(), 5);
}

#[test]
fn stops_at_end_of_generation_and_at_budget() {
    let (mut fake, mut run, record) = setup(4, 100);
    fake.eog_at = Some(7);
    drive(&mut fake, &mut run, false);
    assert_eq!(*record.tokens.borrow().last().unwrap(), EOG);
    assert!(*record.drained.borrow());
    let (mut fake, mut run, record) = setup(4, 3);
    drive(&mut fake, &mut run, false);
    assert_eq!(record.tokens.borrow().len(), 3);
}

#[test]
fn cancelled_output_finishes_without_error() {
    let (mut run, record) = run_with(prompt_of(4), 20, Sampling::GREEDY, Some(3));
    let mut fake = FakeSlots::new();
    drive(&mut fake, &mut run, false);
    assert_eq!(record.tokens.borrow().len(), 3);
    assert!(!*record.drained.borrow());
    assert!(run.into_reply().is_ok());
}

#[test]
fn stepped_path_matches_the_executor() {
    let config = Config { context_tokens: 4096, batch_tokens: 512, prefill_chunk: 512, threads: 1 };
    let prompt = prompt_of(600);
    for alone in [false, true] {
        let mut executor = Executor::new(FakeSlots::new(), config.clone()).unwrap();
        let greedy = executor.generate(&prompt, 20, GenerationMode::UntilEog).unwrap();
        let (mut run, record) = run_with(prompt.clone(), 20, Sampling::GREEDY, None);
        drive(&mut FakeSlots::new(), &mut run, alone);
        assert_eq!(*record.tokens.borrow(), greedy.generated_tokens);

        let sampling = Sampling { temperature: 0.8, seed: Some(11), ..Sampling::GREEDY };
        let mut sampler = Sampler::new(sampling.clone()).unwrap();
        let mut executor = Executor::new(FakeSlots::new(), config.clone()).unwrap();
        let sampled = executor
            .generate_sampled(&prompt, 20, GenerationMode::UntilEog, &mut sampler, |_| Ok(()))
            .unwrap();
        let (mut run, record) = run_with(prompt.clone(), 20, sampling, None);
        drive(&mut FakeSlots::new(), &mut run, alone);
        assert_eq!(*record.tokens.borrow(), sampled.generated_tokens);
    }
}

struct ForcedSlotConstraint {
    queue: std::collections::VecDeque<Option<i32>>,
}

impl LogitConstraint for ForcedSlotConstraint {
    fn sample(
        &mut self,
        logits: &[f32],
        pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
    ) -> Result<i32> {
        pick(logits)
    }

    fn forced_next(&mut self) -> Result<Option<i32>> {
        Ok(self.queue.pop_front().flatten())
    }
}

#[test]
fn slot_run_splices_forced_constraint_tokens_in_batched_turns() {
    let record = Record::default();
    let output = RecordOutput {
        record: record.clone(),
        cancel_at: None,
    };
    let constraint = ForcedSlotConstraint {
        queue: [None, Some(4), Some(5), Some(6), None, Some(EOG)].into(),
    };
    let eog: Arc<[i32]> = Arc::from([EOG]);
    let mut run = SlotRun::new(
        prompt_of(4),
        10,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Some(Box::new(constraint)),
        Box::new(output),
        eog,
    );
    let mut fake = FakeSlots::new();
    drive(&mut fake, &mut run, true);
    let tokens = record.tokens.borrow().clone();
    assert_eq!(tokens.len(), 6);
    assert_eq!(&tokens[1..4], &[4, 5, 6]);
    assert_eq!(*tokens.last().unwrap(), EOG);
    // Prompt (4 tokens at 0) + batched forced turn ([first, 4, 5, 6] at 4): only 2 evaluations total!
    assert_eq!(fake.evaluated, vec![(4, 0), (4, 4)]);
}

#[test]
fn only_a_greedy_run_that_is_generating_offers_a_batch_token() {
    let (mut fake, mut run, record) = setup(4, 8);
    assert_eq!(run.batch_token(), None, "the prompt is not evaluated yet");
    run.advance(&mut fake, false).unwrap();
    let first = record.tokens.borrow()[0];
    // The first generated token sits at position 4, right after the prompt.
    assert_eq!(run.batch_token(), Some((first, 4)));
    let sampling = Sampling { temperature: 0.7, seed: Some(7), ..Sampling::GREEDY };
    let (mut sampled, _) = run_with(prompt_of(4), 8, sampling, None);
    sampled.advance(&mut FakeSlots::new(), false).unwrap();
    assert_eq!(sampled.batch_token(), None);
}

#[test]
fn batched_tokens_advance_the_run_like_its_own_turns() {
    let (mut fake, mut run, record) = setup(4, 4);
    run.advance(&mut fake, false).unwrap();
    assert_eq!(run.accept_batched(9).unwrap(), Advance::Working);
    assert_eq!(run.batch_token(), Some((9, 5)));
    // A batched end-of-generation token ends the run and drains its output.
    assert_eq!(run.accept_batched(EOG).unwrap(), Advance::Finished);
    assert_eq!(run.batch_token(), None);
    assert!(run.accept_batched(3).is_err());
    assert_eq!(record.tokens.borrow()[1..], [9, EOG]);
    assert!(*record.drained.borrow());
}

#[test]
fn batched_tokens_stop_at_the_budget() {
    let (mut fake, mut run, record) = setup(4, 2);
    run.advance(&mut fake, false).unwrap();
    assert_eq!(run.accept_batched(9).unwrap(), Advance::Finished);
    assert_eq!(record.tokens.borrow().len(), 2);
}

struct MaskTrackingConstraint {
    mask: Option<Vec<u32>>,
    forced: std::collections::VecDeque<Option<i32>>,
    accepted: Rc<RefCell<Vec<i32>>>,
}

impl LogitConstraint for MaskTrackingConstraint {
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
        Ok(self.mask.as_deref())
    }

    fn accept_token(&mut self, token: i32) -> Result<()> {
        self.accepted.borrow_mut().push(token);
        Ok(())
    }
}

#[test]
fn prepare_and_accept_sampled_batch_rows_cover_all_modes() {
    use super::super::{BatchOutput, RowSample};

    // 1. Plain greedy -> RowSample::Greedy
    let (mut fake, mut greedy, _) = ready_to_generate(8);
    let row = greedy.prepare_sampled_row(0, VOCABULARY).unwrap();
    assert_eq!(row.sample, RowSample::Greedy);
    assert_eq!(greedy.accept_sampled_batch(BatchOutput::Token(9)).unwrap(), Advance::Working);

    // 2. Sampled without penalties/bias -> RowSample::Device { mask: None }
    let sampling = Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, seed: Some(7), ..Sampling::GREEDY };
    let (mut sampled, sampled_rec) = run_with(prompt_of(4), 8, sampling, None);
    sampled.advance(&mut FakeSlots::new(), false).unwrap();
    let row = sampled.prepare_sampled_row(1, VOCABULARY).unwrap();
    assert!(matches!(row.sample, RowSample::Device { mask: None, params } if params.temperature == 0.7));
    assert_eq!(sampled.accept_sampled_batch(BatchOutput::Token(12)).unwrap(), Advance::Working);
    assert_eq!(*sampled_rec.tokens.borrow().last().unwrap(), 12);

    // 3. Constrained with mask -> RowSample::Device { mask: Some(_) }, and forced_next -> Greedy override without double-accept
    let accepted = Rc::new(RefCell::new(Vec::new()));
    let constraint = MaskTrackingConstraint {
        mask: Some(vec![0b1111_1111]),
        forced: [None, Some(15), None].into(),
        accepted: accepted.clone(),
    };
    let constrained_rec = Record::default();
    let mut constrained = SlotRun::new(
        prompt_of(4),
        8,
        Sampler::new(Sampling { temperature: 0.6, seed: Some(3), ..Sampling::GREEDY }).unwrap(),
        Some(Box::new(constraint)),
        Box::new(RecordOutput { record: constrained_rec.clone(), cancel_at: None }),
        Arc::from([EOG]),
    );
    constrained.advance(&mut FakeSlots::new(), false).unwrap();
    // Step 1: forced_next() == Some(15) -> RowSample::Greedy, batch token ignored, 15 emitted, NOT double-accepted.
    let row = constrained.prepare_sampled_row(2, VOCABULARY).unwrap();
    assert_eq!(row.sample, RowSample::Greedy);
    assert_eq!(constrained.accept_sampled_batch(BatchOutput::Token(99)).unwrap(), Advance::Working);
    assert_eq!(*constrained_rec.tokens.borrow().last().unwrap(), 15);
    assert_eq!(accepted.borrow().len(), 1, "only prompt's first token was accepted via sample, forced token not double-accepted");
    // Step 2: forced_next() == None -> RowSample::Device { mask: Some(...) }, accepted via accept_token.
    let row = constrained.prepare_sampled_row(2, VOCABULARY).unwrap();
    assert!(matches!(row.sample, RowSample::Device { mask: Some(&[0b1111_1111]), .. }));
    assert_eq!(constrained.accept_sampled_batch(BatchOutput::Token(7)).unwrap(), Advance::Working);
    assert_eq!(*constrained_rec.tokens.borrow().last().unwrap(), 7);
    assert_eq!(*accepted.borrow().last().unwrap(), 7);

    // 4. Penalty / logit_bias -> RowSample::HostLogits, matches single-slot Sampler::sample
    let penalty_sampling = Sampling {
        temperature: 0.0,
        repeat_penalty: 1.1,
        repeat_last_n: 16,
        logit_bias: vec![(5, -100.0)],
        ..Sampling::GREEDY
    };
    let (mut host_run, host_rec) = run_with(prompt_of(4), 8, penalty_sampling.clone(), None);
    host_run.advance(&mut FakeSlots::new(), false).unwrap();
    assert_eq!(host_run.batch_token(), None, "penalized/biased greedy must not take token_only fast path");
    let row = host_run.prepare_sampled_row(3, VOCABULARY).unwrap();
    assert_eq!(row.sample, RowSample::HostLogits);
    let mut logits = vec![0.0f32; VOCABULARY];
    logits[5] = 10.0; // banned by logit_bias
    logits[8] = 5.0;  // should win
    assert_eq!(host_run.accept_sampled_batch(BatchOutput::Logits(logits)).unwrap(), Advance::Working);
    assert_eq!(*host_rec.tokens.borrow().last().unwrap(), 8);
    let _ = &mut fake;
}
