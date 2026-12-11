//! Server slots on a real model. Needs a GGUF in `PALITO_SLOT_MODEL`, or
//! models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf.
#![cfg(feature = "cuda")]

use palito::{
    Config, Error, GenerationMode,
    backend::Backend,
    chat::Message,
    cuda::{CudaBackend, CudaMatmul, CudaOptions, open_slot_backend},
    engine::{
        Completion, Device, Engine, EngineOptions, GenerationOptions, SlotEngine, SlotReply,
    },
    slots::{Advance, BatchRow, SlotBackend, SlotRun},
};
use std::path::PathBuf;

fn model() -> PathBuf {
    std::env::var_os("PALITO_SLOT_MODEL").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf"),
        PathBuf::from,
    )
}

fn config() -> Config {
    Config {
        context_tokens: 1024,
        batch_tokens: 512,
        prefill_chunk: 512,
        threads: 4,
    }
}

/// `PALITO_SLOT_PROFILE` picks the matmul profile (e.g. int8-fast for a MoE model).
fn profile() -> CudaMatmul {
    std::env::var("PALITO_SLOT_PROFILE").map_or(CudaMatmul::F32Tiled, |name| {
        clap::ValueEnum::from_str(&name, true).expect("unknown matmul profile")
    })
}

fn options(slots: u32) -> CudaOptions {
    CudaOptions {
        matmul: profile(),
        decode_graph: true,
        prefix_cache: true,
        slots,
        ..CudaOptions::default()
    }
}

fn open(slots: u32) -> Box<dyn SlotBackend> {
    open_slot_backend(&model(), &config(), options(slots)).unwrap()
}

/// A greedy sequence advanced one token at a time.
struct Sequence {
    slot: usize,
    prompt: usize,
    tokens: Vec<i32>,
}

fn begin(backend: &mut dyn SlotBackend, slot: usize, prompt: &[i32]) -> Sequence {
    backend.select_slot(slot).unwrap();
    backend.reset().unwrap();
    let restored = backend.restore_prefix(prompt).unwrap();
    backend
        .evaluate_for_sampling(&prompt[restored..], restored as u32)
        .unwrap();
    backend.store_prefix(prompt).unwrap();
    let first = backend.sample_greedy().unwrap();
    Sequence { slot, prompt: prompt.len(), tokens: vec![first] }
}

fn advance(backend: &mut dyn SlotBackend, sequence: &mut Sequence) {
    backend.select_slot(sequence.slot).unwrap();
    let position = sequence.prompt + sequence.tokens.len() - 1;
    backend
        .evaluate_for_sampling(&[*sequence.tokens.last().unwrap()], position as u32)
        .unwrap();
    let sampled = backend
        .sample_tokens_streaming(1, GenerationMode::FixedLength, &mut |_| Ok(()))
        .unwrap();
    sequence.tokens.extend(sampled);
}

fn run_alone(backend: &mut dyn SlotBackend, slot: usize, prompt: &[i32], count: usize) -> Vec<i32> {
    let mut sequence = begin(backend, slot, prompt);
    while sequence.tokens.len() < count {
        advance(backend, &mut sequence);
    }
    sequence.tokens
}

fn prompt(backend: &dyn SlotBackend, text: &str) -> Vec<i32> {
    backend.tokenize(text).unwrap()
}

const FRANCE: &str = "The capital of France is";
const RAIN: &str = "Write a short haiku about the rain:";

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn interleaved_slots_match_isolated_runs() {
    let mut backend = open(2);
    let (a, b) = (prompt(&*backend, FRANCE), prompt(&*backend, RAIN));
    let alone_a = run_alone(&mut *backend, 0, &a, 32);
    let alone_b = run_alone(&mut *backend, 1, &b, 32);
    backend.abandon_slot(0).unwrap();
    backend.abandon_slot(1).unwrap();
    let mut mixed_a = begin(&mut *backend, 0, &a);
    let mut mixed_b = begin(&mut *backend, 1, &b);
    while mixed_a.tokens.len() < 32 {
        advance(&mut *backend, &mut mixed_a);
        advance(&mut *backend, &mut mixed_b);
    }
    assert_eq!(mixed_a.tokens, alone_a);
    assert_eq!(mixed_b.tokens, alone_b);
}

/// Like `begin`, prefilling in two chunks split at `split`; returns the restored count.
fn begin_split(
    backend: &mut dyn SlotBackend,
    slot: usize,
    prompt: &[i32],
    split: usize,
    count: usize,
) -> (usize, Vec<i32>) {
    backend.select_slot(slot).unwrap();
    backend.reset().unwrap();
    let restored = backend.restore_prefix(prompt).unwrap();
    if restored < split {
        backend.evaluate(&prompt[restored..split], restored as u32).unwrap();
    }
    let from = restored.max(split);
    backend.evaluate_for_sampling(&prompt[from..], from as u32).unwrap();
    backend.store_prefix(prompt).unwrap();
    let mut sequence = Sequence {
        slot,
        prompt: prompt.len(),
        tokens: vec![backend.sample_greedy().unwrap()],
    };
    while sequence.tokens.len() < count {
        advance(backend, &mut sequence);
    }
    (restored, sequence.tokens)
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn a_slot_reuses_the_prompt_prefix_another_slot_cached() {
    let mut backend = open(3);
    let shared = "You are a careful assistant. Answer briefly and cite the rule you used. ".repeat(6);
    let a = prompt(&*backend, &format!("{shared}{FRANCE}"));
    let b = prompt(&*backend, &format!("{shared}{RAIN}"));
    let split = 64;
    assert!(a.len() > split + 4 && b.len() > split + 4 && a[..split] == b[..split]);
    // Uncached reference for b; then slot 1 holds unrelated K/V, so a copy that
    // misses a row cannot be hidden by the reference's leftovers.
    let (cold, alone_b) = begin_split(&mut *backend, 1, &b, split, 24);
    assert_eq!(cold, 0);
    backend.abandon_slot(1).unwrap();
    let other = prompt(&*backend, &"Count the stars: one two three four. ".repeat(12));
    begin_split(&mut *backend, 1, &other, split, 4);
    // Slot 0 caches a's prefix; slot 2 holds an unrelated prompt.
    begin_split(&mut *backend, 0, &a, split, 4);
    let rain = prompt(&*backend, RAIN);
    begin_split(&mut *backend, 2, &rain, 4, 4);
    // Slot 1 adopts slot 0's first chunk and must still match the uncached run.
    let (restored, shared_b) = begin_split(&mut *backend, 1, &b, split, 24);
    assert_eq!(restored, split);
    assert_eq!(shared_b, alone_b);
    // Slot 0 keeps its own prefix cache.
    assert!(backend.restorable(0, &a) >= split);
}

fn int8_fast_options(slots: u32) -> CudaOptions {
    CudaOptions {
        matmul: CudaMatmul::Int8Fast,
        kv_cache: palito::cuda::KvCacheType::F16,
        decode_graph: true,
        prefix_cache: true,
        slots,
        ..CudaOptions::default()
    }
}

/// Decodes `sequences` (already begun) together in batched steps until each has
/// `count` tokens.
fn advance_batched(backend: &mut dyn SlotBackend, sequences: &mut [Sequence], count: usize) {
    while sequences.iter().any(|s| s.tokens.len() < count) {
        let rows: Vec<BatchRow> = sequences
            .iter()
            .map(|s| BatchRow {
                slot: s.slot,
                token: *s.tokens.last().unwrap(),
                position: (s.prompt + s.tokens.len() - 1) as u32,
            })
            .collect();
        let next = backend.decode_batch(&rows).unwrap();
        for (sequence, token) in sequences.iter_mut().zip(next) {
            sequence.tokens.push(token);
        }
    }
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn batched_slot_decode_matches_isolated_decode() {
    // 1024 tokens per slot: the long row spans more attention chunks than the short ones.
    let config = Config { context_tokens: 4096, ..config() };
    let mut backend = open_slot_backend(&model(), &config, int8_fast_options(4)).unwrap();
    assert!(backend.batch_capacity() >= 3);
    let (a, b) = (prompt(&*backend, FRANCE), prompt(&*backend, RAIN));
    let long = prompt(&*backend, &"Explain how a compiler turns source code into machine code. ".repeat(40));
    assert!(long.len() > 400 && long.len() + 40 < 1024);
    let count = 32;
    let alone: Vec<Vec<i32>> = [&a, &b, &long]
        .iter()
        .map(|p| {
            let tokens = run_alone(&mut *backend, 0, p, count);
            backend.abandon_slot(0).unwrap();
            tokens
        })
        .collect();
    // Slots 1 and 3 run the same prompt: rows must not leak into each other.
    let mut sequences = vec![
        begin(&mut *backend, 0, &a),
        begin(&mut *backend, 1, &b),
        begin(&mut *backend, 2, &long),
        begin(&mut *backend, 3, &b),
    ];
    advance_batched(&mut *backend, &mut sequences, count);
    assert_eq!(sequences[1].tokens, sequences[3].tokens);
    for (sequence, alone) in sequences.iter().zip([&alone[0], &alone[1], &alone[2]]) {
        let agree = sequence.tokens.iter().zip(alone).take_while(|(x, y)| x == y).count();
        eprintln!("slot {}: {agree}/{count} tokens agree", sequence.slot);
        eprintln!("  batched {:?}\n  alone   {:?}", sequence.tokens, alone);
        // int8-fast batched projections may round differently from one-token decode;
        // on Qwen3-0.6B all 32 agree, so a short prefix is a safe exact check.
        assert!(agree >= 16, "slot {} diverged after {agree} tokens", sequence.slot);
    }
    // After batched steps a slot continues on its own from the right state.
    let mut tail = Sequence { slot: 0, prompt: a.len(), tokens: sequences[0].tokens.clone() };
    advance(&mut *backend, &mut tail);
    assert_eq!(tail.tokens.len(), count + 1);
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn batched_decode_over_a_shared_prefix_matches_isolated_decode() {
    // Slots that adopted one cached prefix attend to it once for all rows (cascade).
    let config = Config { context_tokens: 4096, ..config() };
    let mut backend = open_slot_backend(&model(), &config, int8_fast_options(4)).unwrap();
    let shared = "Explain how a compiler turns source code into machine code. ".repeat(40);
    // Slot 2's own tail spans several suffix chunks of the others' single one.
    let long_tail = "Now list the stages of an optimizing compiler in order. ".repeat(24);
    let prompts: Vec<Vec<i32>> = [FRANCE, RAIN, long_tail.as_str(), FRANCE]
        .iter()
        .map(|tail| prompt(&*backend, &format!("{shared}{tail}")))
        .collect();
    let split = prompt(&*backend, &shared).len() - 4;
    assert!(split > 400 && prompts.iter().all(|p| p[..split] == prompts[0][..split]));
    assert!(prompts[2].len() > split + 256);
    let count = 32;
    let alone: Vec<Vec<i32>> = prompts[..3]
        .iter()
        .map(|p| {
            let (cold, tokens) = begin_split(&mut *backend, 0, p, split, count);
            assert_eq!(cold, 0);
            backend.abandon_slot(0).unwrap();
            tokens
        })
        .collect();
    // Slot 0 evaluates the shared prefix; slots 1..3 adopt it and add their own tails.
    let mut sequences: Vec<Sequence> = prompts
        .iter()
        .enumerate()
        .map(|(slot, p)| {
            let (restored, tokens) = begin_split(&mut *backend, slot, p, split, 1);
            assert_eq!(restored, if slot == 0 { 0 } else { split });
            Sequence { slot, prompt: p.len(), tokens }
        })
        .collect();
    advance_batched(&mut *backend, &mut sequences, count);
    assert_eq!(sequences[0].tokens, sequences[3].tokens);
    for (sequence, alone) in sequences.iter().zip(&alone) {
        let agree = sequence.tokens.iter().zip(alone).take_while(|(x, y)| x == y).count();
        eprintln!("slot {}: {agree}/{count} tokens agree", sequence.slot);
        assert!(agree >= 16, "slot {} diverged after {agree} tokens", sequence.slot);
    }
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn batched_decode_of_more_than_eight_slots_matches_isolated_decode() {
    // Over 8 rows the batched LM head runs on tensor cores (matvec_q6k_mma16 for Q6_K).
    let slots = 12;
    let config = Config { context_tokens: 256 * slots as u32, ..config() };
    let mut backend = open_slot_backend(&model(), &config, int8_fast_options(slots)).unwrap();
    assert!(backend.batch_capacity() >= slots as usize);
    let texts = [FRANCE, RAIN, "List three prime numbers:", "The opposite of hot is"];
    let prompts: Vec<Vec<i32>> = texts.iter().map(|t| prompt(&*backend, t)).collect();
    let count = 32;
    let alone: Vec<Vec<i32>> = prompts
        .iter()
        .map(|p| {
            let tokens = run_alone(&mut *backend, 0, p, count);
            backend.abandon_slot(0).unwrap();
            tokens
        })
        .collect();
    let mut sequences: Vec<Sequence> = (0..slots as usize)
        .map(|slot| begin(&mut *backend, slot, &prompts[slot % prompts.len()]))
        .collect();
    advance_batched(&mut *backend, &mut sequences, count);
    for sequence in &sequences {
        let reference = &alone[sequence.slot % prompts.len()];
        let agree = sequence.tokens.iter().zip(reference).take_while(|(x, y)| x == y).count();
        eprintln!("slot {}: {agree}/{count} tokens agree", sequence.slot);
        assert!(agree >= 16, "slot {} diverged after {agree} tokens", sequence.slot);
        assert_eq!(sequence.tokens, sequences[sequence.slot % prompts.len()].tokens);
    }
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn switching_after_an_interrupted_burst_keeps_the_other_slot() {
    let mut backend = open(2);
    let (a, b) = (prompt(&*backend, FRANCE), prompt(&*backend, RAIN));
    let alone_b = run_alone(&mut *backend, 1, &b, 16);
    backend.abandon_slot(1).unwrap();
    let mut other = begin(&mut *backend, 1, &b);
    while other.tokens.len() < 4 {
        advance(&mut *backend, &mut other);
    }
    let cancelled = begin(&mut *backend, 0, &a);
    backend
        .evaluate_for_sampling(&[cancelled.tokens[0]], a.len() as u32)
        .unwrap();
    let mut seen = 0;
    let result = backend.sample_tokens_streaming(8, GenerationMode::FixedLength, &mut |_| {
        seen += 1;
        if seen == 2 { Err(Error::Cancelled) } else { Ok(()) }
    });
    assert!(matches!(result, Err(Error::Cancelled)));
    while other.tokens.len() < 16 {
        advance(&mut *backend, &mut other);
    }
    assert_eq!(other.tokens, alone_b);
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn abandoning_a_slot_clears_its_failure_for_the_next() {
    let mut backend = CudaBackend::open(&model(), &config(), options(2)).unwrap();
    let b = prompt(&backend, RAIN);
    let alone_b = run_alone(&mut backend, 1, &b, 8);
    backend.abandon_slot(1).unwrap();
    backend.select_slot(0).unwrap();
    backend.poison_status_for_test().unwrap();
    backend.abandon_slot(0).unwrap();
    assert_eq!(run_alone(&mut backend, 1, &b, 8), alone_b);
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn unread_failure_stays_on_its_slot_across_a_switch() {
    let mut backend = CudaBackend::open(&model(), &config(), options(2)).unwrap();
    let (a, b) = (prompt(&backend, FRANCE), prompt(&backend, RAIN));
    let alone_b = run_alone(&mut backend, 1, &b, 8);
    backend.abandon_slot(1).unwrap();

    // Start slot 1 so resuming it will switch without resetting the shared status word.
    let mut seq_b = begin(&mut backend, 1, &b);
    while seq_b.tokens.len() < 3 {
        advance(&mut backend, &mut seq_b);
    }

    // Run slot 0, then poison the shared status word as an unread speculative replay would.
    let seq_a = begin(&mut backend, 0, &a);
    backend.poison_status_for_test().unwrap();

    // Switching back to slot 1 must not leak slot 0's failure into slot 1.
    while seq_b.tokens.len() < 8 {
        advance(&mut backend, &mut seq_b);
    }
    assert_eq!(seq_b.tokens, alone_b);

    // Switching back to slot 0 must keep it failed until reset.
    backend.select_slot(0).unwrap();
    let next_pos = a.len() as u32;
    assert!(backend.evaluate_for_sampling(&[seq_a.tokens[0]], next_pos).is_err());
    assert!(backend.sample_greedy().is_err());

    // After reset, slot 0 is usable again.
    backend.reset().unwrap();
    let recovered = begin(&mut backend, 0, &a);
    assert_eq!(recovered.tokens[0], seq_a.tokens[0]);
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn reservation_counts_every_slot() {
    let one = open(1).memory_usage().unwrap().numerical_reservation_bytes;
    let two = open(2).memory_usage().unwrap().numerical_reservation_bytes;
    assert!(one < two);
}

fn engine_options(context: Option<u32>) -> EngineOptions {
    EngineOptions { context_tokens: context, ..EngineOptions::default() }
}

fn text_sink() -> Box<dyn FnMut(&str) -> bool> {
    Box::new(|_| true)
}

fn finish(engine: &mut SlotEngine, mut run: SlotRun) -> Completion {
    while let Advance::Working = run.advance(engine.backend_mut(), true).unwrap() {}
    match run.into_reply().unwrap() {
        SlotReply::Text(completion) => completion,
        SlotReply::Tools(_) => panic!("expected a text reply"),
    }
}

#[test]
fn cpu_refuses_several_slots() {
    let options = EngineOptions { device: Device::Cpu, ..EngineOptions::default() };
    let error = SlotEngine::open_slots(&model(), &options, 2).err().unwrap();
    assert!(error.to_string().contains("--parallel"));
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn context_is_split_between_slots() {
    let engine = SlotEngine::open_slots(&model(), &engine_options(Some(4096)), 4).unwrap();
    assert_eq!(engine.context_tokens(), 1024);
    assert_eq!(engine.slots(), 4);
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn prompt_over_the_slot_context_is_refused() {
    let mut engine = SlotEngine::open_slots(&model(), &engine_options(Some(1024)), 4).unwrap();
    let options = GenerationOptions::default();
    let error = engine
        .prepare_complete(&"word ".repeat(600), &options, text_sink())
        .err()
        .unwrap();
    assert!(error.to_string().contains("256-token context"), "{error}");
}

#[test]
#[ignore = "requires a GPU and PALITO_SLOT_MODEL"]
fn stepped_chat_matches_engine_chat_for_short_prompts() {
    let messages = [Message::user("Name three colors.")];
    let options = GenerationOptions {
        max_tokens: Some(48),
        stop: vec!["blue".into()],
        enable_thinking: false,
        ..GenerationOptions::default()
    };
    let expected = {
        let mut engine = Engine::open(&model(), &engine_options(Some(1024))).unwrap();
        engine.chat(&messages, &options, |_| true).unwrap()
    };
    let mut engine = SlotEngine::open_slots(&model(), &engine_options(Some(2048)), 2).unwrap();
    engine.backend_mut().select_slot(0).unwrap();
    let run = engine.prepare_chat(&messages, &options, text_sink()).unwrap();
    let completion = finish(&mut engine, run);
    assert_eq!(completion.text, expected.text);
    assert_eq!(completion.finish_reason, expected.finish_reason);
    assert_eq!(completion.generated_tokens, expected.generated_tokens);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "GPU slot planner test; run with --release")]
fn auto_kv_cascade_keeps_3x_context_per_slot_under_tight_vram_limit() {
    let path = model();
    if !path.exists() {
        return;
    }
    // Probe baseline weights + workspace reservation at minimum 256-token slot context in F16:
    let probe = SlotEngine::open_slots(
        &path,
        &EngineOptions {
            context_tokens: Some(1024), // 256 per slot across 4 slots
            kv_cache: palito::cuda::KvCacheType::F16,
            ..EngineOptions::default()
        },
        4,
    )
    .unwrap();
    assert_eq!(probe.kv_precision(), Some("f16"));
    drop(probe);

    // Measure 1024 per slot in F16 so we can set a tight GPU memory limit that fits ~1024
    // tokens/slot in F16 (2.0 B/elem) and ~3200+ tokens/slot in Q4_0 (0.625 B/elem):
    let base_f16 = open_slot_backend(
        &path,
        &Config {
            context_tokens: 1024,
            batch_tokens: 512,
            prefill_chunk: 512,
            threads: 4,
        },
        CudaOptions {
            matmul: CudaMatmul::Int8Fast,
            kv_cache: palito::cuda::KvCacheType::F16,
            decode_graph: true,
            slots: 4,
            ..CudaOptions::default()
        },
    )
    .unwrap();
    let tight_limit = base_f16.memory_usage().unwrap().numerical_reservation_bytes + (8 << 20);
    drop(base_f16);

    let f16_slots = SlotEngine::open_slots(
        &path,
        &EngineOptions {
            context_tokens: None,
            gpu_memory_limit_bytes: Some(tight_limit),
            kv_cache: palito::cuda::KvCacheType::F16,
            ..EngineOptions::default()
        },
        4,
    )
    .unwrap();
    let f16_ctx = f16_slots.context_tokens();
    assert_eq!(f16_slots.kv_precision(), Some("f16"));
    drop(f16_slots);

    // Under Auto, open_cuda_slots cascades F16 -> Q8_0 -> Q4_0 across all 4 slots!
    let auto_slots = SlotEngine::open_slots(
        &path,
        &EngineOptions {
            context_tokens: None,
            gpu_memory_limit_bytes: Some(tight_limit),
            kv_cache: palito::cuda::KvCacheType::Auto,
            ..EngineOptions::default()
        },
        4,
    )
    .unwrap();
    let auto_ctx = auto_slots.context_tokens();
    assert_eq!(auto_slots.kv_precision(), Some("q4_0"));
    assert!(
        auto_ctx >= f16_ctx * 3,
        "expected >=3x context per slot via F16->Q8_0->Q4_0 cascade, got auto={auto_ctx} vs f16={f16_ctx}"
    );
    drop(auto_slots);

    // Also verify the intermediate Q8_0 step when explicit 4 x 1536 = 6144 total tokens
    // exceeds F16 under `tight_limit` while fitting in Q8_0:
    let q8_slots = SlotEngine::open_slots(
        &path,
        &EngineOptions {
            context_tokens: Some(6144), // 1536 per slot
            gpu_memory_limit_bytes: Some(tight_limit),
            kv_cache: palito::cuda::KvCacheType::Auto,
            ..EngineOptions::default()
        },
        4,
    )
    .unwrap();
    assert_eq!(q8_slots.kv_precision(), Some("q8_0"));
    assert_eq!(q8_slots.context_tokens(), 1536);
}

