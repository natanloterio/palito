//! Batched last prompt chunks across slots (`SlotBackend::prefill_batch`) give every
//! slot the bytes of evaluating its prompt alone. Needs a `.palito` dense model in
//! `PALITO_PLT1_MODEL`, or models/compat-qwen3-8b/qwen3-8b.palito.
#![cfg(all(feature = "cuda", feature = "qtip-research"))]

use palito::{
    Config,
    backend::Backend,
    cuda::{CudaBackend, CudaMatmul, CudaOptions, KvCacheType},
    slots::{PromptRow, SlotBackend},
};
use std::path::PathBuf;

const SLOTS: usize = 4;
const STEPS: usize = 6;

fn model() -> PathBuf {
    std::env::var_os("PALITO_PLT1_MODEL").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/compat-qwen3-8b/qwen3-8b.palito"),
        PathBuf::from,
    )
}

fn open() -> CudaBackend {
    let config = Config {
        context_tokens: 8192,
        batch_tokens: 512,
        prefill_chunk: 512,
        threads: 4,
    };
    CudaBackend::open(
        &model(),
        &config,
        CudaOptions {
            matmul: CudaMatmul::Int8Fast,
            prefix_cache: true,
            slots: SLOTS as u32,
            kv_cache: KvCacheType::F16,
            // As `serve --parallel N` with greedy requests.
            decode_graph: true,
            ..CudaOptions::default()
        },
    )
    .unwrap()
}

fn shared() -> String {
    (0..60)
        .map(|i| format!("Record {i} lists valve {} at {} kPa.", (i * 7) % 13, 100 + i * 3))
        .collect::<Vec<_>>()
        .join(" ")
}

fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best as i32
}

fn assert_same_bytes(a: &[f32], b: &[f32], label: &str) {
    let differing = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(differing, 0, "{label}: {differing} of {} logits differ", a.len());
}

/// Greedy continuation on the selected slot from `token` at `position`: the
/// logits of each step.
fn continue_greedy(backend: &mut CudaBackend, mut token: i32, mut position: usize) -> Vec<Vec<f32>> {
    let mut steps = Vec::new();
    for _ in 0..STEPS {
        backend.evaluate(&[token], position as u32).unwrap();
        let logits = backend.logits().unwrap().to_vec();
        token = argmax(&logits);
        position += 1;
        steps.push(logits);
    }
    steps
}

#[test]
#[ignore = "requires CUDA 13 and a dense PLT1 model (PALITO_PLT1_MODEL)"]
fn batched_slot_prompts_match_one_slot_prompts() {
    let mut backend = open();
    assert!(backend.prompt_batch_capacity() > 0, "slot prompt batching unsupported");
    let base = shared();
    let warm = backend.tokenize(&format!("{base} Question 0: summarize.")).unwrap();
    let questions = [
        "Question 1: which valve reads highest?",
        "Question 2: list every valve above 200 kPa, sorted by pressure, then explain which records repeat a valve number and why that could matter for a maintenance crew planning the next inspection round.",
        "Q3?",
    ];
    let prompts: Vec<Vec<i32>> = questions
        .iter()
        .map(|q| backend.tokenize(&format!("{base} {q}")).unwrap())
        .collect();

    // Slot 0 holds the shared prefix.
    backend.select_slot(0).unwrap();
    backend.reset().unwrap();
    assert_eq!(backend.restore_prefix(&warm).unwrap(), 0);
    for (i, chunk) in warm.chunks(512).enumerate() {
        backend.evaluate(chunk, (i * 512) as u32).unwrap();
    }
    backend.store_prefix(&warm).unwrap();

    // Reference: each prompt alone on its slot.
    let mut expected = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let slot = i + 1;
        backend.select_slot(slot).unwrap();
        backend.reset().unwrap();
        let restored = backend.restore_prefix(prompt).unwrap();
        assert!(restored > 100 && restored < prompt.len(), "restored {restored}");
        backend.evaluate(&prompt[restored..], restored as u32).unwrap();
        backend.store_prefix(prompt).unwrap();
        let logits = backend.logits().unwrap().to_vec();
        let first = argmax(&logits);
        let steps = continue_greedy(&mut backend, first, prompt.len());
        expected.push((restored, first, steps));
    }

    // Batched: the same slots, cleared, restore then one pass.
    for slot in 1..SLOTS {
        backend.abandon_slot(slot).unwrap();
    }
    let mut restored = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        backend.select_slot(i + 1).unwrap();
        backend.reset().unwrap();
        restored.push(backend.restore_prefix(prompt).unwrap());
    }
    let rows: Vec<PromptRow> = prompts
        .iter()
        .enumerate()
        .map(|(i, prompt)| PromptRow {
            slot: i + 1,
            position: restored[i] as u32,
            tokens: &prompt[restored[i]..],
        })
        .collect();
    let firsts = backend.prefill_batch(&rows).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
        let (expected_restored, expected_first, expected_steps) = &expected[i];
        assert_eq!(restored[i], *expected_restored, "slot {} restore", i + 1);
        assert_eq!(firsts[i], *expected_first, "slot {} first token", i + 1);
        backend.select_slot(i + 1).unwrap();
        backend.store_prefix(prompt).unwrap();
        let steps = continue_greedy(&mut backend, firsts[i], prompt.len());
        for (step, (a, b)) in steps.iter().zip(expected_steps).enumerate() {
            assert_same_bytes(a, b, &format!("slot {} step {step}", i + 1));
        }
    }
}
