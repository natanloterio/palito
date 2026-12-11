//! Token-exact prefix reuse on a PLT1 dense model with int8 tensor-core prefill.
//! Needs a `.palito` dense model in `PALITO_PLT1_MODEL`, or
//! models/compat-qwen3-8b/qwen3-8b.palito.
#![cfg(all(feature = "cuda", feature = "qtip-research"))]

use palito::{
    Config,
    backend::Backend,
    cuda::{CudaBackend, CudaMatmul, CudaOptions},
};
use std::path::PathBuf;

fn model() -> PathBuf {
    std::env::var_os("PALITO_PLT1_MODEL").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/compat-qwen3-8b/qwen3-8b.palito"),
        PathBuf::from,
    )
}

fn open(prefix_cache: bool) -> CudaBackend {
    let config = Config {
        context_tokens: 2048,
        batch_tokens: 512,
        prefill_chunk: 512,
        threads: 4,
    };
    CudaBackend::open(
        &model(),
        &config,
        CudaOptions {
            matmul: CudaMatmul::Int8Fast,
            prefix_cache,
            // Two slots: no EAGLE-3 drafter, as in `serve --parallel N`.
            slots: 2,
            ..CudaOptions::default()
        },
    )
    .unwrap()
}

fn text(seed: usize) -> String {
    (0..90)
        .map(|i| format!("Record {} of batch {seed} lists valve {} at {} kPa.", i, (i * 7) % 13, 100 + i * 3))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Evaluates `prompt` as a prompt (between restore and store), split at `cuts`,
/// and returns the restored length and the final logits.
fn prefill(backend: &mut CudaBackend, prompt: &[i32], cuts: &[usize]) -> (usize, Vec<f32>) {
    backend.reset().unwrap();
    let restored = backend.restore_prefix(prompt).unwrap();
    let mut start = restored;
    for &end in cuts.iter().filter(|&&cut| cut > restored).chain([&prompt.len()]) {
        backend.evaluate(&prompt[start..end], start as u32).unwrap();
        start = end;
    }
    backend.store_prefix(prompt).unwrap();
    (restored, backend.logits().unwrap().to_vec())
}

fn every(step: usize, len: usize) -> Vec<usize> {
    (1..).map(|i| i * step).take_while(|&cut| cut < len).collect()
}

fn assert_same_bytes(a: &[f32], b: &[f32], label: &str) {
    let differing = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    assert_eq!(differing, 0, "{label}: {differing} of {} logits differ", a.len());
}

#[test]
#[ignore = "requires CUDA 13 and a dense PLT1 model (PALITO_PLT1_MODEL)"]
fn prompt_evaluation_is_chunk_invariant() {
    let mut backend = open(false);
    let prompt = backend.tokenize(&text(1)).unwrap();
    assert!(prompt.len() > 1100, "prompt has {} tokens", prompt.len());
    let n = prompt.len();
    let (_, reference) = prefill(&mut backend, &prompt, &every(512, n));
    for (label, cuts) in [
        ("13-token chunks", every(13, n)),
        ("a 1-token head", [vec![1], every(512, n)].concat()),
        ("a 1-token tail", [every(512, n - 1), vec![n - 1]].concat()),
        ("a 16-token tail", [every(512, n - 16), vec![n - 16]].concat()),
        ("chunks offset by 300", [vec![300], every(512, n - 300).iter().map(|c| c + 300).collect()].concat()),
    ] {
        let (_, logits) = prefill(&mut backend, &prompt, &cuts);
        assert_same_bytes(&logits, &reference, label);
    }
}

#[test]
#[ignore = "requires CUDA 13 and a dense PLT1 model (PALITO_PLT1_MODEL)"]
fn prefix_cache_resumes_at_the_divergence_token_with_uncached_logits() {
    let mut cached = open(true);
    let shared = text(2);
    let first = cached.tokenize(&format!("{shared} First question: which valve reads highest?")).unwrap();
    let second = cached.tokenize(&format!("{shared} Second question: list the valves above 200 kPa.")).unwrap();
    let common = first.iter().zip(&second).take_while(|(a, b)| a == b).count();
    assert!(common % 512 > 16, "divergence {common} should sit away from a chunk start");

    assert_eq!(prefill(&mut cached, &first, &every(512, first.len())).0, 0);
    let (restored, logits) = prefill(&mut cached, &second, &every(512, second.len()));
    assert_eq!(restored, common, "resumes at the divergence token");
    // The same prompt again resumes at its last token.
    let (again, repeated) = prefill(&mut cached, &second, &every(512, second.len()));
    assert_eq!(again, second.len() - 1);
    drop(cached);

    let mut uncached = open(false);
    let (_, expected) = prefill(&mut uncached, &second, &every(512, second.len()));
    assert_same_bytes(&logits, &expected, "resumed at the divergence token");
    assert_same_bytes(&repeated, &expected, "resumed at the last token");
}
