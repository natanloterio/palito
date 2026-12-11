#![cfg(feature = "cuda")]
//! Packed varlen embedding batches on the real EmbeddingGemma-2 270M GGUF (GPU).
//!
//! `embed_batch` packs several sequences into one bidirectional forward
//! (segment-restricted attention, local RoPE positions, per-sequence mean pool)
//! and routes projections of >= 128 packed tokens to S16 INT8 MMQ. Every vector
//! must match the one-at-a-time `embed()` vector.

use palito::{
    Config,
    backend::Backend,
    cuda::{CudaMatmul, CudaOptions, KvCacheType, open_backend},
};
use std::path::PathBuf;

const MODEL: &str = "models/ollama-recent/ollama--embeddinggemma-2--270m.gguf";
const MIN_COS: f64 = 0.99999;

fn model_path() -> Option<PathBuf> {
    // Worktrees live under <repo>/.worktrees/<name>: look in the crate, then the repo root.
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        crate_dir.join(MODEL),
        crate_dir.join("../..").join(MODEL),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let na: f64 = a.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    dot / (na * nb)
}

/// Token sequence of exactly `len` ids from the model's own tokenizer.
fn sequence(backend: &dyn Backend, seed: usize, len: usize) -> Vec<i32> {
    const WORDS: [&str; 12] = [
        "palito", "embedding", "kernel", "segment", "river", "quantum", "violet", "matrix",
        "harbor", "lantern", "cobalt", "meadow",
    ];
    let mut text = String::new();
    let mut i = seed;
    loop {
        text.push_str(WORDS[i % WORDS.len()]);
        text.push(' ');
        i = i * 7 + 3;
        let ids = backend.tokenize(&text).unwrap();
        if ids.len() >= len {
            return ids[..len].to_vec();
        }
    }
}

fn check_batch(backend: &mut dyn Backend, lens: &[usize], label: &str) {
    let inputs: Vec<Vec<i32>> = lens
        .iter()
        .enumerate()
        .map(|(i, &len)| sequence(backend, i + 1, len))
        .collect();
    let batched = backend.embed_batch(&inputs).unwrap();
    assert_eq!(batched.len(), inputs.len(), "{label}: one vector per input");
    for (i, (tokens, got)) in inputs.iter().zip(&batched).enumerate() {
        let single = backend.embed(tokens).unwrap();
        assert_eq!(got.len(), single.len(), "{label}: input {i} dimension");
        let cos = cosine(got, &single);
        eprintln!("{label}: input {i} ({} tokens) cos {cos:.9}", tokens.len());
        assert!(
            cos >= MIN_COS,
            "{label}: input {i} ({} tokens) batched vs single cosine {cos} < {MIN_COS}",
            tokens.len()
        );
    }
}

#[test]
fn embeddinggemma_packed_batches_match_single_embeds() {
    let Some(path) = model_path() else {
        eprintln!(
            "SKIPPED embeddinggemma_packed_batches_match_single_embeds: {MODEL} not found \
             (palito pull ollama:embeddinggemma-2:270m)"
        );
        return;
    };
    let config = Config {
        context_tokens: 2048,
        batch_tokens: 512,
        prefill_chunk: 512,
        threads: 4,
    };
    let options = CudaOptions {
        matmul: CudaMatmul::Int8Fast,
        kv_cache: KvCacheType::F16,
        fit_context: true,
        ..CudaOptions::default()
    };
    let mut backend = open_backend(&path, &config, options).unwrap();

    // Batch of one: the single-input path, bitwise.
    let one = sequence(backend.as_ref(), 5, 36);
    let single = backend.embed(&one).unwrap();
    let batched = backend.embed_batch(std::slice::from_ref(&one)).unwrap();
    assert_eq!(batched.len(), 1);
    assert!(
        batched[0].iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits()),
        "batch of 1 must be bitwise identical to embed()"
    );

    // < 128 packed tokens: F32 multi16 projections.
    check_batch(backend.as_mut(), &[3, 17, 9, 40, 1, 26], "below-mmq");
    // >= 128 packed tokens: S16 MMQ (split-K and wide tiles), mixed lengths incl. 1 token.
    check_batch(backend.as_mut(), &[36, 1, 203, 12, 90, 36, 7, 150], "above-mmq");
    // > 2048 packed tokens: several packed forwards plus a lone long sequence.
    check_batch(backend.as_mut(), &[700, 600, 500, 400, 1500, 64, 2], "multi-group");
}
