use palito::{
    Config, Error, Executor, GenerationMode, Result,
    backend::{Backend, Capabilities, ModelInfo},
    engine::{FinishReason, SlotReply},
    sampling::{Sampler, Sampling},
    slots::{Advance, CancelFlag, INTERACTIVE_PREFILL_CHUNK, SlotBackend, SlotRun},
    vision::PromptChunk,
};
use std::sync::Arc;

const EOG: i32 = 1;
const VOCABULARY: usize = 64;
const EMB_DIM: usize = 4;

struct PrefixCachingMultimodalBackend {
    info: ModelInfo,
    position: u32,
    reset_clean: bool,
    evaluated_history: Vec<i32>,
    cached_prefix: Option<Vec<i32>>,
    token_evals: Vec<(Vec<i32>, u32)>,
    embedding_evals: Vec<(usize, u32)>,
    restore_calls: Vec<Vec<i32>>,
    store_calls: Vec<Vec<i32>>,
    logits: Vec<f32>,
    cancel_after_evals: Option<(usize, CancelFlag)>,
    eval_counter: usize,
}

impl PrefixCachingMultimodalBackend {
    fn new() -> Self {
        Self {
            info: ModelInfo {
                backend: "test-mm-prefix".into(),
                revision: "test".into(),
                architecture: "test".into(),
                tensor_types: vec![],
                weight_bytes: 0,
                parameters: 0,
                context_tokens: 4096,
                batch_tokens: 2048,
                vocab_tokens: VOCABULARY as u32,
                capabilities: Capabilities {
                    token_step: true,
                    chunked_prefill: true,
                },
            },
            position: 0,
            reset_clean: true,
            evaluated_history: Vec::new(),
            cached_prefix: None,
            token_evals: Vec::new(),
            embedding_evals: Vec::new(),
            restore_calls: Vec::new(),
            store_calls: Vec::new(),
            logits: vec![0.0; VOCABULARY],
            cancel_after_evals: None,
            eval_counter: 0,
        }
    }

    fn clear_turn_logs(&mut self) {
        self.token_evals.clear();
        self.embedding_evals.clear();
        self.restore_calls.clear();
        self.store_calls.clear();
        self.eval_counter = 0;
    }

    fn token_at(&self, position: u32) -> i32 {
        (position % 29) as i32 + 2
    }

    fn maybe_trigger_cancel(&mut self) {
        self.eval_counter += 1;
        if let Some((limit, ref flag)) = self.cancel_after_evals
            && self.eval_counter >= limit
        {
            flag.cancel();
        }
    }
}

impl Backend for PrefixCachingMultimodalBackend {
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
        self.reset_clean = true;
        self.evaluated_history.clear();
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        assert_eq!(
            position, self.position,
            "token evaluation out of order: got pos {position}, expected {}",
            self.position
        );
        self.reset_clean = false;
        self.token_evals.push((tokens.to_vec(), position));
        self.evaluated_history.extend_from_slice(tokens);
        self.position += tokens.len() as u32;
        let next = self.token_at(self.position) as usize;
        self.logits = vec![0.0; VOCABULARY];
        self.logits[next] = 1.0;
        self.maybe_trigger_cancel();
        Ok(())
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        Ok(self.token_at(self.position))
    }

    fn is_eog(&self, token: i32) -> bool {
        token == EOG
    }

    fn restore_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        if !self.reset_clean || self.position != 0 {
            return Err(Error::Invalid(
                "prefix restoration requires a reset backend".into(),
            ));
        }
        self.restore_calls.push(prompt.to_vec());
        let matched = match &self.cached_prefix {
            Some(cached) => cached
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count(),
            None => 0,
        };
        if matched > 0 {
            self.reset_clean = false;
            self.position = matched as u32;
            self.evaluated_history.extend_from_slice(&prompt[..matched]);
            let next = self.token_at(self.position) as usize;
            self.logits = vec![0.0; VOCABULARY];
            self.logits[next] = 1.0;
        }
        Ok(matched)
    }

    fn store_prefix(&mut self, prompt: &[i32]) -> Result<()> {
        assert_eq!(
            self.evaluated_history, prompt,
            "store_prefix must only snapshot the exact evaluated leading token prefix"
        );
        self.store_calls.push(prompt.to_vec());
        self.cached_prefix = Some(prompt.to_vec());
        Ok(())
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(EMB_DIM)
    }

    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        assert_eq!(embeddings.len() % EMB_DIM, 0);
        let count = embeddings.len() / EMB_DIM;
        assert_eq!(
            position, self.position,
            "embedding evaluation out of order: got pos {position}, expected {}",
            self.position
        );
        self.reset_clean = false;
        self.embedding_evals.push((count, position));
        self.position += count as u32;
        let next = self.token_at(self.position) as usize;
        self.logits = vec![0.0; VOCABULARY];
        self.logits[next] = 1.0;
        self.maybe_trigger_cancel();
        Ok(())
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

impl SlotBackend for PrefixCachingMultimodalBackend {
    fn slot_count(&self) -> usize {
        1
    }

    fn select_slot(&mut self, _: usize) -> Result<()> {
        Ok(())
    }

    fn restorable(&self, _: usize, prompt: &[i32]) -> usize {
        match &self.cached_prefix {
            Some(cached) => cached
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count(),
            None => 0,
        }
    }

    fn abandon_slot(&mut self, _: usize) -> Result<()> {
        Ok(())
    }

    fn device_alive(&mut self) -> Result<()> {
        Ok(())
    }
}

fn make_embeddings(count: usize, seed: f32) -> PromptChunk {
    PromptChunk::embeddings_1d(vec![seed; count * EMB_DIM], count)
}

fn make_tokens(start: i32, count: usize) -> Vec<i32> {
    (0..count).map(|i| ((start + i as i32) % 29) + 2).collect()
}

#[test]
fn test_slot_run_multimodal_caches_and_reuses_leading_text_prefix() {
    let mut backend = PrefixCachingMultimodalBackend::new();
    let system_prefix = make_tokens(5, 10);
    let user_turn_1 = vec![20, 21, 22];
    let user_turn_2 = vec![25, 26];

    // Turn 1: cold cache, must evaluate leading tokens + frame 1 + suffix 1, and store prefix.
    let mut run1 = SlotRun::from_multimodal_token_sink(
        vec![
            PromptChunk::Tokens(system_prefix.clone()),
            make_embeddings(6, 1.0),
            PromptChunk::Tokens(user_turn_1.clone()),
        ],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert_eq!(run1.prompt(), system_prefix.as_slice());
    assert_eq!(run1.advance(&mut backend, false).unwrap(), Advance::Finished);
    let SlotReply::Text(comp1) = run1.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(comp1.cached_tokens, 0);
    assert_eq!(backend.restore_calls, vec![system_prefix.clone()]);
    assert_eq!(backend.store_calls, vec![system_prefix.clone()]);
    assert_eq!(
        backend.token_evals,
        vec![(system_prefix.clone(), 0), (user_turn_1, 16)]
    );
    assert_eq!(backend.embedding_evals, vec![(6, 10)]);

    // Turn 2: same leading text prefix + new frame 2 + new suffix 2.
    // Must reuse the cached 10 leading tokens without re-evaluating them.
    backend.clear_turn_logs();
    let mut run2 = SlotRun::from_multimodal_token_sink(
        vec![
            PromptChunk::Tokens(system_prefix.clone()),
            make_embeddings(8, 2.0),
            PromptChunk::Tokens(user_turn_2.clone()),
        ],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert_eq!(run2.advance(&mut backend, false).unwrap(), Advance::Finished);
    let SlotReply::Text(comp2) = run2.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(comp2.cached_tokens, system_prefix.len());
    assert_eq!(backend.restore_calls, vec![system_prefix.clone()]);
    assert_eq!(
        backend.token_evals,
        vec![(user_turn_2, 18)],
        "leading text prefix must not be re-evaluated on cache hit"
    );
    assert_eq!(
        backend.embedding_evals,
        vec![(8, 10)],
        "new frame embeddings must start immediately after restored prefix"
    );
}

#[test]
fn test_slot_run_multimodal_prefix_change_invalidates_cleanly() {
    let mut backend = PrefixCachingMultimodalBackend::new();
    let prefix_a = vec![2, 3, 4, 5, 6, 7];
    let prefix_b = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let suffix = vec![28, 29];

    // Turn 1: populate cache with prefix_a.
    let mut run1 = SlotRun::from_multimodal_token_sink(
        vec![
            PromptChunk::Tokens(prefix_a.clone()),
            make_embeddings(4, 1.0),
            PromptChunk::Tokens(suffix.clone()),
        ],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert_eq!(run1.advance(&mut backend, false).unwrap(), Advance::Finished);

    // Turn 2: switch to completely different prefix_b -> invalidates cleanly, no KV drift.
    backend.clear_turn_logs();
    let mut run2 = SlotRun::from_multimodal_token_sink(
        vec![
            PromptChunk::Tokens(prefix_b.clone()),
            make_embeddings(5, 2.0),
            PromptChunk::Tokens(suffix.clone()),
        ],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert_eq!(run2.advance(&mut backend, false).unwrap(), Advance::Finished);
    let SlotReply::Text(comp2) = run2.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(comp2.cached_tokens, 0);
    assert_eq!(
        backend.token_evals,
        vec![(prefix_b.clone(), 0), (suffix.clone(), 13)]
    );
    assert_eq!(backend.embedding_evals, vec![(5, 8)]);
    assert_eq!(backend.store_calls, vec![prefix_b.clone()]);

    // Turn 3: reuse prefix_b -> full cache hit on the new prefix.
    backend.clear_turn_logs();
    let mut run3 = SlotRun::from_multimodal_token_sink(
        vec![
            PromptChunk::Tokens(prefix_b.clone()),
            make_embeddings(3, 3.0),
            PromptChunk::Tokens(suffix.clone()),
        ],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert_eq!(run3.advance(&mut backend, false).unwrap(), Advance::Finished);
    let SlotReply::Text(comp3) = run3.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(comp3.cached_tokens, prefix_b.len());
    assert_eq!(backend.token_evals, vec![(suffix, 11)]);
    assert_eq!(backend.embedding_evals, vec![(3, 8)]);
}

#[test]
fn test_slot_run_multimodal_cancel_flag_aborts_mid_prefill() {
    let mut backend = PrefixCachingMultimodalBackend::new();
    let cancel_flag = CancelFlag::new();
    // Trigger cancellation right after the first prefill chunk (512 tokens).
    backend.cancel_after_evals = Some((1, cancel_flag.clone()));

    let long_prefix = make_tokens(2, INTERACTIVE_PREFILL_CHUNK + 128);
    let mut run = SlotRun::from_multimodal_token_sink(
        vec![
            PromptChunk::Tokens(long_prefix),
            make_embeddings(INTERACTIVE_PREFILL_CHUNK + 64, 1.0),
            PromptChunk::Tokens(vec![10, 11, 12]),
        ],
        4,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    )
    .with_cancel_flag(cancel_flag);

    assert_eq!(run.advance(&mut backend, false).unwrap(), Advance::Finished);
    assert_eq!(
        backend.token_evals.len(),
        1,
        "must abort immediately after first chunk when CancelFlag is set"
    );
    assert_eq!(backend.token_evals[0].0.len(), INTERACTIVE_PREFILL_CHUNK);
    assert!(
        backend.embedding_evals.is_empty(),
        "embeddings must not be evaluated after mid-prefill cancel"
    );
    assert!(
        backend.store_calls.is_empty(),
        "partial cancelled prefix must not be stored in prefix cache"
    );

    let SlotReply::Text(comp) = run.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(comp.finish_reason, FinishReason::Cancelled);
}

#[test]
fn test_executor_multimodal_streaming_and_constrained_cache_leading_prefix() {
    let backend = PrefixCachingMultimodalBackend::new();
    let config = Config {
        context_tokens: 4096,
        batch_tokens: 2048,
        prefill_chunk: 512,
        threads: 1,
    };
    let mut executor = Executor::new(backend, config).unwrap();

    let system_prefix = make_tokens(3, 12);
    let suffix_1 = vec![20, 21];
    let suffix_2 = vec![22, 23, 24];
    let new_prefix = make_tokens(15, 9);

    // Turn 1 (streaming): cold cache.
    let s1 = executor
        .generate_multimodal_streaming(
            &[
                PromptChunk::Tokens(system_prefix.clone()),
                make_embeddings(5, 1.0),
                PromptChunk::Tokens(suffix_1),
            ],
            1,
            GenerationMode::FixedLength,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(s1.cached_prompt_tokens, 0);

    // Turn 2 (streaming): warm cache, same leading prefix.
    let s2 = executor
        .generate_multimodal_streaming(
            &[
                PromptChunk::Tokens(system_prefix.clone()),
                make_embeddings(7, 2.0),
                PromptChunk::Tokens(suffix_2.clone()),
            ],
            1,
            GenerationMode::FixedLength,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(s2.cached_prompt_tokens, system_prefix.len());

    // Turn 3 (constrained): warm cache, same leading prefix.
    let mut sampler = Sampler::new(Sampling::GREEDY).unwrap();
    let s3 = executor
        .generate_multimodal_constrained(
            &[
                PromptChunk::Tokens(system_prefix.clone()),
                make_embeddings(4, 3.0),
                PromptChunk::Tokens(suffix_2.clone()),
            ],
            1,
            GenerationMode::FixedLength,
            &mut sampler,
            None,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(s3.cached_prompt_tokens, system_prefix.len());

    // Turn 4 (streaming): changed leading prefix -> cache invalidated cleanly.
    let s4 = executor
        .generate_multimodal_streaming(
            &[
                PromptChunk::Tokens(new_prefix.clone()),
                make_embeddings(6, 4.0),
                PromptChunk::Tokens(suffix_2),
            ],
            1,
            GenerationMode::FixedLength,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(s4.cached_prompt_tokens, 0);
}

#[test]
fn test_multimodal_without_leading_tokens_skips_prefix_cache() {
    let mut backend = PrefixCachingMultimodalBackend::new();
    let trailing = vec![10, 11, 12];

    let mut run = SlotRun::from_multimodal_token_sink(
        vec![make_embeddings(5, 1.0), PromptChunk::Tokens(trailing.clone())],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert!(run.prompt().is_empty());
    assert_eq!(run.advance(&mut backend, false).unwrap(), Advance::Finished);
    let SlotReply::Text(comp) = run.into_reply().unwrap() else {
        panic!("expected SlotReply::Text");
    };
    assert_eq!(comp.cached_tokens, 0);
    assert!(backend.restore_calls.is_empty());
    assert!(backend.store_calls.is_empty());
    assert_eq!(backend.embedding_evals, vec![(5, 0)]);
    assert_eq!(backend.token_evals, vec![(trailing, 5)]);
}

#[test]
fn test_multimodal_chunk_validation_rejects_mismatched_grid_and_deepstack() {
    let bad_grid = PromptChunk::Embeddings {
        data: vec![1.0; 6 * EMB_DIM],
        count: 6,
        grid_w: 2,
        grid_h: 2,
        deepstack: Vec::new(),
    };
    let bad_deepstack = PromptChunk::Embeddings {
        data: vec![1.0; 6 * EMB_DIM],
        count: 6,
        grid_w: 3,
        grid_h: 2,
        deepstack: vec![vec![0.1; 5 * EMB_DIM]],
    };
    let valid_spatial = PromptChunk::Embeddings {
        data: vec![1.0; 6 * EMB_DIM],
        count: 6,
        grid_w: 3,
        grid_h: 2,
        deepstack: vec![vec![0.1; 6 * EMB_DIM], vec![0.2; 6 * EMB_DIM]],
    };

    // Executor rejects bad grid and bad deepstack, accepts valid spatial + deepstack
    let mut exec = Executor::new(
        PrefixCachingMultimodalBackend::new(),
        Config {
            context_tokens: 128,
            batch_tokens: 32,
            prefill_chunk: 32,
            threads: 1,
        },
    )
    .unwrap();
    let err = exec
        .generate_multimodal_streaming(&[bad_grid.clone()], 1, GenerationMode::FixedLength, |_| {
            Ok(())
        })
        .unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");
    let err = exec
        .generate_multimodal_streaming(
            &[bad_deepstack.clone()],
            1,
            GenerationMode::FixedLength,
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");
    exec.generate_multimodal_streaming(
        &[valid_spatial.clone()],
        1,
        GenerationMode::FixedLength,
        |_| Ok(()),
    )
    .unwrap();

    // SlotRun rejects bad grid and bad deepstack, accepts valid spatial + deepstack
    let mut backend = PrefixCachingMultimodalBackend::new();
    let mut run_bad_grid = SlotRun::from_multimodal_token_sink(
        vec![bad_grid],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    let err = run_bad_grid.advance(&mut backend, false).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");

    let mut run_bad_ds = SlotRun::from_multimodal_token_sink(
        vec![bad_deepstack],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    let err = run_bad_ds.advance(&mut backend, false).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "expected Error::Invalid, got {err:?}");

    let mut run_valid = SlotRun::from_multimodal_token_sink(
        vec![valid_spatial],
        1,
        Sampler::new(Sampling::GREEDY).unwrap(),
        Arc::from([EOG]),
        |_| true,
    );
    assert_eq!(run_valid.advance(&mut backend, false).unwrap(), Advance::Finished);
}
