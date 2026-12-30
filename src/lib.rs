pub mod audio;
pub mod autotune;
pub mod backend;
pub mod chat;
pub mod engine;
pub mod expert_io;
pub mod expert_ram;
pub mod grammar;
pub mod ffi;
pub mod hub;
pub mod manager;
pub mod sampling;
pub mod slots;
pub mod stop;
pub mod stream;
pub mod cpu;
pub mod reference;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
mod gguf;
pub mod offload;
mod kernels;
#[cfg(feature = "ktransformers")]
pub mod ktransformers;
pub mod tokenizer;
pub mod fp8;
pub mod nvfp4;
pub mod plt1;
pub mod plt2;
#[cfg(feature = "qtip-research")]
pub mod qtip;
pub mod speculative;
pub mod tools;
pub mod vision;
mod transformer;

use backend::{Backend, ModelInfo};
use serde::Serialize;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("invalid request or configuration: {0}")]
    Invalid(String),
    #[error("backend failure: {0}")]
    Backend(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A streaming callback asked to stop generation.
    #[error("generation cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, Serialize)]
pub struct Config {
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub prefill_chunk: u32,
    pub threads: u32,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.context_tokens == 0
            || self.context_tokens > i32::MAX as u32
            || self.batch_tokens == 0
            || self.batch_tokens > self.context_tokens
            || self.prefill_chunk == 0
            || self.prefill_chunk > self.batch_tokens
            || self.threads == 0
            || self.threads > i32::MAX as u32
        {
            return Err(Error::Invalid(
                "require 0 < chunk <= batch <= context <= i32::MAX and 0 < threads <= i32::MAX"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Trained context length from GGUF metadata (`<architecture>.context_length`),
/// read from the file header only.
pub fn model_context_tokens(path: &std::path::Path) -> Result<u32> {
    let metadata = gguf::Gguf::read_scalar_metadata(path)?;
    let arch = match metadata.get("general.architecture") {
        Some(gguf::Value::Text(arch)) => arch.clone(),
        _ => return Err(Error::Invalid("GGUF: missing general.architecture".into())),
    };
    match metadata.get(&format!("{arch}.context_length")) {
        Some(gguf::Value::Integer(n)) if *n > 0 => Ok(u32::try_from(*n).unwrap_or(u32::MAX)),
        _ => Err(Error::Invalid(format!("GGUF: missing {arch}.context_length"))),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GenerationMode {
    UntilEog,
    FixedLength,
}

#[derive(Debug, Serialize)]
pub struct Sample {
    pub prefill_ns: u64,
    pub ttft_ns: u64,
    pub decode_ns: u64,
    pub decode_steps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_passes: Option<usize>,
    #[serde(skip_serializing_if = "is_zero")]
    pub forced_tokens: usize,
    pub generated_tokens: Vec<i32>,
    pub cached_prompt_tokens: usize,
    pub speculation: Option<backend::SpeculationStats>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

pub struct Executor<B: Backend> {
    backend: B,
    config: Config,
}

impl<B: Backend> Executor<B> {
    pub fn new(backend: B, config: Config) -> Result<Self> {
        config.validate()?;
        let info = backend.info();
        if !info.capabilities.token_step
            || (!info.capabilities.chunked_prefill && config.prefill_chunk < config.context_tokens)
        {
            return Err(Error::Invalid(
                "backend lacks token-step or requested chunked-prefill capability".into(),
            ));
        }
        if config.context_tokens > info.context_tokens || config.batch_tokens > info.batch_tokens {
            return Err(Error::Invalid(
                "requested plan exceeds backend context or batch capacity".into(),
            ));
        }
        Ok(Self { backend, config })
    }

    pub fn info(&self) -> &ModelInfo {
        self.backend.info()
    }

    pub fn memory_usage(&self) -> Option<backend::MemoryUsage> {
        self.backend.memory_usage()
    }

    pub fn kv_precision(&self) -> Option<&'static str> {
        self.backend.kv_precision()
    }

    pub fn embedding_dim(&self) -> Option<usize> {
        self.backend.embedding_dim()
    }

    pub fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.config.context_tokens as usize
            || tokens
                .iter()
                .any(|&t| t < 0 || t as u32 >= self.info().vocab_tokens)
        {
            return Err(Error::Invalid(
                "empty tokens, invalid token ID, or input exceeds context".into(),
            ));
        }
        self.backend.embed(tokens)
    }

    /// Embeds several inputs, packed into batched forwards where the backend supports it.
    pub fn embed_batch(&mut self, inputs: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        let context = self.config.context_tokens as usize;
        let vocab = self.info().vocab_tokens;
        if inputs.iter().any(|tokens| {
            tokens.is_empty()
                || tokens.len() > context
                || tokens.iter().any(|&t| t < 0 || t as u32 >= vocab)
        }) {
            return Err(Error::Invalid(
                "empty tokens, invalid token ID, or input exceeds context".into(),
            ));
        }
        self.backend.embed_batch(inputs)
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.backend.tokenize(text)
    }

    pub fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.backend.detokenize(tokens)
    }

    pub fn shared_tokenizer(&self) -> Option<std::sync::Arc<crate::tokenizer::Tokenizer>> {
        self.backend.shared_tokenizer()
    }

    pub fn is_eog(&self, token: i32) -> bool {
        self.backend.is_eog(token)
    }

    pub fn on_request_complete(&mut self) -> Result<()> {
        self.backend.on_request_complete()
    }

    pub fn generate(
        &mut self,
        prompt: &[i32],
        max_tokens: u32,
        mode: GenerationMode,
    ) -> Result<Sample> {
        self.generate_streaming(prompt, max_tokens, mode, |_| Ok(()))
    }

    /// `generate`, passing each generated token to `on_token` as soon as it is
    /// sampled (same tokens, same order). An `on_token` error aborts the request.
    pub fn generate_streaming(
        &mut self,
        prompt: &[i32],
        max_tokens: u32,
        mode: GenerationMode,
        mut on_token: impl FnMut(i32) -> Result<()>,
    ) -> Result<Sample> {
        self.check_request(prompt, max_tokens)?;
        let start = Instant::now();
        let cached_prompt_tokens = self.prefill(prompt, false)?;
        let prefill_ns = nanos(start);
        let first = self.backend.sample_greedy()?;
        let ttft_ns = nanos(start);
        on_token(first)?;
        let mut generated_tokens = vec![first];
        let decode_start = Instant::now();
        while generated_tokens.len() < max_tokens as usize {
            let last = *generated_tokens.last().expect("first token exists");
            if mode == GenerationMode::UntilEog && self.backend.is_eog(last) {
                break;
            }
            let position = (prompt.len() + generated_tokens.len() - 1) as u32;
            self.backend.evaluate_for_sampling(&[last], position)?;
            let maximum = max_tokens as usize - generated_tokens.len();
            let sampled = self
                .backend
                .sample_tokens_streaming(maximum, mode, &mut on_token)?;
            if sampled.is_empty()
                || sampled.len() > maximum
                || sampled
                    .iter()
                    .any(|&token| token < 0 || token as u32 >= self.info().vocab_tokens)
            {
                return Err(Error::Backend("invalid sampled token batch".into()));
            }
            generated_tokens.extend(sampled);
        }
        let decode_steps = generated_tokens.len() - 1;
        let decode_ns = if decode_steps == 0 {
            0
        } else {
            nanos(decode_start)
        };
        let speculation = self.backend.speculation_stats();
        self.backend.on_request_complete()?;
        Ok(Sample {
            prefill_ns,
            ttft_ns,
            decode_ns,
            decode_steps,
            decode_passes: None,
            forced_tokens: 0,
            generated_tokens,
            cached_prompt_tokens,
            speculation,
        })
    }

    /// Generation drawing every token with `sampler` from the host logits (no
    /// token-only fast path). The prompt and generated tokens feed the
    /// sampler's repetition penalties. Same contract as `generate_streaming`.
    pub fn generate_sampled(
        &mut self,
        prompt: &[i32],
        max_tokens: u32,
        mode: GenerationMode,
        sampler: &mut sampling::Sampler,
        on_token: impl FnMut(i32) -> Result<()>,
    ) -> Result<Sample> {
        self.generate_constrained(prompt, max_tokens, mode, sampler, None, on_token)
    }

    /// `generate_sampled` with each token restricted to what `constraint`
    /// allows (a greedy `sampler` takes the best allowed token).
    pub fn generate_constrained(
        &mut self,
        prompt: &[i32],
        max_tokens: u32,
        mode: GenerationMode,
        sampler: &mut sampling::Sampler,
        mut constraint: Option<&mut (dyn grammar::LogitConstraint + '_)>,
        mut on_token: impl FnMut(i32) -> Result<()>,
    ) -> Result<Sample> {
        self.check_request(prompt, max_tokens)?;
        let start = Instant::now();
        sampler.check_vocabulary(self.info().vocab_tokens)?;
        sampler.begin(prompt);
        let forced_first = match constraint.as_deref_mut() {
            Some(c) => c.forced_next()?,
            None => None,
        };
        let cached_prompt_tokens = self.prefill(prompt, forced_first.is_none())?;
        let prefill_ns = nanos(start);
        let mut forced_tokens = 0usize;
        let first = match forced_first {
            Some(tok) => {
                sampler.accept(tok);
                forced_tokens += 1;
                tok
            }
            None => self.draw(sampler, constraint.as_deref_mut())?,
        };
        let ttft_ns = nanos(start);
        on_token(first)?;
        let mut generated_tokens = vec![first];
        let decode_start = Instant::now();
        let batch_cap = grammar::MAX_FF_BATCH
            .min(self.config.batch_tokens as usize)
            .max(1);
        let mut pending = Vec::with_capacity(batch_cap + 1);
        let mut decode_passes = 0usize;
        while generated_tokens.len() < max_tokens as usize {
            let last = *generated_tokens.last().expect("first token exists");
            if mode == GenerationMode::UntilEog && self.backend.is_eog(last) {
                break;
            }
            let position = (prompt.len() + generated_tokens.len() - 1) as u32;
            pending.clear();
            pending.push(last);
            while generated_tokens.len() < max_tokens as usize && pending.len() <= batch_cap {
                let next = match constraint.as_deref_mut() {
                    Some(c) => c.forced_next()?,
                    None => None,
                };
                let Some(tok) = next else { break };
                sampler.accept(tok);
                on_token(tok)?;
                generated_tokens.push(tok);
                forced_tokens += 1;
                if mode == GenerationMode::UntilEog && self.backend.is_eog(tok) {
                    break;
                }
                pending.push(tok);
            }
            if generated_tokens.len() >= max_tokens as usize {
                break;
            }
            let tail = *generated_tokens.last().expect("generated non-empty");
            if mode == GenerationMode::UntilEog && self.backend.is_eog(tail) {
                break;
            }
            if pending.len() > batch_cap {
                self.backend
                    .evaluate_for_sampling(&pending[..batch_cap], position)?;
                decode_passes += 1;
                continue;
            }
            self.backend.evaluate(&pending, position)?;
            decode_passes += 1;
            let token = self.draw(sampler, constraint.as_deref_mut())?;
            on_token(token)?;
            generated_tokens.push(token);
        }
        let decode_steps = generated_tokens.len() - 1;
        let decode_ns = if decode_steps == 0 { 0 } else { nanos(decode_start) };
        let speculation = self.backend.speculation_stats();
        self.backend.on_request_complete()?;
        Ok(Sample {
            prefill_ns,
            ttft_ns,
            decode_ns,
            decode_steps,
            decode_passes: (forced_tokens > 0).then_some(decode_passes),
            forced_tokens,
            generated_tokens,
            cached_prompt_tokens,
            speculation,
        })
    }

    /// Multimodal greedy streaming generation over alternating token IDs and vision embeddings.
    pub fn generate_multimodal_streaming(
        &mut self,
        chunks: &[vision::PromptChunk],
        max_tokens: u32,
        mode: GenerationMode,
        mut on_token: impl FnMut(i32) -> Result<()>,
    ) -> Result<Sample> {
        let prompt_len = self.check_multimodal_request(chunks, max_tokens)?;
        let start = Instant::now();
        let cached_prompt_tokens = self.prefill_chunks(chunks, false)?;
        let prefill_ns = nanos(start);
        let first = self.backend.sample_greedy()?;
        let ttft_ns = nanos(start);
        on_token(first)?;
        let mut generated_tokens = vec![first];
        let decode_start = Instant::now();
        while generated_tokens.len() < max_tokens as usize {
            let last = *generated_tokens.last().expect("first token exists");
            if mode == GenerationMode::UntilEog && self.backend.is_eog(last) {
                break;
            }
            let position = (prompt_len + generated_tokens.len() - 1) as u32;
            self.backend.evaluate_for_sampling(&[last], position)?;
            let maximum = max_tokens as usize - generated_tokens.len();
            let sampled = self
                .backend
                .sample_tokens_streaming(maximum, mode, &mut on_token)?;
            if sampled.is_empty()
                || sampled.len() > maximum
                || sampled
                    .iter()
                    .any(|&token| token < 0 || token as u32 >= self.info().vocab_tokens)
            {
                return Err(Error::Backend("invalid sampled token batch".into()));
            }
            generated_tokens.extend(sampled);
        }
        let decode_steps = generated_tokens.len() - 1;
        let decode_ns = if decode_steps == 0 {
            0
        } else {
            nanos(decode_start)
        };
        let speculation = self.backend.speculation_stats();
        self.backend.on_request_complete()?;
        Ok(Sample {
            prefill_ns,
            ttft_ns,
            decode_ns,
            decode_steps,
            decode_passes: None,
            forced_tokens: 0,
            generated_tokens,
            cached_prompt_tokens,
            speculation,
        })
    }

    /// Multimodal sampled/constrained generation over alternating token IDs and vision embeddings.
    pub fn generate_multimodal_constrained(
        &mut self,
        chunks: &[vision::PromptChunk],
        max_tokens: u32,
        mode: GenerationMode,
        sampler: &mut sampling::Sampler,
        mut constraint: Option<&mut (dyn grammar::LogitConstraint + '_)>,
        mut on_token: impl FnMut(i32) -> Result<()>,
    ) -> Result<Sample> {
        let prompt_len = self.check_multimodal_request(chunks, max_tokens)?;
        let start = Instant::now();
        sampler.check_vocabulary(self.info().vocab_tokens)?;
        let text_history: Vec<i32> = chunks
            .iter()
            .filter_map(|c| match c {
                vision::PromptChunk::Tokens(ts) => Some(ts.as_slice()),
                vision::PromptChunk::Embeddings { .. } => None,
            })
            .flatten()
            .copied()
            .collect();
        sampler.begin(&text_history);
        let forced_first = match constraint.as_deref_mut() {
            Some(c) => c.forced_next()?,
            None => None,
        };
        let cached_prompt_tokens = self.prefill_chunks(chunks, forced_first.is_none())?;
        let prefill_ns = nanos(start);
        let mut forced_tokens = 0usize;
        let first = match forced_first {
            Some(tok) => {
                sampler.accept(tok);
                forced_tokens += 1;
                tok
            }
            None => self.draw(sampler, constraint.as_deref_mut())?,
        };
        let ttft_ns = nanos(start);
        on_token(first)?;
        let mut generated_tokens = vec![first];
        let decode_start = Instant::now();
        let batch_cap = grammar::MAX_FF_BATCH
            .min(self.config.batch_tokens as usize)
            .max(1);
        let mut pending = Vec::with_capacity(batch_cap + 1);
        let mut decode_passes = 0usize;
        while generated_tokens.len() < max_tokens as usize {
            let last = *generated_tokens.last().expect("first token exists");
            if mode == GenerationMode::UntilEog && self.backend.is_eog(last) {
                break;
            }
            let position = (prompt_len + generated_tokens.len() - 1) as u32;
            pending.clear();
            pending.push(last);
            while generated_tokens.len() < max_tokens as usize && pending.len() <= batch_cap {
                let next = match constraint.as_deref_mut() {
                    Some(c) => c.forced_next()?,
                    None => None,
                };
                let Some(tok) = next else { break };
                sampler.accept(tok);
                on_token(tok)?;
                generated_tokens.push(tok);
                forced_tokens += 1;
                if mode == GenerationMode::UntilEog && self.backend.is_eog(tok) {
                    break;
                }
                pending.push(tok);
            }
            if generated_tokens.len() >= max_tokens as usize {
                break;
            }
            let tail = *generated_tokens.last().expect("generated non-empty");
            if mode == GenerationMode::UntilEog && self.backend.is_eog(tail) {
                break;
            }
            if pending.len() > batch_cap {
                self.backend
                    .evaluate_for_sampling(&pending[..batch_cap], position)?;
                decode_passes += 1;
                continue;
            }
            self.backend.evaluate(&pending, position)?;
            decode_passes += 1;
            let token = self.draw(sampler, constraint.as_deref_mut())?;
            on_token(token)?;
            generated_tokens.push(token);
        }
        let decode_steps = generated_tokens.len() - 1;
        let decode_ns = if decode_steps == 0 {
            0
        } else {
            nanos(decode_start)
        };
        let speculation = self.backend.speculation_stats();
        self.backend.on_request_complete()?;
        Ok(Sample {
            prefill_ns,
            ttft_ns,
            decode_ns,
            decode_steps,
            decode_passes: (forced_tokens > 0).then_some(decode_passes),
            forced_tokens,
            generated_tokens,
            cached_prompt_tokens,
            speculation,
        })
    }

    fn check_multimodal_request(
        &self,
        chunks: &[vision::PromptChunk],
        max_tokens: u32,
    ) -> Result<usize> {
        let mut total = 0usize;
        let emb_dim = self.backend.embedding_dim();
        for chunk in chunks {
            match chunk {
                vision::PromptChunk::Tokens(tokens) => {
                    if tokens
                        .iter()
                        .any(|&t| t < 0 || t as u32 >= self.info().vocab_tokens)
                    {
                        return Err(Error::Invalid("invalid token ID in multimodal prompt".into()));
                    }
                    total = total.saturating_add(tokens.len());
                }
                vision::PromptChunk::Embeddings {
                    data,
                    count,
                    grid_w,
                    grid_h,
                    deepstack,
                } => {
                    let dim = emb_dim.ok_or_else(|| {
                        Error::Invalid(
                            "active backend does not support multimodal embedding inputs".into(),
                        )
                    })?;
                    validate_embedding_chunk(*count, data.len(), *grid_w, *grid_h, deepstack, dim)?;
                    total = total.saturating_add(*count);
                }
            }
        }
        let evaluated = total.checked_add(max_tokens.saturating_sub(1) as usize);
        if total == 0
            || max_tokens == 0
            || evaluated.is_none_or(|n| n > self.config.context_tokens as usize)
        {
            return Err(Error::Invalid(
                "empty prompt, invalid token/count, or prompt + generated - 1 exceeds context"
                    .into(),
            ));
        }
        Ok(total)
    }

    fn prefill_chunks(&mut self, chunks: &[vision::PromptChunk], host_logits: bool) -> Result<usize> {
        let chunk_size = self.config.prefill_chunk as usize;
        let emb_dim = self.backend.embedding_dim().unwrap_or(0);
        let non_empty: Vec<&vision::PromptChunk> = chunks
            .iter()
            .filter(|c| c.token_count() > 0)
            .collect();

        let mut leading_seg_count = 0usize;
        let mut leading_tokens: Vec<i32> = Vec::new();
        for segment in &non_empty {
            match segment {
                vision::PromptChunk::Tokens(tokens) => {
                    leading_tokens.extend_from_slice(tokens);
                    leading_seg_count += 1;
                }
                vision::PromptChunk::Embeddings { .. } => break,
            }
        }
        let remaining_segments = &non_empty[leading_seg_count..];

        self.backend.reset()?;
        let mut position = 0usize;
        let mut cached_prompt_tokens = 0usize;
        if !leading_tokens.is_empty() {
            let restored = self.backend.restore_prefix(&leading_tokens)?;
            if restored > leading_tokens.len() {
                return Err(Error::Backend(
                    "prefix restoration exceeds prompt length".into(),
                ));
            }
            cached_prompt_tokens = restored;
            position = restored;
            let uncached = &leading_tokens[restored..];
            if !uncached.is_empty() {
                let is_last_overall = remaining_segments.is_empty();
                let n_sub = uncached.len().div_ceil(chunk_size);
                for (sub_idx, sub) in uncached.chunks(chunk_size).enumerate() {
                    let is_last = is_last_overall && sub_idx + 1 == n_sub;
                    if host_logits && is_last {
                        self.backend.evaluate(sub, position as u32)?;
                    } else {
                        self.backend.evaluate_for_sampling(sub, position as u32)?;
                    }
                    position += sub.len();
                }
            }
            self.backend.store_prefix(&leading_tokens)?;
        }

        for (seg_idx, segment) in remaining_segments.iter().enumerate() {
            let is_last_seg = seg_idx + 1 == remaining_segments.len();
            match segment {
                vision::PromptChunk::Tokens(tokens) => {
                    let n_sub = tokens.len().div_ceil(chunk_size);
                    for (sub_idx, sub) in tokens.chunks(chunk_size).enumerate() {
                        let is_last = is_last_seg && sub_idx + 1 == n_sub;
                        if host_logits && is_last {
                            self.backend.evaluate(sub, position as u32)?;
                        } else {
                            self.backend.evaluate_for_sampling(sub, position as u32)?;
                        }
                        position += sub.len();
                    }
                }
                vision::PromptChunk::Embeddings {
                    data,
                    count,
                    grid_w,
                    grid_h,
                    deepstack,
                } => {
                    let n_sub = (*count).div_ceil(chunk_size);
                    for sub_idx in 0..n_sub {
                        let tok_start = sub_idx * chunk_size;
                        let tok_end = (tok_start + chunk_size).min(*count);
                        let sub = &data[tok_start * emb_dim..tok_end * emb_dim];
                        let slice = backend::VisionChunkSlice {
                            embeddings: sub,
                            grid_w: *grid_w,
                            grid_h: *grid_h,
                            token_offset: tok_start,
                            total_tokens: *count,
                            deepstack,
                        };
                        let is_last = is_last_seg && sub_idx + 1 == n_sub;
                        if host_logits && is_last {
                            self.backend
                                .evaluate_vision_embeddings(slice, position as u32)?;
                        } else {
                            self.backend
                                .evaluate_vision_embeddings_for_sampling(slice, position as u32)?;
                        }
                        position += tok_end - tok_start;
                    }
                }
            }
        }
        Ok(cached_prompt_tokens)
    }

    fn draw(
        &mut self,
        sampler: &mut sampling::Sampler,
        constraint: Option<&mut (dyn grammar::LogitConstraint + '_)>,
    ) -> Result<i32> {
        let logits = self.backend.logits()?;
        if logits.len() != self.info().vocab_tokens as usize {
            return Err(Error::Backend("logits do not cover the vocabulary".into()));
        }
        let token = match constraint {
            None => sampler.sample(logits)?,
            Some(constraint) => constraint.sample(logits, &mut |masked| sampler.sample(masked))?,
        };
        sampler.accept(token);
        Ok(token)
    }

    fn check_request(&self, prompt: &[i32], max_tokens: u32) -> Result<()> {
        let evaluated = prompt
            .len()
            .checked_add(max_tokens.saturating_sub(1) as usize);
        if prompt.is_empty()
            || max_tokens == 0
            || evaluated.is_none_or(|n| n > self.config.context_tokens as usize)
            || prompt
                .iter()
                .any(|&t| t < 0 || t as u32 >= self.info().vocab_tokens)
        {
            return Err(Error::Invalid(
                "empty prompt, invalid token/count, or prompt + generated - 1 exceeds context"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Resets, restores any cached prefix and evaluates the rest of `prompt` in
    /// chunks; `host_logits` materializes the final logits on the host.
    /// Returns the number of prompt tokens restored from the prefix cache.
    fn prefill(&mut self, prompt: &[i32], host_logits: bool) -> Result<usize> {
        // Every request, including a retry after partial native work, starts clean.
        self.backend.reset()?;
        let cached_prompt_tokens = self.backend.restore_prefix(prompt)?;
        if cached_prompt_tokens > prompt.len() {
            return Err(Error::Backend(
                "prefix restoration exceeds prompt length".into(),
            ));
        }
        let chunk_size = self.config.prefill_chunk as usize;
        let rest = &prompt[cached_prompt_tokens..];
        let chunks = rest.len().div_ceil(chunk_size);
        for (index, chunk) in rest.chunks(chunk_size).enumerate() {
            let position = (cached_prompt_tokens + index * chunk_size) as u32;
            if host_logits && index + 1 == chunks {
                self.backend.evaluate(chunk, position)?;
            } else {
                self.backend.evaluate_for_sampling(chunk, position)?;
            }
        }
        self.backend.store_prefix(prompt)?;
        Ok(cached_prompt_tokens)
    }
}

pub(crate) fn validate_embedding_chunk(
    count: usize,
    data_len: usize,
    grid_w: usize,
    grid_h: usize,
    deepstack: &[Vec<f32>],
    dim: usize,
) -> Result<()> {
    let expected = count.checked_mul(dim);
    if count == 0 || expected != Some(data_len) {
        return Err(Error::Invalid(format!(
            "multimodal embedding size mismatch: expected {count}x{dim}, got {data_len} floats"
        )));
    }
    if !((grid_w == 0 && grid_h == 0) || grid_w.checked_mul(grid_h) == Some(count)) {
        return Err(Error::Invalid(format!(
            "multimodal embedding grid mismatch: {grid_w}x{grid_h} does not match {count} tokens"
        )));
    }
    if !deepstack.iter().all(|ds| expected == Some(ds.len())) {
        return Err(Error::Invalid(format!(
            "multimodal deepstack size mismatch: expected {count}x{dim} floats per layer"
        )));
    }
    Ok(())
}

fn nanos(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).expect("elapsed time exceeds 584 years")
}

#[cfg(test)]
mod tests {
    use super::*;
    use backend::Capabilities;

    struct Fake {
        info: ModelInfo,
        calls: Vec<(Vec<i32>, u32)>,
        position: u32,
        resets: usize,
        fail_once: bool,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                info: ModelInfo {
                    backend: "test".into(),
                    revision: "test".into(),
                    architecture: "test".into(),
                    tensor_types: vec![],
                    weight_bytes: 0,
                    parameters: 0,
                    context_tokens: 8,
                    batch_tokens: 3,
                    vocab_tokens: 32,
                    capabilities: Capabilities {
                        token_step: true,
                        chunked_prefill: true,
                    },
                },
                calls: vec![],
                position: 0,
                resets: 0,
                fail_once: false,
            }
        }
    }

    impl Backend for Fake {
        fn info(&self) -> &ModelInfo {
            &self.info
        }
        fn tokenize(&self, _: &str) -> Result<Vec<i32>> {
            Ok(vec![1])
        }
        fn detokenize(&self, _: &[i32]) -> Result<String> {
            Ok(String::new())
        }
        fn reset(&mut self) -> Result<()> {
            self.position = 0;
            self.resets += 1;
            Ok(())
        }
        fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
            assert_eq!(self.position, position);
            self.position += tokens.len() as u32;
            self.calls.push((tokens.to_vec(), position));
            if std::mem::take(&mut self.fail_once) {
                return Err(Error::Backend("injected partial evaluation".into()));
            }
            Ok(())
        }
        fn sample_greedy(&mut self) -> Result<i32> {
            Ok(self.position as i32)
        }
        fn is_eog(&self, token: i32) -> bool {
            token == 5
        }
    }

    fn config() -> Config {
        Config {
            context_tokens: 8,
            batch_tokens: 3,
            prefill_chunk: 3,
            threads: 1,
        }
    }

    #[test]
    fn chunks_prefill_and_advances_decode_positions() {
        let mut executor = Executor::new(Fake::new(), config()).unwrap();
        let sample = executor
            .generate(&[1, 2, 3, 4], 3, GenerationMode::FixedLength)
            .unwrap();
        assert_eq!(
            executor.backend.calls,
            vec![(vec![1, 2, 3], 0), (vec![4], 3), (vec![4], 4), (vec![5], 5)]
        );
        assert_eq!(sample.generated_tokens, vec![4, 5, 6]);
        assert_eq!(sample.decode_steps, 2);
    }

    #[test]
    fn streaming_reports_every_generated_token_and_sink_errors_abort() {
        let mut executor = Executor::new(Fake::new(), config()).unwrap();
        let mut streamed = Vec::new();
        let sample = executor
            .generate_streaming(&[1, 2, 3, 4], 3, GenerationMode::FixedLength, |token| {
                streamed.push(token);
                Ok(())
            })
            .unwrap();
        assert_eq!(streamed, sample.generated_tokens);
        let mut seen = 0;
        let aborted =
            executor.generate_streaming(&[1, 2], 4, GenerationMode::FixedLength, |_| {
                seen += 1;
                if seen == 2 {
                    Err(Error::Invalid("closed output".into()))
                } else {
                    Ok(())
                }
            });
        assert!(aborted.is_err());
        assert_eq!(seen, 2);
        // The next request starts clean after the aborted one.
        let again = executor
            .generate(&[1, 2, 3, 4], 3, GenerationMode::FixedLength)
            .unwrap();
        assert_eq!(again.generated_tokens, sample.generated_tokens);
    }
    #[test]
    fn admits_exact_capacity_and_rejects_overflow_before_reset() {
        let mut executor = Executor::new(Fake::new(), config()).unwrap();
        executor
            .generate(&[1; 6], 3, GenerationMode::FixedLength)
            .unwrap();
        assert!(
            executor
                .generate(&[1; 6], 4, GenerationMode::FixedLength)
                .is_err()
        );
        assert_eq!(executor.backend.resets, 1);
        for (prompt, count) in [(&[][..], 1), (&[1][..], 0), (&[-1][..], 1), (&[32][..], 1)] {
            assert!(
                executor
                    .generate(prompt, count, GenerationMode::FixedLength)
                    .is_err()
            );
        }
    }

    #[test]
    fn next_request_resets_after_partial_failure() {
        let mut fake = Fake::new();
        fake.fail_once = true;
        let mut executor = Executor::new(fake, config()).unwrap();
        assert!(
            executor
                .generate(&[1, 2], 2, GenerationMode::FixedLength)
                .is_err()
        );
        let sample = executor
            .generate(&[1, 2], 1, GenerationMode::FixedLength)
            .unwrap();
        assert_eq!(sample.generated_tokens, vec![2]);
        assert_eq!(sample.decode_steps, 0);
        assert_eq!(sample.decode_ns, 0);
        assert_eq!(executor.backend.resets, 2);
    }

    #[test]
    fn fixed_length_and_eog_modes_are_distinct() {
        let mut executor = Executor::new(Fake::new(), config()).unwrap();
        let sample = executor
            .generate(&[1; 5], 3, GenerationMode::UntilEog)
            .unwrap();
        assert_eq!(sample.generated_tokens, vec![5]);
        let fixed = executor
            .generate(&[1; 5], 3, GenerationMode::FixedLength)
            .unwrap();
        assert_eq!(fixed.generated_tokens, vec![5, 6, 7]);
    }

    #[test]
    fn rejects_unsupported_backend_and_invalid_plan() {
        let mut fake = Fake::new();
        fake.info.capabilities.token_step = false;
        assert!(Executor::new(fake, config()).is_err());
        let mut bad = config();
        bad.prefill_chunk = 4;
        assert!(Executor::new(Fake::new(), bad).is_err());
        let mut smaller = Fake::new();
        smaller.info.context_tokens = 4;
        assert!(Executor::new(smaller, config()).is_err());
    }

    struct ForcedScript {
        script: std::collections::VecDeque<Option<i32>>,
        fallback: i32,
    }

    impl grammar::LogitConstraint for ForcedScript {
        fn sample(
            &mut self,
            logits: &[f32],
            pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
        ) -> Result<i32> {
            let mut masked = vec![grammar::MASKED_LOGIT; logits.len()];
            masked[self.fallback as usize] = logits[self.fallback as usize];
            pick(&masked)
        }

        fn forced_next(&mut self) -> Result<Option<i32>> {
            Ok(self.script.pop_front().flatten())
        }
    }

    impl Fake {
        fn with_logits(context_tokens: u32, batch_tokens: u32) -> Self {
            let mut f = Self::new();
            f.info.context_tokens = context_tokens;
            f.info.batch_tokens = batch_tokens;
            f
        }
    }

    struct FakeWithLogits {
        inner: Fake,
        logits: Vec<f32>,
    }

    impl FakeWithLogits {
        fn new(context_tokens: u32, batch_tokens: u32) -> Self {
            let inner = Fake::with_logits(context_tokens, batch_tokens);
            let vocab = inner.info.vocab_tokens as usize;
            Self {
                inner,
                logits: vec![1.0; vocab],
            }
        }
    }

    impl Backend for FakeWithLogits {
        fn info(&self) -> &ModelInfo {
            self.inner.info()
        }
        fn logits(&self) -> Result<&[f32]> {
            Ok(&self.logits)
        }
        fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
            self.inner.tokenize(text)
        }
        fn detokenize(&self, tokens: &[i32]) -> Result<String> {
            self.inner.detokenize(tokens)
        }
        fn reset(&mut self) -> Result<()> {
            self.inner.reset()
        }
        fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
            self.inner.evaluate(tokens, position)
        }
        fn sample_greedy(&mut self) -> Result<i32> {
            self.inner.sample_greedy()
        }
        fn is_eog(&self, token: i32) -> bool {
            self.inner.is_eog(token)
        }
    }

    #[test]
    fn constrained_jump_forward_batches_tokens_and_honors_budget_and_cancel() {
        let cfg = Config {
            context_tokens: 16,
            batch_tokens: 3,
            prefill_chunk: 3,
            threads: 1,
        };
        let mut executor = Executor::new(FakeWithLogits::new(16, 3), cfg.clone()).unwrap();
        let mut sampler = sampling::Sampler::new(sampling::Sampling {
            repeat_penalty: 1.5,
            repeat_last_n: 16,
            ..sampling::Sampling::GREEDY
        })
        .unwrap();
        // Unforced first draw -> 9, then 4 forced tokens [2, 3, 4, 6], then unforced draw -> 9, then EOG 5.
        let mut script = ForcedScript {
            script: [None, Some(2), Some(3), Some(4), Some(6), None, Some(5)].into(),
            fallback: 9,
        };
        let mut streamed = Vec::new();
        let sample = executor
            .generate_constrained(
                &[1, 2],
                10,
                GenerationMode::UntilEog,
                &mut sampler,
                Some(&mut script),
                |tok| {
                    streamed.push(tok);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(sample.generated_tokens, vec![9, 2, 3, 4, 6, 9, 5]);
        assert_eq!(streamed, sample.generated_tokens);
        assert_eq!(sample.forced_tokens, 5);
        // 6 decode steps coalesced into just 2 post-prefill evaluate passes ([9,2,3] and [4,6])!
        assert_eq!(sample.decode_steps, 6);
        assert_eq!(sample.decode_passes, Some(2));
        assert_eq!(
            executor.backend.inner.calls,
            vec![(vec![1, 2], 0), (vec![9, 2, 3], 2), (vec![4, 6], 5)]
        );

        // Respects max_tokens mid-splice without extra evaluate calls.
        let mut executor2 = Executor::new(FakeWithLogits::new(16, 3), cfg.clone()).unwrap();
        let mut script2 = ForcedScript {
            script: [Some(2), Some(3), Some(4), Some(6), Some(7)].into(),
            fallback: 9,
        };
        let capped = executor2
            .generate_constrained(
                &[1, 2],
                3,
                GenerationMode::UntilEog,
                &mut sampler,
                Some(&mut script2),
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(capped.generated_tokens, vec![2, 3, 4]);
        assert_eq!(capped.decode_passes, Some(0));

        // Respects cancellation mid-splice immediately.
        let mut executor3 = Executor::new(FakeWithLogits::new(16, 3), cfg).unwrap();
        let mut script3 = ForcedScript {
            script: [Some(2), Some(3), Some(4), Some(6)].into(),
            fallback: 9,
        };
        let mut seen = Vec::new();
        let err = executor3.generate_constrained(
            &[1, 2],
            8,
            GenerationMode::UntilEog,
            &mut sampler,
            Some(&mut script3),
            |tok| {
                seen.push(tok);
                if seen.len() == 2 {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            },
        );
        assert!(matches!(err, Err(Error::Cancelled)));
        assert_eq!(seen, vec![2, 3]);
        assert_eq!(executor3.backend.inner.calls.len(), 1); // Only prefill ran!
    }
}
