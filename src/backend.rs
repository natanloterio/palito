use crate::{GenerationMode, Result};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Capabilities {
    pub token_step: bool,
    pub chunked_prefill: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub backend: String,
    pub revision: String,
    pub architecture: String,
    pub tensor_types: Vec<String>,
    pub weight_bytes: u64,
    pub parameters: u64,
    pub context_tokens: u32,
    pub batch_tokens: u32,
    pub vocab_tokens: u32,
    pub capabilities: Capabilities,
}

#[derive(Clone, Debug, Serialize)]
pub struct MemoryUsage {
    pub allocation_domain: &'static str,
    pub weights_allocated_bytes: u64,
    pub kv_allocated_bytes: u64,
    pub kv_live_bytes: u64,
    pub workspace_allocated_bytes: u64,
    pub logits_allocated_bytes: u64,
    pub token_state_allocated_bytes: u64,
    pub prefix_capacity_bytes: u64,
    pub prefix_allocated_bytes: u64,
    pub worker_scratch_bound_bytes: u64,
    pub numerical_reservation_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SpeculationStats {
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub verification_batches: u64,
}

/// Spatial grid and DeepStack context for a sub-batch of pre-computed vision embeddings.
#[derive(Clone, Copy, Debug)]
pub struct VisionChunkSlice<'a> {
    pub embeddings: &'a [f32],
    pub grid_w: usize,
    pub grid_h: usize,
    pub token_offset: usize,
    pub total_tokens: usize,
    pub deepstack: &'a [Vec<f32>],
}

pub fn l2_normalize(values: &mut [f32]) {
    let norm = values
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for x in values {
            *x = (*x as f64 / norm) as f32;
        }
    }
}

/// A single-owner token-step backend. No native types escape this boundary.
///
/// Adapters must preserve token IDs and explicit positions, return errors instead
/// of silently converting weights, and complete device work before returning
/// from `evaluate`. Reset must discard active request state, including failed work.
/// An explicitly enabled immutable prefix cache may survive reset.
/// A backend without token-step access must report that capability as false.
pub trait Backend {
    fn info(&self) -> &ModelInfo;
    fn logits(&self) -> Result<&[f32]> {
        Err(crate::Error::Backend(
            "backend does not expose logits".into(),
        ))
    }
    fn tokenize(&self, text: &str) -> Result<Vec<i32>>;
    fn detokenize(&self, tokens: &[i32]) -> Result<String>;
    /// Shared reference to the backend's already-constructed tokenizer, if any, so
    /// high-level callers (`Engine`) avoid re-parsing the GGUF vocabulary & merges.
    fn shared_tokenizer(&self) -> Option<std::sync::Arc<crate::tokenizer::Tokenizer>> {
        None
    }
    fn reset(&mut self) -> Result<()>;
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()>;
    /// Complete evaluation for greedy generation. Full host logits need not be
    /// materialized; callers requiring them must use `evaluate` instead.
    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.evaluate(tokens, position)
    }
    fn sample_greedy(&mut self) -> Result<i32>;
    fn is_eog(&self, token: i32) -> bool;
    fn memory_usage(&self) -> Option<MemoryUsage> {
        None
    }
    /// Cumulative RAM-tier cache statistics when tiered SSD expert offloading is active.
    fn expert_tier_stats(&self) -> Option<crate::expert_ram::RamTierStats> {
        None
    }
    /// Cumulative tiered-expert server timing, for profiling.
    fn expert_tier_timing(&self) -> Option<crate::expert_ram::TierTiming> {
        None
    }
    fn restore_prefix(&mut self, _prompt: &[i32]) -> Result<usize> {
        Ok(0)
    }
    fn store_prefix(&mut self, _prompt: &[i32]) -> Result<()> {
        Ok(())
    }
    /// Returns sampled tokens with only the final token left unevaluated.
    fn sample_tokens(&mut self, maximum: usize, _mode: GenerationMode) -> Result<Vec<i32>> {
        if maximum == 0 {
            return Err(crate::Error::Invalid(
                "sample maximum must be positive".into(),
            ));
        }
        Ok(vec![self.sample_greedy()?])
    }
    /// `sample_tokens`, passing each token to `sink` as soon as it is known (a
    /// backend that samples several tokens per call may report them before
    /// returning). A sink error aborts the request; the next request resets.
    fn sample_tokens_streaming(
        &mut self,
        maximum: usize,
        mode: GenerationMode,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        let tokens = self.sample_tokens(maximum, mode)?;
        for &token in &tokens {
            sink(token)?;
        }
        Ok(tokens)
    }
    fn speculation_stats(&self) -> Option<SpeculationStats> {
        None
    }
    fn kv_precision(&self) -> Option<&'static str> {
        None
    }
    fn embed(&mut self, _tokens: &[i32]) -> Result<Vec<f32>> {
        Err(crate::Error::Backend(
            "backend does not expose embeddings".into(),
        ))
    }
    /// Embeds several inputs; backends with a packed batched forward override this.
    fn embed_batch(&mut self, inputs: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        inputs.iter().map(|tokens| self.embed(tokens)).collect()
    }
    /// Hidden embedding width `n_embd` when the backend accepts pre-computed embeddings.
    fn embedding_dim(&self) -> Option<usize> {
        None
    }
    /// Evaluates pre-computed token embeddings (`embeddings.len() == count * embedding_dim`)
    /// starting at `position` and populates host logits for the last row.
    fn evaluate_embeddings(&mut self, _embeddings: &[f32], _position: u32) -> Result<()> {
        Err(crate::Error::Backend(
            "backend does not support multimodal embedding inputs".into(),
        ))
    }
    /// Evaluates pre-computed token embeddings for greedy sampling (host logits optional).
    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        self.evaluate_embeddings(embeddings, position)
    }
    /// Evaluates a spatial/DeepStack slice of pre-computed vision embeddings
    /// starting at `position` and populates host logits for the last row.
    fn evaluate_vision_embeddings(
        &mut self,
        slice: VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        self.evaluate_embeddings(slice.embeddings, position)
    }
    /// Evaluates a spatial/DeepStack slice of pre-computed vision embeddings
    /// for greedy sampling (host logits optional).
    fn evaluate_vision_embeddings_for_sampling(
        &mut self,
        slice: VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        self.evaluate_vision_embeddings(slice, position)
    }
    /// Hook invoked at request completion boundaries for idle maintenance (e.g., auto-tune flush/demote).
    fn on_request_complete(&mut self) -> Result<()> {
        Ok(())
    }
}

impl<B: Backend + ?Sized> Backend for Box<B> {
    fn info(&self) -> &ModelInfo {
        (**self).info()
    }
    fn logits(&self) -> Result<&[f32]> {
        (**self).logits()
    }
    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        (**self).tokenize(text)
    }
    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        (**self).detokenize(tokens)
    }
    fn shared_tokenizer(&self) -> Option<std::sync::Arc<crate::tokenizer::Tokenizer>> {
        (**self).shared_tokenizer()
    }
    fn reset(&mut self) -> Result<()> {
        (**self).reset()
    }
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        (**self).evaluate(tokens, position)
    }
    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        (**self).evaluate_for_sampling(tokens, position)
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        (**self).sample_greedy()
    }
    fn is_eog(&self, token: i32) -> bool {
        (**self).is_eog(token)
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        (**self).memory_usage()
    }
    fn expert_tier_stats(&self) -> Option<crate::expert_ram::RamTierStats> {
        (**self).expert_tier_stats()
    }
    fn expert_tier_timing(&self) -> Option<crate::expert_ram::TierTiming> {
        (**self).expert_tier_timing()
    }
    fn restore_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        (**self).restore_prefix(prompt)
    }
    fn store_prefix(&mut self, prompt: &[i32]) -> Result<()> {
        (**self).store_prefix(prompt)
    }
    fn sample_tokens(&mut self, maximum: usize, mode: GenerationMode) -> Result<Vec<i32>> {
        (**self).sample_tokens(maximum, mode)
    }
    fn sample_tokens_streaming(
        &mut self,
        maximum: usize,
        mode: GenerationMode,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        (**self).sample_tokens_streaming(maximum, mode, sink)
    }
    fn speculation_stats(&self) -> Option<SpeculationStats> {
        (**self).speculation_stats()
    }
    fn kv_precision(&self) -> Option<&'static str> {
        (**self).kv_precision()
    }
    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        (**self).embed(tokens)
    }
    fn embed_batch(&mut self, inputs: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        (**self).embed_batch(inputs)
    }
    fn embedding_dim(&self) -> Option<usize> {
        (**self).embedding_dim()
    }
    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        (**self).evaluate_embeddings(embeddings, position)
    }
    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        (**self).evaluate_embeddings_for_sampling(embeddings, position)
    }
    fn evaluate_vision_embeddings(
        &mut self,
        slice: VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        (**self).evaluate_vision_embeddings(slice, position)
    }
    fn evaluate_vision_embeddings_for_sampling(
        &mut self,
        slice: VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        (**self).evaluate_vision_embeddings_for_sampling(slice, position)
    }
    fn on_request_complete(&mut self) -> Result<()> {
        (**self).on_request_complete()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RequestBackendInfo {
    pub backend: String,
    pub endpoint: String,
    pub model: String,
    pub model_path: String,
    pub tokenizer_path: Option<String>,
    pub model_type: Option<String>,
    pub weight_version: String,
    pub server_version: String,
    pub kernel_method: String,
    pub cpu_weight_path: String,
    pub cpu_threads: u32,
    pub num_gpu_experts: Option<u32>,
    pub deferred_experts_per_token: u32,
    pub context_tokens: Option<u32>,
    pub prefix_cache_enabled: bool,
    pub capabilities: Capabilities,
}

#[derive(Serialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum GenerationInput {
    Text(String),
    TokenIds(Vec<i32>),
}

pub struct CompletionRequest {
    pub input: GenerationInput,
    pub max_tokens: u32,
    pub mode: GenerationMode,
}

#[derive(Debug, Serialize)]
pub struct Completion {
    pub text: String,
    pub generated_tokens: Vec<i32>,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub finish_reason: String,
    pub elapsed_ns: u64,
}

/// A whole-request service owns token stepping, batching, and KV lifetimes.
/// It must not be presented as a token-step `Backend` or used by `Executor`.
/// Timings include transport and service scheduling, not isolated kernel phases.
pub trait RequestBackend {
    fn info(&self) -> &RequestBackendInfo;
    fn generate(&mut self, request: &CompletionRequest) -> Result<Completion>;
}
