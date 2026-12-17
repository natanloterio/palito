use crate::{
    Config, Error, Result,
    backend::{Capabilities, ModelInfo},
    gguf::{Gguf, Storage, Tensor, Value},
    tokenizer::Tokenizer,
};
use std::{collections::HashMap, path::Path};

pub(crate) fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("Rust transformer: {message}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Arch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Qwen4Exp,
    Gemma2,
    Gemma3,
    Gemma4,
    Phi3,
    Starcoder2,
    Gpt2,
    Bloom,
    GptNeoX,
    Olmo,
    Olmo2,
    Olmoe,
    Granite,
    DeepSeek2,
    DeepSeek41,
}

#[allow(dead_code)]
impl Arch {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            "qwen3moe" => Ok(Self::Qwen3Moe),
            "qwen4exp" => Ok(Self::Qwen4Exp),
            "gemma2" => Ok(Self::Gemma2),
            "gemma3" => Ok(Self::Gemma3),
            "gemma4" => Ok(Self::Gemma4),
            "phi3" => Ok(Self::Phi3),
            "starcoder2" => Ok(Self::Starcoder2),
            "gpt2" => Ok(Self::Gpt2),
            "bloom" => Ok(Self::Bloom),
            "gptneox" => Ok(Self::GptNeoX),
            "olmo" => Ok(Self::Olmo),
            "olmo2" => Ok(Self::Olmo2),
            "olmoe" => Ok(Self::Olmoe),
            "granite" => Ok(Self::Granite),
            "deepseek2" => Ok(Self::DeepSeek2),
            "deepseek41" => Ok(Self::DeepSeek41),
            other => Err(invalid(format!("unsupported architecture {other}"))),
        }
    }

    pub fn from_metadata(metadata: &HashMap<String, Value>) -> Result<Self> {
        match metadata.get("general.architecture") {
            Some(Value::Text(name)) => Self::parse(name),
            _ => Err(invalid("missing general.architecture")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen4Exp => "qwen4exp",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Gemma4 => "gemma4",
            Self::Phi3 => "phi3",
            Self::Starcoder2 => "starcoder2",
            Self::Gpt2 => "gpt2",
            Self::Bloom => "bloom",
            Self::GptNeoX => "gptneox",
            Self::Olmo => "olmo",
            Self::Olmo2 => "olmo2",
            Self::Olmoe => "olmoe",
            Self::Granite => "granite",
            Self::DeepSeek2 => "deepseek2",
            Self::DeepSeek41 => "deepseek41",
        }
    }
}

/// Parsed GGUF configuration for `general.architecture = "deepseek41"`
/// (`DeepSeek-V4.1-Flash-1214`, 40 blocks, 384-expert top-6 MoE, 4-stream Sinkhorn-20 mHC,
/// CSA2/MLA with cross-layer KV sharing, sparse indexer, and Engram/PLE tables).
#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)]
pub(crate) struct DeepSeek41Config {
    pub block_count: usize,
    pub nextn_predict_layers: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub vocab_size: usize,
    pub feed_forward_length: usize,
    pub leading_dense_block_count: usize,
    // Attention / CSA2 / MLA
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub layer_norm_rms_epsilon: f32,
    pub sliding_window: usize,
    pub kv_source_layers: Vec<usize>,
    pub indexer_source_layers: Vec<usize>,
    // Sparse Indexer
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    // RoPE
    pub rope_dimension_count: usize,
    pub rope_freq_base: f32,
    pub compress_rope_freq_base: f32,
    pub compress_ratios: Vec<usize>,
    pub rope_scaling_type: Option<String>,
    pub rope_scaling_factor: f32,
    pub rope_original_context_length: Option<usize>,
    // MoE + SwiGLU clamp
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_shared_count: usize,
    pub expert_feed_forward_length: usize,
    pub expert_shared_feed_forward_length: usize,
    pub expert_group_count: usize,
    pub expert_group_used_count: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub expert_gating_func: usize,
    pub swiglu_clamp_exp: f32,
    pub swiglu_clamp_shexp: f32,
    // Hyper-Connections (mHC) + Sinkhorn
    pub hyper_connection_count: usize,
    pub sinkhorn_iterations: usize,
    pub sinkhorn_epsilon: f32,
    // Engram / PLE (Per-Layer Embeddings)
    pub ple_layers: Vec<usize>,
    pub ple_embedding_length: usize,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: i32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub engram_token_map: Vec<u32>,
}

#[allow(dead_code)]
impl DeepSeek41Config {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self> {
        Self::from_metadata(&gguf.metadata)
    }

    pub fn from_metadata(metadata: &HashMap<String, Value>) -> Result<Self> {
        let arch = Arch::from_metadata(metadata)?;
        if arch != Arch::DeepSeek41 {
            return Err(invalid(format!(
                "expected deepseek41 architecture, got {}",
                arch.as_str()
            )));
        }

        let req_usize = |key: &str| -> Result<usize> {
            match metadata.get(key) {
                Some(Value::Integer(v)) => {
                    usize::try_from(*v).map_err(|_| invalid(format!("{key} exceeds address space")))
                }
                _ => Err(invalid(format!("missing integer {key}"))),
            }
        };
        let opt_usize_any = |keys: &[&str]| -> Result<Option<usize>> {
            for &key in keys {
                if let Some(val) = metadata.get(key) {
                    return match val {
                        Value::Integer(v) => usize::try_from(*v)
                            .map(Some)
                            .map_err(|_| invalid(format!("{key} exceeds address space"))),
                        _ => Err(invalid(format!("invalid integer {key}"))),
                    };
                }
            }
            Ok(None)
        };
        let opt_f32_any = |keys: &[&str]| -> Result<Option<f32>> {
            for &key in keys {
                if let Some(val) = metadata.get(key) {
                    return match val {
                        Value::Float(v) if v.is_finite() => Ok(Some(*v)),
                        Value::Floats(items) => {
                            let first = items.iter().copied().find(|v| v.is_finite());
                            Ok(first)
                        }
                        _ => Err(invalid(format!("invalid float {key}"))),
                    };
                }
            }
            Ok(None)
        };
        let opt_bool_any = |keys: &[&str]| -> Result<Option<bool>> {
            for &key in keys {
                if let Some(val) = metadata.get(key) {
                    return match val {
                        Value::Bool(v) => Ok(Some(*v)),
                        Value::Integer(v) => Ok(Some(*v != 0)),
                        _ => Err(invalid(format!("invalid bool {key}"))),
                    };
                }
            }
            Ok(None)
        };
        let opt_usize_vec_any = |keys: &[&str]| -> Result<Vec<usize>> {
            for &key in keys {
                if let Some(val) = metadata.get(key) {
                    return match val {
                        Value::Integers(arr) => arr
                            .iter()
                            .map(|&v| {
                                usize::try_from(v)
                                    .map_err(|_| invalid(format!("{key} entry exceeds address space")))
                            })
                            .collect(),
                        _ => Err(invalid(format!("invalid integer array {key}"))),
                    };
                }
            }
            Ok(Vec::new())
        };
        let opt_u64_vec_any = |keys: &[&str]| -> Result<Vec<u64>> {
            for &key in keys {
                if let Some(val) = metadata.get(key) {
                    return match val {
                        Value::Integers(arr) => Ok(arr.clone()),
                        _ => Err(invalid(format!("invalid integer array {key}"))),
                    };
                }
            }
            Ok(Vec::new())
        };
        let opt_u32_vec_any = |keys: &[&str]| -> Result<Vec<u32>> {
            for &key in keys {
                if let Some(val) = metadata.get(key) {
                    return match val {
                        Value::Integers(arr) => Ok(arr.iter().map(|&v| v as u32).collect()),
                        _ => Err(invalid(format!("invalid integer array {key}"))),
                    };
                }
            }
            Ok(Vec::new())
        };

        let block_count = req_usize("deepseek41.block_count")?;
        let nextn_predict_layers = opt_usize_any(&["deepseek41.nextn_predict_layers"])?.unwrap_or(0);
        if block_count == 0 || nextn_predict_layers >= block_count {
            return Err(invalid("deepseek41: invalid block_count or nextn_predict_layers"));
        }
        let context_length = req_usize("deepseek41.context_length")?;
        let embedding_length = req_usize("deepseek41.embedding_length")?;
        if context_length == 0 || embedding_length == 0 {
            return Err(invalid("deepseek41: context_length and embedding_length must be > 0"));
        }
        let vocab_size = match opt_usize_any(&["deepseek41.vocab_size"])? {
            Some(v) => v,
            None => match metadata.get("tokenizer.ggml.tokens") {
                Some(Value::Strings(tokens)) => tokens.len(),
                _ => 0,
            },
        };
        let feed_forward_length = opt_usize_any(&["deepseek41.feed_forward_length"])?.unwrap_or(0);
        let leading_dense_block_count =
            opt_usize_any(&["deepseek41.leading_dense_block_count"])?.unwrap_or(0);

        let head_count = req_usize("deepseek41.attention.head_count")?;
        let head_count_kv = opt_usize_any(&["deepseek41.attention.head_count_kv"])?.unwrap_or(head_count);
        if head_count == 0 || head_count_kv == 0 {
            return Err(invalid("deepseek41: head_count and head_count_kv must be > 0"));
        }
        let key_length = opt_usize_any(&[
            "deepseek41.attention.key_length_mla",
            "deepseek41.attention.key_length",
        ])?
        .unwrap_or(embedding_length / head_count);
        let value_length = opt_usize_any(&[
            "deepseek41.attention.value_length_mla",
            "deepseek41.attention.value_length",
        ])?
        .unwrap_or(key_length);
        let q_lora_rank = opt_usize_any(&["deepseek41.attention.q_lora_rank"])?.unwrap_or(0);
        let kv_lora_rank = opt_usize_any(&["deepseek41.attention.kv_lora_rank"])?.unwrap_or(key_length);
        let layer_norm_rms_epsilon =
            opt_f32_any(&["deepseek41.attention.layer_norm_rms_epsilon"])?.unwrap_or(1e-20);
        if !layer_norm_rms_epsilon.is_finite() || layer_norm_rms_epsilon <= 0.0 {
            return Err(invalid("deepseek41: layer_norm_rms_epsilon must be positive and finite"));
        }
        let sliding_window = opt_usize_any(&["deepseek41.attention.sliding_window"])?.unwrap_or(0);
        let kv_source_layers = opt_usize_vec_any(&[
            "deepseek41.attention.kv_source_layers",
            "deepseek41.kv_source_layers",
        ])?;
        let indexer_source_layers = opt_usize_vec_any(&[
            "deepseek41.attention.indexer.source_layers",
            "deepseek41.attention.indexer_source_layers",
            "deepseek41.indexer_source_layers",
        ])?;
        if kv_source_layers.iter().any(|&l| l >= block_count) {
            return Err(invalid("deepseek41: kv_source_layers entry out of range"));
        }
        if indexer_source_layers.iter().any(|&l| l >= block_count) {
            return Err(invalid("deepseek41: indexer_source_layers entry out of range"));
        }

        let indexer_head_count = opt_usize_any(&[
            "deepseek41.attention.indexer.head_count",
            "deepseek41.indexer.head_count",
        ])?
        .unwrap_or(0);
        let indexer_key_length = opt_usize_any(&[
            "deepseek41.attention.indexer.key_length",
            "deepseek41.indexer.key_length",
        ])?
        .unwrap_or(0);
        let indexer_top_k = opt_usize_any(&[
            "deepseek41.attention.indexer.top_k",
            "deepseek41.indexer.top_k",
        ])?
        .unwrap_or(0);

        let rope_dimension_count =
            opt_usize_any(&["deepseek41.rope.dimension_count"])?.unwrap_or(64);
        let rope_freq_base = opt_f32_any(&["deepseek41.rope.freq_base"])?.unwrap_or(10000.0);
        let compress_rope_freq_base = opt_f32_any(&[
            "deepseek41.attention.compress_rope_freq_base",
            "deepseek41.rope.freq_base",
        ])?
        .unwrap_or(rope_freq_base);
        let compress_ratios = opt_usize_vec_any(&["deepseek41.attention.compress_ratios"])?;
        let rope_scaling_type = match metadata.get("deepseek41.rope.scaling.type") {
            Some(Value::Text(s)) => Some(s.clone()),
            None => None,
            _ => return Err(invalid("invalid deepseek41.rope.scaling.type")),
        };
        let rope_scaling_factor =
            opt_f32_any(&["deepseek41.rope.scaling.factor"])?.unwrap_or(1.0);
        let rope_original_context_length =
            opt_usize_any(&["deepseek41.rope.scaling.original_context_length"])?;

        let expert_count = req_usize("deepseek41.expert_count")?;
        let expert_used_count = req_usize("deepseek41.expert_used_count")?;
        if expert_used_count > expert_count {
            return Err(invalid("deepseek41: expert_used_count exceeds expert_count"));
        }
        let expert_shared_count = opt_usize_any(&["deepseek41.expert_shared_count"])?.unwrap_or(1);
        let expert_feed_forward_length =
            opt_usize_any(&["deepseek41.expert_feed_forward_length"])?.unwrap_or(0);
        let expert_shared_feed_forward_length =
            opt_usize_any(&["deepseek41.expert_shared_feed_forward_length"])?
                .unwrap_or(expert_feed_forward_length);
        let expert_group_count = opt_usize_any(&["deepseek41.expert_group_count"])?.unwrap_or(1);
        let expert_group_used_count =
            opt_usize_any(&["deepseek41.expert_group_used_count"])?.unwrap_or(1);
        let expert_weights_scale =
            opt_f32_any(&["deepseek41.expert_weights_scale"])?.unwrap_or(1.0);
        let expert_weights_norm =
            opt_bool_any(&["deepseek41.expert_weights_norm"])?.unwrap_or(true);
        let expert_gating_func =
            opt_usize_any(&["deepseek41.expert_gating_func"])?.unwrap_or(2);
        let swiglu_clamp_exp = opt_f32_any(&[
            "deepseek41.swiglu_clamp_exp",
            "deepseek41.expert_swiglu_clamp",
            "deepseek41.swiglu_clamp",
        ])?
        .unwrap_or(0.0);
        let swiglu_clamp_shexp = opt_f32_any(&[
            "deepseek41.swiglu_clamp_shexp",
            "deepseek41.shared_expert_swiglu_clamp",
        ])?
        .unwrap_or(0.0);
        if swiglu_clamp_exp < 0.0 || swiglu_clamp_shexp < 0.0 {
            return Err(invalid("deepseek41: swiglu_clamp must be >= 0"));
        }

        let hyper_connection_count = opt_usize_any(&[
            "deepseek41.hyper_connection.count",
            "deepseek41.hyper_connection_count",
            "deepseek41.mhc.count",
        ])?
        .unwrap_or(4);
        let sinkhorn_iterations = opt_usize_any(&[
            "deepseek41.hyper_connection.sinkhorn_iterations",
            "deepseek41.sinkhorn_iterations",
            "deepseek41.mhc.sinkhorn_iterations",
        ])?
        .unwrap_or(20);
        let sinkhorn_epsilon = opt_f32_any(&[
            "deepseek41.hyper_connection.sinkhorn_epsilon",
            "deepseek41.hyper_connection.epsilon",
            "deepseek41.sinkhorn_epsilon",
            "deepseek41.mhc.sinkhorn_epsilon",
        ])?
        .unwrap_or(1e-6);
        if hyper_connection_count == 0
            || sinkhorn_iterations == 0
            || !sinkhorn_epsilon.is_finite()
            || sinkhorn_epsilon <= 0.0
        {
            return Err(invalid("deepseek41: invalid hyper-connection / Sinkhorn parameters"));
        }

        let ple_layers = opt_usize_vec_any(&[
            "deepseek41.ple.layers",
            "deepseek41.engram.layers",
            "deepseek41.ple_layers",
        ])?;
        if ple_layers.iter().any(|&l| l >= block_count) {
            return Err(invalid("deepseek41: ple_layers entry out of range"));
        }
        let ple_embedding_length = opt_usize_any(&[
            "deepseek41.embedding_length_per_layer_input",
            "deepseek41.ple.embedding_length",
            "deepseek41.engram.embedding_length",
        ])?
        .unwrap_or(0);
        let ple_ngram_size = opt_usize_any(&[
            "deepseek41.ple.ngram_size",
            "deepseek41.engram.ngram_size",
        ])?
        .unwrap_or(0);
        let ple_heads_per_ngram = opt_usize_any(&[
            "deepseek41.ple.heads_per_ngram",
            "deepseek41.engram.heads_per_ngram",
        ])?
        .unwrap_or(0);
        let ple_conv_kernel = opt_usize_any(&[
            "deepseek41.ple.conv_kernel",
            "deepseek41.engram.conv_kernel",
        ])?
        .unwrap_or(0);
        let ple_eos_token_id = opt_usize_any(&[
            "deepseek41.ple.eos_token_id",
            "deepseek41.engram.eos_token_id",
            "deepseek41.engram.pad_token_id",
        ])?
        .map(|v| v as u32 as i32)
        .unwrap_or(-1);
        let ple_layer_multipliers = opt_u64_vec_any(&[
            "deepseek41.ple.layer_multipliers",
            "deepseek41.engram.layer_multipliers",
        ])?;
        let ple_head_offsets = opt_u64_vec_any(&[
            "deepseek41.ple.head_offsets",
            "deepseek41.engram.head_offsets",
        ])?;
        let ple_head_vocab_sizes = opt_u64_vec_any(&[
            "deepseek41.ple.head_vocab_sizes",
            "deepseek41.engram.head_vocab_sizes",
        ])?;
        let engram_token_map = opt_u32_vec_any(&[
            "deepseek41.engram.token_map",
            "deepseek41.ple.token_map",
            "deepseek41.engram_token_map",
        ])?;

        Ok(Self {
            block_count,
            nextn_predict_layers,
            context_length,
            embedding_length,
            vocab_size,
            feed_forward_length,
            leading_dense_block_count,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            q_lora_rank,
            kv_lora_rank,
            layer_norm_rms_epsilon,
            sliding_window,
            kv_source_layers,
            indexer_source_layers,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            rope_dimension_count,
            rope_freq_base,
            compress_rope_freq_base,
            compress_ratios,
            rope_scaling_type,
            rope_scaling_factor,
            rope_original_context_length,
            expert_count,
            expert_used_count,
            expert_shared_count,
            expert_feed_forward_length,
            expert_shared_feed_forward_length,
            expert_group_count,
            expert_group_used_count,
            expert_weights_scale,
            expert_weights_norm,
            expert_gating_func,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            hyper_connection_count,
            sinkhorn_iterations,
            sinkhorn_epsilon,
            ple_layers,
            ple_embedding_length,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            engram_token_map,
        })
    }
}

pub(crate) const BLOOM_ALIBI_MAX: f32 = 8.0;

pub(crate) struct Spec {
    pub info: ModelInfo,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    pub rotary_dim: usize,
    pub parallel_residual: bool,
    pub hidden: usize,
    pub experts: usize,
    pub used: usize,
    pub epsilon: f32,
    pub rope_base: f32,
    pub rope_attn_factor: f32,
    pub attention_scale: Option<f32>,
    pub embedding_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub neox: bool,
    pub mrope_sections: Option<[usize; 3]>,
    pub mrope_interleaved: bool,
    #[allow(dead_code)]
    pub n_deepstack_layers: usize,
    #[allow(dead_code)]
    pub multi_slot: bool,
    pub eog: Vec<i32>,
    pub tokenizer: Result<std::sync::Arc<Tokenizer>>,
}

pub(crate) struct Layer<T> {
    pub norm: Option<T>,
    pub q: T,
    pub k: T,
    pub v: T,
    pub qkv_bias: Option<[T; 3]>,
    pub output: T,
    pub q_norm: Option<T>,
    pub k_norm: Option<T>,
    pub ffn_norm: Option<T>,
    pub router: Option<T>,
    pub gate: Option<T>,
    pub up: T,
    pub down: T,
    pub post_norms: Option<[T; 2]>,
    pub affine: Option<AffineLayer<T>>,
}

pub(crate) struct AffineLayer<T> {
    pub norm: T,
    pub attention: T,
    pub ffn_norm: T,
    pub up: T,
    pub down: T,
}

pub(crate) struct Gemma {
    pub local_layers: Vec<bool>,
    pub window: usize,
    pub local_rope_base: f32,
    pub final_softcap: f32,
    pub attention_softcap: f32,
}

impl Gemma {
    pub fn attention(&self, spec: &Spec, layer: usize) -> (i32, f32, f32) {
        let dim = if spec.info.architecture == "gemma3" && self.local_layers.len() == 62 {
            spec.width / spec.heads
        } else {
            spec.dim
        };
        let (window, base) = if self.local_layers[layer] {
            (self.window as i32, self.local_rope_base)
        } else {
            (0, spec.rope_base)
        };
        (window, base, (dim as f32).sqrt().recip())
    }
}

pub(crate) struct Weights<T> {
    pub spec: Spec,
    pub embedding: T,
    pub position_embedding: Option<T>,
    pub embedding_norm: Option<[T; 2]>,
    pub output_norm: Option<T>,
    pub output_norm_bias: Option<T>,
    pub output: Option<T>,
    pub rope_factors: Option<T>,
    pub layers: Vec<Layer<T>>,
    pub gemma: Option<Gemma>,
}

impl<T> Weights<T> {
    #[cfg_attr(not(any(feature = "cuda", feature = "vulkan", all(feature = "metal", target_os = "macos"))), allow(dead_code))]
    pub fn map<U>(self, mut convert: impl FnMut(T) -> Result<U>) -> Result<Weights<U>> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in self.layers {
            layers.push(Layer {
                norm: layer.norm.map(&mut convert).transpose()?,
                q: convert(layer.q)?,
                k: convert(layer.k)?,
                v: convert(layer.v)?,
                qkv_bias: layer
                    .qkv_bias
                    .map(|[q, k, v]| Ok::<_, Error>([convert(q)?, convert(k)?, convert(v)?]))
                    .transpose()?,
                output: convert(layer.output)?,
                q_norm: layer.q_norm.map(&mut convert).transpose()?,
                k_norm: layer.k_norm.map(&mut convert).transpose()?,
                ffn_norm: layer.ffn_norm.map(&mut convert).transpose()?,
                router: layer.router.map(&mut convert).transpose()?,
                gate: layer.gate.map(&mut convert).transpose()?,
                up: convert(layer.up)?,
                down: convert(layer.down)?,
                post_norms: layer
                    .post_norms
                    .map(|[a, b]| Ok::<_, Error>([convert(a)?, convert(b)?]))
                    .transpose()?,
                affine: layer
                    .affine
                    .map(|b| {
                        Ok::<_, Error>(AffineLayer {
                            norm: convert(b.norm)?,
                            attention: convert(b.attention)?,
                            ffn_norm: convert(b.ffn_norm)?,
                            up: convert(b.up)?,
                            down: convert(b.down)?,
                        })
                    })
                    .transpose()?,
            });
        }
        Ok(Weights {
            spec: self.spec,
            embedding: convert(self.embedding)?,
            position_embedding: self.position_embedding.map(&mut convert).transpose()?,
            embedding_norm: self
                .embedding_norm
                .map(|[weight, bias]| Ok::<_, Error>([convert(weight)?, convert(bias)?]))
                .transpose()?,
            output_norm: self.output_norm.map(&mut convert).transpose()?,
            output_norm_bias: self.output_norm_bias.map(&mut convert).transpose()?,
            output: self.output.map(&mut convert).transpose()?,
            rope_factors: self.rope_factors.map(convert).transpose()?,
            layers,
            gemma: self.gemma,
        })
    }
}

impl Weights<Tensor> {
    #[cfg_attr(
        not(all(feature = "metal", target_os = "macos")),
        allow(dead_code)
    )]
    pub fn open(path: &Path, config: &Config) -> Result<Self> {
        config.validate()?;
        Self::from_gguf_inner(Gguf::open(path, false)?, config, crate::plt1::is_plt1_file(path))
    }

    #[cfg(any(
        feature = "cuda",
        feature = "vulkan",
        all(feature = "metal", target_os = "macos")
    ))]
    #[cfg_attr(
        all(feature = "cuda", feature = "qtip-research", not(feature = "vulkan")),
        allow(dead_code)
    )]
    pub(crate) fn open_deferred(path: &Path, config: &Config) -> Result<Self> {
        config.validate()?;
        Self::from_gguf_inner(
            Gguf::open_deferred(path)?,
            config,
            crate::plt1::is_plt1_file(path),
        )
    }

    /// Rejects QTIP3 tensors: only the CUDA backend executes them (open_qtip3).
    pub(crate) fn from_gguf(model: Gguf, config: &Config) -> Result<Self> {
        Self::from_gguf_inner(model, config, false)
    }

    pub(crate) fn from_gguf_with_plt1(
        model: Gguf,
        config: &Config,
        allow_plt1_stubs: bool,
    ) -> Result<Self> {
        Self::from_gguf_inner(model, config, allow_plt1_stubs)
    }

    fn from_gguf_inner(model: Gguf, config: &Config, allow_plt1_stubs: bool) -> Result<Self> {
        if model.has_qtip3() {
            return Err(invalid(
                "QTIP3 tensors need the CUDA backend built with the qtip-research feature",
            ));
        }
        Self::from_gguf_any(model, config, allow_plt1_stubs)
    }

    /// Like `open`, but accepts QTIP3 projections (research, Llama only) and PLT1 bundles.
    #[cfg(feature = "qtip-research")]
    #[cfg_attr(feature = "cuda", allow(dead_code))]
    pub(crate) fn open_qtip3(path: &Path, config: &Config) -> Result<Self> {
        config.validate()?;
        let is_plt1 = crate::plt1::is_plt1_file(path);
        let model = Gguf::open(path, false)?;
        if model.has_qtip3() && model.text("general.architecture")? != "llama" {
            return Err(invalid(
                "QTIP3 tensors are supported for the llama architecture only",
            ));
        }
        Self::from_gguf_any(model, config, is_plt1)
    }

    #[cfg(all(feature = "cuda", feature = "qtip-research"))]
    pub(crate) fn open_qtip3_deferred(path: &Path, config: &Config) -> Result<Self> {
        config.validate()?;
        let is_plt1 = crate::plt1::is_plt1_file(path);
        let model = Gguf::open_deferred(path)?;
        if model.has_qtip3() && model.text("general.architecture")? != "llama" {
            return Err(invalid(
                "QTIP3 tensors are supported for the llama architecture only",
            ));
        }
        Self::from_gguf_any(model, config, is_plt1)
    }

    fn from_gguf_any(mut model: Gguf, config: &Config, allow_plt1_stubs: bool) -> Result<Self> {
        let arch = model.text("general.architecture")?.to_owned();
        let (qwen, moe) = match arch.as_str() {
            "llama" => (false, false),
            "qwen3" | "qwen3vl" => (true, false),
            "qwen3moe" => (true, true),
            "olmoe" => (false, true),
            "gemma2" | "gemma3" | "phi3" | "qwen2" | "qwen2vl" | "starcoder2" | "gpt2" | "bloom"
            | "gptneox" | "olmo" | "olmo2" | "granite" => (false, false),
            _ => return Err(invalid(format!("unsupported architecture {arch}"))),
        };
        let granite = arch == "granite";
        let gemma2 = arch == "gemma2";
        let gemma3 = arch == "gemma3";
        let gemma = gemma2 || gemma3;
        let phi = arch == "phi3";
        let longrope = phi
            && ["rope_factors_short.weight", "rope_factors_long.weight"]
                .iter()
                .any(|name| model.tensors.contains_key(*name));
        let qwen2 = arch == "qwen2" || arch == "qwen2vl";
        let starcoder2 = arch == "starcoder2";
        let gpt2 = arch == "gpt2";
        let bloom = arch == "bloom";
        let gptneox = arch == "gptneox";
        let olmo = arch == "olmo";
        let olmo2 = arch == "olmo2";
        let olmoe = arch == "olmoe";
        if olmoe && model.metadata.contains_key("olmoe.expert_weights_scale") {
            return Err(invalid("olmoe expert weight scaling is not supported"));
        }
        if olmo && model.metadata.contains_key("olmo.attention.clamp_kqv") {
            return Err(invalid("olmo attention clamp is not supported"));
        }
        if granite {
            for unsupported in [
                "granite.deepstack_mapping",
                "granite.expert_shared_feed_forward_length",
            ] {
                if model.metadata.contains_key(unsupported) {
                    return Err(invalid(format!("unsupported {unsupported}")));
                }
            }
            if matches!(
                model.metadata.get("granite.rope.scaling.finetuned"),
                Some(Value::Bool(false))
            ) {
                return Err(invalid("granite NoPE (rope.scaling.finetuned=false) is not supported"));
            }
        }
        let opt_pos_float = |key: &str| -> Result<Option<f32>> {
            match model.metadata.get(key) {
                None => Ok(None),
                Some(Value::Float(v)) if *v == 0.0 => Ok(None),
                Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => Ok(Some(*v)),
                _ => Err(invalid(format!("invalid {key}"))),
            }
        };
        let attention_scale = if granite {
            opt_pos_float("granite.attention.scale")?
        } else {
            None
        };
        let embedding_scale = if granite {
            opt_pos_float("granite.embedding_scale")?.unwrap_or(1.0)
        } else {
            1.0
        };
        let residual_scale = if granite {
            opt_pos_float("granite.residual_scale")?.unwrap_or(1.0)
        } else {
            1.0
        };
        let logit_scale = if granite {
            opt_pos_float("granite.logit_scale")?.unwrap_or(1.0)
        } else {
            1.0
        };
        let affine_ffn = starcoder2 || gpt2 || bloom || gptneox;
        let parallel_residual = if gptneox {
            match model.metadata.get("gptneox.use_parallel_residual") {
                Some(Value::Bool(value)) => *value,
                _ => return Err(invalid("gptneox requires boolean use_parallel_residual")),
            }
        } else {
            false
        };
        let head_norm = qwen || gemma3;
        for suffix in [
            "attention.sliding_window",
            "attention.logit_softcap",
            "attn_logit_softcapping",
            "expert_shared_count",
        ] {
            if !(gemma && suffix == "attention.sliding_window")
                && !(gemma2 && suffix == "attn_logit_softcapping")
                && model.metadata.contains_key(&format!("{arch}.{suffix}"))
            {
                return Err(invalid(format!("unsupported model feature {suffix}")));
            }
        }
        if !moe && model.metadata.contains_key(&format!("{arch}.expert_count")) {
            return Err(invalid(format!("{arch} does not support expert_count")));
        }
        let integer = |suffix: &str| model.integer(&format!("{arch}.{suffix}"));
        let width = integer("embedding_length")?;
        let heads = integer("attention.head_count")?;
        let kv_heads = if (gpt2 || gptneox)
            && !model
                .metadata
                .contains_key(&format!("{arch}.attention.head_count_kv"))
        {
            heads
        } else {
            integer("attention.head_count_kv")?
        };
        let count = integer("block_count")?;
        let context = integer("context_length")?;
        let dim = if head_norm || gemma2 {
            integer("attention.key_length")?
        } else {
            width
                .checked_div(heads)
                .ok_or_else(|| invalid("zero head count"))?
        };
        let hidden = integer(if moe && !olmoe {
            "expert_feed_forward_length"
        } else {
            "feed_forward_length"
        })?;
        let (experts, used) = if moe {
            (integer("expert_count")?, integer("expert_used_count")?)
        } else {
            (0, 1)
        };
        let epsilon = model.float(&format!(
            "{arch}.attention.{}",
            if affine_ffn || olmo {
                "layer_norm_epsilon"
            } else {
                "layer_norm_rms_epsilon"
            }
        ))?;
        let rope_key = format!("{arch}.rope.freq_base");
        let rope_base = if gpt2
            || bloom
            || ((phi || gemma2 || gptneox) && !model.metadata.contains_key(&rope_key))
        {
            10_000.0
        } else {
            model.float(&rope_key)?
        };
        if phi || qwen2 || affine_ffn || olmo || olmo2 || olmoe || granite {
            for suffix in ["attention.key_length", "attention.value_length"] {
                if model.metadata.contains_key(&format!("{arch}.{suffix}"))
                    && integer(suffix)? != dim
                {
                    return Err(invalid(format!(
                        "unsupported {arch} attention head dimension"
                    )));
                }
            }
            if !matches!(
                model.metadata.get(&format!("{arch}.attention.causal")),
                None | Some(Value::Bool(true))
            ) {
                return Err(invalid(format!("{arch} requires causal attention")));
            }
        }
        if width == 0
            || count == 0
            || heads == 0
            || kv_heads == 0
            || hidden == 0
            || heads % kv_heads != 0
            || dim == 0
            || dim % 2 != 0
            || !epsilon.is_finite()
            || !rope_base.is_finite()
            || epsilon <= 0.0
            || rope_base <= 0.0
            || config.context_tokens as usize > context
            || (moe && (experts == 0 || used == 0 || used > experts))
            || (!head_norm && !gemma2 && width % heads != 0)
            || (!head_norm
                && !gemma2
                && !qwen2
                && !affine_ffn
                && !olmo
                && !olmo2
                && !olmoe
                && integer("rope.dimension_count")? != dim)
            || ((head_norm || gemma2) && integer("attention.value_length")? != dim)
        {
            return Err(invalid(
                "invalid dimensions, rotary layout, experts, or context",
            ));
        }
        let rotary_dim = if gptneox {
            let rotary_dim = integer("rope.dimension_count")?;
            if rotary_dim == 0 || rotary_dim > dim || rotary_dim % 2 != 0 || kv_heads != heads {
                return Err(invalid("invalid gptneox rotary dimension or KV head count"));
            }
            rotary_dim
        } else if let Some(value) = model.metadata.get(&format!("{arch}.rope.dimension_count")) {
            if !matches!(value, Value::Integer(n) if *n == dim as u64) {
                return Err(invalid("partial rotary embeddings are not supported"));
            }
            dim
        } else {
            dim
        };
        let (mrope_sections, mrope_interleaved, n_deepstack_layers) =
            parse_mrope_metadata(&model.metadata, &arch, rotary_dim)?;
        let q_width = heads
            .checked_mul(dim)
            .ok_or_else(|| invalid("query width overflow"))?;
        let kv_width = kv_heads
            .checked_mul(dim)
            .ok_or_else(|| invalid("KV width overflow"))?;
        for size in [
            width, heads, kv_heads, dim, hidden, experts, used, q_width, kv_width, count,
        ] {
            if size > i32::MAX as usize {
                return Err(invalid("dimensions exceed CUDA indexing"));
            }
        }
        let vocab = model
            .tensors
            .get("token_embd.weight")
            .filter(|t| t.dims.len() == 2)
            .map(|t| t.dims[1])
            .ok_or_else(|| invalid("missing embedding matrix"))?;
        if vocab == 0 || vocab > i32::MAX as usize {
            return Err(invalid("invalid vocabulary size"));
        }
        let gemma_config = if gemma {
            if model
                .metadata
                .contains_key(&format!("{arch}.rope.dimension_count_swa"))
                || model
                    .metadata
                    .contains_key(&format!("{arch}.attention.scale"))
            {
                return Err(invalid(format!(
                    "unsupported {arch} attention or rotary override"
                )));
            }
            if !matches!(
                model.metadata.get(&format!("{arch}.attention.causal")),
                None | Some(Value::Bool(true))
            ) {
                return Err(invalid(format!("{arch} requires causal attention")));
            }
            let window = if model
                .metadata
                .contains_key(&format!("{arch}.attention.sliding_window"))
            {
                integer("attention.sliding_window")?
            } else if gemma2 {
                4096
            } else {
                0
            };
            if window > i32::MAX as usize {
                return Err(invalid(format!(
                    "{arch} sliding window exceeds indexing range"
                )));
            }
            let pattern = model
                .metadata
                .get(&format!("{arch}.attention.sliding_window_pattern"));
            let local_layers = match (window, pattern) {
                (0, _) => vec![false; count],
                (_, Some(Value::Bools(layers))) if layers.len() == count => layers.clone(),
                (_, None | Some(Value::Integer(_))) => {
                    let period = if pattern.is_some() {
                        integer("attention.sliding_window_pattern")?
                    } else if gemma2 {
                        2
                    } else {
                        6
                    };
                    (0..count)
                        .map(|layer| period == 0 || layer % period != period - 1)
                        .collect()
                }
                _ => return Err(invalid(format!("invalid {arch} sliding window pattern"))),
            };
            let local_rope_key = format!("{arch}.rope.freq_base_swa");
            let local_rope_base = if model.metadata.contains_key(&local_rope_key) {
                model.float(&local_rope_key)?
            } else if gemma2 {
                rope_base
            } else {
                10_000.0
            };
            let final_softcap = match model
                .metadata
                .get(&format!("{arch}.final_logit_softcapping"))
            {
                None => 0.0,
                Some(Value::Float(value)) if value.is_finite() && *value >= 0.0 => *value,
                _ => return Err(invalid(format!("invalid {arch} final logit softcap"))),
            };
            let attention_softcap = if gemma2 {
                if count != 26 || final_softcap <= 0.0 {
                    return Err(invalid(
                        "gemma2 requires the 26-layer layout and a positive final softcap",
                    ));
                }
                model.float("gemma2.attn_logit_softcapping")?
            } else {
                0.0
            };
            Some(Gemma {
                local_layers,
                window,
                local_rope_base,
                final_softcap,
                attention_softcap,
            })
        } else {
            None
        };
        let eos = i32::try_from(model.integer("tokenizer.ggml.eos_token_id")?)
            .map_err(|_| invalid("invalid EOG token"))?;
        if eos < 0 || eos as usize >= vocab {
            return Err(invalid("EOG exceeds vocabulary"));
        }
        let mut eog = vec![eos];
        if starcoder2
            && let Some(Value::Strings(tokens)) = model.metadata.get("tokenizer.ggml.tokens")
        {
            for (id, text) in tokens.iter().take(vocab).enumerate() {
                if matches!(text.as_str(), "<|endoftext|>" | "<fim_pad>")
                    && !eog.contains(&(id as i32))
                {
                    eog.push(id as i32);
                }
            }
        }
        if phi && let Some(Value::Strings(tokens)) = model.metadata.get("tokenizer.ggml.tokens") {
            for (id, text) in tokens.iter().take(vocab).enumerate() {
                if crate::tokenizer::phi3_stop_piece(text) && !eog.contains(&(id as i32)) {
                    eog.push(id as i32);
                }
            }
        }
        if arch == "llama"
            && matches!(model.metadata.get("tokenizer.ggml.pre"),
                Some(Value::Text(pre)) if matches!(pre.as_str(), "llama-bpe" | "llama3" | "llama-v3"))
            && let Some(Value::Strings(tokens)) = model.metadata.get("tokenizer.ggml.tokens")
            && let Some(Value::Integers(types)) = model.metadata.get("tokenizer.ggml.token_type")
        {
            for (id, (text, kind)) in tokens.iter().zip(types).take(vocab).enumerate() {
                if *kind == 3
                    && matches!(
                        text.as_str(),
                        "<|end_of_text|>" | "<|eot_id|>" | "<|eom_id|>"
                    )
                    && !eog.contains(&(id as i32))
                {
                    eog.push(id as i32);
                }
            }
        }
        if qwen || qwen2 || olmo2 {
            if let Some(value) = model.metadata.get("tokenizer.ggml.tokens") {
                let Value::Strings(tokens) = value else {
                    return Err(invalid("invalid Qwen vocabulary"));
                };
                let Some(Value::Integers(types)) = model.metadata.get("tokenizer.ggml.token_type")
                else {
                    return Err(invalid("missing Qwen token types"));
                };
                if tokens.len() != vocab || types.len() != vocab {
                    return Err(invalid("vocabulary/types do not match embeddings"));
                }
                for (id, (text, kind)) in tokens.iter().zip(types).enumerate() {
                    if *kind == 3
                        && matches!(text.as_str(), "<|endoftext|>" | "<|im_end|>")
                        && !eog.contains(&(id as i32))
                    {
                        eog.push(id as i32);
                    }
                }
            }
        }
        if granite
            && let Some(Value::Strings(tokens)) = model.metadata.get("tokenizer.ggml.tokens")
            && let Some(Value::Integers(types)) = model.metadata.get("tokenizer.ggml.token_type")
        {
            for (id, (text, kind)) in tokens.iter().zip(types).take(vocab).enumerate() {
                if *kind == 3
                    && matches!(
                        text.as_str(),
                        "<|end_of_text|>" | "<end_of_utterance>" | "<|im_end|>"
                    )
                    && !eog.contains(&(id as i32))
                {
                    eog.push(id as i32);
                }
            }
        }
        if gemma && let Some(Value::Strings(tokens)) = model.metadata.get("tokenizer.ggml.tokens") {
            let eot = match model.metadata.get("tokenizer.ggml.eot_token_id") {
                Some(Value::Integer(id)) if *id < vocab as u64 => Some(*id as usize),
                None => tokens.iter().position(|token| token == "<end_of_turn>"),
                _ => return Err(invalid("invalid gemma3 end-of-turn token ID")),
            };
            if let Some(id) = eot.filter(|&id| id < vocab && id != eos as usize) {
                eog.push(id as i32);
            }
        }
        let tokenizer = Tokenizer::from_metadata(&model.metadata).and_then(|tokenizer| {
            if tokenizer.vocab_tokens() != vocab {
                return Err(invalid("tokenizer vocabulary mismatch"));
            }
            Ok(std::sync::Arc::new(tokenizer))
        });
        let info = ModelInfo {
            backend: "rust-cpu-transformer-reference".into(),
            revision: env!("CARGO_PKG_VERSION").into(),
            architecture: arch.clone(),
            tensor_types: model.tensor_types.clone(),
            weight_bytes: model.file_bytes,
            parameters: model.parameters,
            context_tokens: config.context_tokens,
            batch_tokens: config.batch_tokens,
            vocab_tokens: vocab as u32,
            capabilities: Capabilities {
                token_step: true,
                chunked_prefill: true,
            },
        };
        let embedding = model.tensor("token_embd.weight", &[width, vocab])?;
        let embedding_norm = if bloom {
            Some([
                model.tensor("token_embd_norm.weight", &[width])?,
                model.tensor("token_embd_norm.bias", &[width])?,
            ])
        } else {
            None
        };
        let position_embedding = gpt2
            .then(|| model.tensor("position_embd.weight", &[width, context]))
            .transpose()?;
        let output_norm = (!olmo)
            .then(|| model.tensor("output_norm.weight", &[width]))
            .transpose()?;
        let output_norm_bias = affine_ffn
            .then(|| model.tensor("output_norm.bias", &[width]))
            .transpose()?;
        if gemma2 && model.tensors.contains_key("output.weight") {
            return Err(invalid("gemma2 requires tied output weights"));
        }
        let output = if model.tensors.contains_key("output.weight") {
            Some(model.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };
        let read_divisors = |model: &mut Gguf, name| {
            let factors = model.tensor(name, &[dim / 2])?;
            if !matches!(&factors.storage, Storage::F32(values)
                if values.iter().all(|v| v.is_finite() && *v > 0.0))
            {
                return Err(invalid(
                    "RoPE frequency divisors must be positive finite F32",
                ));
            }
            Ok(factors)
        };
        let (rope_factors, rope_attn_factor) = if longrope {
            let short = read_divisors(&mut model, "rope_factors_short.weight")?;
            let long = read_divisors(&mut model, "rope_factors_long.weight")?;
            let original = model.integer("phi3.rope.scaling.original_context_length")?;
            let magnitude = model.float("phi3.rope.scaling.attn_factor")?;
            if original == 0 || original >= context || !magnitude.is_finite() || magnitude <= 0.0 {
                return Err(invalid(
                    "invalid Phi-3 LongRoPE context or attention factor",
                ));
            }
            // The pinned oracle selects once using its padded single-sequence context,
            // never at a token position (cached keys must use the same factors).
            let padded_context = u64::from(config.context_tokens).div_ceil(256) * 256;
            let factors = if padded_context > original as u64 {
                long
            } else {
                short
            };
            (Some(factors), magnitude)
        } else if arch == "llama" && model.tensors.contains_key("rope_freqs.weight") {
            (Some(read_divisors(&mut model, "rope_freqs.weight")?), 1.0)
        } else {
            let make_factor_tensor = |vals: Vec<f32>| Tensor {
                block_elements: vals.len(),
                dims: vec![vals.len()],
                storage: Storage::F32(vals),
                accelerated: false,
                int8_kernels: false,
            };
            let scaling_type = match model.metadata.get(&format!("{arch}.rope.scaling.type")) {
                Some(Value::Text(t)) => Some(t.as_str()),
                None => None,
                _ => return Err(invalid("invalid rope.scaling.type")),
            };
            let opt_f = |key: &str| -> Result<Option<f32>> {
                match model.metadata.get(key) {
                    None => Ok(None),
                    Some(Value::Float(v)) if *v == 0.0 => Ok(None),
                    Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => Ok(Some(*v)),
                    _ => Err(invalid(format!("invalid positive float {key}"))),
                }
            };
            let linear_factor = opt_f(&format!("{arch}.rope.scaling.factor"))?
                .or(opt_f(&format!("{arch}.rope.scale_linear"))?);
            let attn_factor_meta = opt_f(&format!("{arch}.rope.scaling.attn_factor"))?;
            match scaling_type {
                None | Some("none") => match linear_factor {
                    Some(f) if (f - 1.0).abs() > 1e-6 => (
                        Some(make_factor_tensor(vec![f; dim / 2])),
                        attn_factor_meta.unwrap_or(1.0),
                    ),
                    _ => (None, attn_factor_meta.unwrap_or(1.0)),
                },
                Some("linear") => {
                    let factor = linear_factor.unwrap_or(1.0);
                    if (factor - 1.0).abs() > 1e-6 {
                        (
                            Some(make_factor_tensor(vec![factor; dim / 2])),
                            attn_factor_meta.unwrap_or(1.0),
                        )
                    } else {
                        (None, attn_factor_meta.unwrap_or(1.0))
                    }
                }
                Some("yarn") => {
                    let factor = linear_factor.unwrap_or(1.0);
                    let orig_ctx = match model
                        .metadata
                        .get(&format!("{arch}.rope.scaling.original_context_length"))
                    {
                        Some(Value::Integer(n)) if *n > 0 => *n as f32,
                        _ => (context as f32 / factor.max(1.0)).max(1.0),
                    };
                    let beta_fast = opt_f(&format!("{arch}.rope.scaling.beta_fast"))?
                        .unwrap_or(32.0);
                    let beta_slow = opt_f(&format!("{arch}.rope.scaling.beta_slow"))?
                        .unwrap_or(1.0);
                    let log_base = rope_base.ln();
                    let corr_dim = |n_rot: f32| -> f32 {
                        (dim as f32) * (orig_ctx / (n_rot * 2.0 * std::f32::consts::PI)).ln()
                            / (2.0 * log_base)
                    };
                    let low = corr_dim(beta_fast).floor().max(0.0);
                    let high = corr_dim(beta_slow).ceil().min((dim / 2 - 1) as f32);
                    let span = (high - low).max(0.001);
                    let mut factors = Vec::with_capacity(dim / 2);
                    for i in 0..(dim / 2) {
                        let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
                        let scale_inv = (1.0 - ramp) / factor + ramp;
                        factors.push(1.0 / scale_inv);
                    }
                    let base_attn = attn_factor_meta.unwrap_or(1.0);
                    let mscale = if factor > 1.0 {
                        base_attn * (1.0 + 0.1 * factor.ln())
                    } else {
                        base_attn
                    };
                    (Some(make_factor_tensor(factors)), mscale)
                }
                Some(other) => {
                    return Err(invalid(format!("unsupported rope.scaling.type {other}")));
                }
            }
        };
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let qkv_bias = if gpt2 || bloom || gptneox {
                let fused =
                    model.tensor(&format!("blk.{i}.attn_qkv.bias"), &[q_width + 2 * kv_width])?;
                let (q, kv) = fused.split_vector(q_width)?;
                let (k, v) = kv.split_vector(kv_width)?;
                Some([q, k, v])
            } else if qwen2 || starcoder2 {
                Some([
                    model.tensor(&format!("blk.{i}.attn_q.bias"), &[q_width])?,
                    model.tensor(&format!("blk.{i}.attn_k.bias"), &[kv_width])?,
                    model.tensor(&format!("blk.{i}.attn_v.bias"), &[kv_width])?,
                ])
            } else {
                None
            };
            let affine = if affine_ffn {
                let mut bias = |name, size| model.tensor(&format!("blk.{i}.{name}.bias"), &[size]);
                Some(AffineLayer {
                    norm: bias("attn_norm", width)?,
                    attention: bias("attn_output", width)?,
                    ffn_norm: bias("ffn_norm", width)?,
                    up: bias("ffn_up", hidden)?,
                    down: bias("ffn_down", width)?,
                })
            } else {
                None
            };
            let mut tensor = |name: &str, dims: &[usize]| {
                let full = format!("blk.{i}.{name}.weight");
                if allow_plt1_stubs
                    && !model.tensors.contains_key(&full)
                    && matches!(
                        name,
                        "attn_q"
                            | "attn_k"
                            | "attn_v"
                            | "attn_output"
                            | "ffn_gate"
                            | "ffn_up"
                            | "ffn_down"
                            | "ffn_gate_exps"
                            | "ffn_up_exps"
                            | "ffn_down_exps"
                    )
                {
                    return Ok(Tensor::plt1_placeholder(dims));
                }
                model.tensor(&full, dims)
            };
            let (q, k, v) = if phi || gpt2 || bloom || gptneox {
                let (q, kv) =
                    tensor("attn_qkv", &[width, q_width + 2 * kv_width])?.split_rows(q_width)?;
                let (k, v) = kv.split_rows(kv_width)?;
                (q, k, v)
            } else {
                (
                    tensor("attn_q", &[width, q_width])?,
                    tensor("attn_k", &[width, kv_width])?,
                    tensor("attn_v", &[width, kv_width])?,
                )
            };
            let (gate, up) = if phi {
                let (gate, up) = tensor("ffn_up", &[width, 2 * hidden])?.split_rows(hidden)?;
                (Some(gate), up)
            } else if moe {
                (
                    Some(tensor("ffn_gate_exps", &[width, hidden, experts])?),
                    tensor("ffn_up_exps", &[width, hidden, experts])?,
                )
            } else {
                (
                    if affine_ffn {
                        None
                    } else {
                        Some(tensor("ffn_gate", &[width, hidden])?)
                    },
                    tensor("ffn_up", &[width, hidden])?,
                )
            };
            layers.push(Layer {
                norm: (!olmo && !olmo2)
                    .then(|| tensor("attn_norm", &[width]))
                    .transpose()?,
                q,
                k,
                v,
                qkv_bias,
                output: tensor("attn_output", &[q_width, width])?,
                q_norm: if olmo2 || olmoe {
                    Some(tensor("attn_q_norm", &[q_width])?)
                } else if head_norm {
                    Some(tensor("attn_q_norm", &[dim])?)
                } else {
                    None
                },
                k_norm: if olmo2 || olmoe {
                    Some(tensor("attn_k_norm", &[kv_width])?)
                } else if head_norm {
                    Some(tensor("attn_k_norm", &[dim])?)
                } else {
                    None
                },
                ffn_norm: (!olmo && !olmo2)
                    .then(|| tensor("ffn_norm", &[width]))
                    .transpose()?,
                router: if moe {
                    Some(tensor("ffn_gate_inp", &[width, experts])?)
                } else {
                    None
                },
                gate,
                up,
                down: if moe {
                    tensor("ffn_down_exps", &[hidden, width, experts])?
                } else {
                    tensor("ffn_down", &[hidden, width])?
                },
                post_norms: if gemma || olmo2 {
                    Some([
                        tensor("post_attention_norm", &[width])?,
                        tensor("post_ffw_norm", &[width])?,
                    ])
                } else {
                    None
                },
                affine,
            });
        }
        if !model.tensors.is_empty() {
            return Err(invalid("unsupported tensors remain in model"));
        }
        Ok(Self {
            spec: Spec {
                info,
                width,
                heads,
                kv_heads,
                dim,
                rotary_dim,
                parallel_residual,
                hidden,
                experts,
                used,
                epsilon,
                rope_base,
                rope_attn_factor,
                attention_scale,
                embedding_scale,
                residual_scale,
                logit_scale,
                multi_slot: false,
                neox: head_norm
                    || phi
                    || qwen2
                    || gemma2
                    || starcoder2
                    || gptneox
                    || olmo2
                    || olmoe,
                mrope_sections,
                mrope_interleaved,
                n_deepstack_layers,
                eog,
                tokenizer,
            },
            embedding,
            position_embedding,
            embedding_norm,
            output_norm,
            output_norm_bias,
            output,
            rope_factors,
            layers,
            gemma: gemma_config,
        })
    }

    #[cfg_attr(not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))), allow(dead_code))]
    pub fn bytes(&self) -> u64 {
        let mut bytes = self.embedding.allocated_bytes()
            + self
                .position_embedding
                .as_ref()
                .map_or(0, Tensor::allocated_bytes)
            + self.output_norm.as_ref().map_or(0, Tensor::allocated_bytes)
            + self
                .output_norm_bias
                .as_ref()
                .map_or(0, Tensor::allocated_bytes)
            + self.output.as_ref().map_or(0, Tensor::allocated_bytes)
            + self
                .rope_factors
                .as_ref()
                .map_or(0, Tensor::allocated_bytes);
        if let Some([weight, bias]) = &self.embedding_norm {
            bytes += weight.allocated_bytes() + bias.allocated_bytes();
        }
        for l in &self.layers {
            for t in [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down] {
                bytes += t.allocated_bytes();
            }
            for t in [
                &l.norm,
                &l.ffn_norm,
                &l.q_norm,
                &l.k_norm,
                &l.router,
                &l.gate,
            ]
            .into_iter()
            .flatten()
            {
                bytes += t.allocated_bytes();
            }
            if let Some(b) = &l.affine {
                bytes += [&b.norm, &b.attention, &b.ffn_norm, &b.up, &b.down]
                    .into_iter()
                    .map(Tensor::allocated_bytes)
                    .sum::<u64>();
            }
            if let Some([a, b]) = &l.post_norms {
                bytes += a.allocated_bytes() + b.allocated_bytes();
            }
            if let Some(biases) = &l.qkv_bias {
                bytes += biases.iter().map(Tensor::allocated_bytes).sum::<u64>();
            }
        }
        bytes
    }
}

fn parse_mrope_metadata(
    metadata: &std::collections::HashMap<String, Value>,
    arch: &str,
    rotary_dim: usize,
) -> Result<(Option<[usize; 3]>, bool, usize)> {
    let sections_key = format!("{arch}.rope.dimension_sections");
    let mrope_sections = match metadata.get(&sections_key) {
        None => None,
        Some(Value::Integers(vals)) if vals.len() == 3 || (vals.len() == 4 && vals[3] == 0) => {
            let s0 = usize::try_from(vals[0])
                .map_err(|_| invalid(format!("invalid {sections_key}")))?;
            let s1 = usize::try_from(vals[1])
                .map_err(|_| invalid(format!("invalid {sections_key}")))?;
            let s2 = usize::try_from(vals[2])
                .map_err(|_| invalid(format!("invalid {sections_key}")))?;
            let sum = s0
                .checked_add(s1)
                .and_then(|v| v.checked_add(s2))
                .ok_or_else(|| invalid(format!("{sections_key} overflow")))?;
            if sum > 0 {
                if sum.checked_mul(2) != Some(rotary_dim) {
                    return Err(invalid(format!(
                        "{sections_key} sum {sum} * 2 != rotary_dim {rotary_dim}"
                    )));
                }
                Some([s0, s1, s2])
            } else {
                None
            }
        }
        Some(_) => return Err(invalid(format!("invalid {sections_key}"))),
    };
    let mrope_interleaved = arch == "qwen3vl" && mrope_sections.is_some();
    let deepstack_key = format!("{arch}.n_deepstack_layers");
    let n_deepstack_layers = match metadata.get(&deepstack_key) {
        None => 0,
        Some(Value::Integer(n)) => {
            usize::try_from(*n).map_err(|_| invalid(format!("invalid {deepstack_key}")))?
        }
        Some(_) => return Err(invalid(format!("invalid {deepstack_key}"))),
    };
    Ok((mrope_sections, mrope_interleaved, n_deepstack_layers))
}

#[allow(dead_code)]
pub(crate) fn mrope_pair_position(
    pair: usize,
    pos: [i32; 3],
    sections: [usize; 3],
    interleaved: bool,
) -> i32 {
    if interleaved {
        if pair % 3 == 1 && pair < 3 * sections[1] {
            pos[1]
        } else if pair % 3 == 2 && pair < 3 * sections[2] {
            pos[2]
        } else {
            pos[0]
        }
    } else if pair < sections[0] {
        pos[0]
    } else if pair < sections[0] + sections[1] {
        pos[1]
    } else {
        pos[2]
    }
}

pub(crate) fn route(scores: &[f32], used: usize) -> Result<Vec<(usize, f32)>> {
    route_softmax(scores, used, true)
}

pub(crate) fn route_softmax(
    scores: &[f32],
    used: usize,
    normalize_selected: bool,
) -> Result<Vec<(usize, f32)>> {
    if used == 0 || used > scores.len() || scores.iter().any(|v| !v.is_finite()) {
        return Err(invalid("invalid router scores or expert count"));
    }
    let mut ids: Vec<_> = (0..scores.len()).collect();
    ids.sort_unstable_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .expect("finite scores")
            .then(a.cmp(&b))
    });
    ids.truncate(used);
    let max = scores[ids[0]];
    let sum: f32 = if normalize_selected {
        ids.iter().map(|&id| (scores[id] - max).exp()).sum()
    } else {
        scores.iter().map(|&score| (score - max).exp()).sum()
    };
    Ok(ids
        .into_iter()
        .map(|id| (id, (scores[id] - max).exp() / sum))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_is_stable_normalized_and_rejects_nonfinite_scores() {
        let selected = route(&[-1000.0, 1000.0, 1000.0, 999.0], 3).unwrap();
        assert_eq!(selected.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 2, 3]);
        assert!((selected.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(route(&[f32::NAN], 1).is_err());
        assert!(route(&[0.0], 2).is_err());
        assert!(route(&[0.0], 0).is_err());
    }
}

#[cfg(test)]
mod mrope_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn contiguous_qwen2vl_sections_map_pairs_to_t_y_x() {
        let sections = [16, 24, 24];
        let pos = [10, 25, 42];
        assert_eq!(mrope_pair_position(0, pos, sections, false), 10);
        assert_eq!(mrope_pair_position(15, pos, sections, false), 10);
        assert_eq!(mrope_pair_position(16, pos, sections, false), 25);
        assert_eq!(mrope_pair_position(39, pos, sections, false), 25);
        assert_eq!(mrope_pair_position(40, pos, sections, false), 42);
        assert_eq!(mrope_pair_position(63, pos, sections, false), 42);
    }

    #[test]
    fn interleaved_qwen3vl_imrope_sections_match_axis_quotas() {
        let sections = [24, 20, 20];
        let pos = [10, 25, 42];
        assert_eq!(mrope_pair_position(0, pos, sections, true), 10);
        assert_eq!(mrope_pair_position(1, pos, sections, true), 25);
        assert_eq!(mrope_pair_position(2, pos, sections, true), 42);
        assert_eq!(mrope_pair_position(57, pos, sections, true), 10);
        assert_eq!(mrope_pair_position(58, pos, sections, true), 25);
        assert_eq!(mrope_pair_position(59, pos, sections, true), 42);
        for pair in 60..=63 {
            assert_eq!(mrope_pair_position(pair, pos, sections, true), 10);
        }

        let mut counts = (0usize, 0usize, 0usize);
        for pair in 0..64 {
            match mrope_pair_position(pair, pos, sections, true) {
                10 => counts.0 += 1,
                25 => counts.1 += 1,
                42 => counts.2 += 1,
                other => panic!("unexpected position {other} at pair {pair}"),
            }
        }
        assert_eq!(counts, (24, 20, 20));
    }

    #[test]
    fn text_token_identity_for_both_layouts() {
        let pos = [77, 77, 77];
        for pair in 0..64 {
            assert_eq!(mrope_pair_position(pair, pos, [16, 24, 24], false), 77);
            assert_eq!(mrope_pair_position(pair, pos, [24, 20, 20], true), 77);
        }
    }

    #[test]
    fn parses_gguf_dimension_sections_and_deepstack_layers() {
        let mut meta = HashMap::new();
        meta.insert(
            "qwen2vl.rope.dimension_sections".to_string(),
            Value::Integers(vec![16, 24, 24, 0]),
        );
        let (sections, interleaved, deepstack) =
            parse_mrope_metadata(&meta, "qwen2vl", 128).unwrap();
        assert_eq!(sections, Some([16, 24, 24]));
        assert!(!interleaved);
        assert_eq!(deepstack, 0);

        let mut meta3 = HashMap::new();
        meta3.insert(
            "qwen3vl.rope.dimension_sections".to_string(),
            Value::Integers(vec![24, 20, 20, 0]),
        );
        meta3.insert(
            "qwen3vl.n_deepstack_layers".to_string(),
            Value::Integer(3),
        );
        let (sections, interleaved, deepstack) =
            parse_mrope_metadata(&meta3, "qwen3vl", 128).unwrap();
        assert_eq!(sections, Some([24, 20, 20]));
        assert!(interleaved);
        assert_eq!(deepstack, 3);

        // Mismatched rotary_dim must fail
        assert!(parse_mrope_metadata(&meta3, "qwen3vl", 64).is_err());

        // Missing metadata returns None / false / 0
        let empty = HashMap::new();
        assert_eq!(
            parse_mrope_metadata(&empty, "qwen3", 128).unwrap(),
            (None, false, 0)
        );
    }
}
