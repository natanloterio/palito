//! Native CPU reference execution for `general.architecture = "gemma4"` (`e2b`, `e4b`,
//! `12b`, `26b`, `medgemma2`) and `general.architecture = "gemma-embedding2"` (`embeddinggemma-2`).
//!
//! Matches upstream `llama.cpp` (`src/models/gemma4.cpp`, `src/models/gemma-embedding2.cpp`):
//! - Scaled input embeddings (`sqrt(n_embd)`), Per-Layer Embeddings (PLE) with token + projection
//!   (`gemma4`, `(proj + emb) / sqrt(2)`) or projection-only (`gemma-embedding2`), GeGLU per-layer
//!   gating, and per-layer post-norm + `layer_output_scale`.
//! - Dual SWA vs global head geometry (`key_length_swa` vs `key_length`), per-layer `head_count_kv`,
//!   SWA vs global RoPE (`rope.freq_base_swa` vs `rope.freq_base` + proportional `rope_freqs.weight`),
//!   learned Q/K RMSNorm, parameterless V RMSNorm, `K = V` when `attn_v` is omitted, and `attn_scale = 1.0`.
//! - `shared_kv_layers`: trailing layers reuse the K/V cache of the last non-shared layer of the
//!   same SWA/global type without allocating or computing duplicate K/V states.
//! - Parallel Dense MLP + Top-K Routed MoE (`gemma4:26b` / `medgemma2:26b`) with parameterless
//!   router RMSNorm, `1/sqrt(n_embd) * ffn_gate_inp.scale`, fused or split expert `gate_up`,
//!   and optional per-expert `ffn_down_exps.scale`.
//! - Bidirectional symmetric-SWA / global attention + mean-pooled `output.weight` projection
//!   + L2 normalization for `gemma-embedding2`.

use crate::{
    Config, Error, Result,
    backend::{Capabilities, ModelInfo, l2_normalize},
    cpu::{attend_with_divisor, norm, rotary_with_factors},
    gguf::{Gguf, Storage, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::{invalid, route},
};
use rayon::prelude::*;

#[inline(always)]
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

#[inline]
fn rms_norm_unit(input: &[f32], epsilon: f32, output: &mut [f32]) {
    let mean_sq =
        (input.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / input.len() as f64)
            as f32;
    let scale = (mean_sq + epsilon).sqrt().recip();
    for (o, &x) in output.iter_mut().zip(input) {
        *o = x * scale;
    }
}

#[derive(Clone)]
pub(crate) struct Gemma4Params {
    pub is_embedding: bool,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub causal: bool,
    pub width: usize,
    pub out_dim: usize,
    pub layers: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub first_shared_kv_layer: usize,
    pub d_ple: usize,
    pub key_length: usize,
    pub key_length_swa: usize,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub kv_source: Vec<usize>,
    pub heads: Vec<usize>,
    pub kv_heads: Vec<usize>,
    pub ffn_hidden: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub ffn_exp_hidden: Vec<usize>,
    pub epsilon: f32,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub final_softcap: f32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub vocab: usize,
}

impl Gemma4Params {
    #[inline]
    pub fn head_dim(&self, il: usize) -> usize {
        if self.is_swa[il] {
            self.key_length_swa
        } else {
            self.key_length
        }
    }

    #[inline]
    pub fn has_kv(&self, il: usize) -> bool {
        self.kv_source[il] == il
    }

    #[inline]
    pub fn q_width(&self, il: usize) -> usize {
        self.heads[il] * self.head_dim(il)
    }

    #[inline]
    pub fn kv_width(&self, il: usize) -> usize {
        self.kv_heads[il] * self.head_dim(il)
    }
}

pub(crate) enum Gemma4MoeExperts {
    FusedGateUp(Tensor),
    Split { gate: Tensor, up: Tensor },
}

pub(crate) struct Gemma4Moe {
    pub router_proj: Tensor,
    pub router_scale: Tensor,
    pub pre_ffw_norm_2: Tensor,
    pub post_ffw_norm_1: Tensor,
    pub post_ffw_norm_2: Tensor,
    pub experts: Gemma4MoeExperts,
    pub down_exps: Tensor,
    pub down_exps_scale: Option<Vec<f32>>,
}

pub(crate) struct Gemma4LayerPle {
    pub inp_gate: Tensor,
    pub proj: Tensor,
    pub post_norm: Tensor,
}

pub(crate) struct Gemma4KvWeights {
    pub wk: Tensor,
    pub wv: Option<Tensor>,
    pub k_norm: Tensor,
}

pub(crate) struct Gemma4Layer {
    pub attn_norm: Tensor,
    pub wq: Tensor,
    pub kv: Option<Gemma4KvWeights>,
    pub q_norm: Tensor,
    pub wo: Tensor,
    pub post_attn_norm: Tensor,
    pub ffn_norm: Tensor,
    pub ffn_gate: Tensor,
    pub ffn_up: Tensor,
    pub ffn_down: Tensor,
    pub post_ffw_norm: Tensor,
    pub moe: Option<Gemma4Moe>,
    pub ple: Option<Gemma4LayerPle>,
    pub layer_output_scale: Option<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

pub(crate) struct Gemma4ModelPle {
    pub tok_embd: Option<Tensor>,
    pub model_proj: Tensor,
    pub proj_norm: Tensor,
}

pub(crate) struct Gemma4 {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub params: Gemma4Params,
    pub embedding: Tensor,
    pub output_norm: Tensor,
    pub output: Option<Tensor>,
    pub rope_freqs: Option<Vec<f32>>,
    pub ple: Option<Gemma4ModelPle>,
    pub layers: Vec<Gemma4Layer>,
}

fn read_usize_or_vec(
    gguf: &Gguf,
    key: &str,
    layers: usize,
    default: Option<usize>,
) -> Result<Vec<usize>> {
    match gguf.metadata.get(key) {
        None => match default {
            Some(v) => Ok(vec![v; layers]),
            None => Err(invalid(format!("missing {key}"))),
        },
        Some(Value::Integer(v)) => {
            let v = usize::try_from(*v).map_err(|_| invalid(format!("{key} overflow")))?;
            Ok(vec![v; layers])
        }
        Some(Value::Integers(vals)) if vals.len() == layers => vals
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| invalid(format!("{key} overflow"))))
            .collect(),
        _ => Err(invalid(format!("invalid {key}"))),
    }
}

fn is_multimodal_tower_tensor(name: &str) -> bool {
    name.starts_with("mm.")
        || name.starts_with("v.")
        || name.starts_with("a.")
        || name.starts_with("vision_tower.")
        || name.starts_with("audio_tower.")
        || name.starts_with("embed_vision.")
        || name.starts_with("embed_audio.")
}

impl Gemma4 {
    pub(crate) fn load(mut gguf: Gguf, config: &Config, alloc_host_kv: bool) -> Result<Self> {
        config.validate()?;
        let arch = gguf.text("general.architecture")?.to_owned();
        if !matches!(arch.as_str(), "gemma4" | "gemma-embedding2") {
            return Err(invalid(format!("expected gemma4 or gemma-embedding2, got {arch}")));
        }
        let is_embedding = arch == "gemma-embedding2";

        for unsupported in [
            "rope.scaling.type",
            "rope.scaling.factor",
            "rope.scale_linear",
            "attn_logit_softcapping",
        ] {
            if gguf.metadata.contains_key(&format!("{arch}.{unsupported}")) {
                return Err(invalid(format!("unsupported {arch}.{unsupported}")));
            }
        }

        let integer = |suffix: &str| gguf.integer(&format!("{arch}.{suffix}"));
        let opt_integer = |suffix: &str| -> Result<Option<usize>> {
            let key = format!("{arch}.{suffix}");
            match gguf.metadata.get(&key) {
                None => Ok(None),
                Some(Value::Integer(v)) => {
                    usize::try_from(*v).map(Some).map_err(|_| invalid(format!("{key} overflow")))
                }
                _ => Err(invalid(format!("invalid {key}"))),
            }
        };
        let opt_nonneg_float = |suffix: &str| -> Result<Option<f32>> {
            let key = format!("{arch}.{suffix}");
            match gguf.metadata.get(&key) {
                None => Ok(None),
                Some(Value::Float(v)) if v.is_finite() && *v >= 0.0 => Ok(Some(*v)),
                _ => Err(invalid(format!("invalid {key}"))),
            }
        };

        let causal = match gguf.metadata.get(&format!("{arch}.attention.causal")) {
            None => !is_embedding,
            Some(Value::Bool(v)) => *v,
            _ => return Err(invalid(format!("invalid {arch}.attention.causal"))),
        };
        if is_embedding && causal {
            return Err(invalid("gemma-embedding2 requires non-causal bidirectional attention"));
        }
        if !is_embedding && !causal {
            return Err(invalid("non-causal gemma4 is not supported"));
        }
        if is_embedding {
            if let Some(pool) = opt_integer("pooling_type")?
                && pool != 1
            {
                return Err(invalid(format!(
                    "unsupported gemma-embedding2.pooling_type {pool} (expected 1 = MEAN)"
                )));
            }
        }

        let total_blocks = integer("block_count")?;
        let nextn = opt_integer("nextn_predict_layers")?.unwrap_or(0);
        if total_blocks == 0 || nextn >= total_blocks {
            return Err(invalid(format!("invalid {arch} block_count")));
        }
        let layers = total_blocks;
        let width = integer("embedding_length")?;
        let out_dim = if is_embedding {
            opt_integer("embedding_length_out")?.unwrap_or(width)
        } else {
            width
        };
        let d_ple = opt_integer("embedding_length_per_layer_input")?.unwrap_or(0);
        let context = integer("context_length")?;
        if config.context_tokens as usize > context {
            return Err(invalid(format!("{arch} context exceeds model context_length")));
        }

        let heads = read_usize_or_vec(&gguf, &format!("{arch}.attention.head_count"), layers, None)?;
        let kv_heads = read_usize_or_vec(
            &gguf,
            &format!("{arch}.attention.head_count_kv"),
            layers,
            None,
        )?;
        let ffn_hidden = read_usize_or_vec(
            &gguf,
            &format!("{arch}.feed_forward_length"),
            layers,
            None,
        )?;

        let key_length = integer("attention.key_length")?;
        let value_length = integer("attention.value_length")?;
        let key_length_swa = opt_integer("attention.key_length_swa")?.unwrap_or(key_length);
        let value_length_swa = opt_integer("attention.value_length_swa")?.unwrap_or(value_length);
        if key_length == 0
            || key_length != value_length
            || key_length % 2 != 0
            || key_length_swa == 0
            || key_length_swa != value_length_swa
            || key_length_swa % 2 != 0
        {
            return Err(invalid(format!("invalid {arch} key/value head lengths")));
        }
        if let Some(rot) = opt_integer("rope.dimension_count")?
            && rot != key_length
        {
            return Err(invalid(format!("unsupported {arch}.rope.dimension_count")));
        }
        if let Some(rot_swa) = opt_integer("rope.dimension_count_swa")?
            && rot_swa != key_length_swa
        {
            return Err(invalid(format!("unsupported {arch}.rope.dimension_count_swa")));
        }

        let sliding_window = integer("attention.sliding_window")?;
        if sliding_window == 0 || sliding_window > i32::MAX as usize {
            return Err(invalid(format!("invalid {arch}.attention.sliding_window")));
        }
        let is_swa = match gguf
            .metadata
            .get(&format!("{arch}.attention.sliding_window_pattern"))
        {
            Some(Value::Bools(p)) if p.len() >= layers => p[..layers].to_vec(),
            Some(Value::Integer(period)) => {
                let p = *period as usize;
                (0..layers).map(|l| p == 0 || l % p < p - 1).collect()
            }
            None if is_embedding => (0..layers).map(|l| l % 6 < 5).collect(),
            _ => return Err(invalid(format!("invalid {arch}.attention.sliding_window_pattern"))),
        };

        let shared_kv_layers = opt_integer("attention.shared_kv_layers")?.unwrap_or(0);
        if shared_kv_layers >= layers || (shared_kv_layers > 0 && layers - shared_kv_layers < 2) {
            return Err(invalid(format!("invalid {arch}.attention.shared_kv_layers")));
        }
        let first_shared_kv_layer = layers - shared_kv_layers;
        let mut kv_source = Vec::with_capacity(layers);
        for il in 0..layers {
            if il < first_shared_kv_layer {
                kv_source.push(il);
            } else {
                let donor = (0..first_shared_kv_layer)
                    .rev()
                    .find(|&j| is_swa[j] == is_swa[il])
                    .ok_or_else(|| {
                        invalid(format!(
                            "{arch} shared KV layer {il} has no earlier donor of matching SWA type"
                        ))
                    })?;
                kv_source.push(donor);
            }
        }

        for il in 0..layers {
            let h = heads[il];
            let kvh = kv_heads[il];
            let ffn = ffn_hidden[il];
            let donor = kv_source[il];
            if h == 0
                || kvh == 0
                || h % kvh != 0
                || ffn == 0
                || kv_heads[donor] != kvh
            {
                return Err(invalid(format!("invalid {arch} per-layer head/FFN geometry at layer {il}")));
            }
        }

        let n_expert = opt_integer("expert_count")?.unwrap_or(0);
        let n_expert_used = opt_integer("expert_used_count")?.unwrap_or(0);
        let ffn_exp_hidden = if n_expert > 0 {
            if n_expert_used == 0 || n_expert_used > n_expert {
                return Err(invalid(format!("invalid {arch} expert_used_count")));
            }
            read_usize_or_vec(
                &gguf,
                &format!("{arch}.expert_feed_forward_length"),
                layers,
                None,
            )?
        } else {
            vec![0; layers]
        };

        let epsilon = gguf.float(&format!("{arch}.attention.layer_norm_rms_epsilon"))?;
        let rope_base = gguf.float(&format!("{arch}.rope.freq_base"))?;
        let rope_base_swa = opt_nonneg_float("rope.freq_base_swa")?
            .filter(|&v| v > 0.0)
            .unwrap_or(10_000.0);
        let final_softcap = opt_nonneg_float("final_logit_softcapping")?.unwrap_or(0.0);

        let vocab = gguf
            .tensors
            .get("token_embd.weight")
            .filter(|t| t.dims.len() == 2)
            .map(|t| t.dims[1])
            .ok_or_else(|| invalid("missing token_embd.weight"))?;
        if vocab == 0 || vocab > i32::MAX as usize || width == 0 || out_dim == 0 {
            return Err(invalid(format!("invalid {arch} vocabulary or dimensions")));
        }

        let eos = i32::try_from(gguf.integer("tokenizer.ggml.eos_token_id")?)
            .map_err(|_| invalid("invalid eos_token_id"))?;
        if eos < 0 || eos as usize >= vocab {
            return Err(invalid("eos_token_id exceeds vocabulary"));
        }
        let mut eog = vec![eos];
        if let Some(Value::Strings(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens") {
            for (id, text) in tokens.iter().take(vocab).enumerate() {
                if matches!(
                    text.as_str(),
                    "<eos>" | "<turn|>" | "<end_of_turn>" | "<|tool_response>"
                ) && !eog.contains(&(id as i32))
                {
                    eog.push(id as i32);
                }
            }
        }

        let tokenizer = Tokenizer::from_metadata(&gguf.metadata).and_then(|tok| {
            if tok.vocab_tokens() != vocab {
                return Err(invalid("tokenizer vocabulary mismatch"));
            }
            Ok(tok)
        });

        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let output_norm = gguf.tensor("output_norm.weight", &[width])?;
        let output = if is_embedding {
            Some(gguf.tensor("output.weight", &[width, out_dim])?)
        } else if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };

        let rope_freqs = if gguf.tensors.contains_key("rope_freqs.weight") {
            let t = gguf.tensor("rope_freqs.weight", &[key_length / 2])?;
            let Storage::F32(vals) = t.storage else {
                return Err(invalid("rope_freqs.weight must be F32"));
            };
            if vals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
                return Err(invalid("invalid rope_freqs.weight values"));
            }
            Some(vals)
        } else {
            None
        };

        let ple = if d_ple > 0 {
            let ple_total = d_ple
                .checked_mul(layers)
                .ok_or_else(|| invalid("PLE dimension overflow"))?;
            let tok_embd = if is_embedding {
                if gguf.tensors.contains_key("per_layer_token_embd.weight") {
                    return Err(invalid(
                        "gemma-embedding2 uses projection-only PLE (unexpected per_layer_token_embd.weight)",
                    ));
                }
                None
            } else {
                Some(gguf.tensor("per_layer_token_embd.weight", &[ple_total, vocab])?)
            };
            let model_proj = gguf.tensor("per_layer_model_proj.weight", &[width, ple_total])?;
            let proj_norm = gguf.tensor("per_layer_proj_norm.weight", &[d_ple])?;
            Some(Gemma4ModelPle {
                tok_embd,
                model_proj,
                proj_norm,
            })
        } else {
            None
        };

        let params = Gemma4Params {
            is_embedding,
            causal,
            width,
            out_dim,
            layers,
            first_shared_kv_layer,
            d_ple,
            key_length,
            key_length_swa,
            sliding_window,
            is_swa,
            kv_source,
            heads,
            kv_heads,
            ffn_hidden,
            n_expert,
            n_expert_used,
            ffn_exp_hidden,
            epsilon,
            rope_base,
            rope_base_swa,
            final_softcap,
            vocab,
        };

        let ctx_cap = if alloc_host_kv && !is_embedding {
            config.context_tokens as usize
        } else {
            0
        };
        let mut model_layers = Vec::with_capacity(layers);
        for il in 0..layers {
            let head_dim = params.head_dim(il);
            let qw = params.q_width(il);
            let kvw = params.kv_width(il);
            let n_ff = params.ffn_hidden[il];
            let attn_norm = gguf.tensor(&format!("blk.{il}.attn_norm.weight"), &[width])?;

            let qkv_name = format!("blk.{il}.attn_qkv.weight");
            let (wq, kv) = if gguf.tensors.contains_key(&qkv_name) {
                if !params.has_kv(il) {
                    let qkv = gguf.tensors.remove(&qkv_name).unwrap();
                    let (wq, _) = qkv.split_rows(qw)?;
                    (wq, None)
                } else {
                    let qkv = gguf.tensor(&qkv_name, &[width, qw + 2 * kvw])?;
                    let (wq, kv_rest) = qkv.split_rows(qw)?;
                    let (wk, wv) = kv_rest.split_rows(kvw)?;
                    let k_norm =
                        gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?;
                    (
                        wq,
                        Some(Gemma4KvWeights {
                            wk,
                            wv: Some(wv),
                            k_norm,
                        }),
                    )
                }
            } else {
                let wq = gguf.tensor(&format!("blk.{il}.attn_q.weight"), &[width, qw])?;
                let kv = if params.has_kv(il) {
                    let wk = gguf.tensor(&format!("blk.{il}.attn_k.weight"), &[width, kvw])?;
                    let v_name = format!("blk.{il}.attn_v.weight");
                    let wv = if gguf.tensors.contains_key(&v_name) {
                        Some(gguf.tensor(&v_name, &[width, kvw])?)
                    } else {
                        None
                    };
                    let k_norm =
                        gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?;
                    Some(Gemma4KvWeights { wk, wv, k_norm })
                } else {
                    // Drop unused K/V weights if a converter emitted them on shared-KV layers.
                    gguf.tensors.remove(&format!("blk.{il}.attn_k.weight"));
                    gguf.tensors.remove(&format!("blk.{il}.attn_v.weight"));
                    gguf.tensors.remove(&format!("blk.{il}.attn_k_norm.weight"));
                    None
                };
                (wq, kv)
            };

            let q_norm = gguf.tensor(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim])?;
            let wo = gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[qw, width])?;
            let post_attn_norm =
                gguf.tensor(&format!("blk.{il}.post_attention_norm.weight"), &[width])?;

            let ffn_norm = gguf.tensor(&format!("blk.{il}.ffn_norm.weight"), &[width])?;
            let ffn_gate = gguf.tensor(&format!("blk.{il}.ffn_gate.weight"), &[width, n_ff])?;
            let ffn_up = gguf.tensor(&format!("blk.{il}.ffn_up.weight"), &[width, n_ff])?;
            let ffn_down = gguf.tensor(&format!("blk.{il}.ffn_down.weight"), &[n_ff, width])?;
            let post_ffw_norm =
                gguf.tensor(&format!("blk.{il}.post_ffw_norm.weight"), &[width])?;

            let gate_inp_name = format!("blk.{il}.ffn_gate_inp.weight");
            let moe = if gguf.tensors.contains_key(&gate_inp_name) {
                if n_expert == 0 {
                    return Err(invalid("MoE router tensor present without expert_count"));
                }
                let n_ff_exp = params.ffn_exp_hidden[il];
                if n_ff_exp == 0 {
                    return Err(invalid("MoE layer has zero expert_feed_forward_length"));
                }
                let router_proj = gguf.tensor(&gate_inp_name, &[width, n_expert])?;
                let router_scale =
                    gguf.tensor(&format!("blk.{il}.ffn_gate_inp.scale"), &[width])?;
                let pre_ffw_norm_2 =
                    gguf.tensor(&format!("blk.{il}.pre_ffw_norm_2.weight"), &[width])?;
                let post_ffw_norm_1 =
                    gguf.tensor(&format!("blk.{il}.post_ffw_norm_1.weight"), &[width])?;
                let post_ffw_norm_2 =
                    gguf.tensor(&format!("blk.{il}.post_ffw_norm_2.weight"), &[width])?;

                let fused_name = format!("blk.{il}.ffn_gate_up_exps.weight");
                let experts = if gguf.tensors.contains_key(&fused_name) {
                    Gemma4MoeExperts::FusedGateUp(gguf.tensor(
                        &fused_name,
                        &[width, 2 * n_ff_exp, n_expert],
                    )?)
                } else {
                    Gemma4MoeExperts::Split {
                        gate: gguf.tensor(
                            &format!("blk.{il}.ffn_gate_exps.weight"),
                            &[width, n_ff_exp, n_expert],
                        )?,
                        up: gguf.tensor(
                            &format!("blk.{il}.ffn_up_exps.weight"),
                            &[width, n_ff_exp, n_expert],
                        )?,
                    }
                };
                let down_exps = gguf.tensor(
                    &format!("blk.{il}.ffn_down_exps.weight"),
                    &[n_ff_exp, width, n_expert],
                )?;
                let down_scale_name = format!("blk.{il}.ffn_down_exps.scale");
                let down_exps_scale = if gguf.tensors.contains_key(&down_scale_name) {
                    let s = gguf.tensor(&down_scale_name, &[n_expert])?;
                    let Storage::F32(vals) = s.storage else {
                        return Err(invalid("ffn_down_exps.scale must be F32"));
                    };
                    Some(vals)
                } else {
                    None
                };
                Some(Gemma4Moe {
                    router_proj,
                    router_scale,
                    pre_ffw_norm_2,
                    post_ffw_norm_1,
                    post_ffw_norm_2,
                    experts,
                    down_exps,
                    down_exps_scale,
                })
            } else {
                None
            };

            let layer_ple = if d_ple > 0 {
                Some(Gemma4LayerPle {
                    inp_gate: gguf.tensor(&format!("blk.{il}.inp_gate.weight"), &[width, d_ple])?,
                    proj: gguf.tensor(&format!("blk.{il}.proj.weight"), &[d_ple, width])?,
                    post_norm: gguf.tensor(&format!("blk.{il}.post_norm.weight"), &[width])?,
                })
            } else {
                None
            };

            let scale_name = format!("blk.{il}.layer_output_scale.weight");
            let layer_output_scale = if gguf.tensors.contains_key(&scale_name) {
                let s = gguf.tensor(&scale_name, &[1])?;
                Some(s.floats()[0])
            } else {
                None
            };

            let kv_elems = if params.has_kv(il) {
                ctx_cap
                    .checked_mul(kvw)
                    .ok_or_else(|| invalid("Gemma 4 KV cache overflow"))?
            } else {
                0
            };
            model_layers.push(Gemma4Layer {
                attn_norm,
                wq,
                kv,
                q_norm,
                wo,
                post_attn_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm,
                moe,
                ple: layer_ple,
                layer_output_scale,
                keys: vec![0.0; kv_elems],
                values: vec![0.0; kv_elems],
            });
        }

        // Strip optional MTP / multimodal tower tensors if bundled in the GGUF.
        gguf.tensors
            .retain(|name, _| !is_multimodal_tower_tensor(name) && !name.contains(".nextn."));
        if !gguf.tensors.is_empty() {
            let mut leftover: Vec<_> = gguf.tensors.keys().cloned().collect();
            leftover.sort();
            return Err(invalid(format!(
                "unsupported tensors remain in {arch} model: {}",
                leftover.join(", ")
            )));
        }

        let info = ModelInfo {
            backend: "rust-cpu-transformer-reference".into(),
            revision: env!("CARGO_PKG_VERSION").into(),
            architecture: arch,
            tensor_types: gguf.tensor_types,
            weight_bytes: gguf.file_bytes,
            parameters: gguf.parameters,
            context_tokens: config.context_tokens,
            batch_tokens: config.batch_tokens,
            vocab_tokens: vocab as u32,
            capabilities: Capabilities {
                token_step: true,
                chunked_prefill: true,
            },
        };

        Ok(Self {
            info,
            tokenizer,
            eog,
            params,
            embedding,
            output_norm,
            output,
            rope_freqs,
            ple,
            layers: model_layers,
        })
    }

    pub(crate) fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.keys.fill(0.0);
            layer.values.fill(0.0);
        }
    }

    fn compute_ple_inputs(&self, tokens: Option<&[i32]>, count: usize, x: &[f32]) -> Option<Vec<f32>> {
        let ple = self.ple.as_ref()?;
        let p = &self.params;
        let ple_row = p.layers * p.d_ple;
        let mut proj = vec![0.0f32; count * ple_row];
        ple.model_proj.multiply_direct(x, count, &mut proj);

        let inv_sqrt_w = (p.width as f32).sqrt().recip();
        for v in &mut proj {
            *v *= inv_sqrt_w;
        }
        let mut normed = vec![0.0f32; count * ple_row];
        normed
            .par_chunks_exact_mut(p.d_ple)
            .zip(proj.par_chunks_exact(p.d_ple))
            .for_each(|(dst, src)| {
                norm(src, &ple.proj_norm, p.epsilon, dst);
            });

        if let (Some(tok_embd), Some(tokens)) = (&ple.tok_embd, tokens) {
            let emb_scale = (p.d_ple as f32).sqrt();
            let combine_scale = std::f32::consts::FRAC_1_SQRT_2;
            let mut row_buf = vec![0.0f32; ple_row];
            for (t, &tok) in tokens.iter().enumerate() {
                tok_embd.row(tok as usize, &mut row_buf);
                let dst = &mut normed[t * ple_row..(t + 1) * ple_row];
                for (d, &e) in dst.iter_mut().zip(&row_buf) {
                    *d = (*d + e * emb_scale) * combine_scale;
                }
            }
        }
        Some(normed)
    }

    /// Evaluates causal `tokens` starting at `start_pos` and writes final-token `logits`.
    pub(crate) fn evaluate_batch(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        if self.params.is_embedding {
            return Err(Error::Invalid(
                "gemma-embedding2 is an embedding model; use embed() or POST /v1/embeddings".into(),
            ));
        }
        let mut last_hidden = vec![0.0f32; self.params.width];
        self.forward_causal_hidden(tokens, start_pos, &mut last_hidden)?;
        self.project_logits(&last_hidden, logits);
        Ok(())
    }

    /// Evaluates pre-computed embeddings (`embeddings.len() == count * width`) starting at `start_pos`.
    pub(crate) fn evaluate_embeddings(
        &mut self,
        embeddings: &[f32],
        start_pos: usize,
        logits: &mut [f32],
    ) -> Result<()> {
        if self.params.is_embedding {
            return Err(Error::Invalid(
                "gemma-embedding2 is an embedding model; use embed() or POST /v1/embeddings".into(),
            ));
        }
        let w = self.params.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(w) {
            return Err(Error::Invalid(
                "gemma4 embedding input length must be a positive multiple of hidden width".into(),
            ));
        }
        let count = embeddings.len() / w;
        let mut last_hidden = vec![0.0f32; w];
        self.forward_causal_from_x(embeddings.to_vec(), None, count, start_pos, &mut last_hidden)?;
        self.project_logits(&last_hidden, logits);
        Ok(())
    }

    fn project_logits(&self, last_hidden: &[f32], logits: &mut [f32]) {
        let out_proj = self.output.as_ref().unwrap_or(&self.embedding);
        out_proj.multiply_direct(last_hidden, 1, logits);
        if self.params.final_softcap > 0.0 {
            let cap = self.params.final_softcap;
            for l in logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
    }

    pub(crate) fn evaluate_hidden_last(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        out_hidden: &mut [f32],
    ) -> Result<()> {
        self.forward_causal_hidden(tokens, start_pos, out_hidden)
    }

    fn forward_causal_hidden(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        last_hidden: &mut [f32],
    ) -> Result<()> {
        let count = tokens.len();
        let w = self.params.width;
        let embed_scale = (w as f32).sqrt();
        let mut x = vec![0.0f32; count * w];
        for (t, &tok) in tokens.iter().enumerate() {
            let dst = &mut x[t * w..(t + 1) * w];
            self.embedding.row(tok as usize, dst);
            for v in dst {
                *v *= embed_scale;
            }
        }
        self.forward_causal_from_x(x, Some(tokens), count, start_pos, last_hidden)
    }

    fn forward_causal_from_x(
        &mut self,
        mut x: Vec<f32>,
        tokens: Option<&[i32]>,
        count: usize,
        start_pos: usize,
        last_hidden: &mut [f32],
    ) -> Result<()> {
        let w = self.params.width;
        let ple_inputs = self.compute_ple_inputs(tokens, count, &x);
        let mut normed = vec![0.0f32; count * w];
        let mut attn_proj = vec![0.0f32; count * w];
        let mut attn_post = vec![0.0f32; count * w];

        for il in 0..self.params.layers {
            let is_swa = self.params.is_swa[il];
            let head_dim = self.params.head_dim(il);
            let heads = self.params.heads[il];
            let kv_heads = self.params.kv_heads[il];
            let qw = heads * head_dim;
            let kvw = kv_heads * head_dim;
            let eps = self.params.epsilon;
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let factors = if is_swa {
                None
            } else {
                self.rope_freqs.as_deref()
            };

            {
                let attn_norm_w = &self.layers[il].attn_norm;
                normed
                    .par_chunks_exact_mut(w)
                    .zip(x.par_chunks_exact(w))
                    .for_each(|(dst, src)| norm(src, attn_norm_w, eps, dst));
            }

            let mut q = vec![0.0f32; count * qw];
            self.layers[il].wq.multiply_direct(&normed, count, &mut q);
            {
                let q_norm_w = &self.layers[il].q_norm;
                q.par_chunks_exact_mut(qw).enumerate().for_each(|(t, qt)| {
                    let pos = start_pos + t;
                    let mut scratch = vec![0.0f32; head_dim];
                    for h in qt.chunks_exact_mut(head_dim) {
                        norm(h, q_norm_w, eps, &mut scratch);
                        h.copy_from_slice(&scratch);
                        rotary_with_factors(h, head_dim, pos, rope_base, true, factors, 1.0);
                    }
                });
            }

            if self.params.has_kv(il) {
                let mut k = vec![0.0f32; count * kvw];
                let mut v = vec![0.0f32; count * kvw];
                let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                kv_w.wk.multiply_direct(&normed, count, &mut k);
                if let Some(wv) = &kv_w.wv {
                    wv.multiply_direct(&normed, count, &mut v);
                } else {
                    v.copy_from_slice(&k);
                }
                let k_norm_w = &kv_w.k_norm;
                k.par_chunks_exact_mut(kvw)
                    .zip(v.par_chunks_exact_mut(kvw))
                    .enumerate()
                    .for_each(|(t, (kt, vt))| {
                        let pos = start_pos + t;
                        let mut scratch = vec![0.0f32; head_dim];
                        for kh in kt.chunks_exact_mut(head_dim) {
                            norm(kh, k_norm_w, eps, &mut scratch);
                            kh.copy_from_slice(&scratch);
                            rotary_with_factors(kh, head_dim, pos, rope_base, true, factors, 1.0);
                        }
                        for vh in vt.chunks_exact_mut(head_dim) {
                            rms_norm_unit(vh, eps, &mut scratch);
                            vh.copy_from_slice(&scratch);
                        }
                    });
                let cache_start = start_pos * kvw;
                let cache_end = (start_pos + count) * kvw;
                self.layers[il].keys[cache_start..cache_end].copy_from_slice(&k);
                self.layers[il].values[cache_start..cache_end].copy_from_slice(&v);
            }

            let donor = self.params.kv_source[il];
            let swa_win = self.params.sliding_window;
            let mut attended = vec![0.0f32; count * qw];
            {
                let donor_keys = &self.layers[donor].keys;
                let donor_values = &self.layers[donor].values;
                attended
                    .par_chunks_exact_mut(qw)
                    .zip(q.par_chunks_exact(qw))
                    .enumerate()
                    .for_each(|(t, (out_t, q_t))| {
                        let pos = start_pos + t;
                        let start = if is_swa {
                            (pos + 1).saturating_sub(swa_win)
                        } else {
                            0
                        };
                        let span = pos + 1 - start;
                        let mut scores = vec![0.0f32; span];
                        attend_with_divisor(
                            q_t,
                            &donor_keys[start * kvw..(pos + 1) * kvw],
                            &donor_values[start * kvw..(pos + 1) * kvw],
                            heads,
                            kv_heads,
                            head_dim,
                            span,
                            1.0,
                            0.0,
                            0.0,
                            out_t,
                            &mut scores,
                        );
                    });
            }

            let layer = &self.layers[il];
            layer.wo.multiply_direct(&attended, count, &mut attn_proj);
            attn_post
                .par_chunks_exact_mut(w)
                .zip(attn_proj.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &layer.post_attn_norm, eps, dst));
            for (xi, &ai) in x.iter_mut().zip(&attn_post) {
                *xi += ai;
            }

            self.apply_ffn_ple_and_scale(il, count, ple_inputs.as_deref(), &mut x, &mut normed)?;
        }

        norm(
            &x[(count - 1) * w..count * w],
            &self.output_norm,
            self.params.epsilon,
            last_hidden,
        );
        Ok(())
    }

    /// Evaluates bidirectional `gemma-embedding2` (or causal `gemma4` fallback) and returns
    /// the L2-normalized sequence embedding.
    pub(crate) fn embed_sequence(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if !self.params.is_embedding {
            self.reset();
            let mut hidden = vec![0.0f32; self.params.width];
            self.evaluate_hidden_last(tokens, 0, &mut hidden)?;
            l2_normalize(&mut hidden);
            self.reset();
            return Ok(hidden);
        }

        let count = tokens.len();
        let w = self.params.width;
        let out_dim = self.params.out_dim;
        let eps = self.params.epsilon;
        let embed_scale = (w as f32).sqrt();

        let mut x = vec![0.0f32; count * w];
        for (t, &tok) in tokens.iter().enumerate() {
            let dst = &mut x[t * w..(t + 1) * w];
            self.embedding.row(tok as usize, dst);
            for v in dst {
                *v *= embed_scale;
            }
        }

        let ple_inputs = self.compute_ple_inputs(Some(tokens), count, &x);
        let mut normed = vec![0.0f32; count * w];
        let mut attn_proj = vec![0.0f32; count * w];
        let mut attn_post = vec![0.0f32; count * w];
        let half_swa = (self.params.sliding_window / 2) as isize;

        for il in 0..self.params.layers {
            let is_swa = self.params.is_swa[il];
            let head_dim = self.params.head_dim(il);
            let heads = self.params.heads[il];
            let kv_heads = self.params.kv_heads[il];
            let qw = heads * head_dim;
            let kvw = kv_heads * head_dim;
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let factors = if is_swa {
                None
            } else {
                self.rope_freqs.as_deref()
            };

            {
                let attn_norm_w = &self.layers[il].attn_norm;
                normed
                    .par_chunks_exact_mut(w)
                    .zip(x.par_chunks_exact(w))
                    .for_each(|(dst, src)| norm(src, attn_norm_w, eps, dst));
            }

            let mut q = vec![0.0f32; count * qw];
            let mut k = vec![0.0f32; count * kvw];
            let mut v = vec![0.0f32; count * kvw];
            let layer = &self.layers[il];
            layer.wq.multiply_direct(&normed, count, &mut q);
            let kv_w = layer.kv.as_ref().expect("gemma-embedding2 KV weights");
            kv_w.wk.multiply_direct(&normed, count, &mut k);
            if let Some(wv) = &kv_w.wv {
                wv.multiply_direct(&normed, count, &mut v);
            } else {
                v.copy_from_slice(&k);
            }

            q.par_chunks_exact_mut(qw)
                .zip(k.par_chunks_exact_mut(kvw))
                .zip(v.par_chunks_exact_mut(kvw))
                .enumerate()
                .for_each(|(pos, ((qt, kt), vt))| {
                    let mut scratch = vec![0.0f32; head_dim];
                    for h in qt.chunks_exact_mut(head_dim) {
                        norm(h, &layer.q_norm, eps, &mut scratch);
                        h.copy_from_slice(&scratch);
                        rotary_with_factors(h, head_dim, pos, rope_base, true, factors, 1.0);
                    }
                    for kh in kt.chunks_exact_mut(head_dim) {
                        norm(kh, &kv_w.k_norm, eps, &mut scratch);
                        kh.copy_from_slice(&scratch);
                        rotary_with_factors(kh, head_dim, pos, rope_base, true, factors, 1.0);
                    }
                    for vh in vt.chunks_exact_mut(head_dim) {
                        rms_norm_unit(vh, eps, &mut scratch);
                        vh.copy_from_slice(&scratch);
                    }
                });

            let mut attended = vec![0.0f32; count * qw];
            attended
                .par_chunks_exact_mut(qw)
                .zip(q.par_chunks_exact(qw))
                .enumerate()
                .for_each(|(q_pos, (out_t, q_t))| {
                    let (start, end) = if is_swa {
                        let s = (q_pos as isize - half_swa).max(0) as usize;
                        let e = ((q_pos as isize + half_swa + 1) as usize).min(count);
                        (s, e)
                    } else {
                        (0, count)
                    };
                    let span = end - start;
                    let mut scores = vec![0.0f32; span];
                    attend_with_divisor(
                        q_t,
                        &k[start * kvw..end * kvw],
                        &v[start * kvw..end * kvw],
                        heads,
                        kv_heads,
                        head_dim,
                        span,
                        1.0,
                        0.0,
                        0.0,
                        out_t,
                        &mut scores,
                    );
                });

            layer.wo.multiply_direct(&attended, count, &mut attn_proj);
            attn_post
                .par_chunks_exact_mut(w)
                .zip(attn_proj.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &layer.post_attn_norm, eps, dst));
            for (xi, &ai) in x.iter_mut().zip(&attn_post) {
                *xi += ai;
            }

            self.apply_ffn_ple_and_scale(il, count, ple_inputs.as_deref(), &mut x, &mut normed)?;
        }

        normed
            .par_chunks_exact_mut(w)
            .zip(x.par_chunks_exact(w))
            .for_each(|(dst, src)| norm(src, &self.output_norm, eps, dst));

        let out_w = self.output.as_ref().expect("gemma-embedding2 output.weight");
        let mut projected = vec![0.0f32; count * out_dim];
        out_w.multiply_direct(&normed, count, &mut projected);

        let inv_count = 1.0 / (count as f64);
        let mut acc = vec![0.0f64; out_dim];
        for t in 0..count {
            let row = &projected[t * out_dim..(t + 1) * out_dim];
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += f64::from(v);
            }
        }
        let mut pooled: Vec<f32> = acc.into_iter().map(|a| (a * inv_count) as f32).collect();
        l2_normalize(&mut pooled);
        Ok(pooled)
    }

    fn apply_ffn_ple_and_scale(
        &self,
        il: usize,
        count: usize,
        ple_inputs: Option<&[f32]>,
        x: &mut [f32],
        normed: &mut [f32],
    ) -> Result<()> {
        let w = self.params.width;
        let eps = self.params.epsilon;
        let n_ff = self.params.ffn_hidden[il];
        let layer = &self.layers[il];

        normed
            .par_chunks_exact_mut(w)
            .zip(x.par_chunks_exact(w))
            .for_each(|(dst, src)| norm(src, &layer.ffn_norm, eps, dst));

        let mut gate = vec![0.0f32; count * n_ff];
        let mut up = vec![0.0f32; count * n_ff];
        Tensor::multiply_pair(&layer.ffn_gate, &layer.ffn_up, normed, count, &mut gate, &mut up);
        gate.par_iter_mut()
            .zip(up.par_iter())
            .for_each(|(g, &u)| *g = gelu_tanh(*g) * u);
        let mut mlp_out = vec![0.0f32; count * w];
        layer.ffn_down.multiply_direct(&gate, count, &mut mlp_out);

        if let Some(moe) = &layer.moe {
            let mut mlp_normed = vec![0.0f32; count * w];
            mlp_normed
                .par_chunks_exact_mut(w)
                .zip(mlp_out.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &moe.post_ffw_norm_1, eps, dst));

            let mut moe_in = vec![0.0f32; count * w];
            moe_in
                .par_chunks_exact_mut(w)
                .zip(x.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &moe.pre_ffw_norm_2, eps, dst));

            let inv_sqrt_w = (w as f32).sqrt().recip();
            let r_scale = moe.router_scale.floats();
            let mut r_in = vec![0.0f32; count * w];
            r_in.par_chunks_exact_mut(w)
                .zip(x.par_chunks_exact(w))
                .for_each(|(dst, src)| {
                    rms_norm_unit(src, eps, dst);
                    for (d, &s) in dst.iter_mut().zip(r_scale) {
                        *d *= inv_sqrt_w * s;
                    }
                });
            let n_exp = self.params.n_expert;
            let k_used = self.params.n_expert_used;
            let n_ff_exp = self.params.ffn_exp_hidden[il];
            let mut router_logits = vec![0.0f32; count * n_exp];
            moe.router_proj
                .multiply_direct(&r_in, count, &mut router_logits);

            let mut moe_out = vec![0.0f32; count * w];
            for t in 0..count {
                let selected = route(&router_logits[t * n_exp..(t + 1) * n_exp], k_used)?;
                let tok_in = &moe_in[t * w..(t + 1) * w];
                let mut acts = vec![0.0f32; k_used * n_ff_exp];
                match &moe.experts {
                    Gemma4MoeExperts::FusedGateUp(gu) => {
                        let mut gu_buf = vec![0.0f32; 2 * n_ff_exp];
                        for (slot, &(exp_id, _)) in selected.iter().enumerate() {
                            gu.multiply_expert(exp_id, tok_in, &mut gu_buf);
                            let (g_part, u_part) = gu_buf.split_at(n_ff_exp);
                            let act_dst = &mut acts[slot * n_ff_exp..(slot + 1) * n_ff_exp];
                            for ((a, &g), &u) in act_dst.iter_mut().zip(g_part).zip(u_part) {
                                *a = gelu_tanh(g) * u;
                            }
                        }
                    }
                    Gemma4MoeExperts::Split { gate: ge, up: ue } => {
                        let mut ups = vec![0.0f32; k_used * n_ff_exp];
                        Tensor::multiply_experts_gate_up(
                            ge,
                            ue,
                            &selected,
                            tok_in,
                            &mut acts,
                            &mut ups,
                        );
                        for (g, &u) in acts.iter_mut().zip(&ups) {
                            *g = gelu_tanh(*g) * u;
                        }
                    }
                }
                let mut downs = vec![0.0f32; k_used * w];
                Tensor::multiply_experts_down(&moe.down_exps, &selected, &acts, &mut downs);
                let dst = &mut moe_out[t * w..(t + 1) * w];
                for (slot, &(exp_id, prob)) in selected.iter().enumerate() {
                    let exp_scale = moe
                        .down_exps_scale
                        .as_ref()
                        .map_or(1.0, |s| s[exp_id]);
                    let weight = prob * exp_scale;
                    for (acc, &dv) in dst.iter_mut().zip(&downs[slot * w..(slot + 1) * w]) {
                        *acc += weight * dv;
                    }
                }
            }

            let mut moe_normed = vec![0.0f32; count * w];
            moe_normed
                .par_chunks_exact_mut(w)
                .zip(moe_out.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &moe.post_ffw_norm_2, eps, dst));

            for (m, &e) in mlp_normed.iter_mut().zip(&moe_normed) {
                *m += e;
            }
            normed
                .par_chunks_exact_mut(w)
                .zip(mlp_normed.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &layer.post_ffw_norm, eps, dst));
        } else {
            normed
                .par_chunks_exact_mut(w)
                .zip(mlp_out.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &layer.post_ffw_norm, eps, dst));
        }

        for (xi, &fi) in x.iter_mut().zip(&*normed) {
            *xi += fi;
        }

        if let (Some(ple_l), Some(ple_all)) = (&layer.ple, ple_inputs) {
            let d_ple = self.params.d_ple;
            let ple_stride = self.params.layers * d_ple;
            let mut gated = vec![0.0f32; count * d_ple];
            ple_l.inp_gate.multiply_direct(x, count, &mut gated);
            for t in 0..count {
                let g_row = &mut gated[t * d_ple..(t + 1) * d_ple];
                let p_row = &ple_all[t * ple_stride + il * d_ple..t * ple_stride + (il + 1) * d_ple];
                for (g, &p) in g_row.iter_mut().zip(p_row) {
                    *g = gelu_tanh(*g) * p;
                }
            }
            let mut ple_proj = vec![0.0f32; count * w];
            ple_l.proj.multiply_direct(&gated, count, &mut ple_proj);
            normed
                .par_chunks_exact_mut(w)
                .zip(ple_proj.par_chunks_exact(w))
                .for_each(|(dst, src)| norm(src, &ple_l.post_norm, eps, dst));
            for (xi, &pi) in x.iter_mut().zip(&*normed) {
                *xi += pi;
            }
        }

        if let Some(scale) = layer.layer_output_scale {
            for xi in x.iter_mut() {
                *xi *= scale;
            }
        }
        Ok(())
    }
}
