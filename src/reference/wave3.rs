//! Native CPU reference execution for Cycle 18 Wave-3 architectures:
//! - `general.architecture = "muse-glimmer"` (`muse-glimmer:30b`)
//! - `general.architecture = "ricursive"` (`ripple-preview:65b`)
//! - `general.architecture = "flint"` (`flint-1.1`)
//!
//! Every equation is verified 1:1 against upstream `llama.cpp`
//! (`src/models/muse-glimmer.cpp`, `src/models/ricursive.cpp`, `src/models/flint.cpp`).

use crate::{
    Config, Result,
    backend::{Capabilities, ModelInfo},
    cpu::{norm, rotary},
    gguf::{Gguf, Storage, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub(crate) struct Wave3Params {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub arch: String,
    pub layers: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub vocab: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub neox_rope: bool,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub swa_window: usize,
    pub is_swa: Vec<bool>,
    pub has_rope: Vec<bool>,
    pub epsilon: f32,
    pub post_norm_epsilon: f32,
    pub embd_norm_unit: bool,
    pub embedding_scale: f32,
    pub save_x0_vres: bool,
    pub swiglu_clamp: Vec<f32>,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub ffn_hidden: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub ffn_exp_hidden: usize,
    pub ffn_shexp_hidden: usize,
    pub expert_gating_func: u32,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
}

impl Wave3Params {
    #[inline]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    #[inline]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    #[inline]
    pub fn rope_base_for_layer(&self, il: usize) -> f32 {
        if self.is_swa[il] {
            self.rope_base_swa
        } else {
            self.rope_base
        }
    }
}

pub(crate) enum Wave3Qkv {
    Fused(Tensor),
    Split { wq: Tensor, wk: Tensor, wv: Tensor },
}

pub(crate) enum Wave3MoeExperts {
    FusedGateUp(Tensor),
    Split { gate: Tensor, up: Tensor },
}

pub(crate) struct Wave3MoeFfn {
    pub router: Tensor,
    pub exp_probs_bias: Option<Vec<f32>>,
    pub experts: Wave3MoeExperts,
    pub down_exps: Tensor,
    pub shared_gate: Tensor,
    pub shared_up: Tensor,
    pub shared_down: Tensor,
}

pub(crate) enum Wave3Ffn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    },
    Moe(Wave3MoeFfn),
}

pub(crate) struct Wave3Layer {
    pub attn_norm: Tensor,
    pub qkv: Wave3Qkv,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub attn_gate: Option<Tensor>,
    pub vres_lambda: Option<f32>,
    pub attn_sinks: Option<Vec<f32>>,
    pub wo: Tensor,
    pub post_attn_norm: Option<Tensor>,
    pub ffn_norm: Tensor,
    pub ffn: Wave3Ffn,
    pub post_ffw_norm: Option<Tensor>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

pub(crate) struct Wave3 {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub(crate) params: Wave3Params,
    pub(crate) embedding: Tensor,
    pub(crate) output_norm: Tensor,
    pub(crate) output: Option<Tensor>,
    pub(crate) layers: Vec<Wave3Layer>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn norm_unit(input: &[f32], epsilon: f32, output: &mut [f32]) {
    let mean_sq =
        (input.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / input.len() as f64)
            as f32;
    let inv = (mean_sq + epsilon).sqrt().recip();
    for (o, &x) in output.iter_mut().zip(input) {
        *o = x * inv;
    }
}

fn norm_rows(input: &[f32], weights: &Tensor, width: usize, epsilon: f32, output: &mut [f32]) {
    if input.len() == width {
        norm(input, weights, epsilon, output);
    } else {
        output
            .par_chunks_exact_mut(width)
            .zip(input.par_chunks_exact(width))
            .for_each(|(dst, src)| norm(src, weights, epsilon, dst));
    }
}

fn parse_bool_pattern(
    gguf: &Gguf,
    key: &str,
    layers: usize,
    default_period: Option<usize>,
    require_exact_array: bool,
) -> Result<Vec<bool>> {
    match gguf.metadata.get(key) {
        Some(Value::Bools(arr)) => {
            if arr.len() != layers && (require_exact_array || arr.len() < layers) {
                return Err(invalid(format!(
                    "{key}: expected {layers} entries, got {}",
                    arr.len()
                )));
            }
            Ok(arr[..layers].to_vec())
        }
        Some(Value::Bool(b)) if !require_exact_array => Ok(vec![*b; layers]),
        Some(Value::Integer(period)) if !require_exact_array => {
            let p = *period as usize;
            Ok((0..layers).map(|il| p == 0 || (il % p < p - 1)).collect())
        }
        None if default_period.is_some() => {
            let p = default_period.unwrap();
            Ok((0..layers).map(|il| p == 0 || (il % p < p - 1)).collect())
        }
        _ => Err(invalid(format!("missing or invalid {key}"))),
    }
}

fn collect_eog(gguf: &Gguf, arch: &str, vocab: usize) -> Result<Vec<i32>> {
    let eos = gguf.integer("tokenizer.ggml.eos_token_id")?;
    if eos >= vocab {
        return Err(invalid(format!("{arch} EOS exceeds vocabulary")));
    }
    let mut eog = vec![eos as i32];
    if let Some(Value::Integers(extra_eos)) = gguf.metadata.get("tokenizer.ggml.eos_token_ids") {
        for &id in extra_eos {
            if (id as usize) < vocab && !eog.contains(&(id as i32)) {
                eog.push(id as i32);
            }
        }
    }
    if let Some(Value::Integer(eot)) = gguf.metadata.get("tokenizer.ggml.eot_token_id") {
        let eot_u = *eot as usize;
        if eot_u >= vocab {
            return Err(invalid(format!("{arch} eot_token_id exceeds vocabulary")));
        }
        if !eog.contains(&(eot_u as i32)) {
            eog.push(eot_u as i32);
        }
    }
    let is_flint_pre = matches!(
        gguf.metadata.get("tokenizer.ggml.pre"),
        Some(Value::Text(pre)) if pre == "flint"
    ) || arch == "flint";
    if let (Some(Value::Strings(tokens)), Some(Value::Integers(types))) = (
        gguf.metadata.get("tokenizer.ggml.tokens"),
        gguf.metadata.get("tokenizer.ggml.token_type"),
    ) {
        for (id, (text, kind)) in tokens.iter().zip(types).take(vocab).enumerate() {
            if matches!(*kind, 3 | 4) {
                let is_stop = matches!(
                    text.as_str(),
                    "<|endoftext|>"
                        | "<|end_of_text|>"
                        | "<|im_end|>"
                        | "<|eot|>"
                        | "<|eot_id|>"
                        | "<end_of_turn>"
                ) || (is_flint_pre
                    && matches!(text.as_str(), "<|user|>" | "<|observation|>"));
                if is_stop && !eog.contains(&(id as i32)) {
                    eog.push(id as i32);
                }
            }
        }
    }
    Ok(eog)
}

fn load_qkv(
    gguf: &mut Gguf,
    il: usize,
    width: usize,
    q_width: usize,
    kv_width: usize,
    forbid_fused: bool,
) -> Result<Wave3Qkv> {
    let fused_name = format!("blk.{il}.attn_qkv.weight");
    if !forbid_fused && gguf.tensors.contains_key(&fused_name) {
        Ok(Wave3Qkv::Fused(
            gguf.tensor(&fused_name, &[width, q_width + 2 * kv_width])?,
        ))
    } else {
        Ok(Wave3Qkv::Split {
            wq: gguf.tensor(&format!("blk.{il}.attn_q.weight"), &[width, q_width])?,
            wk: gguf.tensor(&format!("blk.{il}.attn_k.weight"), &[width, kv_width])?,
            wv: gguf.tensor(&format!("blk.{il}.attn_v.weight"), &[width, kv_width])?,
        })
    }
}

impl Wave3 {
    pub fn load(mut gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        let arch = gguf.text("general.architecture")?.to_owned();
        if !matches!(arch.as_str(), "muse-glimmer" | "ricursive" | "flint") {
            return Err(invalid(format!("unsupported Wave-3 architecture {arch}")));
        }
        for unsupported in [
            "rope.scaling.type",
            "rope.scaling.factor",
            "rope.scaling.attn_factor",
            "rope.scale_linear",
            "attention.logit_softcap",
            "attn_logit_softcapping",
        ] {
            if gguf.metadata.contains_key(&format!("{arch}.{unsupported}")) {
                return Err(invalid(format!("unsupported {arch}.{unsupported}")));
            }
        }
        if !matches!(
            gguf.metadata.get(&format!("{arch}.attention.causal")),
            None | Some(Value::Bool(true))
        ) {
            return Err(invalid(format!("{arch} requires causal attention")));
        }

        let integer = |key: &str| gguf.integer(&format!("{arch}.{key}"));
        let opt_float = |key: &str| -> Result<Option<f32>> {
            let full = format!("{arch}.{key}");
            match gguf.metadata.get(&full) {
                None => Ok(None),
                Some(Value::Float(v)) if v.is_finite() => Ok(Some(*v)),
                _ => Err(invalid(format!("invalid {full}"))),
            }
        };

        let layers_count = integer("block_count")?;
        let trained_context = integer("context_length")?;
        let context = config.context_tokens as usize;
        if layers_count == 0 || context == 0 || context > trained_context {
            return Err(invalid(format!("invalid {arch} block_count or context")));
        }
        let width = integer("embedding_length")?;
        let heads = integer("attention.head_count")?;
        let kv_heads = integer("attention.head_count_kv")?;
        let head_dim = integer("attention.key_length")?;
        let val_dim = integer("attention.value_length")?;
        let epsilon = gguf.float(&format!("{arch}.attention.layer_norm_rms_epsilon"))?;
        let rope_base = gguf.float(&format!("{arch}.rope.freq_base"))?;
        let rope_base_swa = match opt_float("rope.freq_base_swa")? {
            Some(v) if v > 0.0 => v,
            Some(_) => return Err(invalid(format!("invalid {arch}.rope.freq_base_swa"))),
            None => rope_base,
        };
        let rotary_dim = match gguf.metadata.get(&format!("{arch}.rope.dimension_count")) {
            None => head_dim,
            Some(Value::Integer(v)) => usize::try_from(*v)
                .map_err(|_| invalid(format!("{arch}.rope.dimension_count overflow")))?,
            _ => return Err(invalid(format!("invalid {arch}.rope.dimension_count"))),
        };
        if width == 0
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || head_dim == 0
            || head_dim != val_dim
            || head_dim % 2 != 0
            || rotary_dim == 0
            || rotary_dim > head_dim
            || rotary_dim % 2 != 0
            || head_dim > 256
        {
            return Err(invalid(format!(
                "invalid {arch} attention dimensions or rotary layout"
            )));
        }

        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(tokens))
                if !tokens.is_empty() && tokens.len() <= i32::MAX as usize =>
            {
                tokens.len()
            }
            _ => return Err(invalid(format!("invalid {arch} vocabulary"))),
        };
        if let Some(Value::Integer(meta_vocab)) = gguf.metadata.get(&format!("{arch}.vocab_size"))
            && *meta_vocab as usize != vocab
        {
            return Err(invalid(format!("{arch}.vocab_size mismatches tokenizer vocabulary")));
        }

        let eog = collect_eog(&gguf, &arch, vocab)?;
        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);

        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let cache_len = context
            .checked_mul(kv_width)
            .ok_or_else(|| invalid(format!("{arch} KV capacity overflow")))?;

        let (params, layers) = match arch.as_str() {
            "muse-glimmer" => {
                let ffn_hidden = integer("feed_forward_length")?;
                let swa_window = integer("attention.sliding_window")?;
                if ffn_hidden == 0 || swa_window == 0 {
                    return Err(invalid("muse-glimmer requires positive ffn and sliding_window"));
                }
                let is_swa = parse_bool_pattern(
                    &gguf,
                    "muse-glimmer.attention.sliding_window_pattern",
                    layers_count,
                    Some(4),
                    false,
                )?;
                let has_rope = is_swa.clone();
                let logit_scale = gguf.float("muse-glimmer.logit_scale")?;
                let final_logit_softcap = match opt_float("final_logit_softcapping")? {
                    None | Some(0.0) => 0.0,
                    Some(v) if v > 0.0 => v,
                    _ => return Err(invalid("invalid muse-glimmer.final_logit_softcapping")),
                };
                let mut layers = Vec::with_capacity(layers_count);
                for il in 0..layers_count {
                    let attn_norm =
                        gguf.tensor(&format!("blk.{il}.attn_norm.weight"), &[width])?;
                    let post_attn_norm = Some(
                        gguf.tensor(&format!("blk.{il}.post_attention_norm.weight"), &[width])?,
                    );
                    let qkv = load_qkv(&mut gguf, il, width, q_width, kv_width, false)?;
                    let q_norm =
                        gguf.tensor(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim])?;
                    let k_norm =
                        gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?;
                    let attn_gate = Some(
                        gguf.tensor(&format!("blk.{il}.attn_gate.weight"), &[width, q_width])?,
                    );
                    let wo =
                        gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[q_width, width])?;
                    let ffn_norm = gguf.tensor(&format!("blk.{il}.ffn_norm.weight"), &[width])?;
                    let post_ffw_norm =
                        Some(gguf.tensor(&format!("blk.{il}.post_ffw_norm.weight"), &[width])?);
                    let ffn = Wave3Ffn::Dense {
                        gate: gguf
                            .tensor(&format!("blk.{il}.ffn_gate.weight"), &[width, ffn_hidden])?,
                        up: gguf
                            .tensor(&format!("blk.{il}.ffn_up.weight"), &[width, ffn_hidden])?,
                        down: gguf
                            .tensor(&format!("blk.{il}.ffn_down.weight"), &[ffn_hidden, width])?,
                    };
                    layers.push(Wave3Layer {
                        attn_norm,
                        qkv,
                        q_norm,
                        k_norm,
                        attn_gate,
                        vres_lambda: None,
                        attn_sinks: None,
                        wo,
                        post_attn_norm,
                        ffn_norm,
                        ffn,
                        post_ffw_norm,
                        keys: vec![0.0; if host_state { cache_len } else { 0 }],
                        values: vec![0.0; if host_state { cache_len } else { 0 }],
                    });
                }
                let params = Wave3Params {
                    arch: arch.clone(),
                    layers: layers_count,
                    vocab,
                    width,
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim,
                    neox_rope: false, // LLAMA_ROPE_TYPE_NORM in llama-model.cpp
                    rope_base,
                    rope_base_swa,
                    swa_window,
                    is_swa,
                    has_rope,
                    epsilon,
                    post_norm_epsilon: 1e-8, // post_norm_eps = 1e-8f in muse-glimmer.cpp
                    embd_norm_unit: true,
                    embedding_scale: 1.0,
                    save_x0_vres: false,
                    swiglu_clamp: vec![0.0; layers_count],
                    logit_scale,
                    final_logit_softcap,
                    ffn_hidden,
                    n_expert: 0,
                    n_expert_used: 0,
                    ffn_exp_hidden: 0,
                    ffn_shexp_hidden: 0,
                    expert_gating_func: 0,
                    expert_weights_norm: false,
                    expert_weights_scale: 1.0,
                };
                (params, layers)
            }
            "ricursive" => {
                let ffn_hidden = integer("feed_forward_length")?;
                let swa_window = integer("attention.sliding_window")?;
                if ffn_hidden == 0 || swa_window == 0 {
                    return Err(invalid("ricursive requires positive ffn and sliding_window"));
                }
                let is_swa = parse_bool_pattern(
                    &gguf,
                    "ricursive.attention.sliding_window_pattern",
                    layers_count,
                    Some(5),
                    true,
                )?;
                if !is_swa.iter().any(|&b| b) {
                    return Err(invalid("ricursive requires at least one SWA layer"));
                }
                let has_rope = if gguf
                    .metadata
                    .contains_key("ricursive.attention.rope_pattern")
                {
                    let rp = parse_bool_pattern(
                        &gguf,
                        "ricursive.attention.rope_pattern",
                        layers_count,
                        None,
                        false,
                    )?;
                    if rp != is_swa {
                        return Err(invalid(
                            "ricursive rope_pattern must match sliding_window_pattern",
                        ));
                    }
                    rp
                } else {
                    is_swa.clone()
                };
                let embedding_scale = match opt_float("embedding_scale")? {
                    None | Some(0.0) => 1.0,
                    Some(v) if v > 0.0 => v,
                    _ => return Err(invalid("invalid ricursive.embedding_scale")),
                };
                let swiglu_clamp = match gguf.metadata.get("ricursive.swiglu_clamp") {
                    None => vec![0.0; layers_count],
                    Some(Value::Float(v)) if v.is_finite() && *v >= 0.0 => {
                        vec![*v; layers_count]
                    }
                    Some(Value::Floats(vals)) if vals.len() == layers_count => {
                        if vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
                            return Err(invalid(
                                "ricursive.swiglu_clamp entries must be finite and >= 0",
                            ));
                        }
                        vals.clone()
                    }
                    _ => return Err(invalid("invalid ricursive.swiglu_clamp")),
                };

                let mut layers: Vec<Wave3Layer> = Vec::with_capacity(layers_count);
                for il in 0..layers_count {
                    let attn_norm =
                        gguf.tensor(&format!("blk.{il}.attn_norm.weight"), &[width])?;
                    // ricursive feeds distinct v_in into wv when attn_vres_lambda is present, so Q/K/V are split
                    let qkv = load_qkv(&mut gguf, il, width, q_width, kv_width, true)?;
                    let q_norm =
                        gguf.tensor(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim])?;
                    let k_norm =
                        gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?;
                    let gate_name = format!("blk.{il}.attn_gate.weight");
                    let attn_gate = if gguf.tensors.contains_key(&gate_name) {
                        Some(gguf.tensor(&gate_name, &[width, q_width])?)
                    } else {
                        None
                    };
                    let vres_name = format!("blk.{il}.attn_vres_lambda.weight");
                    let vres_lambda = if gguf.tensors.contains_key(&vres_name) {
                        let t = gguf.tensor(&vres_name, &[1])?;
                        let Storage::F32(vals) = t.storage else {
                            return Err(invalid("attn_vres_lambda must be F32"));
                        };
                        Some(vals[0])
                    } else {
                        None
                    };
                    if il > 0 {
                        if attn_gate.is_some() != layers[0].attn_gate.is_some() {
                            return Err(invalid(
                                "ricursive: attn_gate must be present in all layers or none",
                            ));
                        }
                        if vres_lambda.is_some() != layers[0].vres_lambda.is_some() {
                            return Err(invalid(
                                "ricursive: attn_vres_lambda must be present in all layers or none",
                            ));
                        }
                    }
                    let wo =
                        gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[q_width, width])?;
                    let post_attn_norm = Some(
                        gguf.tensor(&format!("blk.{il}.post_attention_norm.weight"), &[width])?,
                    );
                    let ffn_norm = gguf.tensor(&format!("blk.{il}.ffn_norm.weight"), &[width])?;
                    let ffn = Wave3Ffn::Dense {
                        gate: gguf
                            .tensor(&format!("blk.{il}.ffn_gate.weight"), &[width, ffn_hidden])?,
                        up: gguf
                            .tensor(&format!("blk.{il}.ffn_up.weight"), &[width, ffn_hidden])?,
                        down: gguf
                            .tensor(&format!("blk.{il}.ffn_down.weight"), &[ffn_hidden, width])?,
                    };
                    let post_ffw_norm =
                        Some(gguf.tensor(&format!("blk.{il}.post_ffw_norm.weight"), &[width])?);
                    layers.push(Wave3Layer {
                        attn_norm,
                        qkv,
                        q_norm,
                        k_norm,
                        attn_gate,
                        vres_lambda,
                        attn_sinks: None,
                        wo,
                        post_attn_norm,
                        ffn_norm,
                        ffn,
                        post_ffw_norm,
                        keys: vec![0.0; if host_state { cache_len } else { 0 }],
                        values: vec![0.0; if host_state { cache_len } else { 0 }],
                    });
                }
                let save_x0_vres = layers[0].vres_lambda.is_some();
                let params = Wave3Params {
                    arch: arch.clone(),
                    layers: layers_count,
                    vocab,
                    width,
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim,
                    neox_rope: true, // LLAMA_ROPE_TYPE_NEOX in llama-model.cpp
                    rope_base,
                    rope_base_swa,
                    swa_window,
                    is_swa,
                    has_rope,
                    epsilon,
                    post_norm_epsilon: epsilon,
                    embd_norm_unit: false,
                    embedding_scale,
                    save_x0_vres,
                    swiglu_clamp,
                    logit_scale: 1.0,
                    final_logit_softcap: 0.0,
                    ffn_hidden,
                    n_expert: 0,
                    n_expert_used: 0,
                    ffn_exp_hidden: 0,
                    ffn_shexp_hidden: 0,
                    expert_gating_func: 0,
                    expert_weights_norm: false,
                    expert_weights_scale: 1.0,
                };
                (params, layers)
            }
            "flint" => {
                if rotary_dim != head_dim {
                    return Err(invalid("flint requires rotary_dim == head_dim"));
                }
                let leading_dense_layers = integer("leading_dense_block_count")?;
                let ffn_hidden = if leading_dense_layers > 0 {
                    let h = integer("feed_forward_length")?;
                    if h == 0 {
                        return Err(invalid("flint feed_forward_length must be > 0"));
                    }
                    h
                } else {
                    0
                };
                let swa_window = integer("attention.sliding_window")?;
                let is_swa = parse_bool_pattern(
                    &gguf,
                    "flint.attention.sliding_window_pattern",
                    layers_count,
                    None,
                    true,
                )?;
                let has_rope = parse_bool_pattern(
                    &gguf,
                    "flint.attention.rope_pattern",
                    layers_count,
                    None,
                    true,
                )?;
                if is_swa.iter().any(|&b| b) && swa_window == 0 {
                    return Err(invalid("flint sliding_window must be > 0 when SWA active"));
                }

                let has_moe_layers = leading_dense_layers < layers_count;
                let (
                    n_expert,
                    n_expert_used,
                    ffn_exp_hidden,
                    ffn_shexp_hidden,
                    expert_gating_func,
                    expert_weights_norm,
                    expert_weights_scale,
                ) = if has_moe_layers {
                    let n_exp = integer("expert_count")?;
                    let k_used = integer("expert_used_count")?;
                    if n_exp == 0 || k_used == 0 || k_used > n_exp {
                        return Err(invalid("invalid flint expert_count or expert_used_count"));
                    }
                    let exp_ff_key = "flint.expert_feed_forward_length";
                    let n_ff_exp = match gguf.metadata.get(exp_ff_key) {
                        Some(Value::Integer(v)) => usize::try_from(*v)
                            .map_err(|_| invalid("flint expert_feed_forward_length overflow"))?,
                        Some(Value::Integers(vals)) if vals.len() >= layers_count => {
                            let first = vals[leading_dense_layers] as usize;
                            if vals[leading_dense_layers..layers_count]
                                .iter()
                                .any(|&v| v as usize != first)
                            {
                                return Err(invalid(
                                    "non-uniform flint expert_feed_forward_length is unsupported",
                                ));
                            }
                            first
                        }
                        _ => return Err(invalid("missing or invalid flint.expert_feed_forward_length")),
                    };
                    let _shared_count = integer("expert_shared_count")?;
                    let n_ff_shexp = integer("expert_shared_feed_forward_length")?;
                    if n_ff_exp == 0 || n_ff_shexp == 0 {
                        return Err(invalid("flint expert FFN dimensions must be > 0"));
                    }
                    let gating_func = integer("expert_gating_func")? as u32;
                    if !matches!(gating_func, 1 | 2) {
                        return Err(invalid(format!(
                            "unsupported flint.expert_gating_func {gating_func} (expected 1=softmax or 2=sigmoid)"
                        )));
                    }
                    let weights_norm = match gguf.metadata.get("flint.expert_weights_norm") {
                        Some(Value::Bool(b)) => *b,
                        _ => return Err(invalid("missing boolean flint.expert_weights_norm")),
                    };
                    let weights_scale = match opt_float("expert_weights_scale")? {
                        None | Some(0.0) => 1.0,
                        Some(v) if v > 0.0 => v,
                        _ => return Err(invalid("invalid flint.expert_weights_scale")),
                    };
                    (
                        n_exp,
                        k_used,
                        n_ff_exp,
                        n_ff_shexp,
                        gating_func,
                        weights_norm,
                        weights_scale,
                    )
                } else {
                    (0, 0, 0, 0, 2, true, 1.0)
                };

                let mut layers = Vec::with_capacity(layers_count);
                for il in 0..layers_count {
                    let attn_norm =
                        gguf.tensor(&format!("blk.{il}.attn_norm.weight"), &[width])?;
                    let qkv = load_qkv(&mut gguf, il, width, q_width, kv_width, false)?;
                    let q_norm =
                        gguf.tensor(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim])?;
                    let k_norm =
                        gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?;
                    let sinks_t =
                        gguf.tensor(&format!("blk.{il}.attn_sinks.weight"), &[heads])?;
                    let Storage::F32(sinks_vec) = sinks_t.storage else {
                        return Err(invalid("flint attn_sinks.weight must be F32"));
                    };
                    let wo =
                        gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[q_width, width])?;
                    let ffn_norm = gguf.tensor(&format!("blk.{il}.ffn_norm.weight"), &[width])?;

                    let ffn = if il < leading_dense_layers {
                        Wave3Ffn::Dense {
                            gate: gguf.tensor(
                                &format!("blk.{il}.ffn_gate.weight"),
                                &[width, ffn_hidden],
                            )?,
                            up: gguf
                                .tensor(&format!("blk.{il}.ffn_up.weight"), &[width, ffn_hidden])?,
                            down: gguf.tensor(
                                &format!("blk.{il}.ffn_down.weight"),
                                &[ffn_hidden, width],
                            )?,
                        }
                    } else {
                        let router = gguf.tensor(
                            &format!("blk.{il}.ffn_gate_inp.weight"),
                            &[width, n_expert],
                        )?;
                        let bias_name = format!("blk.{il}.exp_probs_b.bias");
                        let exp_probs_bias = if gguf.tensors.contains_key(&bias_name) {
                            let bt = gguf.tensor(&bias_name, &[n_expert])?;
                            let Storage::F32(bv) = bt.storage else {
                                return Err(invalid("exp_probs_b.bias must be F32"));
                            };
                            Some(bv)
                        } else {
                            None
                        };
                        let fused_name = format!("blk.{il}.ffn_gate_up_exps.weight");
                        let experts = if gguf.tensors.contains_key(&fused_name) {
                            Wave3MoeExperts::FusedGateUp(gguf.tensor(
                                &fused_name,
                                &[width, 2 * ffn_exp_hidden, n_expert],
                            )?)
                        } else {
                            Wave3MoeExperts::Split {
                                gate: gguf.tensor(
                                    &format!("blk.{il}.ffn_gate_exps.weight"),
                                    &[width, ffn_exp_hidden, n_expert],
                                )?,
                                up: gguf.tensor(
                                    &format!("blk.{il}.ffn_up_exps.weight"),
                                    &[width, ffn_exp_hidden, n_expert],
                                )?,
                            }
                        };
                        let down_exps = gguf.tensor(
                            &format!("blk.{il}.ffn_down_exps.weight"),
                            &[ffn_exp_hidden, width, n_expert],
                        )?;
                        let shared_gate = gguf.tensor(
                            &format!("blk.{il}.ffn_gate_shexp.weight"),
                            &[width, ffn_shexp_hidden],
                        )?;
                        let shared_up = gguf.tensor(
                            &format!("blk.{il}.ffn_up_shexp.weight"),
                            &[width, ffn_shexp_hidden],
                        )?;
                        let shared_down = gguf.tensor(
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            &[ffn_shexp_hidden, width],
                        )?;
                        Wave3Ffn::Moe(Wave3MoeFfn {
                            router,
                            exp_probs_bias,
                            experts,
                            down_exps,
                            shared_gate,
                            shared_up,
                            shared_down,
                        })
                    };

                    layers.push(Wave3Layer {
                        attn_norm,
                        qkv,
                        q_norm,
                        k_norm,
                        attn_gate: None,
                        vres_lambda: None,
                        attn_sinks: Some(sinks_vec),
                        wo,
                        post_attn_norm: None,
                        ffn_norm,
                        ffn,
                        post_ffw_norm: None,
                        keys: vec![0.0; if host_state { cache_len } else { 0 }],
                        values: vec![0.0; if host_state { cache_len } else { 0 }],
                    });
                }

                let params = Wave3Params {
                    arch: arch.clone(),
                    layers: layers_count,
                    vocab,
                    width,
                    heads,
                    kv_heads,
                    head_dim,
                    rotary_dim,
                    neox_rope: true, // LLAMA_ROPE_TYPE_NEOX in llama-model.cpp
                    rope_base,
                    rope_base_swa: rope_base, // flint.cpp get_rope_params uses global freq_base
                    swa_window,
                    is_swa,
                    has_rope,
                    epsilon,
                    post_norm_epsilon: epsilon,
                    embd_norm_unit: false,
                    embedding_scale: 1.0,
                    save_x0_vres: false,
                    swiglu_clamp: vec![0.0; layers_count],
                    logit_scale: 1.0,
                    final_logit_softcap: 0.0,
                    ffn_hidden,
                    n_expert,
                    n_expert_used,
                    ffn_exp_hidden,
                    ffn_shexp_hidden,
                    expert_gating_func,
                    expert_weights_norm,
                    expert_weights_scale,
                };
                (params, layers)
            }
            _ => unreachable!(),
        };

        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let output_norm = gguf.tensor("output_norm.weight", &[width])?;
        let output = if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else if arch == "ricursive" {
            None
        } else {
            return Err(invalid(format!("{arch}: missing tensor output.weight")));
        };

        if !gguf.tensors.is_empty() {
            return Err(invalid(format!(
                "unsupported tensors remain in {arch} model"
            )));
        }

        Ok(Self {
            info: ModelInfo {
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
            },
            tokenizer,
            eog,
            params,
            embedding,
            output_norm,
            output,
            layers,
        })
    }

    pub fn reset(&mut self) {
        // KV caches are overwritten by position; no recurrent state to clear.
    }

    pub fn evaluate_batch(&mut self, tokens: &[i32], start_pos: usize, logits: &mut [f32]) -> Result<()> {
        let mut last_hidden = vec![0.0f32; self.params.width];
        self.evaluate_hidden_last(tokens, start_pos, &mut last_hidden)?;
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        head.multiply_direct(&last_hidden, 1, logits);
        let scale = self.params.logit_scale;
        let cap = self.params.final_logit_softcap;
        if scale != 1.0 || cap > 0.0 {
            for v in logits.iter_mut() {
                let scaled = *v * scale;
                *v = if cap > 0.0 {
                    cap * (scaled / cap).tanh()
                } else {
                    scaled
                };
            }
        }
        Ok(())
    }

    pub fn evaluate_hidden_last(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        last_hidden: &mut [f32],
    ) -> Result<()> {
        let n = tokens.len();
        let w = self.params.width;
        let q_w = self.params.q_width();
        let kv_w = self.params.kv_width();
        let hd = self.params.head_dim;
        let rot_dim = self.params.rotary_dim;
        let eps = self.params.epsilon;
        let post_eps = self.params.post_norm_epsilon;
        let max_dense_ff = self.params.ffn_hidden.max(self.params.ffn_shexp_hidden).max(1);

        let mut x = vec![0.0f32; n * w];
        for (t, &tok) in tokens.iter().enumerate() {
            let row = &mut x[t * w..(t + 1) * w];
            self.embedding.row(tok as usize, row);
            if self.params.embedding_scale != 1.0 {
                let s = self.params.embedding_scale;
                for v in row.iter_mut() {
                    *v *= s;
                }
            }
            if self.params.embd_norm_unit {
                let mut tmp = vec![0.0f32; w];
                norm_unit(row, eps, &mut tmp);
                row.copy_from_slice(&tmp);
            }
        }

        let x0 = if self.params.save_x0_vres {
            x.clone()
        } else {
            Vec::new()
        };

        let mut normed = vec![0.0f32; n * w];
        let mut v_in = if self.params.save_x0_vres {
            vec![0.0f32; n * w]
        } else {
            Vec::new()
        };
        let mut q_raw = vec![0.0f32; n * q_w];
        let mut k_raw = vec![0.0f32; n * kv_w];
        let mut v_raw = vec![0.0f32; n * kv_w];
        let mut qkv_fused = vec![0.0f32; n * (q_w + 2 * kv_w)];
        let mut q = vec![0.0f32; n * q_w];
        let mut attended = vec![0.0f32; n * q_w];
        let mut attn_gate_buf = vec![0.0f32; n * q_w];
        let mut proj = vec![0.0f32; n * w];
        let mut gate_buf = vec![0.0f32; n * max_dense_ff];
        let mut up_buf = vec![0.0f32; n * max_dense_ff];

        let attn_scale = (hd as f32).sqrt().recip();

        for il in 0..self.params.layers {
            norm_rows(&x, &self.layers[il].attn_norm, w, eps, &mut normed);

            match &self.layers[il].qkv {
                Wave3Qkv::Fused(wqkv) => {
                    let stride = q_w + 2 * kv_w;
                    wqkv.multiply_direct(&normed, n, &mut qkv_fused);
                    for t in 0..n {
                        let row = &qkv_fused[t * stride..(t + 1) * stride];
                        q_raw[t * q_w..(t + 1) * q_w].copy_from_slice(&row[..q_w]);
                        k_raw[t * kv_w..(t + 1) * kv_w].copy_from_slice(&row[q_w..q_w + kv_w]);
                        v_raw[t * kv_w..(t + 1) * kv_w].copy_from_slice(&row[q_w + kv_w..]);
                    }
                }
                Wave3Qkv::Split { wq, wk, wv } => {
                    if let Some(lam) = self.layers[il].vres_lambda {
                        let mix = sigmoid(lam);
                        for ((dst, &x0v), &anv) in v_in.iter_mut().zip(&x0).zip(&normed) {
                            *dst = x0v + (anv - x0v) * mix;
                        }
                        Tensor::multiply_pair(wq, wk, &normed, n, &mut q_raw, &mut k_raw);
                        wv.multiply_direct(&v_in, n, &mut v_raw);
                    } else {
                        Tensor::multiply_qkv(
                            wq, wk, wv, &normed, n, &mut q_raw, &mut k_raw, &mut v_raw,
                        );
                    }
                }
            }

            let has_rope = self.params.has_rope[il];
            let layer_base = self.params.rope_base_for_layer(il);
            let neox = self.params.neox_rope;
            let mut k_normed = vec![0.0f32; kv_w];
            for t in 0..n {
                let cur_pos = start_pos + t;
                for (dst, src) in q[t * q_w..(t + 1) * q_w]
                    .chunks_exact_mut(hd)
                    .zip(q_raw[t * q_w..(t + 1) * q_w].chunks_exact(hd))
                {
                    norm(src, &self.layers[il].q_norm, eps, dst);
                    if has_rope {
                        rotary(&mut dst[..rot_dim], rot_dim, cur_pos, layer_base, neox);
                    }
                }
                for (dst, src) in k_normed
                    .chunks_exact_mut(hd)
                    .zip(k_raw[t * kv_w..(t + 1) * kv_w].chunks_exact(hd))
                {
                    norm(src, &self.layers[il].k_norm, eps, dst);
                    if has_rope {
                        rotary(&mut dst[..rot_dim], rot_dim, cur_pos, layer_base, neox);
                    }
                }
                self.layers[il].keys[cur_pos * kv_w..(cur_pos + 1) * kv_w]
                    .copy_from_slice(&k_normed);
                self.layers[il].values[cur_pos * kv_w..(cur_pos + 1) * kv_w]
                    .copy_from_slice(&v_raw[t * kv_w..(t + 1) * kv_w]);
            }

            let is_swa = self.params.is_swa[il];
            let swa_win = self.params.swa_window;
            let heads = self.params.heads;
            let kv_heads = self.params.kv_heads;
            let gqa = heads / kv_heads;
            let sinks_ref = self.layers[il].attn_sinks.as_deref();
            let keys_ref = &self.layers[il].keys;
            let vals_ref = &self.layers[il].values;

            attended
                .par_chunks_exact_mut(q_w)
                .zip(q.par_chunks_exact(q_w))
                .enumerate()
                .for_each(|(t, (att_tok, q_tok))| {
                    let cur_pos = start_pos + t;
                    let end = cur_pos + 1;
                    let start = if is_swa {
                        end.saturating_sub(swa_win)
                    } else {
                        0
                    };
                    let span = end - start;
                    let mut scores = vec![0.0f32; span];
                    for h in 0..heads {
                        let kv_h = h / gqa;
                        let q_h = &q_tok[h * hd..(h + 1) * hd];
                        let out_h = &mut att_tok[h * hd..(h + 1) * hd];
                        out_h.fill(0.0);

                        let mut max_s = f32::NEG_INFINITY;
                        for (idx, tk) in (start..end).enumerate() {
                            let k_h = &keys_ref[tk * kv_w + kv_h * hd..tk * kv_w + (kv_h + 1) * hd];
                            let dot: f32 = q_h.iter().zip(k_h).map(|(a, b)| a * b).sum();
                            let s = dot * attn_scale;
                            scores[idx] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        if let Some(sinks) = sinks_ref {
                            max_s = max_s.max(sinks[h]);
                        }
                        let mut denom = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            denom += *s;
                        }
                        if let Some(sinks) = sinks_ref {
                            denom += (sinks[h] - max_s).exp();
                        }
                        let inv_d = denom.recip();
                        for (idx, tk) in (start..end).enumerate() {
                            let weight = scores[idx] * inv_d;
                            let v_h = &vals_ref[tk * kv_w + kv_h * hd..tk * kv_w + (kv_h + 1) * hd];
                            for (o, &vv) in out_h.iter_mut().zip(v_h) {
                                *o += weight * vv;
                            }
                        }
                    }
                });

            if let Some(ag) = &self.layers[il].attn_gate {
                ag.multiply_direct(&normed, n, &mut attn_gate_buf);
                for (a, &g) in attended.iter_mut().zip(&attn_gate_buf) {
                    *a *= sigmoid(g);
                }
            }

            self.layers[il].wo.multiply_direct(&attended, n, &mut proj);
            if let Some(pan) = &self.layers[il].post_attn_norm {
                let mut tmp = vec![0.0f32; n * w];
                norm_rows(&proj, pan, w, post_eps, &mut tmp);
                for (xv, &pv) in x.iter_mut().zip(&tmp) {
                    *xv += pv;
                }
            } else {
                for (xv, &pv) in x.iter_mut().zip(&proj) {
                    *xv += pv;
                }
            }

            norm_rows(&x, &self.layers[il].ffn_norm, w, eps, &mut normed);

            match &self.layers[il].ffn {
                Wave3Ffn::Dense { gate, up, down } => {
                    let n_ff = self.params.ffn_hidden;
                    let ff_elems = n * n_ff;
                    Tensor::multiply_pair(
                        gate,
                        up,
                        &normed,
                        n,
                        &mut gate_buf[..ff_elems],
                        &mut up_buf[..ff_elems],
                    );
                    let clamp = self.params.swiglu_clamp[il];
                    if clamp > 0.0 {
                        for (g, &u) in gate_buf[..ff_elems].iter_mut().zip(&up_buf[..ff_elems]) {
                            let gc = g.min(clamp);
                            let uc = u.clamp(-clamp, clamp);
                            *g = silu(gc) * uc;
                        }
                    } else {
                        for (g, &u) in gate_buf[..ff_elems].iter_mut().zip(&up_buf[..ff_elems]) {
                            *g = silu(*g) * u;
                        }
                    }
                    down.multiply_direct(&gate_buf[..ff_elems], n, &mut proj);
                }
                Wave3Ffn::Moe(moe) => {
                    let n_exp = self.params.n_expert;
                    let k_used = self.params.n_expert_used;
                    let n_ff_exp = self.params.ffn_exp_hidden;
                    let n_ff_shexp = self.params.ffn_shexp_hidden;
                    let mut router_logits = vec![0.0f32; n * n_exp];
                    moe.router.multiply_direct(&normed, n, &mut router_logits);
                    proj.fill(0.0);

                    let mut probs = vec![0.0f32; n_exp];
                    let mut sel_scores = vec![0.0f32; n_exp];
                    let mut ids: Vec<usize> = (0..n_exp).collect();
                    let mut selected = Vec::with_capacity(k_used);
                    let mut acts = vec![0.0f32; k_used * n_ff_exp];
                    let mut ups = vec![0.0f32; k_used * n_ff_exp];
                    let mut downs = vec![0.0f32; k_used * w];

                    for t in 0..n {
                        let tok_in = &normed[t * w..(t + 1) * w];
                        let row_logits = &router_logits[t * n_exp..(t + 1) * n_exp];
                        if self.params.expert_gating_func == 2 {
                            for (pr, &lv) in probs.iter_mut().zip(row_logits) {
                                *pr = sigmoid(lv);
                            }
                        } else {
                            let max_l = row_logits
                                .iter()
                                .copied()
                                .fold(f32::NEG_INFINITY, f32::max);
                            let mut sum_all = 0.0f32;
                            for (pr, &lv) in probs.iter_mut().zip(row_logits) {
                                let e = (lv - max_l).exp();
                                *pr = e;
                                sum_all += e;
                            }
                            let inv_all = sum_all.recip();
                            for pr in &mut probs {
                                *pr *= inv_all;
                            }
                        }
                        if let Some(bias) = &moe.exp_probs_bias {
                            for ((ss, &pr), &bv) in sel_scores.iter_mut().zip(&probs).zip(bias) {
                                *ss = pr + bv;
                            }
                        } else {
                            sel_scores.copy_from_slice(&probs);
                        }

                        for (idx, val) in ids.iter_mut().enumerate() {
                            *val = idx;
                        }
                        ids.sort_unstable_by(|&a, &b| {
                            sel_scores[b]
                                .partial_cmp(&sel_scores[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then(a.cmp(&b))
                        });

                        selected.clear();
                        let norm_factor = if self.params.expert_weights_norm {
                            let sum_sel: f32 = ids[..k_used].iter().map(|&eid| probs[eid]).sum();
                            self.params.expert_weights_scale
                                / sum_sel.max(6.103_515_625e-5_f32)
                        } else {
                            self.params.expert_weights_scale
                        };
                        for &eid in &ids[..k_used] {
                            selected.push((eid, probs[eid] * norm_factor));
                        }

                        match &moe.experts {
                            Wave3MoeExperts::FusedGateUp(gu) => {
                                let mut gu_buf = vec![0.0f32; 2 * n_ff_exp];
                                for (slot, &(eid, _)) in selected.iter().enumerate() {
                                    gu.multiply_expert(eid, tok_in, &mut gu_buf);
                                    let (g_part, u_part) = gu_buf.split_at(n_ff_exp);
                                    let dst_act = &mut acts[slot * n_ff_exp..(slot + 1) * n_ff_exp];
                                    for ((a, &g), &u) in dst_act.iter_mut().zip(g_part).zip(u_part) {
                                        *a = silu(g) * u;
                                    }
                                }
                            }
                            Wave3MoeExperts::Split { gate: ge, up: ue } => {
                                Tensor::multiply_experts_gate_up(
                                    ge,
                                    ue,
                                    &selected,
                                    tok_in,
                                    &mut acts,
                                    &mut ups,
                                );
                                for (g, &u) in acts.iter_mut().zip(&ups) {
                                    *g = silu(*g) * u;
                                }
                            }
                        }

                        Tensor::multiply_experts_down(
                            &moe.down_exps,
                            &selected,
                            &acts,
                            &mut downs,
                        );
                        let dst = &mut proj[t * w..(t + 1) * w];
                        for (slot, &(_, w_prob)) in selected.iter().enumerate() {
                            for (acc, &dv) in
                                dst.iter_mut().zip(&downs[slot * w..(slot + 1) * w])
                            {
                                *acc += w_prob * dv;
                            }
                        }
                    }

                    // Un-gated shared expert branch (flint.cpp:154-167)
                    let sh_elems = n * n_ff_shexp;
                    Tensor::multiply_pair(
                        &moe.shared_gate,
                        &moe.shared_up,
                        &normed,
                        n,
                        &mut gate_buf[..sh_elems],
                        &mut up_buf[..sh_elems],
                    );
                    for (g, &u) in gate_buf[..sh_elems].iter_mut().zip(&up_buf[..sh_elems]) {
                        *g = silu(*g) * u;
                    }
                    let mut sh_out = vec![0.0f32; n * w];
                    moe.shared_down
                        .multiply_direct(&gate_buf[..sh_elems], n, &mut sh_out);
                    for (dst, &sv) in proj.iter_mut().zip(&sh_out) {
                        *dst += sv;
                    }
                }
            }

            if let Some(pfn) = &self.layers[il].post_ffw_norm {
                let mut tmp = vec![0.0f32; n * w];
                norm_rows(&proj, pfn, w, post_eps, &mut tmp);
                for (xv, &pv) in x.iter_mut().zip(&tmp) {
                    *xv += pv;
                }
            } else {
                for (xv, &pv) in x.iter_mut().zip(&proj) {
                    *xv += pv;
                }
            }
        }

        norm(&x[(n - 1) * w..n * w], &self.output_norm, eps, last_hidden);
        Ok(())
    }
}
