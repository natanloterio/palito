use crate::{
    Config, Result,
    backend::{Capabilities, ModelInfo},
    cpu::{attend_with_divisor, norm, rotary},
    gguf::{Gguf, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Qwen35Params {
    pub width: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub state_dim: usize,
    pub inner: usize,
    pub d_qk: usize,
    pub channels: usize,
    pub kernel: usize,
    pub epsilon: f32,
    pub base: f32,
    pub causal: bool,
    pub readout_marker_token_id: Option<i32>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub expert_weights_scale: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct HadamardSpec {
    pub block_size: usize,
    pub signs: HashMap<usize, Vec<f32>>,
    pub gdn_v_grouped: bool,
    pub embd_inv: bool,
    pub output_rot: bool,
}

impl HadamardSpec {
    fn from_gguf(gguf: &Gguf) -> Result<Option<(Self, HashSet<String>)>> {
        if !gguf.metadata.contains_key("prism.hadamard.version")
            && !gguf.metadata.contains_key("prism.hadamard.tied_output")
        {
            return Ok(None);
        }
        let version = gguf.integer("prism.hadamard.version")?;
        if version != 1 && version != 2 {
            return Err(invalid(format!(
                "unsupported prism.hadamard.version {version}"
            )));
        }
        let tied_output = match gguf.metadata.get("prism.hadamard.tied_output") {
            Some(Value::Bool(v)) => *v,
            None => false,
            _ => return Err(invalid("invalid prism.hadamard.tied_output")),
        };
        if (version == 2) != tied_output {
            return Err(invalid(
                "prism.hadamard version 2 requires tied_output=true; version 1 forbids it",
            ));
        }
        if tied_output && gguf.tensors.contains_key("output.weight") {
            return Err(invalid(
                "prism.hadamard.tied_output requires output.weight to be absent",
            ));
        }
        let block_size = gguf.integer("prism.hadamard.block_size")?;
        if block_size == 0 || !block_size.is_power_of_two() || block_size > 4096 {
            return Err(invalid(format!(
                "invalid prism.hadamard.block_size {block_size}"
            )));
        }
        if gguf.text("prism.hadamard.transform")? != "normalized-sylvester-walsh-hadamard" {
            return Err(invalid("unsupported prism.hadamard.transform"));
        }
        if gguf.text("prism.hadamard.axis")? != "input-last-dimension" {
            return Err(invalid("unsupported prism.hadamard.axis"));
        }
        let sign_mode = gguf.text("prism.hadamard.sign_mode")?;
        let mut signs = HashMap::new();
        match sign_mode {
            "identity" => {}
            "explicit" => {
                let Some(Value::Integers(widths)) =
                    gguf.metadata.get("prism.hadamard.sign_widths")
                else {
                    return Err(invalid("missing prism.hadamard.sign_widths"));
                };
                let Some(Value::Integers(values)) =
                    gguf.metadata.get("prism.hadamard.sign_values")
                else {
                    return Err(invalid("missing prism.hadamard.sign_values"));
                };
                if widths.is_empty() {
                    return Err(invalid("empty prism.hadamard.sign_widths"));
                }
                let mut offset = 0usize;
                for &w_raw in widths {
                    let w = w_raw as u32 as i32;
                    if w <= 0 {
                        return Err(invalid("non-positive prism.hadamard sign width"));
                    }
                    let w = w as usize;
                    if w % block_size != 0 || offset + w > values.len() {
                        return Err(invalid("invalid prism.hadamard sign width or slice"));
                    }
                    let mut vec = Vec::with_capacity(w);
                    for &v_raw in &values[offset..offset + w] {
                        let s = v_raw as u32 as i32;
                        if s != 1 && s != -1 {
                            return Err(invalid("prism.hadamard sign values must be +/-1"));
                        }
                        vec.push(s as f32);
                    }
                    if signs.insert(w, vec).is_some() {
                        return Err(invalid("duplicate prism.hadamard sign width"));
                    }
                    offset += w;
                }
                if offset != values.len() {
                    return Err(invalid("prism.hadamard.sign_values length mismatch"));
                }
            }
            _ => return Err(invalid("unsupported prism.hadamard.sign_mode")),
        }
        let gdn_v_grouped = match gguf.metadata.get("prism.hadamard.gdn_v_grouped") {
            Some(Value::Bool(v)) => *v,
            None => false,
            _ => return Err(invalid("invalid prism.hadamard.gdn_v_grouped")),
        };
        let Some(Value::Strings(weight_list)) = gguf.metadata.get("prism.hadamard.weight_names")
        else {
            return Err(invalid("missing prism.hadamard.weight_names"));
        };
        if weight_list.is_empty() {
            return Err(invalid("prism.hadamard.weight_names is empty"));
        }
        let mut weight_names = HashSet::with_capacity(weight_list.len());
        for name in weight_list {
            if !weight_names.insert(name.clone()) {
                return Err(invalid(format!("duplicate prism.hadamard weight {name}")));
            }
        }
        let mut embd_inv = false;
        if let Some(val) = gguf.metadata.get("prism.hadamard.inverse_weight_names") {
            let Value::Strings(inv_names) = val else {
                return Err(invalid("invalid prism.hadamard.inverse_weight_names"));
            };
            for name in inv_names {
                if name != "token_embd.weight" {
                    return Err(invalid(format!(
                        "unsupported prism.hadamard inverse weight {name}"
                    )));
                }
                embd_inv = true;
            }
        }
        if tied_output && !embd_inv {
            return Err(invalid(
                "prism.hadamard.tied_output requires token_embd.weight in inverse_weight_names",
            ));
        }
        let output_rot = tied_output || weight_names.contains("output.weight");
        Ok(Some((
            Self {
                block_size,
                signs,
                gdn_v_grouped,
                embd_inv,
                output_rot,
            },
            weight_names,
        )))
    }

    fn validate_width(&self, width: usize, name: &str) -> Result<()> {
        if width % self.block_size != 0 {
            return Err(invalid(format!(
                "prism.hadamard block_size {} does not divide width {width} of {name}",
                self.block_size
            )));
        }
        if !self.signs.is_empty() && !self.signs.contains_key(&width) {
            return Err(invalid(format!(
                "prism.hadamard missing sign vector of width {width} for {name}"
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn apply_embd_inverse(&self, data: &mut [f32], width: usize) {
        if !self.embd_inv {
            return;
        }
        let signs = self.signs.get(&width).map(Vec::as_slice);
        for row in data.chunks_exact_mut(width) {
            fwht_blocks_in_place(row, self.block_size);
            if let Some(s) = signs {
                for (v, &sg) in row.iter_mut().zip(s) {
                    *v *= sg;
                }
            }
        }
    }

    #[inline]
    pub fn transform_input(
        &self,
        src: &[f32],
        dst: &mut [f32],
        width: usize,
        gdn_perm: Option<(usize, usize, usize)>,
    ) {
        let signs = self.signs.get(&width).map(Vec::as_slice);
        for (s_row, d_row) in src.chunks_exact(width).zip(dst.chunks_exact_mut(width)) {
            if let Some((hd, nk, rep)) = gdn_perm
                && rep > 1
            {
                for r in 0..rep {
                    for k in 0..nk {
                        let s_off = (r * nk + k) * hd;
                        let d_off = (k * rep + r) * hd;
                        d_row[d_off..d_off + hd].copy_from_slice(&s_row[s_off..s_off + hd]);
                    }
                }
            } else {
                d_row.copy_from_slice(s_row);
            }
            if let Some(s) = signs {
                for (v, &sg) in d_row.iter_mut().zip(s) {
                    *v *= sg;
                }
            }
            fwht_blocks_in_place(d_row, self.block_size);
        }
    }
}

#[inline]
pub(crate) fn fwht_blocks_in_place(row: &mut [f32], block_size: usize) {
    let scale = (block_size as f32).sqrt().recip();
    for block in row.chunks_exact_mut(block_size) {
        let mut len = 1usize;
        while len < block_size {
            for start in (0..block_size).step_by(2 * len) {
                let (left, right) = block[start..start + 2 * len].split_at_mut(len);
                for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                    let u = *a;
                    let v = *b;
                    *a = u + v;
                    *b = u - v;
                }
            }
            len <<= 1;
        }
        for v in block.iter_mut() {
            *v *= scale;
        }
    }
}

pub(crate) struct Dense {
    pub(crate) qg: Tensor,
    pub(crate) k: Tensor,
    pub(crate) v: Tensor,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
    pub(crate) output: Tensor,
    pub(crate) qg_rot: bool,
    pub(crate) k_rot: bool,
    pub(crate) v_rot: bool,
    pub(crate) output_rot: bool,
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
}

pub(crate) struct Delta {
    pub(crate) qkv: Tensor,
    pub(crate) z: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) alpha: Tensor,
    pub(crate) dt: Tensor,
    pub(crate) decay: Tensor,
    pub(crate) conv: Tensor,
    pub(crate) norm: Tensor,
    pub(crate) output: Tensor,
    pub(crate) qkv_rot: bool,
    pub(crate) z_rot: bool,
    pub(crate) beta_rot: bool,
    pub(crate) alpha_rot: bool,
    pub(crate) output_rot: bool,
    pub(crate) history: Vec<f32>,
    pub(crate) state: Vec<f32>,
}

pub(crate) enum Attention {
    Dense(Dense),
    Delta(Delta),
}

pub(crate) enum Qwen35MoeExperts {
    FusedGateUp(Tensor),
    Split { gate: Tensor, up: Tensor },
}

pub(crate) struct Qwen35SharedExpert {
    pub(crate) gate_inp: Tensor,
    pub(crate) gate: Tensor,
    pub(crate) up: Tensor,
    pub(crate) down: Tensor,
}

pub(crate) struct Qwen35MoeFfn {
    pub(crate) router: Tensor,
    pub(crate) experts: Qwen35MoeExperts,
    pub(crate) down_exps: Tensor,
    pub(crate) shared: Option<Qwen35SharedExpert>,
}

pub(crate) enum LayerFfn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        gate_rot: bool,
        up_rot: bool,
        down_rot: bool,
    },
    Moe(Qwen35MoeFfn),
}

pub(crate) struct Layer {
    pub(crate) attention: Attention,
    pub(crate) input_norm: Tensor,
    pub(crate) ffn_norm: Tensor,
    pub(crate) ffn: LayerFfn,
}

pub(crate) struct Qwen35 {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub(crate) params: Qwen35Params,
    pub(crate) width: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) epsilon: f32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) base: f32,
    pub(crate) hadamard: Option<HadamardSpec>,
    pub(crate) embedding: Tensor,
    pub(crate) output_norm: Tensor,
    pub(crate) output: Option<Tensor>,
    pub(crate) layers: Vec<Layer>,
}

impl Qwen35 {
    pub fn load(mut gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        let arch = gguf.text("general.architecture")?.to_owned();
        if !matches!(arch.as_str(), "qwen35" | "qwen35moe") {
            return Err(invalid(format!("expected qwen35/qwen35moe, got {arch}")));
        }
        let is_moe = arch == "qwen35moe";
        let integer = |key: &str| gguf.integer(&format!("{arch}.{key}"));
        let opt_integer = |key: &str| -> Result<Option<usize>> {
            let full = format!("{arch}.{key}");
            if gguf.metadata.contains_key(&full) {
                gguf.integer(&full).map(Some)
            } else {
                Ok(None)
            }
        };
        for key in [
            "attention.sliding_window",
            "attention.scale",
            "rope.scaling.type",
            "rope.scaling.factor",
            "rope.scaling.attn_factor",
            "rope.scale_linear",
        ] {
            if gguf.metadata.contains_key(&format!("{arch}.{key}")) {
                return Err(invalid(format!("unsupported {arch}.{key}")));
            }
        }
        let causal = match gguf.metadata.get(&format!("{arch}.attention.causal")) {
            None | Some(Value::Bool(true)) => true,
            Some(Value::Bool(false)) => false,
            _ => return Err(invalid(format!("invalid {arch}.attention.causal"))),
        };
        let raw_blocks = integer("block_count")?;
        let nextn = opt_integer("nextn_predict_layers")?.unwrap_or(0);
        if raw_blocks == 0 || nextn >= raw_blocks {
            return Err(invalid(format!(
                "invalid {arch} block_count or nextn_predict_layers"
            )));
        }
        let count = raw_blocks - nextn;
        let is_recurrent: Vec<bool> = match gguf
            .metadata
            .get(&format!("{arch}.attention.recurrent_layers"))
        {
            Some(Value::Bools(vec)) if vec.len() == raw_blocks || vec.len() == count => {
                vec[..count].to_vec()
            }
            Some(_) => return Err(invalid(format!("invalid {arch}.attention.recurrent_layers"))),
            None => {
                let interval = opt_integer("full_attention_interval")?.unwrap_or(4);
                if interval == 0 {
                    return Err(invalid(format!("invalid {arch}.full_attention_interval")));
                }
                (0..count).map(|i| (i + 1) % interval != 0).collect()
            }
        };

        let context = config.context_tokens as usize;
        if context == 0 || context > integer("context_length")? {
            return Err(invalid(format!("invalid {arch} context")));
        }
        let width = integer("embedding_length")?;
        let (hidden, n_expert, n_expert_used, n_ff_exp, n_ff_shexp, expert_weights_scale) =
            if is_moe {
                let n_expert = integer("expert_count")?;
                let n_expert_used = integer("expert_used_count")?;
                if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
                    return Err(invalid("invalid qwen35moe expert_count or expert_used_count"));
                }
                let n_ff_opt = opt_integer("feed_forward_length")?.unwrap_or(0);
                let exp_ff_key = format!("{arch}.expert_feed_forward_length");
                let n_ff_exp = match gguf.metadata.get(&exp_ff_key) {
                    Some(Value::Integer(v)) => usize::try_from(*v)
                        .map_err(|_| invalid("qwen35moe expert_feed_forward_length overflow"))?,
                    Some(Value::Integers(vals)) if !vals.is_empty() => {
                        let first = vals[0] as usize;
                        if vals[..vals.len().min(count)].iter().any(|&v| v as usize != first) {
                            return Err(invalid(
                                "non-uniform qwen35moe expert_feed_forward_length is unsupported",
                            ));
                        }
                        first
                    }
                    None => n_ff_opt / n_expert_used,
                    _ => return Err(invalid("invalid qwen35moe.expert_feed_forward_length")),
                };
                if n_ff_exp == 0 {
                    return Err(invalid("qwen35moe expert_feed_forward_length must be > 0"));
                }
                let n_ff_shexp = opt_integer("expert_shared_feed_forward_length")?.unwrap_or(n_ff_opt);
                let expert_weights_scale =
                    match gguf.metadata.get(&format!("{arch}.expert_weights_scale")) {
                        None => 1.0,
                        Some(Value::Float(v)) if *v == 0.0 => 1.0,
                        Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => *v,
                        _ => return Err(invalid("invalid qwen35moe.expert_weights_scale")),
                    };
                (
                    n_ff_shexp.max(n_ff_exp),
                    n_expert,
                    n_expert_used,
                    n_ff_exp,
                    n_ff_shexp,
                    expert_weights_scale,
                )
            } else {
                let hidden = integer("feed_forward_length")?;
                if hidden == 0 {
                    return Err(invalid("qwen35 feed_forward_length must be > 0"));
                }
                (hidden, 0, 0, 0, 0, 1.0)
            };
        let heads = integer("attention.head_count")?;
        let kv_heads = integer("attention.head_count_kv")?;
        let head_dim = integer("attention.key_length")?;
        let val_dim = integer("attention.value_length")?;
        let rotary_dim = integer("rope.dimension_count")?;
        if width == 0
            || hidden == 0
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || head_dim == 0
            || head_dim != val_dim
            || head_dim % 2 != 0
            || rotary_dim == 0
            || rotary_dim > head_dim
            || rotary_dim % 2 != 0
        {
            return Err(invalid(format!("invalid {arch} dimensions or rotary layout")));
        }
        match gguf.metadata.get(&format!("{arch}.rope.dimension_sections")) {
            None => {}
            Some(Value::Integers(values)) if !values.is_empty() && values.len() <= 4 => {
                let total_pairs: usize = values.iter().map(|&v| v as usize).sum();
                if 2 * total_pairs != rotary_dim {
                    return Err(invalid(format!(
                        "{arch}.rope.dimension_sections mismatch with rope.dimension_count"
                    )));
                }
            }
            _ => return Err(invalid(format!("invalid {arch}.rope.dimension_sections"))),
        }

        let any_recurrent = is_recurrent.iter().any(|&b| b);
        let (kernel, state_dim, k_heads, v_heads, inner) = if any_recurrent {
            let kernel = integer("ssm.conv_kernel")?;
            let state_dim = integer("ssm.state_size")?;
            let k_heads = integer("ssm.group_count")?;
            let v_heads = integer("ssm.time_step_rank")?;
            let inner = integer("ssm.inner_size")?;
            if kernel < 2
                || state_dim == 0
                || k_heads == 0
                || v_heads < k_heads
                || v_heads % k_heads != 0
                || inner != v_heads.saturating_mul(state_dim)
            {
                return Err(invalid(format!("invalid {arch} Gated-DeltaNet SSM dimensions")));
            }
            (kernel, state_dim, k_heads, v_heads, inner)
        } else {
            (4, 128, 16, 16, 2048)
        };
        let d_qk = k_heads * state_dim;
        let channels = 2 * d_qk + inner;

        let epsilon = gguf.float(&format!("{arch}.attention.layer_norm_rms_epsilon"))?;
        let base = gguf.float(&format!("{arch}.rope.freq_base"))?;
        if !epsilon.is_finite() || epsilon <= 0.0 || !base.is_finite() || base <= 0.0 {
            return Err(invalid(format!("invalid {arch} epsilon or rotary base")));
        }
        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(tokens))
                if !tokens.is_empty() && tokens.len() <= i32::MAX as usize =>
            {
                tokens.len()
            }
            _ => return Err(invalid(format!("invalid {arch} vocabulary"))),
        };
        let readout_marker_token_id = match opt_integer("decision.readout_marker_token_id")? {
            Some(id) if id < vocab => Some(id as i32),
            Some(_) => {
                return Err(invalid(format!(
                    "{arch} decision.readout_marker_token_id exceeds vocabulary"
                )));
            }
            None => None,
        };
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
        if let Some(Value::Integer(eot)) = gguf.metadata.get("tokenizer.ggml.eot_token_id")
            && (*eot as usize) < vocab
            && !eog.contains(&(*eot as i32))
        {
            eog.push(*eot as i32);
        }
        if let (Some(Value::Strings(tokens)), Some(Value::Integers(types))) = (
            gguf.metadata.get("tokenizer.ggml.tokens"),
            gguf.metadata.get("tokenizer.ggml.token_type"),
        ) {
            for (id, (text, kind)) in tokens.iter().zip(types).enumerate() {
                if id != eos
                    && *kind == 3
                    && matches!(
                        text.as_str(),
                        "<|endoftext|>"
                            | "<|im_end|>"
                            | "<|fim_pad|>"
                            | "<|repo_name|>"
                            | "<|file_sep|>"
                    )
                {
                    eog.push(id as i32);
                }
            }
        }

        let mut hadamard_parsed = HadamardSpec::from_gguf(&gguf)?;
        if is_moe && hadamard_parsed.is_some() {
            return Err(invalid("prism.hadamard is not supported on qwen35moe"));
        }
        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);
        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let output_norm = gguf.tensor("output_norm.weight", &[width])?;
        let output = if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };
        if let Some((ref hdmd, ref mut wn)) = hadamard_parsed {
            if hdmd.embd_inv {
                hdmd.validate_width(width, "token_embd.weight")?;
            }
            if hdmd.output_rot {
                hdmd.validate_width(width, "output.weight")?;
                wn.remove("output.weight");
            }
        }

        let cache_len = context
            .checked_mul(kv_heads * head_dim)
            .ok_or_else(|| invalid("qwen35 KV capacity overflow"))?;
        let d_attn = heads * head_dim;
        let mut take_rot = |full_name: &str, in_width: usize| -> Result<bool> {
            let Some((ref hdmd, ref mut wn)) = hadamard_parsed else {
                return Ok(false);
            };
            if wn.remove(full_name) {
                hdmd.validate_width(in_width, full_name)?;
                Ok(true)
            } else {
                Ok(false)
            }
        };

        let mut layers = Vec::with_capacity(count);
        for (i, &recr) in is_recurrent.iter().enumerate() {
            let attention = if !recr {
                let qg_name = format!("blk.{i}.attn_q.weight");
                let k_name = format!("blk.{i}.attn_k.weight");
                let v_name = format!("blk.{i}.attn_v.weight");
                let o_name = format!("blk.{i}.attn_output.weight");
                let qg_rot = take_rot(&qg_name, width)?;
                let k_rot = take_rot(&k_name, width)?;
                let v_rot = take_rot(&v_name, width)?;
                let output_rot = take_rot(&o_name, d_attn)?;
                Attention::Dense(Dense {
                    qg: gguf.tensor(&qg_name, &[width, 2 * d_attn])?,
                    k: gguf.tensor(&k_name, &[width, kv_heads * head_dim])?,
                    v: gguf.tensor(&v_name, &[width, kv_heads * head_dim])?,
                    q_norm: gguf.tensor(&format!("blk.{i}.attn_q_norm.weight"), &[head_dim])?,
                    k_norm: gguf.tensor(&format!("blk.{i}.attn_k_norm.weight"), &[head_dim])?,
                    output: gguf.tensor(&o_name, &[d_attn, width])?,
                    qg_rot,
                    k_rot,
                    v_rot,
                    output_rot,
                    keys: vec![0.0; if host_state { cache_len } else { 0 }],
                    values: vec![0.0; if host_state { cache_len } else { 0 }],
                })
            } else {
                let qkv_name = format!("blk.{i}.attn_qkv.weight");
                let z_name = format!("blk.{i}.attn_gate.weight");
                let beta_name = format!("blk.{i}.ssm_beta.weight");
                let alpha_name = format!("blk.{i}.ssm_alpha.weight");
                let out_name = format!("blk.{i}.ssm_out.weight");
                let qkv_rot = take_rot(&qkv_name, width)?;
                let z_rot = take_rot(&z_name, width)?;
                let beta_rot = take_rot(&beta_name, width)?;
                let alpha_rot = take_rot(&alpha_name, width)?;
                let output_rot = take_rot(&out_name, inner)?;
                Attention::Delta(Delta {
                    qkv: gguf.tensor(&qkv_name, &[width, channels])?,
                    z: gguf.tensor(&z_name, &[width, inner])?,
                    beta: gguf.tensor(&beta_name, &[width, v_heads])?,
                    alpha: gguf.tensor(&alpha_name, &[width, v_heads])?,
                    dt: gguf.tensor(&format!("blk.{i}.ssm_dt.bias"), &[v_heads])?,
                    decay: gguf.tensor(&format!("blk.{i}.ssm_a"), &[v_heads])?,
                    conv: gguf
                        .tensor(&format!("blk.{i}.ssm_conv1d.weight"), &[kernel, channels])?,
                    norm: gguf.tensor(&format!("blk.{i}.ssm_norm.weight"), &[state_dim])?,
                    output: gguf.tensor(&out_name, &[inner, width])?,
                    qkv_rot,
                    z_rot,
                    beta_rot,
                    alpha_rot,
                    output_rot,
                    history: vec![
                        0.0;
                        if host_state {
                            channels * (kernel - 1)
                        } else {
                            0
                        }
                    ],
                    state: vec![
                        0.0;
                        if host_state {
                            v_heads * state_dim * state_dim
                        } else {
                            0
                        }
                    ],
                })
            };
            let ffn = if is_moe {
                let router = gguf.tensor(&format!("blk.{i}.ffn_gate_inp.weight"), &[width, n_expert])?;
                let fused_name = format!("blk.{i}.ffn_gate_up_exps.weight");
                let experts = if gguf.tensors.contains_key(&fused_name) {
                    Qwen35MoeExperts::FusedGateUp(gguf.tensor(
                        &fused_name,
                        &[width, 2 * n_ff_exp, n_expert],
                    )?)
                } else {
                    Qwen35MoeExperts::Split {
                        gate: gguf.tensor(
                            &format!("blk.{i}.ffn_gate_exps.weight"),
                            &[width, n_ff_exp, n_expert],
                        )?,
                        up: gguf.tensor(
                            &format!("blk.{i}.ffn_up_exps.weight"),
                            &[width, n_ff_exp, n_expert],
                        )?,
                    }
                };
                let down_exps = gguf.tensor(
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    &[n_ff_exp, width, n_expert],
                )?;
                let up_shexp_name = format!("blk.{i}.ffn_up_shexp.weight");
                let shared = if gguf.tensors.contains_key(&up_shexp_name) {
                    if n_ff_shexp == 0 {
                        return Err(invalid("qwen35moe shared expert present with zero n_ff_shexp"));
                    }
                    let gate_inp_name = format!("blk.{i}.ffn_gate_inp_shexp.weight");
                    let mut gate_inp = gguf
                        .tensors
                        .remove(&gate_inp_name)
                        .ok_or_else(|| invalid(format!("missing tensor {gate_inp_name}")))?;
                    if gate_inp.dims == [width] {
                        gate_inp.dims = vec![width, 1];
                    } else if gate_inp.dims != [width, 1] {
                        return Err(invalid(format!(
                            "{gate_inp_name}: expected [{width}] or [{width}, 1], got {:?}",
                            gate_inp.dims
                        )));
                    }
                    Some(Qwen35SharedExpert {
                        gate_inp,
                        gate: gguf.tensor(
                            &format!("blk.{i}.ffn_gate_shexp.weight"),
                            &[width, n_ff_shexp],
                        )?,
                        up: gguf.tensor(&up_shexp_name, &[width, n_ff_shexp])?,
                        down: gguf.tensor(
                            &format!("blk.{i}.ffn_down_shexp.weight"),
                            &[n_ff_shexp, width],
                        )?,
                    })
                } else {
                    None
                };
                LayerFfn::Moe(Qwen35MoeFfn {
                    router,
                    experts,
                    down_exps,
                    shared,
                })
            } else {
                let g_name = format!("blk.{i}.ffn_gate.weight");
                let u_name = format!("blk.{i}.ffn_up.weight");
                let d_name = format!("blk.{i}.ffn_down.weight");
                let gate_rot = take_rot(&g_name, width)?;
                let up_rot = take_rot(&u_name, width)?;
                let down_rot = take_rot(&d_name, hidden)?;
                LayerFfn::Dense {
                    gate: gguf.tensor(&g_name, &[width, hidden])?,
                    up: gguf.tensor(&u_name, &[width, hidden])?,
                    down: gguf.tensor(&d_name, &[hidden, width])?,
                    gate_rot,
                    up_rot,
                    down_rot,
                }
            };
            layers.push(Layer {
                attention,
                input_norm: gguf.tensor(&format!("blk.{i}.attn_norm.weight"), &[width])?,
                ffn_norm: gguf.tensor(&format!("blk.{i}.post_attention_norm.weight"), &[width])?,
                ffn,
            });
        }
        if nextn > 0 {
            gguf.tensors.remove("d2t");
            gguf.tensors.retain(|name, _| {
                let Some(rest) = name.strip_prefix("blk.") else {
                    return true;
                };
                let Some((idx_str, _)) = rest.split_once('.') else {
                    return true;
                };
                let Ok(idx) = idx_str.parse::<usize>() else {
                    return true;
                };
                !(count..raw_blocks).contains(&idx)
            });
            if let Some((_, ref mut wn)) = hadamard_parsed {
                wn.retain(|name| {
                    let Some(rest) = name.strip_prefix("blk.") else {
                        return true;
                    };
                    let Some((idx_str, _)) = rest.split_once('.') else {
                        return true;
                    };
                    let Ok(idx) = idx_str.parse::<usize>() else {
                        return true;
                    };
                    !(count..raw_blocks).contains(&idx)
                });
            }
        }
        if let Some((_, ref wn)) = hadamard_parsed
            && !wn.is_empty()
        {
            return Err(invalid("unmatched prism.hadamard.weight_names remain"));
        }
        if !gguf.tensors.is_empty() {
            return Err(invalid(format!("unsupported tensors remain in {arch} text model")));
        }
        let params = Qwen35Params {
            width,
            hidden,
            heads,
            kv_heads,
            head_dim,
            rotary_dim,
            k_heads,
            v_heads,
            state_dim,
            inner,
            d_qk,
            channels,
            kernel,
            epsilon,
            base,
            causal,
            readout_marker_token_id,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            expert_weights_scale,
        };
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
            width,
            epsilon,
            base,
            hadamard: hadamard_parsed.map(|(h, _)| h),
            embedding,
            output_norm,
            output,
            layers,
        })
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn allocated_weight_bytes(&self) -> u64 {
        let mut total = self.embedding.allocated_bytes()
            + self.output_norm.allocated_bytes()
            + self.output.as_ref().map_or(0, Tensor::allocated_bytes);
        for l in &self.layers {
            total += l.input_norm.allocated_bytes() + l.ffn_norm.allocated_bytes();
            match &l.ffn {
                LayerFfn::Dense { gate, up, down, .. } => {
                    total += gate.allocated_bytes() + up.allocated_bytes() + down.allocated_bytes();
                }
                LayerFfn::Moe(m) => {
                    total += m.router.allocated_bytes() + m.down_exps.allocated_bytes();
                    match &m.experts {
                        Qwen35MoeExperts::FusedGateUp(gu) => total += gu.allocated_bytes(),
                        Qwen35MoeExperts::Split { gate, up } => {
                            total += gate.allocated_bytes() + up.allocated_bytes();
                        }
                    }
                    if let Some(sh) = &m.shared {
                        total += sh.gate_inp.allocated_bytes()
                            + sh.gate.allocated_bytes()
                            + sh.up.allocated_bytes()
                            + sh.down.allocated_bytes();
                    }
                }
            }
            match &l.attention {
                Attention::Dense(d) => {
                    total += d.qg.allocated_bytes()
                        + d.k.allocated_bytes()
                        + d.v.allocated_bytes()
                        + d.q_norm.allocated_bytes()
                        + d.k_norm.allocated_bytes()
                        + d.output.allocated_bytes();
                }
                Attention::Delta(d) => {
                    total += d.qkv.allocated_bytes()
                        + d.z.allocated_bytes()
                        + d.beta.allocated_bytes()
                        + d.alpha.allocated_bytes()
                        + d.dt.allocated_bytes()
                        + d.decay.allocated_bytes()
                        + d.conv.allocated_bytes()
                        + d.norm.allocated_bytes()
                        + d.output.allocated_bytes();
                }
            }
        }
        total
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            if let Attention::Delta(delta) = &mut layer.attention {
                delta.history.fill(0.0);
                delta.state.fill(0.0);
            }
        }
    }

    pub fn step(&mut self, token: i32, pos: usize, logits: &mut [f32]) {
        self.evaluate_batch(&[token], pos, logits);
    }

    pub fn step_hidden(&mut self, token: i32, pos: usize, normalized: &mut [f32]) {
        self.evaluate_hidden_batch(&[token], pos, normalized);
    }

    pub fn evaluate_batch(&mut self, tokens: &[i32], pos: usize, logits: &mut [f32]) {
        let mut last_hidden = vec![0.0; self.width];
        self.evaluate_hidden_batch(tokens, pos, &mut last_hidden);
        self.project_logits(&last_hidden, logits);
    }

    pub fn evaluate_embeddings(&mut self, embeddings: &[f32], pos: usize, logits: &mut [f32]) {
        let n = embeddings.len() / self.width;
        let mut last_hidden = vec![0.0; self.width];
        self.evaluate_hidden_from_x(embeddings.to_vec(), None, n, pos, &mut last_hidden);
        self.project_logits(&last_hidden, logits);
    }

    fn project_logits(&self, last_hidden: &[f32], logits: &mut [f32]) {
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        if let Some(ref hdmd) = self.hadamard
            && hdmd.output_rot
        {
            let mut rot = vec![0.0; self.width];
            hdmd.transform_input(last_hidden, &mut rot, self.width, None);
            head.multiply_direct(&rot, 1, logits);
        } else {
            head.multiply_direct(last_hidden, 1, logits);
        }
    }

    pub fn evaluate_hidden_batch(&mut self, tokens: &[i32], pos: usize, last_hidden: &mut [f32]) {
        let p = self.params;
        let n = tokens.len();
        let mut x = vec![0.0; n * p.width];
        for (t, &tok) in tokens.iter().enumerate() {
            self.embedding
                .row(tok as usize, &mut x[t * p.width..(t + 1) * p.width]);
        }
        if let Some(ref hdmd) = self.hadamard {
            hdmd.apply_embd_inverse(&mut x, p.width);
        }
        self.evaluate_hidden_from_x(x, Some(tokens), n, pos, last_hidden);
    }

    fn evaluate_hidden_from_x(
        &mut self,
        mut x: Vec<f32>,
        tokens: Option<&[i32]>,
        n: usize,
        pos: usize,
        last_hidden: &mut [f32],
    ) {
        let p = self.params;
        let mut normalized = vec![0.0; n * p.width];
        let mut rot_buf = vec![
            0.0;
            if self.hadamard.is_some() {
                n * p.width.max(p.hidden).max(p.inner).max(p.heads * p.head_dim)
            } else {
                0
            }
        ];
        let mut projected = vec![0.0; n * p.width];
        let mut gate = vec![0.0; n * p.hidden];
        let mut up = vec![0.0; n * p.hidden];

        let hdmd_ref = self.hadamard.as_ref();
        for layer in &mut self.layers {
            norm_rows(&x, &layer.input_norm, p.width, p.epsilon, &mut normalized);
            match &mut layer.attention {
                Attention::Dense(attn) => {
                    attn.eval_batch(
                        &normalized,
                        n,
                        pos,
                        &p,
                        hdmd_ref,
                        &mut rot_buf,
                        &mut projected,
                    );
                }
                Attention::Delta(attn) => {
                    attn.eval_batch(&normalized, n, &p, hdmd_ref, &mut rot_buf, &mut projected);
                }
            }
            for (xv, &yv) in x.iter_mut().zip(&projected) {
                *xv += yv;
            }
            norm_rows(&x, &layer.ffn_norm, p.width, p.epsilon, &mut normalized);
            match &layer.ffn {
                LayerFfn::Dense {
                    gate: gate_t,
                    up: up_t,
                    down: down_t,
                    gate_rot,
                    up_rot,
                    down_rot,
                } => {
                    if let Some(hdmd) = hdmd_ref
                        && (*gate_rot || *up_rot)
                    {
                        hdmd.transform_input(&normalized, &mut rot_buf[..n * p.width], p.width, None);
                        let g_in = if *gate_rot {
                            &rot_buf[..n * p.width]
                        } else {
                            &normalized[..]
                        };
                        let u_in = if *up_rot {
                            &rot_buf[..n * p.width]
                        } else {
                            &normalized[..]
                        };
                        if gate_rot == up_rot {
                            Tensor::multiply_pair(gate_t, up_t, g_in, n, &mut gate, &mut up);
                        } else {
                            gate_t.multiply_direct(g_in, n, &mut gate);
                            up_t.multiply_direct(u_in, n, &mut up);
                        }
                    } else {
                        Tensor::multiply_pair(gate_t, up_t, &normalized, n, &mut gate, &mut up);
                    }
                    for (g, &u) in gate.iter_mut().zip(&up) {
                        *g = silu(*g) * u;
                    }
                    if let Some(hdmd) = hdmd_ref
                        && *down_rot
                    {
                        hdmd.transform_input(&gate, &mut rot_buf[..n * p.hidden], p.hidden, None);
                        down_t.multiply_direct(&rot_buf[..n * p.hidden], n, &mut projected);
                    } else {
                        down_t.multiply_direct(&gate, n, &mut projected);
                    }
                }
                LayerFfn::Moe(moe) => {
                    let n_exp = p.n_expert;
                    let k_used = p.n_expert_used;
                    let n_ff_exp = p.n_ff_exp;
                    let mut router_logits = vec![0.0f32; n * n_exp];
                    moe.router.multiply_direct(&normalized, n, &mut router_logits);
                    projected.fill(0.0);

                    let mut probs = vec![0.0f32; n_exp];
                    let mut ids: Vec<usize> = (0..n_exp).collect();
                    let mut selected = Vec::with_capacity(k_used);
                    let mut acts = vec![0.0f32; k_used * n_ff_exp];
                    let mut ups = vec![0.0f32; k_used * n_ff_exp];
                    let mut downs = vec![0.0f32; k_used * p.width];

                    for t in 0..n {
                        let tok_in = &normalized[t * p.width..(t + 1) * p.width];
                        let row_logits = &router_logits[t * n_exp..(t + 1) * n_exp];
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

                        for (idx, val) in ids.iter_mut().enumerate() {
                            *val = idx;
                        }
                        ids.sort_unstable_by(|&a, &b| {
                            probs[b]
                                .partial_cmp(&probs[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then(a.cmp(&b))
                        });
                        selected.clear();
                        let mut sum_sel = 0.0f32;
                        for &eid in &ids[..k_used] {
                            sum_sel += probs[eid];
                        }
                        let norm_scale =
                            p.expert_weights_scale / sum_sel.max(6.103_515_625e-5_f32);
                        for &eid in &ids[..k_used] {
                            selected.push((eid, probs[eid] * norm_scale));
                        }

                        match &moe.experts {
                            Qwen35MoeExperts::FusedGateUp(gu) => {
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
                            Qwen35MoeExperts::Split { gate: ge, up: ue } => {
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
                        let dst = &mut projected[t * p.width..(t + 1) * p.width];
                        for (slot, &(_, w_prob)) in selected.iter().enumerate() {
                            for (acc, &dv) in
                                dst.iter_mut().zip(&downs[slot * p.width..(slot + 1) * p.width])
                            {
                                *acc += w_prob * dv;
                            }
                        }
                    }

                    if let Some(sh) = &moe.shared {
                        let sh_len = n * p.n_ff_shexp;
                        Tensor::multiply_pair(
                            &sh.gate,
                            &sh.up,
                            &normalized,
                            n,
                            &mut gate[..sh_len],
                            &mut up[..sh_len],
                        );
                        for (g, &u) in gate[..sh_len].iter_mut().zip(&up[..sh_len]) {
                            *g = silu(*g) * u;
                        }
                        let mut sh_out = vec![0.0f32; n * p.width];
                        sh.down.multiply_direct(&gate[..sh_len], n, &mut sh_out);
                        let mut sh_gate_logits = vec![0.0f32; n];
                        sh.gate_inp
                            .multiply_direct(&normalized, n, &mut sh_gate_logits);
                        for t in 0..n {
                            let sg = sigmoid(sh_gate_logits[t]);
                            for (dst, &sv) in projected[t * p.width..(t + 1) * p.width]
                                .iter_mut()
                                .zip(&sh_out[t * p.width..(t + 1) * p.width])
                            {
                                *dst += sg * sv;
                            }
                        }
                    }
                }
            }
            for (xv, &yv) in x.iter_mut().zip(&projected) {
                *xv += yv;
            }
        }
        let readout_idx = p
            .readout_marker_token_id
            .and_then(|marker| tokens.and_then(|ts| ts.iter().rposition(|&t| t == marker)))
            .unwrap_or(n - 1);
        let last_row = &x[readout_idx * p.width..(readout_idx + 1) * p.width];
        norm(last_row, &self.output_norm, p.epsilon, last_hidden);
    }
}

fn norm_rows(input: &[f32], weights: &Tensor, width: usize, epsilon: f32, output: &mut [f32]) {
    if input.len() == width {
        norm(input, weights, epsilon, output);
    } else {
        output
            .par_chunks_exact_mut(width)
            .zip(input.par_chunks_exact(width))
            .for_each(|(out, inp)| norm(inp, weights, epsilon, out));
    }
}

fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

impl Dense {
    #[allow(clippy::too_many_arguments)]
    fn eval_batch(
        &mut self,
        input: &[f32],
        n: usize,
        pos: usize,
        p: &Qwen35Params,
        hdmd: Option<&HadamardSpec>,
        rot_buf: &mut [f32],
        output: &mut [f32],
    ) {
        let d_attn = p.heads * p.head_dim;
        let kv_width = p.kv_heads * p.head_dim;
        let mut qg = vec![0.0; n * 2 * d_attn];
        let mut q = vec![0.0; n * d_attn];
        let mut k_raw = vec![0.0; n * kv_width];
        let mut v_raw = vec![0.0; n * kv_width];

        if let Some(h) = hdmd
            && (self.qg_rot || self.k_rot || self.v_rot)
        {
            h.transform_input(input, &mut rot_buf[..n * p.width], p.width, None);
            let qg_in = if self.qg_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            let k_in = if self.k_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            let v_in = if self.v_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            if self.qg_rot && self.k_rot && self.v_rot {
                Tensor::multiply_qkv(
                    &self.qg, &self.k, &self.v, qg_in, n, &mut qg, &mut k_raw, &mut v_raw,
                );
            } else {
                self.qg.multiply_direct(qg_in, n, &mut qg);
                self.k.multiply_direct(k_in, n, &mut k_raw);
                self.v.multiply_direct(v_in, n, &mut v_raw);
            }
        } else {
            Tensor::multiply_qkv(
                &self.qg, &self.k, &self.v, input, n, &mut qg, &mut k_raw, &mut v_raw,
            );
        }

        let mut k_normed = vec![0.0; kv_width];
        for t in 0..n {
            let cur_pos = pos + t;
            let qg_tok = &qg[t * 2 * d_attn..(t + 1) * 2 * d_attn];
            let q_tok = &mut q[t * d_attn..(t + 1) * d_attn];
            for (dst, src) in q_tok
                .chunks_exact_mut(p.head_dim)
                .zip(qg_tok.chunks_exact(2 * p.head_dim))
            {
                norm(&src[..p.head_dim], &self.q_norm, p.epsilon, dst);
                rotary(&mut dst[..p.rotary_dim], p.rotary_dim, cur_pos, p.base, true);
            }
            let k_src = &k_raw[t * kv_width..(t + 1) * kv_width];
            for (dst, src) in k_normed
                .chunks_exact_mut(p.head_dim)
                .zip(k_src.chunks_exact(p.head_dim))
            {
                norm(src, &self.k_norm, p.epsilon, dst);
                rotary(&mut dst[..p.rotary_dim], p.rotary_dim, cur_pos, p.base, true);
            }
            self.keys[cur_pos * kv_width..(cur_pos + 1) * kv_width].copy_from_slice(&k_normed);
            self.values[cur_pos * kv_width..(cur_pos + 1) * kv_width]
                .copy_from_slice(&v_raw[t * kv_width..(t + 1) * kv_width]);
        }

        let mut attended = vec![0.0; n * d_attn];
        let divisor = (p.head_dim as f32).sqrt();
        if n > 1 {
            let keys_ref = &self.keys;
            let values_ref = &self.values;
            attended
                .par_chunks_exact_mut(d_attn)
                .zip(q.par_chunks_exact(d_attn))
                .enumerate()
                .for_each(|(t, (att_tok, q_tok))| {
                    let count = if p.causal { pos + t + 1 } else { pos + n };
                    let mut scores = vec![0.0; count];
                    attend_with_divisor(
                        q_tok,
                        keys_ref,
                        values_ref,
                        p.heads,
                        p.kv_heads,
                        p.head_dim,
                        count,
                        divisor,
                        0.0,
                        0.0,
                        att_tok,
                        &mut scores,
                    );
                });
        } else {
            let count = pos + 1;
            let mut scores = vec![0.0; count];
            attend_with_divisor(
                &q,
                &self.keys,
                &self.values,
                p.heads,
                p.kv_heads,
                p.head_dim,
                count,
                divisor,
                0.0,
                0.0,
                &mut attended,
                &mut scores,
            );
        }

        for (att_tok, qg_tok) in attended
            .chunks_exact_mut(d_attn)
            .zip(qg.chunks_exact(2 * d_attn))
        {
            for (dst, src) in att_tok
                .chunks_exact_mut(p.head_dim)
                .zip(qg_tok.chunks_exact(2 * p.head_dim))
            {
                for (x, g) in dst.iter_mut().zip(&src[p.head_dim..]) {
                    *x *= sigmoid(*g);
                }
            }
        }

        if let Some(h) = hdmd
            && self.output_rot
        {
            h.transform_input(&attended, &mut rot_buf[..n * d_attn], d_attn, None);
            self.output
                .multiply_direct(&rot_buf[..n * d_attn], n, output);
        } else {
            self.output.multiply_direct(&attended, n, output);
        }
    }
}

impl Delta {
    fn eval_batch(
        &mut self,
        input: &[f32],
        n: usize,
        p: &Qwen35Params,
        hdmd: Option<&HadamardSpec>,
        rot_buf: &mut [f32],
        output: &mut [f32],
    ) {
        let mut qkv_all = vec![0.0; n * p.channels];
        let mut z_all = vec![0.0; n * p.inner];
        let mut alpha_all = vec![0.0; n * p.v_heads];
        let mut beta_all = vec![0.0; n * p.v_heads];

        if let Some(h) = hdmd
            && (self.qkv_rot || self.z_rot || self.alpha_rot || self.beta_rot)
        {
            h.transform_input(input, &mut rot_buf[..n * p.width], p.width, None);
            let qkv_in = if self.qkv_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            let z_in = if self.z_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            let a_in = if self.alpha_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            let b_in = if self.beta_rot {
                &rot_buf[..n * p.width]
            } else {
                input
            };
            if self.qkv_rot == self.z_rot {
                Tensor::multiply_pair(&self.qkv, &self.z, qkv_in, n, &mut qkv_all, &mut z_all);
            } else {
                self.qkv.multiply_direct(qkv_in, n, &mut qkv_all);
                self.z.multiply_direct(z_in, n, &mut z_all);
            }
            if self.alpha_rot == self.beta_rot {
                Tensor::multiply_pair(&self.alpha, &self.beta, a_in, n, &mut alpha_all, &mut beta_all);
            } else {
                self.alpha.multiply_direct(a_in, n, &mut alpha_all);
                self.beta.multiply_direct(b_in, n, &mut beta_all);
            }
        } else {
            Tensor::multiply_pair(&self.qkv, &self.z, input, n, &mut qkv_all, &mut z_all);
            Tensor::multiply_pair(
                &self.alpha,
                &self.beta,
                input,
                n,
                &mut alpha_all,
                &mut beta_all,
            );
        }

        let conv_w = self.conv.floats();
        let dt_b = self.dt.floats();
        let decay_a = self.decay.floats();
        let inv_sqrt_s = (p.state_dim as f32).sqrt().recip();
        let mut out_all = vec![0.0; n * p.inner];
        let mut mixed = vec![0.0; p.state_dim];

        for t in 0..n {
            let qkv = &mut qkv_all[t * p.channels..(t + 1) * p.channels];
            let z = &z_all[t * p.inner..(t + 1) * p.inner];
            let alpha = &alpha_all[t * p.v_heads..(t + 1) * p.v_heads];
            let beta = &beta_all[t * p.v_heads..(t + 1) * p.v_heads];
            let out = &mut out_all[t * p.inner..(t + 1) * p.inner];

            for ((x, history), filter) in qkv
                .iter_mut()
                .zip(self.history.chunks_exact_mut(p.kernel - 1))
                .zip(conv_w.chunks_exact(p.kernel))
            {
                let sum = dot(history, &filter[..p.kernel - 1]) + *x * filter[p.kernel - 1];
                history.rotate_left(1);
                history[p.kernel - 2] = *x;
                *x = silu(sum);
            }
            for head in qkv[..2 * p.d_qk].chunks_exact_mut(p.state_dim) {
                let scale = (dot(head, head) + p.epsilon).sqrt().recip();
                head.iter_mut().for_each(|x| *x *= scale);
            }

            for (h, state) in self
                .state
                .chunks_exact_mut(p.state_dim * p.state_dim)
                .enumerate()
            {
                let kh = h % p.k_heads;
                let qk_range = kh * p.state_dim..(kh + 1) * p.state_dim;
                let v_range = h * p.state_dim..(h + 1) * p.state_dim;
                let q = &qkv[qk_range.clone()];
                let k = &qkv[p.d_qk..][qk_range];
                let v = &qkv[2 * p.d_qk..][v_range.clone()];
                let a = alpha[h] + dt_b[h];
                let softplus = if a > 20.0 { a } else { a.exp().ln_1p() };
                let decay = (softplus * decay_a[h]).exp();
                let beta_h = sigmoid(beta[h]);
                for (j, row) in state.chunks_exact_mut(p.state_dim).enumerate() {
                    row.iter_mut().for_each(|x| *x *= decay);
                    let delta = (v[j] - dot(row, k)) * beta_h;
                    for (x, &kv) in row.iter_mut().zip(k) {
                        *x += delta * kv;
                    }
                    mixed[j] = dot(row, q) * inv_sqrt_s;
                }
                norm(&mixed, &self.norm, p.epsilon, &mut out[v_range.clone()]);
                for (x, &zv) in out[v_range].iter_mut().zip(&z[h * p.state_dim..(h + 1) * p.state_dim]) {
                    *x *= silu(zv);
                }
            }
        }

        if let Some(h) = hdmd
            && self.output_rot
        {
            let gdn_perm = h
                .gdn_v_grouped
                .then_some((p.state_dim, p.k_heads, p.v_heads / p.k_heads));
            h.transform_input(&out_all, &mut rot_buf[..n * p.inner], p.inner, gdn_perm);
            self.output
                .multiply_direct(&rot_buf[..n * p.inner], n, output);
        } else {
            self.output.multiply_direct(&out_all, n, output);
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
