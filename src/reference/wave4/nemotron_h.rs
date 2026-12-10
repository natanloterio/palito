//! Native CPU reference for `nemotron_h` / `nemotron_h_moe` (`nemotron-3.5-lightning:30b`).
//!
//! Heterogeneous per-layer block dispatch (`nemotron-h.cpp`):
//! - `is_recr = head_count_kv[il] == 0 && feed_forward_length[il] == 0`: Mamba-2 SSM mixer
//!   (`mamba-base.cpp::build_mamba2_layer` + `ssm-scan.cu::ssm_scan_f32_group`)
//! - `feed_forward_length[il] == 0`: NoPE GQA self-attention (`1 / sqrt(head_dim)`)
//! - `feed_forward_length[il] > 0`: `ReLU^2` MoE (`sigmoid(logits) + exp_probs_b.bias` top-k,
//!   unbiased normalized sigmoid weights * `expert_weights_scale`, + un-gated `ReLU^2` shared
//!   expert) or dense `ReLU^2` FFN.
//! - Trailing `nextn_predict_layers` MTP blocks are cleanly skipped.

use super::collect_wave4_eog;
use crate::{
    Config, Result,
    backend::{Capabilities, ModelInfo},
    cpu::{attend_with_divisor, norm},
    gguf::{Gguf, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use rayon::prelude::*;

#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct NemotronHParams {
    pub arch: String,
    pub layers: usize,
    pub vocab: usize,
    pub width: usize,
    pub epsilon: f32,
    pub heads: usize,
    pub kv_heads_max: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub d_inner: usize,
    pub d_state: usize,
    pub n_ssm_head: usize,
    pub n_group: usize,
    pub n_expert: usize,
    pub n_expert_used_max: usize,
    pub n_ff_exp_max: usize,
    pub n_ff_shexp: usize,
    pub n_ff_dense_max: usize,
    pub moe_latent_size: usize,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
}

impl NemotronHParams {
    #[inline]
    pub fn ssm_conv_dim(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }

    #[inline]
    pub fn ssm_in_proj_dim(&self) -> usize {
        self.d_inner + self.ssm_conv_dim() + self.n_ssm_head
    }

    #[inline]
    pub fn ssm_head_dim(&self) -> usize {
        self.d_inner / self.n_ssm_head.max(1)
    }

    #[inline]
    pub fn ssm_group_dim(&self) -> usize {
        self.d_inner / self.n_group.max(1)
    }
}

pub(crate) struct NemotronMamba2 {
    pub ssm_in: Tensor,
    pub conv1d_w: Vec<f32>,
    pub conv1d_b: Option<Vec<f32>>,
    pub dt_bias: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub ssm_d: Vec<f32>,
    pub ssm_norm: Tensor,
    pub ssm_out: Tensor,
    pub conv_hist: Vec<f32>,
    pub ssm_state: Vec<f32>,
}

pub(crate) struct NemotronAttn {
    pub heads: usize,
    pub kv_heads: usize,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub wq_b: Option<Vec<f32>>,
    pub wk_b: Option<Vec<f32>>,
    pub wv_b: Option<Vec<f32>>,
    pub wo_b: Option<Vec<f32>>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

pub(crate) struct NemotronMoe {
    pub n_expert_layer: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub router: Tensor,
    pub exp_probs_bias: Option<Vec<f32>>,
    pub latent_down: Option<Tensor>,
    pub latent_up: Option<Tensor>,
    pub up_exps: Tensor,
    pub down_exps: Tensor,
    pub shared_up: Option<Tensor>,
    pub shared_down: Option<Tensor>,
}

pub(crate) struct NemotronDenseFfn {
    pub n_ff: usize,
    pub up: Tensor,
    pub down: Tensor,
    pub up_b: Option<Vec<f32>>,
    pub down_b: Option<Vec<f32>>,
}

pub(crate) enum NemotronBlock {
    Mamba2(NemotronMamba2),
    Attention(NemotronAttn),
    Moe(NemotronMoe),
    DenseFfn(NemotronDenseFfn),
}

pub(crate) struct NemotronLayer {
    pub norm: Tensor,
    pub block: NemotronBlock,
}

pub(crate) struct NemotronH {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub(crate) params: NemotronHParams,
    pub(crate) embedding: Tensor,
    pub(crate) output_norm: Tensor,
    pub(crate) output: Option<Tensor>,
    pub(crate) layers: Vec<NemotronLayer>,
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
fn relu_sqr(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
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

fn read_u32_or_arr(
    gguf: &Gguf,
    key: &str,
    len: usize,
    default_val: Option<usize>,
) -> Result<Vec<usize>> {
    match gguf.metadata.get(key) {
        Some(Value::Integer(v)) => Ok(vec![*v as usize; len]),
        Some(Value::Integers(arr)) => {
            if arr.len() < len {
                return Err(invalid(format!(
                    "{key}: expected at least {len} entries, got {}",
                    arr.len()
                )));
            }
            Ok(arr[..len].iter().map(|&v| v as usize).collect())
        }
        None if default_val.is_some() => Ok(vec![default_val.unwrap(); len]),
        _ => Err(invalid(format!("missing or invalid {key}"))),
    }
}

fn decode_f32_any_shape(gguf: &mut Gguf, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
    let t = gguf
        .tensors
        .remove(name)
        .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
    let elems: usize = t.dims.iter().product();
    if elems != expected_elems {
        return Err(invalid(format!(
            "{name}: expected {expected_elems} elements, got {:?} ({elems})",
            t.dims
        )));
    }
    match t.storage {
        crate::gguf::Storage::F32(v) => Ok(v),
        _ => {
            let width = t.dims[0];
            let rows = elems / width;
            let mut out = vec![0.0f32; elems];
            for r in 0..rows {
                t.row(r, &mut out[r * width..(r + 1) * width]);
            }
            Ok(out)
        }
    }
}

impl NemotronH {
    pub fn load(mut gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        config.validate()?;
        let arch = gguf.text("general.architecture")?.to_owned();
        let raw_blocks = gguf.integer(&format!("{arch}.block_count"))?;
        let nextn = match gguf.metadata.get(&format!("{arch}.nextn_predict_layers")) {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid(format!("invalid {arch}.nextn_predict_layers"))),
        };
        if raw_blocks == 0 || nextn >= raw_blocks {
            return Err(invalid(format!(
                "invalid {arch} block_count={raw_blocks} nextn={nextn}"
            )));
        }
        let layers_count = raw_blocks - nextn;
        let width = gguf.integer(&format!("{arch}.embedding_length"))?;
        let trained_context = gguf.integer(&format!("{arch}.context_length"))?;
        if width == 0 || config.context_tokens as usize > trained_context {
            return Err(invalid(format!("{arch}: invalid width or context_tokens")));
        }
        let context = config.context_tokens as usize;

        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(v)) if !v.is_empty() && v.len() <= i32::MAX as usize => v.len(),
            _ => return Err(invalid(format!("invalid {arch} vocabulary"))),
        };
        if let Some(Value::Integer(vs)) = gguf.metadata.get(&format!("{arch}.vocab_size"))
            && *vs as usize != vocab
        {
            return Err(invalid(format!(
                "{arch}.vocab_size ({vs}) != tokenizer size ({vocab})"
            )));
        }

        let epsilon = match gguf
            .metadata
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .or_else(|| {
                gguf.metadata
                    .get(&format!("{arch}.attention.layer_norm_epsilon"))
            }) {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => *v,
            _ => return Err(invalid(format!("missing {arch} RMS epsilon"))),
        };

        let head_arr = read_u32_or_arr(&gguf, &format!("{arch}.attention.head_count"), raw_blocks, None)?;
        let head_kv_arr = read_u32_or_arr(
            &gguf,
            &format!("{arch}.attention.head_count_kv"),
            raw_blocks,
            None,
        )?;
        let n_ff_arr = read_u32_or_arr(
            &gguf,
            &format!("{arch}.feed_forward_length"),
            raw_blocks,
            Some(0),
        )?;

        let heads_default = head_arr.iter().copied().max().unwrap_or(0);
        let head_dim = match gguf.metadata.get(&format!("{arch}.attention.key_length")) {
            Some(Value::Integer(v)) if *v > 0 => *v as usize,
            None if heads_default > 0 && width % heads_default == 0 => width / heads_default,
            _ => return Err(invalid(format!("invalid {arch}.attention.key_length"))),
        };
        if let Some(Value::Integer(vl)) = gguf.metadata.get(&format!("{arch}.attention.value_length"))
            && *vl as usize != head_dim
        {
            return Err(invalid(format!(
                "{arch}: key_length ({head_dim}) != value_length ({vl})"
            )));
        }

        let d_conv = gguf.integer(&format!("{arch}.ssm.conv_kernel"))?;
        let d_inner = gguf.integer(&format!("{arch}.ssm.inner_size"))?;
        let d_state = gguf.integer(&format!("{arch}.ssm.state_size"))?;
        let n_ssm_head = gguf.integer(&format!("{arch}.ssm.time_step_rank"))?;
        let n_group = gguf.integer(&format!("{arch}.ssm.group_count"))?;
        if d_conv < 2
            || d_inner == 0
            || d_state == 0
            || n_ssm_head == 0
            || n_group == 0
            || d_inner % n_ssm_head != 0
            || d_inner % n_group != 0
            || n_ssm_head % n_group != 0
        {
            return Err(invalid(format!("invalid {arch} Mamba-2 SSM dimensions")));
        }

        let n_expert = match gguf.metadata.get(&format!("{arch}.expert_count")) {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid(format!("invalid {arch}.expert_count"))),
        };
        let n_expert_used_arr = if n_expert > 0 {
            read_u32_or_arr(&gguf, &format!("{arch}.expert_used_count"), raw_blocks, None)?
        } else {
            vec![0; raw_blocks]
        };
        let n_ff_exp_arr = if n_expert > 0 {
            read_u32_or_arr(
                &gguf,
                &format!("{arch}.expert_feed_forward_length"),
                raw_blocks,
                Some(0),
            )?
        } else {
            vec![0; raw_blocks]
        };
        let n_ff_shexp = match gguf
            .metadata
            .get(&format!("{arch}.expert_shared_feed_forward_length"))
        {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid(format!("invalid {arch}.expert_shared_feed_forward_length"))),
        };
        let moe_latent_size = match gguf.metadata.get(&format!("{arch}.moe_latent_size")) {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid(format!("invalid {arch}.moe_latent_size"))),
        };
        let expert_weights_norm = match gguf.metadata.get(&format!("{arch}.expert_weights_norm")) {
            Some(Value::Bool(b)) => *b,
            None => true,
            _ => return Err(invalid(format!("invalid {arch}.expert_weights_norm"))),
        };
        let expert_weights_scale = match gguf.metadata.get(&format!("{arch}.expert_weights_scale")) {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => *v,
            None => 1.0,
            _ => return Err(invalid(format!("invalid {arch}.expert_weights_scale"))),
        };

        let eog = collect_wave4_eog(&gguf, &arch, vocab)?;
        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);
        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let output_norm = gguf.tensor("output_norm.weight", &[width])?;
        let output = if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };

        let conv_dim = d_inner + 2 * n_group * d_state;
        let d_in_proj = d_inner + conv_dim + n_ssm_head;
        let moe_embd = if moe_latent_size > 0 {
            moe_latent_size
        } else {
            width
        };

        let mut kv_heads_max = 0usize;
        let mut n_expert_used_max = 0usize;
        let mut n_ff_exp_max = 0usize;
        let mut n_ff_dense_max = 0usize;
        let mut layers = Vec::with_capacity(layers_count);

        for il in 0..layers_count {
            let norm_t = gguf.tensor(&format!("blk.{il}.attn_norm.weight"), &[width])?;
            let is_recr = head_kv_arr[il] == 0 && n_ff_arr[il] == 0;
            let block = if is_recr {
                let ssm_in = gguf.tensor(&format!("blk.{il}.ssm_in.weight"), &[width, d_in_proj])?;
                let conv_t = gguf.tensor(
                    &format!("blk.{il}.ssm_conv1d.weight"),
                    &[d_conv, conv_dim],
                )?;
                let conv1d_w = conv_t.floats().to_vec();
                let conv_b_name = format!("blk.{il}.ssm_conv1d.bias");
                let conv1d_b = if gguf.tensors.contains_key(&conv_b_name) {
                    Some(gguf.tensor(&conv_b_name, &[conv_dim])?.floats().to_vec())
                } else {
                    None
                };
                let dt_bias = gguf
                    .tensor(&format!("blk.{il}.ssm_dt.bias"), &[n_ssm_head])?
                    .floats()
                    .to_vec();
                let ssm_a = decode_f32_any_shape(&mut gguf, &format!("blk.{il}.ssm_a"), n_ssm_head)?;
                let ssm_d = decode_f32_any_shape(&mut gguf, &format!("blk.{il}.ssm_d"), n_ssm_head)?;
                let ssm_norm_vec = decode_f32_any_shape(
                    &mut gguf,
                    &format!("blk.{il}.ssm_norm.weight"),
                    d_inner,
                )?;
                let ssm_norm = Tensor {
                    dims: vec![d_inner],
                    storage: crate::gguf::Storage::F32(ssm_norm_vec),
                    accelerated: crate::kernels::avx2_available(),
                    int8_kernels: false,
                    block_elements: d_inner,
                };
                let ssm_out = gguf.tensor(&format!("blk.{il}.ssm_out.weight"), &[d_inner, width])?;
                NemotronBlock::Mamba2(NemotronMamba2 {
                    ssm_in,
                    conv1d_w,
                    conv1d_b,
                    dt_bias,
                    ssm_a,
                    ssm_d,
                    ssm_norm,
                    ssm_out,
                    conv_hist: vec![
                        0.0;
                        if host_state {
                            conv_dim * (d_conv - 1)
                        } else {
                            0
                        }
                    ],
                    ssm_state: vec![0.0; if host_state { d_inner * d_state } else { 0 }],
                })
            } else if n_ff_arr[il] == 0 {
                let h_i = head_arr[il];
                let kh_i = head_kv_arr[il];
                if h_i == 0 || kh_i == 0 || h_i % kh_i != 0 {
                    return Err(invalid(format!("{arch}: invalid attention heads at layer {il}")));
                }
                kv_heads_max = kv_heads_max.max(kh_i);
                let q_w = h_i * head_dim;
                let kv_w = kh_i * head_dim;
                let wq = gguf.tensor(&format!("blk.{il}.attn_q.weight"), &[width, q_w])?;
                let wk = gguf.tensor(&format!("blk.{il}.attn_k.weight"), &[width, kv_w])?;
                let wv = gguf.tensor(&format!("blk.{il}.attn_v.weight"), &[width, kv_w])?;
                let wo = gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[q_w, width])?;
                let mut opt_bias = |suffix: &str, len: usize| -> Result<Option<Vec<f32>>> {
                    let b_name = format!("blk.{il}.{suffix}");
                    if gguf.tensors.contains_key(&b_name) {
                        Ok(Some(gguf.tensor(&b_name, &[len])?.floats().to_vec()))
                    } else {
                        Ok(None)
                    }
                };
                let wq_b = opt_bias("attn_q.bias", q_w)?;
                let wk_b = opt_bias("attn_k.bias", kv_w)?;
                let wv_b = opt_bias("attn_v.bias", kv_w)?;
                let wo_b = opt_bias("attn_output.bias", width)?;
                let cache_elems = if host_state { context * kv_w } else { 0 };
                NemotronBlock::Attention(NemotronAttn {
                    heads: h_i,
                    kv_heads: kh_i,
                    wq,
                    wk,
                    wv,
                    wo,
                    wq_b,
                    wk_b,
                    wv_b,
                    wo_b,
                    keys: vec![0.0; cache_elems],
                    values: vec![0.0; cache_elems],
                })
            } else if n_expert > 0 && gguf.tensors.contains_key(&format!("blk.{il}.ffn_gate_inp.weight")) {
                let router_name = format!("blk.{il}.ffn_gate_inp.weight");
                let n_exp_l = gguf
                    .tensors
                    .get(&router_name)
                    .and_then(|t| t.dims.get(1).copied())
                    .unwrap_or(n_expert);
                let k_used = n_expert_used_arr[il];
                if k_used == 0 || n_exp_l < k_used || n_exp_l > n_expert {
                    return Err(invalid(format!("{arch}: invalid MoE expert count at layer {il}")));
                }
                let n_ff_exp = if n_ff_exp_arr[il] > 0 {
                    n_ff_exp_arr[il]
                } else {
                    n_ff_arr[il] / k_used
                };
                if n_ff_exp == 0 {
                    return Err(invalid(format!("{arch}: zero n_ff_exp at layer {il}")));
                }
                n_expert_used_max = n_expert_used_max.max(k_used);
                n_ff_exp_max = n_ff_exp_max.max(n_ff_exp);

                let router = gguf.tensor(&router_name, &[width, n_exp_l])?;
                let bias_name = format!("blk.{il}.exp_probs_b.bias");
                let exp_probs_bias = if gguf.tensors.contains_key(&bias_name) {
                    Some(gguf.tensor(&bias_name, &[n_exp_l])?.floats().to_vec())
                } else {
                    None
                };
                let ld_name = format!("blk.{il}.ffn_latent_down.weight");
                let latent_down = if gguf.tensors.contains_key(&ld_name) {
                    Some(gguf.tensor(&ld_name, &[width, moe_embd])?)
                } else {
                    None
                };
                let lu_name = format!("blk.{il}.ffn_latent_up.weight");
                let latent_up = if gguf.tensors.contains_key(&lu_name) {
                    Some(gguf.tensor(&lu_name, &[moe_embd, width])?)
                } else {
                    None
                };
                let up_exps = gguf.tensor(
                    &format!("blk.{il}.ffn_up_exps.weight"),
                    &[moe_embd, n_ff_exp, n_exp_l],
                )?;
                let down_exps = gguf.tensor(
                    &format!("blk.{il}.ffn_down_exps.weight"),
                    &[n_ff_exp, moe_embd, n_exp_l],
                )?;
                let sh_up_name = format!("blk.{il}.ffn_up_shexp.weight");
                let (shared_up, shared_down) = if gguf.tensors.contains_key(&sh_up_name) {
                    if n_ff_shexp == 0 {
                        return Err(invalid(format!(
                            "{arch}: shared expert tensor present with n_ff_shexp == 0"
                        )));
                    }
                    (
                        Some(gguf.tensor(&sh_up_name, &[width, n_ff_shexp])?),
                        Some(gguf.tensor(
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            &[n_ff_shexp, width],
                        )?),
                    )
                } else {
                    (None, None)
                };
                NemotronBlock::Moe(NemotronMoe {
                    n_expert_layer: n_exp_l,
                    n_expert_used: k_used,
                    n_ff_exp,
                    router,
                    exp_probs_bias,
                    latent_down,
                    latent_up,
                    up_exps,
                    down_exps,
                    shared_up,
                    shared_down,
                })
            } else {
                let n_ff = n_ff_arr[il];
                n_ff_dense_max = n_ff_dense_max.max(n_ff);
                let up = gguf.tensor(&format!("blk.{il}.ffn_up.weight"), &[width, n_ff])?;
                let down = gguf.tensor(&format!("blk.{il}.ffn_down.weight"), &[n_ff, width])?;
                let up_b_name = format!("blk.{il}.ffn_up.bias");
                let up_b = if gguf.tensors.contains_key(&up_b_name) {
                    Some(gguf.tensor(&up_b_name, &[n_ff])?.floats().to_vec())
                } else {
                    None
                };
                let down_b_name = format!("blk.{il}.ffn_down.bias");
                let down_b = if gguf.tensors.contains_key(&down_b_name) {
                    Some(gguf.tensor(&down_b_name, &[width])?.floats().to_vec())
                } else {
                    None
                };
                NemotronBlock::DenseFfn(NemotronDenseFfn {
                    n_ff,
                    up,
                    down,
                    up_b,
                    down_b,
                })
            };

            layers.push(NemotronLayer {
                norm: norm_t,
                block,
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
                !(layers_count..raw_blocks).contains(&idx)
            });
        }
        if !gguf.tensors.is_empty() {
            let leftover: Vec<_> = gguf.tensors.keys().take(5).cloned().collect();
            return Err(invalid(format!(
                "unsupported tensors remain in {arch} model: {leftover:?}"
            )));
        }

        let params = NemotronHParams {
            arch: arch.clone(),
            layers: layers_count,
            vocab,
            width,
            epsilon,
            heads: heads_default,
            kv_heads_max,
            head_dim,
            d_conv,
            d_inner,
            d_state,
            n_ssm_head,
            n_group,
            n_expert,
            n_expert_used_max,
            n_ff_exp_max,
            n_ff_shexp,
            n_ff_dense_max,
            moe_latent_size,
            expert_weights_norm,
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
            embedding,
            output_norm,
            output,
            layers,
        })
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            match &mut layer.block {
                NemotronBlock::Mamba2(m) => {
                    m.conv_hist.fill(0.0);
                    m.ssm_state.fill(0.0);
                }
                NemotronBlock::Attention(a) => {
                    a.keys.fill(0.0);
                    a.values.fill(0.0);
                }
                NemotronBlock::Moe(_) | NemotronBlock::DenseFfn(_) => {}
            }
        }
    }

    pub fn evaluate_batch(&mut self, tokens: &[i32], pos: usize, logits: &mut [f32]) -> Result<()> {
        let mut last_hidden = vec![0.0f32; self.params.width];
        self.evaluate_hidden_last(tokens, pos, &mut last_hidden)?;
        let head = self.output.as_ref().unwrap_or(&self.embedding);
        head.multiply_direct(&last_hidden, 1, logits);
        Ok(())
    }

    pub fn evaluate_hidden_last(
        &mut self,
        tokens: &[i32],
        pos: usize,
        last_hidden: &mut [f32],
    ) -> Result<()> {
        let n = tokens.len();
        let p = &self.params;
        let w = p.width;
        let mut x = vec![0.0f32; n * w];
        let mut normed = vec![0.0f32; n * w];
        let mut sub_out = vec![0.0f32; n * w];

        for (t, &tok) in tokens.iter().enumerate() {
            self.embedding.row(tok as usize, &mut x[t * w..(t + 1) * w]);
        }

        let conv_dim = p.ssm_conv_dim();
        let d_in_proj = p.ssm_in_proj_dim();
        let ssm_hd = p.ssm_head_dim();
        let group_dim = p.ssm_group_dim();
        let heads_per_group = p.n_ssm_head / p.n_group;

        for layer in &mut self.layers {
            norm_rows(&x, &layer.norm, w, p.epsilon, &mut normed);
            match &mut layer.block {
                NemotronBlock::Mamba2(m) => {
                    let mut proj = vec![0.0f32; n * d_in_proj];
                    m.ssm_in.multiply_direct(&normed, n, &mut proj);
                    let mut y_all = vec![0.0f32; n * p.d_inner];
                    let norm_w = m.ssm_norm.floats();

                    for t in 0..n {
                        let row = &proj[t * d_in_proj..(t + 1) * d_in_proj];
                        let z = &row[..p.d_inner];
                        let xbc_in = &row[p.d_inner..p.d_inner + conv_dim];
                        let dt_raw = &row[p.d_inner + conv_dim..];

                        let mut xbc = vec![0.0f32; conv_dim];
                        for c in 0..conv_dim {
                            let hist = &mut m.conv_hist[c * (p.d_conv - 1)..(c + 1) * (p.d_conv - 1)];
                            let filt = &m.conv1d_w[c * p.d_conv..(c + 1) * p.d_conv];
                            let mut sum = 0.0f32;
                            for k in 0..(p.d_conv - 1) {
                                sum += hist[k] * filt[k];
                            }
                            let xin = xbc_in[c];
                            sum += xin * filt[p.d_conv - 1];
                            hist.rotate_left(1);
                            hist[p.d_conv - 2] = xin;
                            if let Some(b) = &m.conv1d_b {
                                sum += b[c];
                            }
                            xbc[c] = silu(sum);
                        }

                        let x_conv = &xbc[..p.d_inner];
                        let b_conv = &xbc[p.d_inner..p.d_inner + p.n_group * p.d_state];
                        let c_conv = &xbc[p.d_inner + p.n_group * p.d_state..];
                        let y_tok = &mut y_all[t * p.d_inner..(t + 1) * p.d_inner];

                        for h in 0..p.n_ssm_head {
                            let g = h / heads_per_group;
                            let b_g = &b_conv[g * p.d_state..(g + 1) * p.d_state];
                            let c_g = &c_conv[g * p.d_state..(g + 1) * p.d_state];
                            let u = dt_raw[h] + m.dt_bias[h];
                            let dt_sp = if u <= 20.0 { u.exp().ln_1p() } else { u };
                            let da = (dt_sp * m.ssm_a[h]).exp();
                            let skip_d = m.ssm_d[h];

                            for d in 0..ssm_hd {
                                let ch = h * ssm_hd + d;
                                let x_val = x_conv[ch];
                                let x_dt = x_val * dt_sp;
                                let st = &mut m.ssm_state[ch * p.d_state..(ch + 1) * p.d_state];
                                let mut acc = 0.0f32;
                                for s in 0..p.d_state {
                                    let ns = st[s] * da + b_g[s] * x_dt;
                                    st[s] = ns;
                                    acc += ns * c_g[s];
                                }
                                let y_raw = acc + x_val * skip_d;
                                y_tok[ch] = silu(z[ch]) * y_raw;
                            }
                        }

                        // Grouped RMSNorm over `[group_dim, n_group]`
                        for g in 0..p.n_group {
                            let grp = &mut y_tok[g * group_dim..(g + 1) * group_dim];
                            let gw = &norm_w[g * group_dim..(g + 1) * group_dim];
                            let mean_sq = (grp
                                .iter()
                                .map(|&v| f64::from(v) * f64::from(v))
                                .sum::<f64>()
                                / group_dim as f64) as f32;
                            let inv = (mean_sq + p.epsilon).sqrt().recip();
                            for (v, &wv) in grp.iter_mut().zip(gw) {
                                *v = *v * inv * wv;
                            }
                        }
                    }

                    m.ssm_out.multiply_direct(&y_all, n, &mut sub_out);
                }
                NemotronBlock::Attention(a) => {
                    let q_w = a.heads * p.head_dim;
                    let kv_w = a.kv_heads * p.head_dim;
                    let mut q = vec![0.0f32; n * q_w];
                    let mut k = vec![0.0f32; n * kv_w];
                    let mut v = vec![0.0f32; n * kv_w];
                    Tensor::multiply_qkv(&a.wq, &a.wk, &a.wv, &normed, n, &mut q, &mut k, &mut v);
                    if let Some(qb) = &a.wq_b {
                        for row in q.chunks_exact_mut(q_w) {
                            for (qv, &bv) in row.iter_mut().zip(qb) {
                                *qv += bv;
                            }
                        }
                    }
                    if let Some(kb) = &a.wk_b {
                        for row in k.chunks_exact_mut(kv_w) {
                            for (kv_v, &bv) in row.iter_mut().zip(kb) {
                                *kv_v += bv;
                            }
                        }
                    }
                    if let Some(vb) = &a.wv_b {
                        for row in v.chunks_exact_mut(kv_w) {
                            for (vv, &bv) in row.iter_mut().zip(vb) {
                                *vv += bv;
                            }
                        }
                    }
                    for t in 0..n {
                        let cur_pos = pos + t;
                        a.keys[cur_pos * kv_w..(cur_pos + 1) * kv_w]
                            .copy_from_slice(&k[t * kv_w..(t + 1) * kv_w]);
                        a.values[cur_pos * kv_w..(cur_pos + 1) * kv_w]
                            .copy_from_slice(&v[t * kv_w..(t + 1) * kv_w]);
                    }
                    let mut attended = vec![0.0f32; n * q_w];
                    let divisor = (p.head_dim as f32).sqrt();
                    let keys_ref = &a.keys;
                    let values_ref = &a.values;
                    let heads = a.heads;
                    let kv_heads = a.kv_heads;
                    let hd = p.head_dim;
                    attended
                        .par_chunks_exact_mut(q_w)
                        .zip(q.par_chunks_exact(q_w))
                        .enumerate()
                        .for_each(|(t, (att_tok, q_tok))| {
                            let count = pos + t + 1;
                            let mut scores = vec![0.0f32; count];
                            attend_with_divisor(
                                q_tok, keys_ref, values_ref, heads, kv_heads, hd, count, divisor,
                                0.0, 0.0, att_tok, &mut scores,
                            );
                        });
                    a.wo.multiply_direct(&attended, n, &mut sub_out);
                    if let Some(ob) = &a.wo_b {
                        for row in sub_out.chunks_exact_mut(w) {
                            for (ov, &bv) in row.iter_mut().zip(ob) {
                                *ov += bv;
                            }
                        }
                    }
                }
                NemotronBlock::Moe(m) => {
                    let n_exp = m.n_expert_layer;
                    let k_used = m.n_expert_used;
                    let n_ff_exp = m.n_ff_exp;
                    let moe_embd = if p.moe_latent_size > 0 {
                        p.moe_latent_size
                    } else {
                        w
                    };

                    let mut router_logits = vec![0.0f32; n * n_exp];
                    m.router.multiply_direct(&normed, n, &mut router_logits);

                    let mut latent_buf = Vec::new();
                    let moe_in: &[f32] = if let Some(ld) = &m.latent_down {
                        latent_buf.resize(n * moe_embd, 0.0f32);
                        ld.multiply_direct(&normed, n, &mut latent_buf);
                        &latent_buf
                    } else {
                        &normed
                    };

                    let mut moe_combined = vec![0.0f32; n * moe_embd];
                    let mut probs = vec![0.0f32; n_exp];
                    let mut sel_probs = vec![0.0f32; n_exp];
                    let mut ids: Vec<usize> = (0..n_exp).collect();
                    let mut selected = Vec::with_capacity(k_used);
                    let mut acts = vec![0.0f32; k_used * n_ff_exp];
                    let mut downs = vec![0.0f32; k_used * moe_embd];

                    for t in 0..n {
                        let tok_in = &moe_in[t * moe_embd..(t + 1) * moe_embd];
                        let rl = &router_logits[t * n_exp..(t + 1) * n_exp];
                        for e in 0..n_exp {
                            let pr = sigmoid(rl[e]);
                            probs[e] = pr;
                            sel_probs[e] =
                                pr + m.exp_probs_bias.as_ref().map_or(0.0, |b| b[e]);
                        }
                        for (idx, v) in ids.iter_mut().enumerate() {
                            *v = idx;
                        }
                        ids.sort_unstable_by(|&a, &b| {
                            sel_probs[b]
                                .partial_cmp(&sel_probs[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then(a.cmp(&b))
                        });
                        selected.clear();
                        let mut sum_sel = 0.0f32;
                        for &eid in &ids[..k_used] {
                            sum_sel += probs[eid];
                        }
                        let factor = if p.expert_weights_norm {
                            p.expert_weights_scale / sum_sel.max(6.103_515_625e-5_f32)
                        } else {
                            p.expert_weights_scale
                        };
                        for &eid in &ids[..k_used] {
                            selected.push((eid, probs[eid] * factor));
                        }

                        for (slot, &(eid, _)) in selected.iter().enumerate() {
                            let dst_act = &mut acts[slot * n_ff_exp..(slot + 1) * n_ff_exp];
                            m.up_exps.multiply_expert(eid, tok_in, dst_act);
                            for v in dst_act {
                                *v = relu_sqr(*v);
                            }
                        }
                        Tensor::multiply_experts_down(&m.down_exps, &selected, &acts, &mut downs);
                        let dst = &mut moe_combined[t * moe_embd..(t + 1) * moe_embd];
                        for (slot, &(_, w_prob)) in selected.iter().enumerate() {
                            for (acc, &dv) in dst
                                .iter_mut()
                                .zip(&downs[slot * moe_embd..(slot + 1) * moe_embd])
                            {
                                *acc += w_prob * dv;
                            }
                        }
                    }

                    if let Some(lu) = &m.latent_up {
                        lu.multiply_direct(&moe_combined, n, &mut sub_out);
                    } else {
                        sub_out.copy_from_slice(&moe_combined);
                    }

                    if let (Some(sh_up), Some(sh_down)) = (&m.shared_up, &m.shared_down) {
                        let mut sh_act = vec![0.0f32; n * p.n_ff_shexp];
                        let mut sh_out = vec![0.0f32; n * w];
                        sh_up.multiply_direct(&normed, n, &mut sh_act);
                        for v in &mut sh_act {
                            *v = relu_sqr(*v);
                        }
                        sh_down.multiply_direct(&sh_act, n, &mut sh_out);
                        for (dst, &sv) in sub_out.iter_mut().zip(&sh_out) {
                            *dst += sv;
                        }
                    }
                }
                NemotronBlock::DenseFfn(d) => {
                    let mut act = vec![0.0f32; n * d.n_ff];
                    d.up.multiply_direct(&normed, n, &mut act);
                    if let Some(ub) = &d.up_b {
                        for row in act.chunks_exact_mut(d.n_ff) {
                            for (av, &bv) in row.iter_mut().zip(ub) {
                                *av = relu_sqr(*av + bv);
                            }
                        }
                    } else {
                        for av in &mut act {
                            *av = relu_sqr(*av);
                        }
                    }
                    d.down.multiply_direct(&act, n, &mut sub_out);
                    if let Some(db) = &d.down_b {
                        for row in sub_out.chunks_exact_mut(w) {
                            for (ov, &bv) in row.iter_mut().zip(db) {
                                *ov += bv;
                            }
                        }
                    }
                }
            }

            for (xv, &sv) in x.iter_mut().zip(&sub_out) {
                *xv += sv;
            }
        }

        let last_row = &x[(n - 1) * w..n * w];
        norm(last_row, &self.output_norm, p.epsilon, last_hidden);
        Ok(())
    }
}
