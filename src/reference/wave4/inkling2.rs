//! Native CPU reference for `inkling2` & `inkling2_loop` (`inkling-2-mini`).
//!
//! Verified line-by-line against `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`,
//! and `src/llama-graph.cpp` (`LLM_FFN_SITU`):
//! - 24 physical layers with 3-pass `[6, 18)` core loop -> `48` distinct KV & ShortConv state slots!
//! - Depth-attention `mix` (`1e-6` unit RMSNorm over `[b_{m-1}, ..., b_0, cur]` + `1/sqrt(width)` softmax).
//! - Cross-pass low-rank (`rank=64`) loop control `(1 - tanh(forget)) * cur + tanh(gain) * msg`.
//! - Causal `k=4` ShortConv on K, V (with input-dependent per-KV-head dynamic taps on full-attn layers),
//!   post-attn, and post-FFN, scaled by `1 / sqrt(((dynamic ? 2 : 1) * n_conv + 1))`.
//! - QK/Rel L2 clipping (`t * x / max(|x|, t)`), unit RMSNorm on V, log-scale `tau(pos)` on full-attn Q & R,
//!   learned relative-position bias `[n_rel, n_extent]` + per-token `attn_sink_proj` NoPE attention,
//!   pre-`wo` `sigmoid(attn_gate)`.
//! - Block-6 attention residual stream (`ip % block_size == 0` pushes `inpSA` to `blocks` without adding).
//! - `128`-expert `top-8` biased-sigmoid **Situ** (`beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)`) `IQ4_NL` MoE.
//! - `n_vocab_unpadded` output slice + `final_logit_softcapping = 30.0`.

use super::collect_wave4_eog;
use crate::{
    Config, Result,
    backend::{Capabilities, ModelInfo},
    cpu::norm,
    gguf::{Gguf, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use rayon::prelude::*;

#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Inkling2Params {
    pub arch: String,
    pub n_phys: usize,
    pub n_slot: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub gate_rank: usize,
    pub vocab_unpadded: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub is_swa_phys: Vec<bool>,
    pub swa_window: usize,
    pub epsilon: f32,
    pub qk_clip: f32,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub attn_res_block_size: usize,
    pub n_conv: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcap: f32,
}

impl Inkling2Params {
    #[inline]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    #[inline]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    #[inline]
    pub fn sconv_channels(&self) -> usize {
        2 * self.kv_width() + 2 * self.width
    }

    #[inline]
    pub fn tau(&self, pos: usize) -> f32 {
        let ratio = ((pos + 1) as f32 / self.log_scale_floor as f32).max(1.0);
        1.0 + self.log_scale_alpha * ratio.ln()
    }
}

pub(crate) enum InklingAttnNorms {
    Swa {
        attn_norm: Tensor,
    },
    Full {
        q_inp_norm: Tensor,
        k_inp_norm: Tensor,
        v_inp_norm: Tensor,
        k_conv_proj: Tensor,
        v_conv_proj: Tensor,
    },
}

pub(crate) struct InklingLoopCtrl {
    pub down: Tensor,
    pub gain: Tensor,
    pub forget: Tensor,
}

pub(crate) struct InklingLoopLayer {
    pub msg_query: Vec<f32>, // [4 * width], 4 rows of `width`
    pub ctrls: [InklingLoopCtrl; 4], // Q, K, V, FFN
}

pub(crate) struct InklingPhysLayer {
    pub norms: InklingAttnNorms,
    pub wq: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub attn_gate: Tensor,
    pub q_clip: Vec<f32>,   // [heads * head_dim]
    pub sink_proj: Tensor,  // [width, heads]
    pub attn_rel: Tensor,   // [width, n_rel * heads]
    pub rel_bias: Vec<f32>, // [n_extent * n_rel]
    pub rel_clip: Vec<f32>, // [heads * n_rel]
    pub k_conv: Vec<f32>,   // [kv_width * n_conv]
    pub v_conv: Vec<f32>,   // [kv_width * n_conv]
    pub attn_post_conv: Vec<f32>, // [width * n_conv]
    pub ffn_post_conv: Vec<f32>,  // [width * n_conv]
    pub attn_res_query: Option<Vec<f32>>, // None on ip=0, [width] if is_swa, [3*width] if full
    pub ffn_res_query: Vec<f32>,          // [width]
    pub ffn_norm: Tensor,
    pub router: Tensor,
    pub exp_probs_bias: Option<Vec<f32>>,
    pub gate_up_exps: Tensor,
    pub down_exps: Tensor,
    pub loop_layer: Option<InklingLoopLayer>,
}

pub(crate) struct InklingSlotState {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub conv_hist: Vec<f32>, // [sconv_channels * (n_conv - 1)]
}

pub(crate) struct Inkling2 {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub(crate) params: Inkling2Params,
    pub(crate) embedding: Tensor,
    pub(crate) embd_norm: Tensor,
    pub(crate) output_res_query: Vec<f32>,
    pub(crate) output_norm: Tensor,
    pub(crate) output: Tensor,
    pub(crate) phys_layers: Vec<InklingPhysLayer>,
    pub(crate) slots: Vec<InklingSlotState>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

#[inline]
fn unit_rms_norm(src: &[f32], eps: f32, dst: &mut [f32]) {
    let mean_sq =
        (src.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / src.len() as f64) as f32;
    let inv = (mean_sq + eps).sqrt().recip();
    for (o, &x) in dst.iter_mut().zip(src) {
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

#[inline]
fn clip_row_in_place(row: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
    if let Some(s) = scale {
        for (v, &sv) in row.iter_mut().zip(s) {
            *v *= sv;
        }
    }
    let norm_sq: f32 = row.iter().map(|&v| v * v).sum();
    let l2 = norm_sq.sqrt();
    let inv = 1.0f32 / l2.max(threshold);
    let factor = inv * threshold;
    for v in row.iter_mut() {
        *v *= factor;
    }
}

fn decode_f32_tensor(gguf: &mut Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    let t = gguf.tensor(name, dims)?;
    match t.storage {
        crate::gguf::Storage::F32(v) => Ok(v),
        _ => {
            let width = dims[0];
            let elems: usize = dims.iter().product();
            let rows = elems / width;
            let mut out = vec![0.0f32; elems];
            for r in 0..rows {
                t.row(r, &mut out[r * width..(r + 1) * width]);
            }
            Ok(out)
        }
    }
}

fn read_uniform_u32(gguf: &Gguf, key: &str, n_layers: usize) -> Result<usize> {
    match gguf.metadata.get(key) {
        Some(Value::Integer(v)) if *v > 0 => Ok(*v as usize),
        Some(Value::Integers(arr)) if arr.len() >= n_layers && arr[0] > 0 => {
            let first = arr[0] as usize;
            if arr[..n_layers].iter().any(|&x| x as usize != first) {
                return Err(invalid(format!("{key}: heterogeneous head counts unsupported")));
            }
            Ok(first)
        }
        _ => Err(invalid(format!("missing or invalid {key}"))),
    }
}

/// Depth-attention `mix` (`inkling2.cpp:181-208`):
/// `states = [rms_norm(b_{m-1}, 1e-6), ..., rms_norm(b_0, 1e-6), rms_norm(cur, 1e-6)]`.
/// Returns `n_queries` vectors, each of shape `[n_tokens * width]`.
fn mix_depth(
    blocks: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    n_tokens: usize,
    width: usize,
) -> Vec<Vec<f32>> {
    let depth = blocks.len() + 1;
    let mut states = vec![vec![0.0f32; n_tokens * width]; depth];
    for (idx, blk) in blocks.iter().rev().enumerate() {
        for t in 0..n_tokens {
            unit_rms_norm(
                &blk[t * width..(t + 1) * width],
                1e-6,
                &mut states[idx][t * width..(t + 1) * width],
            );
        }
    }
    for t in 0..n_tokens {
        unit_rms_norm(
            &cur[t * width..(t + 1) * width],
            1e-6,
            &mut states[depth - 1][t * width..(t + 1) * width],
        );
    }

    let inv_sqrt_w = (width as f32).sqrt().recip();
    let mut out = vec![vec![0.0f32; n_tokens * width]; n_queries];
    let mut scores = vec![0.0f32; depth];
    for q in 0..n_queries {
        let q_vec = &query[q * width..(q + 1) * width];
        for t in 0..n_tokens {
            let mut max_s = f32::NEG_INFINITY;
            for r in 0..depth {
                let s_row = &states[r][t * width..(t + 1) * width];
                let dot: f32 = s_row.iter().zip(q_vec).map(|(&a, &b)| a * b).sum();
                let sc = dot * inv_sqrt_w;
                scores[r] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let inv_e = sum_e.recip();
            let dst = &mut out[q][t * width..(t + 1) * width];
            for r in 0..depth {
                let alpha = scores[r] * inv_e;
                let s_row = &states[r][t * width..(t + 1) * width];
                for (d, &sv) in dst.iter_mut().zip(s_row) {
                    *d += alpha * sv;
                }
            }
        }
    }
    out
}

/// Cross-pass loop gate (`inkling2.cpp:265-275`):
/// `gate = ctrl_down @ [rms_norm(cur, 1e-6); rms_norm(msg, 1e-6)]`
/// `out = cur - tanh(ctrl_forget @ gate) * cur + tanh(ctrl_gain @ gate) * msg`.
fn apply_loop_control(
    cur: &[f32],
    message: &[f32],
    ctrl: &InklingLoopCtrl,
    n_tokens: usize,
    width: usize,
    rank: usize,
) -> Vec<f32> {
    let mut gate_in = vec![0.0f32; n_tokens * 2 * width];
    for t in 0..n_tokens {
        let dst = &mut gate_in[t * 2 * width..(t + 1) * 2 * width];
        unit_rms_norm(&cur[t * width..(t + 1) * width], 1e-6, &mut dst[..width]);
        unit_rms_norm(
            &message[t * width..(t + 1) * width],
            1e-6,
            &mut dst[width..],
        );
    }
    let mut low = vec![0.0f32; n_tokens * rank];
    ctrl.down.multiply_direct(&gate_in, n_tokens, &mut low);
    let mut gain = vec![0.0f32; n_tokens * width];
    let mut forget = vec![0.0f32; n_tokens * width];
    Tensor::multiply_pair(&ctrl.gain, &ctrl.forget, &low, n_tokens, &mut gain, &mut forget);

    let mut out = vec![0.0f32; n_tokens * width];
    for i in 0..n_tokens * width {
        let g = gain[i].tanh();
        let f = forget[i].tanh();
        let c = cur[i];
        out[i] = (c - f * c) + g * message[i];
    }
    out
}

/// Causal ShortConv (`inkling2.cpp:212-261`):
/// `out = (cur + conv_static + conv_dynamic) / sqrt(((dynamic ? 2 : 1) * n_conv + 1))`.
fn convolve_short(
    cur: &[f32],
    weight: &[f32],
    dynamic: Option<(&[f32], usize)>, // (taps [n_tokens * (n_heads * n_conv)], n_heads)
    conv_hist: &mut [f32],
    ch_offset: usize,
    channels: usize,
    n_conv: usize,
    n_tokens: usize,
) -> Vec<f32> {
    let hist_len = n_conv - 1;
    let mut out = vec![0.0f32; n_tokens * channels];
    let scale = (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32)
        .sqrt()
        .recip();

    for c in 0..channels {
        let h_slice = &mut conv_hist[(ch_offset + c) * hist_len..(ch_offset + c + 1) * hist_len];
        let w_slice = &weight[c * n_conv..(c + 1) * n_conv];
        for t in 0..n_tokens {
            let x_cur = cur[t * channels + c];
            // Static causal conv over [t - (n_conv - 1), ..., t]
            let mut acc = 0.0f32;
            for k in 0..hist_len {
                let val = if t + k < hist_len {
                    h_slice[t + k]
                } else {
                    cur[(t + k - hist_len) * channels + c]
                };
                acc += val * w_slice[k];
            }
            acc += x_cur * w_slice[hist_len];

            if let Some((dyn_taps, n_heads)) = dynamic {
                let kh = c / (channels / n_heads);
                let tap_base = t * (n_heads * n_conv) + kh * n_conv;
                for lag in 0..n_conv {
                    let val = if lag == 0 {
                        x_cur
                    } else if t >= lag {
                        cur[(t - lag) * channels + c]
                    } else {
                        h_slice[hist_len - (lag - t)]
                    };
                    acc += val * dyn_taps[tap_base + lag];
                }
            }

            out[t * channels + c] = (x_cur + acc) * scale;
        }
        // Update history with last `hist_len` inputs
        let mut new_h = vec![0.0f32; hist_len];
        for k in 0..hist_len {
            new_h[k] = if n_tokens + k < hist_len {
                h_slice[n_tokens + k]
            } else {
                cur[(n_tokens + k - hist_len) * channels + c]
            };
        }
        h_slice.copy_from_slice(&new_h);
    }
    out
}

impl Inkling2 {
    pub fn load(mut gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        config.validate()?;
        let arch = gguf.text("general.architecture")?.to_owned();
        let is_loop = arch == "inkling2_loop";

        let n_phys = gguf.integer(&format!("{arch}.block_count"))?;
        if let Some(Value::Integer(nextn)) = gguf.metadata.get(&format!("{arch}.nextn_predict_layers"))
            && *nextn > 0
        {
            return Err(invalid(format!("{arch}: nextn_predict_layers unsupported")));
        }
        let width = gguf.integer(&format!("{arch}.embedding_length"))?;
        let trained_context = gguf.integer(&format!("{arch}.context_length"))?;
        if n_phys == 0 || width == 0 || config.context_tokens as usize > trained_context {
            return Err(invalid(format!("{arch}: invalid dimensions or context")));
        }
        let context = config.context_tokens as usize;

        let vocab_padded = gguf.integer(&format!("{arch}.vocab_size"))?;
        let vocab_unpadded = gguf.integer(&format!("{arch}.vocab_size_unpadded"))?;
        let tok_len = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(v)) if !v.is_empty() => v.len(),
            _ => return Err(invalid(format!("invalid {arch} vocabulary"))),
        };
        if vocab_unpadded == 0 || vocab_unpadded > vocab_padded || vocab_unpadded != tok_len {
            return Err(invalid(format!(
                "{arch}: vocab mismatch unpadded={vocab_unpadded} padded={vocab_padded} tok={tok_len}"
            )));
        }

        let attn_res_block_size = gguf.integer(&format!("{arch}.attn_res.block_size"))?;
        let (core_start, core_end, n_passes, gate_rank) = if is_loop {
            let cs = gguf.integer(&format!("{arch}.loop.start"))?;
            let ce = gguf.integer(&format!("{arch}.loop.end"))?;
            let np = gguf.integer(&format!("{arch}.loop.count"))?;
            let gr = gguf.integer(&format!("{arch}.loop.gate_rank"))?;
            let varying = match gguf.metadata.get(&format!("{arch}.loop.varying")) {
                Some(Value::Bool(b)) => *b,
                None => false,
                _ => return Err(invalid(format!("invalid {arch}.loop.varying"))),
            };
            if np < if varying { 1 } else { 2 }
                || gr == 0
                || cs == 0
                || cs >= ce
                || ce > n_phys
                || attn_res_block_size == 0
                || cs % attn_res_block_size != 0
                || ce % attn_res_block_size != 0
            {
                return Err(invalid(format!("{arch}: invalid loop core [{cs}, {ce})")));
            }
            (cs, ce, np, gr)
        } else {
            (0, 0, 1, 0)
        };
        let n_slot = if is_loop {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };

        let heads = read_uniform_u32(&gguf, &format!("{arch}.attention.head_count"), n_phys)?;
        let kv_heads = read_uniform_u32(&gguf, &format!("{arch}.attention.head_count_kv"), n_phys)?;
        let head_dim = gguf.integer(&format!("{arch}.attention.key_length"))?;
        let val_dim = gguf.integer(&format!("{arch}.attention.value_length"))?;
        if kv_heads == 0 || heads % kv_heads != 0 || head_dim == 0 || head_dim != val_dim {
            return Err(invalid(format!("{arch}: invalid head dimensions")));
        }

        let swa_window = gguf.integer(&format!("{arch}.attention.sliding_window"))?;
        let is_swa_phys = match gguf
            .metadata
            .get(&format!("{arch}.attention.sliding_window_pattern"))
        {
            Some(Value::Bools(arr)) if arr.len() == n_phys => arr.clone(),
            _ => {
                return Err(invalid(format!(
                    "missing or invalid {arch}.attention.sliding_window_pattern"
                )));
            }
        };

        let epsilon = gguf.float(&format!("{arch}.attention.layer_norm_rms_epsilon"))?;
        let qk_clip = gguf.float(&format!("{arch}.attention.qk_clip"))?;
        let n_rel = gguf.integer(&format!("{arch}.attention.relative_length"))?;
        let rel_extent = gguf.integer(&format!("{arch}.attention.relative_extent"))?;
        let rel_clip = gguf.float(&format!("{arch}.attention.relative_clip"))?;
        let log_scale_floor = gguf.integer(&format!("{arch}.attention.log_scale_floor"))?;
        let log_scale_alpha = match gguf.metadata.get(&format!("{arch}.attention.log_scale_alpha")) {
            Some(Value::Float(v)) if v.is_finite() && *v >= 0.0 => *v,
            _ => return Err(invalid(format!("invalid {arch}.attention.log_scale_alpha"))),
        };
        let n_conv = gguf.integer(&format!("{arch}.shortconv.l_cache"))?;
        if !(2..=64).contains(&n_conv)
            || n_rel == 0
            || rel_extent == 0
            || swa_window == 0
            || log_scale_floor == 0
            || attn_res_block_size == 0
        {
            return Err(invalid(format!("{arch}: invalid conv/rel/swa parameters")));
        }

        let n_expert = gguf.integer(&format!("{arch}.expert_count"))?;
        let n_expert_used = read_uniform_u32(&gguf, &format!("{arch}.expert_used_count"), n_phys)?;
        let n_ff_exp =
            read_uniform_u32(&gguf, &format!("{arch}.expert_feed_forward_length"), n_phys)?;
        let expert_weights_scale = match gguf.metadata.get(&format!("{arch}.expert_weights_scale")) {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => *v,
            None => 1.0,
            _ => return Err(invalid(format!("invalid {arch}.expert_weights_scale"))),
        };
        let situ_beta = gguf.float(&format!("{arch}.activation.situ_beta"))?;
        let situ_linear_beta = gguf.float(&format!("{arch}.activation.situ_linear_beta"))?;
        let final_logit_softcap =
            match gguf.metadata.get(&format!("{arch}.final_logit_softcapping")) {
                Some(Value::Float(v)) if v.is_finite() && *v >= 0.0 => *v,
                None => 0.0,
                _ => return Err(invalid(format!("invalid {arch}.final_logit_softcapping"))),
            };

        let eog = collect_wave4_eog(&gguf, &arch, vocab_unpadded)?;
        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);

        let embedding = gguf.tensor("token_embd.weight", &[width, vocab_padded])?;
        let embd_norm = gguf.tensor("token_embd_norm.weight", &[width])?;
        let output_res_query = decode_f32_tensor(&mut gguf, "output_res_query.weight", &[width])?;
        let output_norm = gguf.tensor("output_norm.weight", &[width])?;
        let output_full = gguf.tensor("output.weight", &[width, vocab_padded])?;
        let output = if vocab_unpadded < vocab_padded {
            output_full.split_rows(vocab_unpadded)?.0
        } else {
            output_full
        };

        let q_w = heads * head_dim;
        let kv_w = kv_heads * head_dim;
        let mut phys_layers = Vec::with_capacity(n_phys);

        for i in 0..n_phys {
            let is_swa = is_swa_phys[i];
            let extent = if is_swa { swa_window } else { rel_extent };

            let wq = gguf.tensor(&format!("blk.{i}.attn_q.weight"), &[width, q_w])?;
            let wk = gguf.tensor(&format!("blk.{i}.attn_k.weight"), &[width, kv_w])?;
            let wv = gguf.tensor(&format!("blk.{i}.attn_v.weight"), &[width, kv_w])?;
            let wo = gguf.tensor(&format!("blk.{i}.attn_output.weight"), &[q_w, width])?;
            let attn_gate = gguf.tensor(&format!("blk.{i}.attn_gate.weight"), &[width, q_w])?;

            let q_clip = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.attn_q_clip.weight"),
                &[head_dim, heads],
            )?;
            let sink_proj =
                gguf.tensor(&format!("blk.{i}.attn_sink_proj.weight"), &[width, heads])?;
            let attn_rel =
                gguf.tensor(&format!("blk.{i}.attn_rel.weight"), &[width, n_rel * heads])?;
            let rel_bias = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.attn_rel_bias.weight"),
                &[n_rel, extent],
            )?;
            let rel_clip = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.attn_rel_clip.weight"),
                &[n_rel, heads],
            )?;

            let k_conv = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.attn_k_conv.weight"),
                &[n_conv, kv_w],
            )?;
            let v_conv = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.attn_v_conv.weight"),
                &[n_conv, kv_w],
            )?;
            let attn_post_conv = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.attn_post_conv.weight"),
                &[n_conv, width],
            )?;
            let ffn_post_conv = decode_f32_tensor(
                &mut gguf,
                &format!("blk.{i}.ffn_post_conv.weight"),
                &[n_conv, width],
            )?;

            let norms = if is_swa {
                InklingAttnNorms::Swa {
                    attn_norm: gguf.tensor(&format!("blk.{i}.attn_norm.weight"), &[width])?,
                }
            } else {
                InklingAttnNorms::Full {
                    q_inp_norm: gguf
                        .tensor(&format!("blk.{i}.attn_q_inp_norm.weight"), &[width])?,
                    k_inp_norm: gguf
                        .tensor(&format!("blk.{i}.attn_k_inp_norm.weight"), &[width])?,
                    v_inp_norm: gguf
                        .tensor(&format!("blk.{i}.attn_v_inp_norm.weight"), &[width])?,
                    k_conv_proj: gguf.tensor(
                        &format!("blk.{i}.attn_k_conv_proj.weight"),
                        &[width, n_conv * kv_heads],
                    )?,
                    v_conv_proj: gguf.tensor(
                        &format!("blk.{i}.attn_v_conv_proj.weight"),
                        &[width, n_conv * kv_heads],
                    )?,
                }
            };

            let attn_res_query = if i > 0 {
                let q_name = format!("blk.{i}.attn_res_query.weight");
                if is_swa {
                    Some(decode_f32_tensor(&mut gguf, &q_name, &[width])?)
                } else {
                    Some(decode_f32_tensor(&mut gguf, &q_name, &[width, 3])?)
                }
            } else {
                None
            };
            let ffn_res_query =
                decode_f32_tensor(&mut gguf, &format!("blk.{i}.ffn_res_query.weight"), &[width])?;

            let ffn_norm = gguf.tensor(&format!("blk.{i}.ffn_norm.weight"), &[width])?;
            let router =
                gguf.tensor(&format!("blk.{i}.ffn_gate_inp.weight"), &[width, n_expert])?;
            let bias_name = format!("blk.{i}.exp_probs_b.bias");
            let exp_probs_bias = if gguf.tensors.contains_key(&bias_name) {
                Some(gguf.tensor(&bias_name, &[n_expert])?.floats().to_vec())
            } else {
                None
            };
            let gate_up_exps = gguf.tensor(
                &format!("blk.{i}.ffn_gate_up_exps.weight"),
                &[width, 2 * n_ff_exp, n_expert],
            )?;
            let down_exps = gguf.tensor(
                &format!("blk.{i}.ffn_down_exps.weight"),
                &[n_ff_exp, width, n_expert],
            )?;

            let loop_layer = if is_loop && (core_start..core_end).contains(&i) {
                let msg_query = decode_f32_tensor(
                    &mut gguf,
                    &format!("blk.{i}.loop_msg_query.weight"),
                    &[width, 4],
                )?;
                let mut load_ctrl = |tag: &str| -> Result<InklingLoopCtrl> {
                    Ok(InklingLoopCtrl {
                        down: gguf.tensor(
                            &format!("blk.{i}.loop_{tag}_ctrl_down.weight"),
                            &[2 * width, gate_rank],
                        )?,
                        gain: gguf.tensor(
                            &format!("blk.{i}.loop_{tag}_ctrl_gain.weight"),
                            &[gate_rank, width],
                        )?,
                        forget: gguf.tensor(
                            &format!("blk.{i}.loop_{tag}_ctrl_forget.weight"),
                            &[gate_rank, width],
                        )?,
                    })
                };
                let ctrls = [
                    load_ctrl("q")?,
                    load_ctrl("k")?,
                    load_ctrl("v")?,
                    load_ctrl("ffn")?,
                ];
                Some(InklingLoopLayer { msg_query, ctrls })
            } else {
                None
            };

            phys_layers.push(InklingPhysLayer {
                norms,
                wq,
                wk,
                wv,
                wo,
                attn_gate,
                q_clip,
                sink_proj,
                attn_rel,
                rel_bias,
                rel_clip,
                k_conv,
                v_conv,
                attn_post_conv,
                ffn_post_conv,
                attn_res_query,
                ffn_res_query,
                ffn_norm,
                router,
                exp_probs_bias,
                gate_up_exps,
                down_exps,
                loop_layer,
            });
        }

        if !gguf.tensors.is_empty() {
            let leftover: Vec<_> = gguf.tensors.keys().take(5).cloned().collect();
            return Err(invalid(format!(
                "unsupported tensors remain in {arch} model: {leftover:?}"
            )));
        }

        let params = Inkling2Params {
            arch: arch.clone(),
            n_phys,
            n_slot,
            core_start,
            core_end,
            n_passes,
            gate_rank,
            vocab_unpadded,
            width,
            heads,
            kv_heads,
            head_dim,
            is_swa_phys,
            swa_window,
            epsilon,
            qk_clip,
            n_rel,
            rel_extent,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            attn_res_block_size,
            n_conv,
            n_expert,
            n_expert_used,
            n_ff_exp,
            expert_weights_scale,
            situ_beta,
            situ_linear_beta,
            final_logit_softcap,
        };

        let sconv_ch = params.sconv_channels();
        let mut slots = Vec::with_capacity(n_slot);
        for _ in 0..n_slot {
            let kv_elems = if host_state { context * kv_w } else { 0 };
            let conv_elems = if host_state {
                sconv_ch * (n_conv - 1)
            } else {
                0
            };
            slots.push(InklingSlotState {
                keys: vec![0.0; kv_elems],
                values: vec![0.0; kv_elems],
                conv_hist: vec![0.0; conv_elems],
            });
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
                vocab_tokens: vocab_unpadded as u32,
                capabilities: Capabilities {
                    token_step: true,
                    chunked_prefill: true,
                },
            },
            tokenizer,
            eog,
            params,
            embedding,
            embd_norm,
            output_res_query,
            output_norm,
            output,
            phys_layers,
            slots,
        })
    }

    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.keys.fill(0.0);
            slot.values.fill(0.0);
            slot.conv_hist.fill(0.0);
        }
    }

    pub fn evaluate_batch(&mut self, tokens: &[i32], pos: usize, logits: &mut [f32]) -> Result<()> {
        let mut last_hidden = vec![0.0f32; self.params.width];
        self.evaluate_hidden_last(tokens, pos, &mut last_hidden)?;
        self.output.multiply_direct(&last_hidden, 1, logits);
        if self.params.final_logit_softcap > 0.0 {
            let cap = self.params.final_logit_softcap;
            for l in logits.iter_mut() {
                *l = cap * (*l / cap).tanh();
            }
        }
        Ok(())
    }

    pub fn evaluate_hidden_last(
        &mut self,
        tokens: &[i32],
        pos: usize,
        last_hidden: &mut [f32],
    ) -> Result<()> {
        let n = tokens.len();
        let w = self.params.width;
        let mut raw_emb = vec![0.0f32; n * w];
        for (t, &tok) in tokens.iter().enumerate() {
            self.embedding
                .row(tok as usize, &mut raw_emb[t * w..(t + 1) * w]);
        }
        let mut cur = vec![0.0f32; n * w];
        norm_rows(&raw_emb, &self.embd_norm, w, self.params.epsilon, &mut cur);

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        if self.params.n_passes <= 1 {
            for ip in 0..self.params.n_phys {
                cur = self.eval_layer(ip, ip, &cur, &mut blocks, None, n, pos);
            }
        } else {
            let cs = self.params.core_start;
            let ce = self.params.core_end;
            for ip in 0..cs {
                cur = self.eval_layer(ip, ip, &cur, &mut blocks, None, n, pos);
            }
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            for pass in 0..self.params.n_passes {
                let mut bank: Vec<Vec<f32>> = Vec::new();
                let mut bank_out = Vec::new();
                if pass > 0 {
                    bank.extend_from_slice(&blocks[prelude_blocks.len() + 1..]);
                    bank_out = cur;
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                }
                for ip in cs..ce {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        self.params.n_phys + (pass - 1) * (ce - cs) + (ip - cs)
                    };
                    if pass == 0 {
                        cur = self.eval_layer(slot, ip, &cur, &mut blocks, None, n, pos);
                    } else {
                        let msg_q = &self.phys_layers[ip]
                            .loop_layer
                            .as_ref()
                            .expect("loop core layer")
                            .msg_query;
                        let msgs = mix_depth(&bank, &bank_out, msg_q, 4, n, w);
                        cur = self.eval_layer(slot, ip, &cur, &mut blocks, Some(&msgs), n, pos);
                    }
                }
            }
            for ip in ce..self.params.n_phys {
                cur = self.eval_layer(ip, ip, &cur, &mut blocks, None, n, pos);
            }
        }

        let out_mixed = mix_depth(&blocks, &cur, &self.output_res_query, 1, n, w);
        let last_in = &out_mixed[0][(n - 1) * w..n * w];
        norm(last_in, &self.output_norm, self.params.epsilon, last_hidden);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_layer(
        &mut self,
        slot_idx: usize,
        ip: usize,
        cur: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
        n: usize,
        pos: usize,
    ) -> Vec<f32> {
        let p = &self.params;
        let layer = &self.phys_layers[ip];
        let slot = &mut self.slots[slot_idx];
        let w = p.width;
        let q_w = p.q_width();
        let kv_w = p.kv_width();
        let is_swa = p.is_swa_phys[ip];
        let extent = if is_swa { p.swa_window } else { p.rel_extent };

        let inp_sa = cur.to_vec();

        // 1. Attention inputs (depth mix + optional cross-pass loop control + input norms)
        let mut raw_inputs: [Vec<f32>; 3] = if let Some(res_q) = &layer.attn_res_query {
            let n_q = if is_swa { 1 } else { 3 };
            let mixed = mix_depth(blocks, cur, res_q, n_q, n, w);
            if is_swa {
                [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
            } else {
                [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
            }
        } else {
            [cur.to_vec(), cur.to_vec(), cur.to_vec()]
        };

        if let Some(msgs) = messages {
            let loop_l = layer.loop_layer.as_ref().expect("loop layer");
            for j in 0..3 {
                raw_inputs[j] = apply_loop_control(
                    &raw_inputs[j],
                    &msgs[j],
                    &loop_l.ctrls[j],
                    n,
                    w,
                    p.gate_rank,
                );
            }
        }

        let mut inputs = [vec![0.0f32; n * w], vec![0.0f32; n * w], vec![0.0f32; n * w]];
        match &layer.norms {
            InklingAttnNorms::Swa { attn_norm } => {
                if messages.is_some() {
                    for j in 0..3 {
                        norm_rows(&raw_inputs[j], attn_norm, w, p.epsilon, &mut inputs[j]);
                    }
                } else {
                    let [in0, in1, in2] = &mut inputs;
                    norm_rows(&raw_inputs[0], attn_norm, w, p.epsilon, in0);
                    in1.copy_from_slice(in0);
                    in2.copy_from_slice(in0);
                }
            }
            InklingAttnNorms::Full {
                q_inp_norm,
                k_inp_norm,
                v_inp_norm,
                ..
            } => {
                norm_rows(&raw_inputs[0], q_inp_norm, w, p.epsilon, &mut inputs[0]);
                norm_rows(&raw_inputs[1], k_inp_norm, w, p.epsilon, &mut inputs[1]);
                norm_rows(&raw_inputs[2], v_inp_norm, w, p.epsilon, &mut inputs[2]);
            }
        }

        // 2. Self-Attention + ShortConv on K/V + QK/Rel clip + RelBias + Sinks + Gate + PostConv
        let mut q_cur = vec![0.0f32; n * q_w];
        let mut k_raw = vec![0.0f32; n * kv_w];
        let mut v_raw = vec![0.0f32; n * kv_w];
        let mut r_cur = vec![0.0f32; n * p.heads * p.n_rel];
        let mut sinks = vec![0.0f32; n * p.heads];
        let mut attn_gate_val = vec![0.0f32; n * q_w];

        layer.wq.multiply_direct(&inputs[0], n, &mut q_cur);
        layer.wk.multiply_direct(&inputs[1], n, &mut k_raw);
        layer.wv.multiply_direct(&inputs[2], n, &mut v_raw);
        layer.attn_rel.multiply_direct(&inputs[0], n, &mut r_cur);
        layer.sink_proj.multiply_direct(&inputs[0], n, &mut sinks);
        layer.attn_gate.multiply_direct(&inputs[0], n, &mut attn_gate_val);

        let (k_dyn_buf, v_dyn_buf) = match &layer.norms {
            InklingAttnNorms::Swa { .. } => (None, None),
            InklingAttnNorms::Full {
                k_conv_proj,
                v_conv_proj,
                ..
            } => {
                let mut kd = vec![0.0f32; n * p.n_conv * p.kv_heads];
                let mut vd = vec![0.0f32; n * p.n_conv * p.kv_heads];
                k_conv_proj.multiply_direct(&inputs[1], n, &mut kd);
                v_conv_proj.multiply_direct(&inputs[2], n, &mut vd);
                (Some(kd), Some(vd))
            }
        };

        let mut k_cur = convolve_short(
            &k_raw,
            &layer.k_conv,
            k_dyn_buf.as_deref().map(|b| (b, p.kv_heads)),
            &mut slot.conv_hist,
            0,
            kv_w,
            p.n_conv,
            n,
        );
        let mut v_cur = convolve_short(
            &v_raw,
            &layer.v_conv,
            v_dyn_buf.as_deref().map(|b| (b, p.kv_heads)),
            &mut slot.conv_hist,
            kv_w,
            kv_w,
            p.n_conv,
            n,
        );

        let mut v_normed = vec![0.0f32; kv_w];
        for t in 0..n {
            let cur_pos = pos + t;
            let tau_val = if is_swa { 1.0 } else { p.tau(cur_pos) };

            let q_tok = &mut q_cur[t * q_w..(t + 1) * q_w];
            for h in 0..p.heads {
                let qh = &mut q_tok[h * p.head_dim..(h + 1) * p.head_dim];
                let qc = &layer.q_clip[h * p.head_dim..(h + 1) * p.head_dim];
                clip_row_in_place(qh, Some(qc), p.qk_clip);
                if !is_swa {
                    for v in qh.iter_mut() {
                        *v *= tau_val;
                    }
                }
            }

            let k_tok = &mut k_cur[t * kv_w..(t + 1) * kv_w];
            for kh in 0..p.kv_heads {
                let k_h = &mut k_tok[kh * p.head_dim..(kh + 1) * p.head_dim];
                clip_row_in_place(k_h, None, p.qk_clip);
            }

            let v_tok = &mut v_cur[t * kv_w..(t + 1) * kv_w];
            for kh in 0..p.kv_heads {
                unit_rms_norm(
                    &v_tok[kh * p.head_dim..(kh + 1) * p.head_dim],
                    p.epsilon,
                    &mut v_normed[kh * p.head_dim..(kh + 1) * p.head_dim],
                );
            }

            let r_tok = &mut r_cur[t * p.heads * p.n_rel..(t + 1) * p.heads * p.n_rel];
            for h in 0..p.heads {
                let rh = &mut r_tok[h * p.n_rel..(h + 1) * p.n_rel];
                let rc = &layer.rel_clip[h * p.n_rel..(h + 1) * p.n_rel];
                clip_row_in_place(rh, Some(rc), p.rel_clip);
                if !is_swa {
                    for v in rh.iter_mut() {
                        *v *= tau_val;
                    }
                }
            }

            slot.keys[cur_pos * kv_w..(cur_pos + 1) * kv_w].copy_from_slice(k_tok);
            slot.values[cur_pos * kv_w..(cur_pos + 1) * kv_w].copy_from_slice(&v_normed);
        }

        let inv_sqrt_hd = (p.head_dim as f32).sqrt().recip();
        let gqa_ratio = p.heads / p.kv_heads;
        let mut attended = vec![0.0f32; n * q_w];
        let keys_ref = &slot.keys;
        let values_ref = &slot.values;
        let rel_bias_ref = &layer.rel_bias;

        attended
            .par_chunks_exact_mut(q_w)
            .enumerate()
            .for_each(|(t, att_tok)| {
                let cur_pos = pos + t;
                let end = cur_pos + 1;
                let start = if is_swa {
                    end.saturating_sub(p.swa_window)
                } else {
                    0
                };
                let vis_len = end - start;
                let mut scores = vec![0.0f32; vis_len];

                for h in 0..p.heads {
                    let kh = h / gqa_ratio;
                    let qh = &q_cur[(t * p.heads + h) * p.head_dim..(t * p.heads + h + 1) * p.head_dim];
                    let rh = &r_cur[(t * p.heads + h) * p.n_rel..(t * p.heads + h + 1) * p.n_rel];
                    let sink_h = sinks[t * p.heads + h];

                    // Zero-sink baseline (`exp(0) = 1` in denominator after subtracting `sink_h`)
                    let mut max_s = 0.0f32;
                    for (idx, tk) in (start..end).enumerate() {
                        let kh_row = &keys_ref[(tk * p.kv_heads + kh) * p.head_dim
                            ..(tk * p.kv_heads + kh + 1) * p.head_dim];
                        let qk_dot: f32 = qh.iter().zip(kh_row).map(|(&a, &b)| a * b).sum();
                        let dist = cur_pos - tk;
                        let rel_b = if dist < extent {
                            let rb_row = &rel_bias_ref[dist * p.n_rel..(dist + 1) * p.n_rel];
                            rb_row.iter().zip(rh).map(|(&a, &b)| a * b).sum::<f32>()
                        } else {
                            0.0
                        };
                        let sc = qk_dot * inv_sqrt_hd + rel_b - sink_h;
                        scores[idx] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }

                    let mut denom = (0.0f32 - max_s).exp();
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        denom += *sc;
                    }
                    let inv_d = denom.recip();
                    let out_h = &mut att_tok[h * p.head_dim..(h + 1) * p.head_dim];
                    for (idx, tk) in (start..end).enumerate() {
                        let weight = scores[idx] * inv_d;
                        let vh_row = &values_ref[(tk * p.kv_heads + kh) * p.head_dim
                            ..(tk * p.kv_heads + kh + 1) * p.head_dim];
                        for (o, &vv) in out_h.iter_mut().zip(vh_row) {
                            *o += weight * vv;
                        }
                    }
                }
            });

        for (a, &g) in attended.iter_mut().zip(&attn_gate_val) {
            *a *= sigmoid(g);
        }

        let mut wo_out = vec![0.0f32; n * w];
        layer.wo.multiply_direct(&attended, n, &mut wo_out);
        let attn_out = convolve_short(
            &wo_out,
            &layer.attn_post_conv,
            None,
            &mut slot.conv_hist,
            2 * kv_w,
            w,
            p.n_conv,
            n,
        );

        // 3. Block-6 residual update (`inkling2.cpp:395-401`)
        let ffn_inp = if ip % p.attn_res_block_size == 0 {
            blocks.push(inp_sa);
            attn_out
        } else {
            let mut sum = inp_sa;
            for (s, &a) in sum.iter_mut().zip(&attn_out) {
                *s += a;
            }
            sum
        };

        // 4. MoE + Situ + FFN ShortConv
        let mut ffn_mixed = mix_depth(blocks, &ffn_inp, &layer.ffn_res_query, 1, n, w)
            .into_iter()
            .next()
            .unwrap();
        if let Some(msgs) = messages {
            let loop_l = layer.loop_layer.as_ref().expect("loop layer");
            ffn_mixed =
                apply_loop_control(&ffn_mixed, &msgs[3], &loop_l.ctrls[3], n, w, p.gate_rank);
        }
        let mut ffn_normed = vec![0.0f32; n * w];
        norm_rows(&ffn_mixed, &layer.ffn_norm, w, p.epsilon, &mut ffn_normed);

        let n_exp = p.n_expert;
        let k_used = p.n_expert_used;
        let n_ff_exp = p.n_ff_exp;
        let beta = p.situ_beta;
        let lb = p.situ_linear_beta;

        let mut router_logits = vec![0.0f32; n * n_exp];
        layer.router.multiply_direct(&ffn_normed, n, &mut router_logits);

        let mut moe_out = vec![0.0f32; n * w];
        let mut probs = vec![0.0f32; n_exp];
        let mut sel_probs = vec![0.0f32; n_exp];
        let mut ids: Vec<usize> = (0..n_exp).collect();
        let mut selected = Vec::with_capacity(k_used);
        let mut gu_buf = vec![0.0f32; 2 * n_ff_exp];
        let mut acts = vec![0.0f32; k_used * n_ff_exp];
        let mut downs = vec![0.0f32; k_used * w];

        for t in 0..n {
            let tok_in = &ffn_normed[t * w..(t + 1) * w];
            let rl = &router_logits[t * n_exp..(t + 1) * n_exp];
            for e in 0..n_exp {
                let pr = sigmoid(rl[e]);
                probs[e] = pr;
                sel_probs[e] = pr + layer.exp_probs_bias.as_ref().map_or(0.0, |b| b[e]);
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
            // `inkling2.cpp:47`: `hparams.expert_weights_norm_eps = 1e-20f`
            let factor = p.expert_weights_scale / (sum_sel + 1e-20_f32);
            for &eid in &ids[..k_used] {
                selected.push((eid, probs[eid] * factor));
            }

            for (s_idx, &(eid, _)) in selected.iter().enumerate() {
                layer.gate_up_exps.multiply_expert(eid, tok_in, &mut gu_buf);
                let (g_part, u_part) = gu_buf.split_at(n_ff_exp);
                let dst_act = &mut acts[s_idx * n_ff_exp..(s_idx + 1) * n_ff_exp];
                for ((a, &g), &u) in dst_act.iter_mut().zip(g_part).zip(u_part) {
                    let g_act = beta * (g / beta).tanh() * sigmoid(g);
                    let u_act = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
                    *a = g_act * u_act;
                }
            }
            Tensor::multiply_experts_down(&layer.down_exps, &selected, &acts, &mut downs);
            let dst = &mut moe_out[t * w..(t + 1) * w];
            for (s_idx, &(_, w_prob)) in selected.iter().enumerate() {
                for (acc, &dv) in dst.iter_mut().zip(&downs[s_idx * w..(s_idx + 1) * w]) {
                    *acc += w_prob * dv;
                }
            }
        }

        let ffn_post = convolve_short(
            &moe_out,
            &layer.ffn_post_conv,
            None,
            &mut slot.conv_hist,
            2 * kv_w + w,
            w,
            p.n_conv,
            n,
        );

        let mut out = ffn_inp;
        for (o, &f) in out.iter_mut().zip(&ffn_post) {
            *o += f;
        }
        out
    }
}
