//! Native CPU reference for `qwen4exp` (`qwen4`).
//!
//! Verified line-by-line against `src/models/qwen4exp.cpp` and `src/llama-memory-hybrid-idx.cpp`:
//! - Lazy `pread` N-gram PLE gather (`per_layer_token_embd.weight` stays `Storage::DeferredPacked`,
//!   reading & dequantizing ONLY `16` active 3-gram hash rows per token, with EOS reset!).
//! - 4-stream Low-Rank Hyper-Connections (`hc_count=4, low_rank=256`, `build_hc_mix` / `build_hc_combine`
//!   + final `output_hc_{norm,down,up}`).
//! - `build_ple` on `ple.layers = [1]` (grouped RMSNorms, signed-sqrt sigmoid gate, `k=4, dil=3`
//!   causal dilated depthwise Conv1d + SiLU).
//! - Query-Sparse Attention (`QSA`) Lightning Indexer (`compress_ratio=4, top_k=2048`): raw indexer
//!   key cache, mean-pooled + normed + IMRoPE'd pool keys, ReLU multi-head scorer, top-k pool + tail
//!   selection, interleaved `[Q | gate]` per head + QK-RMSNorm + NeoX partial RoPE (`rotary_dim=64`).
//! - 3:1 GQA-DeltaNet (`k_heads=16, v_heads=32, state_dim=128`, **`sigmoid(z)`** output gate!).
//! - `256`-expert `top-8` softmax MoE + sigmoid-gated shared expert + `nextn_predict_layers` skip.

use super::collect_wave4_eog;
use crate::{
    Config, Error, Result,
    backend::{Capabilities, ModelInfo},
    cpu::{norm, rotary},
    gguf::{Gguf, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub(crate) struct Qwen4PleSpec {
    pub layer_idx: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: i32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub scale: f32,
}

impl Qwen4PleSpec {
    #[inline]
    pub fn emb_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    #[inline]
    pub fn conv_hist_cols(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }

    /// Exact host-side N-gram hash (`qwen4exp.cpp:1098-1122`).
    /// `tok_hist` contains all tokens of the sequence `[0 .. start_pos + count]`.
    pub fn hash_rows(&self, tok_hist: &[i32], start_pos: usize, count: usize, out_rows: &mut [usize]) {
        assert_eq!(out_rows.len(), count * self.n_heads);
        for i in 0..count {
            let p = start_pos + i;
            let mut ctx = vec![0u64; self.ngram_size];
            ctx[0] = tok_hist[p] as u64;
            let mut cut = false;
            for s in 1..self.ngram_size {
                let prev_tok = if !cut && p >= s {
                    Some(tok_hist[p - s])
                } else {
                    None
                };
                if prev_tok.is_none_or(|t| t < 0 || t == self.eos_token_id) {
                    cut = true;
                }
                ctx[s] = if cut {
                    self.eos_token_id as u64
                } else {
                    prev_tok.unwrap() as u64
                };
            }

            for n in 2..=self.ngram_size {
                let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
                }
                let base = (n - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let h_i = base + g;
                    let row = (mixed % self.head_vocab_sizes[h_i]) + self.head_offsets[h_i];
                    out_rows[i * self.n_heads + h_i] = row as usize;
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct Qwen4ExpParams {
    pub layers: usize,
    pub vocab: usize,
    pub width: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub epsilon: f32,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_base: f32,
    pub idx_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub kpool: usize,
    pub compress_ratios: Vec<usize>,
    pub ssm_conv_kernel: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub state_dim: usize,
    pub inner: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_ff_dense: usize,
    pub expert_weights_scale: f32,
    pub ple: Option<Qwen4PleSpec>,
}

impl Qwen4ExpParams {
    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc * self.width
    }

    #[inline]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    #[inline]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    #[inline]
    pub fn gdn_qk_dim(&self) -> usize {
        self.k_heads * self.state_dim
    }

    #[inline]
    pub fn gdn_conv_channels(&self) -> usize {
        2 * self.gdn_qk_dim() + self.inner
    }
}

pub(crate) enum Qwen4HcDown {
    Merged(Tensor), // [hc_dim, hc_lr + hc]
    Split { down: Tensor, inject: Tensor },
}

pub(crate) struct Qwen4HcMixer {
    pub norm: Vec<f32>, // [hc_dim]
    pub down: Qwen4HcDown,
    pub up: Tensor, // [hc_lr, hc_dim]
}

pub(crate) struct Qwen4HcHead {
    pub norm: Vec<f32>, // [hc_dim]
    pub down: Tensor,   // [hc_dim, hc_lr]
    pub up: Tensor,     // [hc_lr, hc_dim]
}

pub(crate) struct Qwen4PleLayer {
    pub key: Tensor,           // [ple_emb_dim, hc_dim]
    pub value: Tensor,         // [ple_emb_dim, width]
    pub norm_key: Vec<f32>,    // [hc_dim]
    pub norm_query: Vec<f32>,  // [hc_dim]
    pub norm_conv: Vec<f32>,   // [hc_dim]
    pub conv1d: Vec<f32>,      // [hc_dim * conv_kernel]
    pub conv_hist: Vec<f32>,   // [hc_dim * conv_hist_cols]
}

pub(crate) struct Qwen4QsaAttn {
    pub wq_full: Tensor, // [width, 2 * q_width]
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub idx_q_proj: Tensor, // [width, idx_heads * idx_head_dim]
    pub idx_k_proj: Tensor, // [width, idx_head_dim]
    pub idx_q_norm: Tensor, // [idx_head_dim]
    pub idx_k_norm: Tensor, // [idx_head_dim]
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub idx_k_raw: Vec<f32>,    // [context * idx_head_dim]
    pub idx_k_pooled: Vec<f32>, // [(context / kpool) * idx_head_dim]
}

pub(crate) enum Qwen4GdnQkvz {
    Merged(Tensor), // [width, conv_channels + inner]
    Split { qkv: Tensor, z: Tensor },
}

pub(crate) enum Qwen4GdnBetaAlpha {
    Merged(Tensor), // [width, 2 * v_heads]
    Split { beta: Tensor, alpha: Tensor },
}

pub(crate) struct Qwen4Gdn {
    pub qkvz: Qwen4GdnQkvz,
    pub beta_alpha: Qwen4GdnBetaAlpha,
    pub conv1d: Vec<f32>, // [conv_channels * ssm_conv_kernel]
    pub dt_bias: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub ssm_norm: Tensor,
    pub ssm_out: Tensor,
    pub conv_hist: Vec<f32>,
    pub state: Vec<f32>,
}

pub(crate) enum Qwen4Mixer {
    Qsa(Qwen4QsaAttn),
    Gdn(Qwen4Gdn),
}

pub(crate) enum Qwen4MoeExperts {
    FusedGateUp(Tensor),
    Split { gate: Tensor, up: Tensor },
}

pub(crate) struct Qwen4SharedExpert {
    pub gate_inp: Tensor, // [width, 1]
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

pub(crate) enum Qwen4Ffn {
    Dense {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    },
    Moe {
        router: Tensor,
        experts: Qwen4MoeExperts,
        down_exps: Tensor,
        shared: Option<Qwen4SharedExpert>,
    },
}

pub(crate) struct Qwen4Layer {
    pub ple: Option<Qwen4PleLayer>,
    pub hc_attn: Qwen4HcMixer,
    pub mixer: Qwen4Mixer,
    pub hc_ffn: Qwen4HcMixer,
    pub ffn: Qwen4Ffn,
}

/// The `nextn` multi-token-prediction block (llama.cpp `graph_mtp`): one QSA
/// layer fed by `eh_proj([enorm(embed(token)); hnorm(h)_s])` per hc stream, with
/// its own hyper-connection head and the shared output projection.
pub(crate) struct Qwen4Mtp {
    pub layer: Qwen4Layer,
    pub eh_proj: Tensor,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub head: Qwen4HcHead,
}

pub(crate) struct Qwen4Exp {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub(crate) params: Qwen4ExpParams,
    pub(crate) embedding: Tensor,
    pub(crate) ple_table: Option<Tensor>,
    pub(crate) hc_head: Qwen4HcHead,
    pub(crate) output: Option<Tensor>,
    pub(crate) layers: Vec<Qwen4Layer>,
    pub(crate) tok_history: Vec<i32>,
    /// Loaded only when the caller asks for MTP drafting (`load_mtp`).
    pub(crate) mtp: Option<Qwen4Mtp>,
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
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn grouped_rms_norm(
    src: &[f32],
    gamma: &[f32],
    width: usize,
    hc: usize,
    n_tokens: usize,
    eps: f32,
    dst: &mut [f32],
) {
    let hc_dim = hc * width;
    for t in 0..n_tokens {
        for c in 0..hc {
            let off = t * hc_dim + c * width;
            let s = &src[off..off + width];
            let g = &gamma[c * width..(c + 1) * width];
            let d = &mut dst[off..off + width];
            let mean_sq =
                (s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / width as f64) as f32;
            let inv = (mean_sq + eps).sqrt().recip();
            for ((o, &sv), &gv) in d.iter_mut().zip(s).zip(g) {
                *o = sv * inv * gv;
            }
        }
    }
}

fn eval_hc_mix(
    res_hc: &[f32],
    mixer: &Qwen4HcMixer,
    width: usize,
    hc: usize,
    hc_lr: usize,
    n: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = hc * width;
    let inv_hc = 1.0f32 / hc as f32;
    let mut xn = vec![0.0f32; n * hc_dim];
    grouped_rms_norm(res_hc, &mixer.norm, width, hc, n, eps, &mut xn);

    let mut lo = vec![0.0f32; n * hc_lr];
    let mut inject = vec![0.0f32; n * hc];
    match &mixer.down {
        Qwen4HcDown::Merged(w_di) => {
            let stride = hc_lr + hc;
            let mut di = vec![0.0f32; n * stride];
            w_di.multiply_direct(&xn, n, &mut di);
            for t in 0..n {
                let row = &di[t * stride..(t + 1) * stride];
                for i in 0..hc_lr {
                    lo[t * hc_lr + i] = silu(row[i] * inv_hc);
                }
                for c in 0..hc {
                    inject[t * hc + c] = row[hc_lr + c] * inv_hc;
                }
            }
        }
        Qwen4HcDown::Split {
            down: w_d,
            inject: w_i,
        } => {
            Tensor::multiply_pair(w_d, w_i, &xn, n, &mut lo, &mut inject);
            for v in &mut lo {
                *v = silu(*v * inv_hc);
            }
            for v in &mut inject {
                *v *= inv_hc;
            }
        }
    }

    let mut gate = vec![0.0f32; n * hc_dim];
    mixer.up.multiply_direct(&lo, n, &mut gate);

    let mut mixed = vec![0.0f32; n * width];
    for t in 0..n {
        let out_t = &mut mixed[t * width..(t + 1) * width];
        for c in 0..hc {
            let xn_c = &xn[t * hc_dim + c * width..t * hc_dim + (c + 1) * width];
            let g_c = &gate[t * hc_dim + c * width..t * hc_dim + (c + 1) * width];
            for ((m, &xv), &gv) in out_t.iter_mut().zip(xn_c).zip(g_c) {
                *m += xv * sigmoid(gv);
            }
        }
        for m in out_t {
            *m *= inv_hc;
        }
    }
    (mixed, inject)
}

fn eval_hc_head(
    res_hc_last: &[f32],
    head: &Qwen4HcHead,
    width: usize,
    hc: usize,
    hc_lr: usize,
    eps: f32,
    out_hidden: &mut [f32],
) {
    let hc_dim = hc * width;
    let inv_hc = 1.0f32 / hc as f32;
    let mut xn = vec![0.0f32; hc_dim];
    grouped_rms_norm(res_hc_last, &head.norm, width, hc, 1, eps, &mut xn);

    let mut lo = vec![0.0f32; hc_lr];
    head.down.multiply_direct(&xn, 1, &mut lo);
    for v in &mut lo {
        *v = silu(*v * inv_hc);
    }
    let mut gate = vec![0.0f32; hc_dim];
    head.up.multiply_direct(&lo, 1, &mut gate);

    out_hidden.fill(0.0);
    for c in 0..hc {
        let xn_c = &xn[c * width..(c + 1) * width];
        let g_c = &gate[c * width..(c + 1) * width];
        for ((m, &xv), &gv) in out_hidden.iter_mut().zip(xn_c).zip(g_c) {
            *m += xv * sigmoid(gv);
        }
    }
    for m in out_hidden {
        *m *= inv_hc;
    }
}

fn eval_hc_combine(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    width: usize,
    hc: usize,
    n: usize,
) {
    let hc_dim = hc * width;
    for t in 0..n {
        let bo = &block_out[t * width..(t + 1) * width];
        for c in 0..hc {
            let w_c = 2.0f32 * sigmoid(inject[t * hc + c]);
            let dst = &mut res_hc[t * hc_dim + c * width..t * hc_dim + (c + 1) * width];
            for (r, &b) in dst.iter_mut().zip(bo) {
                *r += b * w_c;
            }
        }
    }
}

fn load_hc_norm(gguf: &mut Gguf, name: &str, width: usize, hc: usize) -> Result<Vec<f32>> {
    let t = gguf
        .tensors
        .remove(name)
        .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
    if t.dims != [width * hc] && t.dims != [width, hc] {
        return Err(invalid(format!(
            "{name}: expected [{}] or [{width}, {hc}], got {:?}",
            width * hc,
            t.dims
        )));
    }
    match t.storage {
        crate::gguf::Storage::F32(v) => Ok(v),
        _ => {
            let w0 = t.dims[0];
            let rows = (width * hc) / w0;
            let mut out = vec![0.0f32; width * hc];
            for r in 0..rows {
                t.row(r, &mut out[r * w0..(r + 1) * w0]);
            }
            Ok(out)
        }
    }
}

impl Qwen4Exp {
    pub fn load(gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        Self::load_with_mtp(gguf, config, host_state, false)
    }

    /// `load`, also keeping the `nextn` MTP block when `load_mtp` and the file has one.
    pub fn load_with_mtp(
        mut gguf: Gguf,
        config: &Config,
        host_state: bool,
        load_mtp: bool,
    ) -> Result<Self> {
        config.validate()?;
        let arch = gguf.text("general.architecture")?.to_owned();
        if arch != "qwen4exp" {
            return Err(invalid(format!("expected qwen4exp, got {arch}")));
        }

        let raw_blocks = gguf.integer("qwen4exp.block_count")?;
        let nextn = match gguf.metadata.get("qwen4exp.nextn_predict_layers") {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid("invalid qwen4exp.nextn_predict_layers")),
        };
        if raw_blocks == 0 || nextn >= raw_blocks {
            return Err(invalid("invalid qwen4exp block_count / nextn"));
        }
        let layers_count = raw_blocks - nextn;

        let width = gguf.integer("qwen4exp.embedding_length")?;
        let trained_context = gguf.integer("qwen4exp.context_length")?;
        if width == 0 || config.context_tokens as usize > trained_context {
            return Err(invalid("qwen4exp: invalid width or context"));
        }
        let context = config.context_tokens as usize;

        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(v)) if !v.is_empty() && v.len() <= i32::MAX as usize => v.len(),
            _ => return Err(invalid("invalid qwen4exp vocabulary")),
        };

        let epsilon = gguf.float("qwen4exp.attention.layer_norm_rms_epsilon")?;
        let hc = gguf.integer("qwen4exp.hyper_connection.count")?;
        let hc_lr = gguf.integer("qwen4exp.hyper_connection.low_rank")?;
        if hc <= 1 || hc_lr == 0 {
            return Err(invalid("qwen4exp: hc_count must be > 1 and hc_low_rank > 0"));
        }
        let hc_dim = hc * width;

        let heads = gguf.integer("qwen4exp.attention.head_count")?;
        let kv_heads = gguf.integer("qwen4exp.attention.head_count_kv")?;
        let head_dim = gguf.integer("qwen4exp.attention.key_length")?;
        let val_dim = gguf.integer("qwen4exp.attention.value_length")?;
        let rotary_dim = gguf.integer("qwen4exp.rope.dimension_count")?;
        let rope_base = gguf.float("qwen4exp.rope.freq_base")?;
        if kv_heads == 0
            || heads % kv_heads != 0
            || head_dim == 0
            || head_dim != val_dim
            || rotary_dim == 0
            || rotary_dim % 2 != 0
            || rotary_dim > head_dim
        {
            return Err(invalid("qwen4exp: invalid attention / RoPE dimensions"));
        }
        match gguf.metadata.get("qwen4exp.rope.dimension_sections") {
            Some(Value::Integers(sec)) if sec.len() >= 4 => {}
            _ => return Err(invalid("missing qwen4exp.rope.dimension_sections")),
        }

        let idx_heads = gguf.integer("qwen4exp.attention.indexer.head_count")?;
        let idx_head_dim = gguf.integer("qwen4exp.attention.indexer.key_length")?;
        let idx_top_k = gguf.integer("qwen4exp.attention.indexer.top_k")?;
        if idx_heads == 0 || idx_head_dim == 0 || idx_top_k == 0 || rotary_dim > idx_head_dim {
            return Err(invalid("qwen4exp: invalid indexer parameters"));
        }

        let compress_ratios = match gguf.metadata.get("qwen4exp.attention.compress_ratios") {
            Some(Value::Integer(r)) => vec![*r as usize; raw_blocks],
            Some(Value::Integers(arr)) if arr.len() >= raw_blocks => {
                arr[..raw_blocks].iter().map(|&r| r as usize).collect()
            }
            None => vec![0; raw_blocks],
            _ => return Err(invalid("invalid qwen4exp.attention.compress_ratios")),
        };
        let mut kpool = 0usize;
        for &r in &compress_ratios[..layers_count] {
            if r == 0 {
                continue;
            }
            if kpool != 0 && r != kpool {
                return Err(invalid("qwen4exp: QSA layers must share one compress_ratio"));
            }
            kpool = r;
        }
        if kpool == 1 || (kpool > 0 && idx_top_k % kpool != 0) {
            return Err(invalid(
                "qwen4exp: compress_ratio must be 0 or >= 2 dividing indexer.top_k",
            ));
        }

        let is_recurrent: Vec<bool> =
            match gguf.metadata.get("qwen4exp.attention.recurrent_layers") {
                Some(Value::Bools(arr)) if arr.len() >= layers_count => {
                    arr[..layers_count].to_vec()
                }
                None => {
                    let interval = match gguf.metadata.get("qwen4exp.full_attention_interval") {
                        Some(Value::Integer(v)) if *v > 0 => *v as usize,
                        None => 4,
                        _ => return Err(invalid("invalid qwen4exp.full_attention_interval")),
                    };
                    (0..layers_count)
                        .map(|i| (i + 1) % interval != 0)
                        .collect()
                }
                _ => return Err(invalid("invalid qwen4exp.attention.recurrent_layers")),
            };

        let ssm_conv_kernel = gguf.integer("qwen4exp.ssm.conv_kernel")?;
        let k_heads = gguf.integer("qwen4exp.ssm.group_count")?;
        let v_heads = gguf.integer("qwen4exp.ssm.time_step_rank")?;
        let state_dim = gguf.integer("qwen4exp.ssm.state_size")?;
        let inner = gguf.integer("qwen4exp.ssm.inner_size")?;
        if ssm_conv_kernel < 2
            || k_heads == 0
            || v_heads == 0
            || state_dim == 0
            || v_heads % k_heads != 0
            || v_heads * state_dim != inner
        {
            return Err(invalid("qwen4exp: invalid GDN SSM parameters"));
        }

        // Optional PLE N-gram spec
        let ple = match gguf.metadata.get("qwen4exp.ple.layers") {
            Some(Value::Integers(ple_layers)) if !ple_layers.is_empty() => {
                if ple_layers.len() != 1 {
                    return Err(invalid("qwen4exp: only one PLE layer is supported"));
                }
                let ple_il = ple_layers[0] as usize;
                if ple_il >= layers_count || !is_recurrent[ple_il] {
                    return Err(invalid("qwen4exp: PLE layer must be a recurrent trunk layer"));
                }
                let ngram_size = gguf.integer("qwen4exp.ple.ngram_size")?;
                let heads_per_ngram = gguf.integer("qwen4exp.ple.heads_per_ngram")?;
                let conv_kernel = gguf.integer("qwen4exp.ple.conv_kernel")?;
                let eos_token_id = gguf.integer("qwen4exp.ple.eos_token_id")? as i32;
                let ple_head_dim = gguf.integer("qwen4exp.embedding_length_per_layer_input")?;
                let n_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
                if !(2..=8).contains(&ngram_size)
                    || n_heads == 0
                    || n_heads > 64
                    || conv_kernel == 0
                    || ple_head_dim == 0
                {
                    return Err(invalid("qwen4exp: invalid PLE dimensions"));
                }
                let multipliers = match gguf.metadata.get("qwen4exp.ple.layer_multipliers") {
                    Some(Value::Integers(v)) if v.len() >= ngram_size => {
                        v[..ngram_size].to_vec()
                    }
                    _ => return Err(invalid("missing qwen4exp.ple.layer_multipliers")),
                };
                let head_offsets = match gguf.metadata.get("qwen4exp.ple.head_offsets") {
                    Some(Value::Integers(v)) if v.len() >= n_heads => v[..n_heads].to_vec(),
                    _ => return Err(invalid("missing qwen4exp.ple.head_offsets")),
                };
                let head_vocab_sizes = match gguf.metadata.get("qwen4exp.ple.head_vocab_sizes") {
                    Some(Value::Integers(v)) if v.len() >= n_heads && v[..n_heads].iter().all(|&s| s > 0) => {
                        v[..n_heads].to_vec()
                    }
                    _ => return Err(invalid("missing qwen4exp.ple.head_vocab_sizes")),
                };
                let scale = if gguf.tensors.contains_key("per_layer_token_embd.scale") {
                    gguf.tensor("per_layer_token_embd.scale", &[1])?.floats()[0]
                } else {
                    1.0
                };
                Some(Qwen4PleSpec {
                    layer_idx: ple_il,
                    ngram_size,
                    heads_per_ngram,
                    n_heads,
                    head_dim: ple_head_dim,
                    conv_kernel,
                    eos_token_id,
                    multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    scale,
                })
            }
            _ => None,
        };

        let n_expert = match gguf.metadata.get("qwen4exp.expert_count") {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid("invalid qwen4exp.expert_count")),
        };
        let n_expert_used = if n_expert > 0 {
            gguf.integer("qwen4exp.expert_used_count")?
        } else {
            0
        };
        let n_ff_exp = if n_expert > 0 {
            gguf.integer("qwen4exp.expert_feed_forward_length")?
        } else {
            0
        };
        let n_ff_shexp = match gguf.metadata.get("qwen4exp.expert_shared_feed_forward_length") {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => return Err(invalid("invalid qwen4exp.expert_shared_feed_forward_length")),
        };
        let n_ff_dense = match gguf.metadata.get("qwen4exp.feed_forward_length") {
            Some(Value::Integer(n)) => *n as usize,
            None => 0,
            _ => 0,
        };
        let expert_weights_scale = match gguf.metadata.get("qwen4exp.expert_weights_scale") {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => *v,
            None => 1.0,
            _ => return Err(invalid("invalid qwen4exp.expert_weights_scale")),
        };

        let eog = collect_wave4_eog(&gguf, &arch, vocab)?;
        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);

        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let hc_head = Qwen4HcHead {
            norm: load_hc_norm(&mut gguf, "output_hc_norm.weight", width, hc)?,
            down: gguf.tensor("output_hc_down.weight", &[hc_dim, hc_lr])?,
            up: gguf.tensor("output_hc_up.weight", &[hc_lr, hc_dim])?,
        };
        let output = if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };

        let ple_table = if let Some(ref ps) = ple {
            let min_rows = ps
                .head_offsets
                .iter()
                .zip(&ps.head_vocab_sizes)
                .map(|(&o, &v)| (o + v) as usize)
                .max()
                .unwrap_or(0);
            let tbl = gguf
                .tensors
                .remove("per_layer_token_embd.weight")
                .ok_or_else(|| invalid("missing tensor per_layer_token_embd.weight"))?;
            if tbl.dims.len() != 2 || tbl.dims[0] != ps.head_dim || tbl.dims[1] < min_rows {
                return Err(invalid(format!(
                    "per_layer_token_embd.weight: expected [{}, >= {min_rows}], got {:?}",
                    ps.head_dim, tbl.dims
                )));
            }
            Some(tbl)
        } else {
            None
        };

        let q_w = heads * head_dim;
        let kv_w = kv_heads * head_dim;
        let conv_ch = 2 * k_heads * state_dim + inner;

        let mtp_blocks = usize::from(load_mtp && nextn > 0 && !host_state);
        let mut is_recurrent = is_recurrent;
        // The MTP block is one full-attention (QSA) layer.
        is_recurrent.resize(layers_count + mtp_blocks, false);
        let mut layers = Vec::with_capacity(layers_count + mtp_blocks);
        for il in 0..layers_count + mtp_blocks {
            let load_hc_mixer = |gguf: &mut Gguf, tag: &str| -> Result<Qwen4HcMixer> {
                let norm_vec =
                    load_hc_norm(gguf, &format!("blk.{il}.hc_{tag}_norm.weight"), width, hc)?;
                let up = gguf.tensor(&format!("blk.{il}.hc_{tag}_up.weight"), &[hc_lr, hc_dim])?;
                let di_name = format!("blk.{il}.hc_{tag}_down_inject.weight");
                let down = if gguf.tensors.contains_key(&di_name) {
                    Qwen4HcDown::Merged(gguf.tensor(&di_name, &[hc_dim, hc_lr + hc])?)
                } else {
                    Qwen4HcDown::Split {
                        down: gguf
                            .tensor(&format!("blk.{il}.hc_{tag}_down.weight"), &[hc_dim, hc_lr])?,
                        inject: gguf
                            .tensor(&format!("blk.{il}.hc_{tag}_inject.weight"), &[hc_dim, hc])?,
                    }
                };
                Ok(Qwen4HcMixer {
                    norm: norm_vec,
                    down,
                    up,
                })
            };

            let hc_attn = load_hc_mixer(&mut gguf, "attn")?;
            let hc_ffn = load_hc_mixer(&mut gguf, "ffn")?;

            let mixer = if !is_recurrent[il] {
                let kv_elems = if host_state { context * kv_w } else { 0 };
                let idx_raw_elems = if host_state {
                    context * idx_head_dim
                } else {
                    0
                };
                let idx_pool_elems = if host_state && kpool > 0 {
                    (context / kpool).max(1) * idx_head_dim
                } else {
                    0
                };
                Qwen4Mixer::Qsa(Qwen4QsaAttn {
                    wq_full: gguf.tensor(&format!("blk.{il}.attn_q.weight"), &[width, 2 * q_w])?,
                    wk: gguf.tensor(&format!("blk.{il}.attn_k.weight"), &[width, kv_w])?,
                    wv: gguf.tensor(&format!("blk.{il}.attn_v.weight"), &[width, kv_w])?,
                    wo: gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[q_w, width])?,
                    q_norm: gguf.tensor(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim])?,
                    k_norm: gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?,
                    idx_q_proj: gguf.tensor(
                        &format!("blk.{il}.indexer.q_proj.weight"),
                        &[width, idx_heads * idx_head_dim],
                    )?,
                    idx_k_proj: gguf.tensor(
                        &format!("blk.{il}.indexer.k_proj.weight"),
                        &[width, idx_head_dim],
                    )?,
                    idx_q_norm: gguf
                        .tensor(&format!("blk.{il}.indexer.q_norm.weight"), &[idx_head_dim])?,
                    idx_k_norm: gguf
                        .tensor(&format!("blk.{il}.indexer.k_norm.weight"), &[idx_head_dim])?,
                    keys: vec![0.0; kv_elems],
                    values: vec![0.0; kv_elems],
                    idx_k_raw: vec![0.0; idx_raw_elems],
                    idx_k_pooled: vec![0.0; idx_pool_elems],
                })
            } else {
                let qkvz_name = format!("blk.{il}.attn_qkv_gate.weight");
                let qkvz = if gguf.tensors.contains_key(&qkvz_name) {
                    Qwen4GdnQkvz::Merged(gguf.tensor(&qkvz_name, &[width, conv_ch + inner])?)
                } else {
                    Qwen4GdnQkvz::Split {
                        qkv: gguf.tensor(&format!("blk.{il}.attn_qkv.weight"), &[width, conv_ch])?,
                        z: gguf.tensor(&format!("blk.{il}.attn_gate.weight"), &[width, inner])?,
                    }
                };
                let ba_name = format!("blk.{il}.ssm_beta_alpha.weight");
                let beta_alpha = if gguf.tensors.contains_key(&ba_name) {
                    Qwen4GdnBetaAlpha::Merged(gguf.tensor(&ba_name, &[width, 2 * v_heads])?)
                } else {
                    Qwen4GdnBetaAlpha::Split {
                        beta: gguf
                            .tensor(&format!("blk.{il}.ssm_beta.weight"), &[width, v_heads])?,
                        alpha: gguf
                            .tensor(&format!("blk.{il}.ssm_alpha.weight"), &[width, v_heads])?,
                    }
                };
                let conv1d = gguf
                    .tensor(
                        &format!("blk.{il}.ssm_conv1d.weight"),
                        &[ssm_conv_kernel, conv_ch],
                    )?
                    .floats()
                    .to_vec();
                let dt_bias = gguf
                    .tensor(&format!("blk.{il}.ssm_dt.bias"), &[v_heads])?
                    .floats()
                    .to_vec();
                let ssm_a = gguf
                    .tensor(&format!("blk.{il}.ssm_a"), &[v_heads])?
                    .floats()
                    .to_vec();
                let ssm_norm = gguf.tensor(&format!("blk.{il}.ssm_norm.weight"), &[state_dim])?;
                let ssm_out = gguf.tensor(&format!("blk.{il}.ssm_out.weight"), &[inner, width])?;
                Qwen4Mixer::Gdn(Qwen4Gdn {
                    qkvz,
                    beta_alpha,
                    conv1d,
                    dt_bias,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                    conv_hist: vec![
                        0.0;
                        if host_state {
                            conv_ch * (ssm_conv_kernel - 1)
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

            let ple_layer = if let Some(ref ps) = ple
                && ps.layer_idx == il
            {
                let ple_emb_dim = ps.emb_dim();
                let key = gguf.tensor(&format!("blk.{il}.ple_key.weight"), &[ple_emb_dim, hc_dim])?;
                let value =
                    gguf.tensor(&format!("blk.{il}.ple_value.weight"), &[ple_emb_dim, width])?;
                let norm_key =
                    load_hc_norm(&mut gguf, &format!("blk.{il}.ple_norm_key.weight"), width, hc)?;
                let norm_query =
                    load_hc_norm(&mut gguf, &format!("blk.{il}.ple_norm_query.weight"), width, hc)?;
                let norm_conv =
                    load_hc_norm(&mut gguf, &format!("blk.{il}.ple_norm_conv.weight"), width, hc)?;
                let conv_name = format!("blk.{il}.ple_conv1d.weight");
                let conv_t = gguf
                    .tensors
                    .remove(&conv_name)
                    .ok_or_else(|| invalid(format!("missing tensor {conv_name}")))?;
                if conv_t.dims != [ps.conv_kernel, hc_dim]
                    && conv_t.dims != [ps.conv_kernel, 1, hc_dim]
                {
                    return Err(invalid(format!(
                        "{conv_name}: unexpected shape {:?}",
                        conv_t.dims
                    )));
                }
                let mut conv1d = vec![0.0f32; hc_dim * ps.conv_kernel];
                match conv_t.storage {
                    crate::gguf::Storage::F32(v) => conv1d.copy_from_slice(&v),
                    _ => {
                        for c in 0..hc_dim {
                            conv_t.row(
                                c,
                                &mut conv1d[c * ps.conv_kernel..(c + 1) * ps.conv_kernel],
                            );
                        }
                    }
                }
                Some(Qwen4PleLayer {
                    key,
                    value,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d,
                    conv_hist: vec![
                        0.0;
                        if host_state {
                            hc_dim * ps.conv_hist_cols()
                        } else {
                            0
                        }
                    ],
                })
            } else {
                None
            };

            let ffn = if n_expert == 0 {
                Qwen4Ffn::Dense {
                    gate: gguf.tensor(&format!("blk.{il}.ffn_gate.weight"), &[width, n_ff_dense])?,
                    up: gguf.tensor(&format!("blk.{il}.ffn_up.weight"), &[width, n_ff_dense])?,
                    down: gguf.tensor(&format!("blk.{il}.ffn_down.weight"), &[n_ff_dense, width])?,
                }
            } else {
                let router = gguf.tensor(
                    &format!("blk.{il}.ffn_gate_inp.weight"),
                    &[width, n_expert],
                )?;
                let fused_name = format!("blk.{il}.ffn_gate_up_exps.weight");
                let experts = if gguf.tensors.contains_key(&fused_name) {
                    Qwen4MoeExperts::FusedGateUp(gguf.tensor(
                        &fused_name,
                        &[width, 2 * n_ff_exp, n_expert],
                    )?)
                } else {
                    Qwen4MoeExperts::Split {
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
                let up_sh_name = format!("blk.{il}.ffn_up_shexp.weight");
                let shared = if gguf.tensors.contains_key(&up_sh_name) {
                    let gate_inp_name = format!("blk.{il}.ffn_gate_inp_shexp.weight");
                    let mut gate_inp = gguf
                        .tensors
                        .remove(&gate_inp_name)
                        .ok_or_else(|| invalid(format!("missing tensor {gate_inp_name}")))?;
                    if gate_inp.dims == [width] {
                        gate_inp.dims = vec![width, 1];
                    } else if gate_inp.dims != [width, 1] {
                        return Err(invalid(format!(
                            "{gate_inp_name}: unexpected shape {:?}",
                            gate_inp.dims
                        )));
                    }
                    Some(Qwen4SharedExpert {
                        gate_inp,
                        gate: gguf.tensor(
                            &format!("blk.{il}.ffn_gate_shexp.weight"),
                            &[width, n_ff_shexp],
                        )?,
                        up: gguf.tensor(&up_sh_name, &[width, n_ff_shexp])?,
                        down: gguf.tensor(
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            &[n_ff_shexp, width],
                        )?,
                    })
                } else {
                    None
                };
                Qwen4Ffn::Moe {
                    router,
                    experts,
                    down_exps,
                    shared,
                }
            };

            layers.push(Qwen4Layer {
                ple: ple_layer,
                hc_attn,
                mixer,
                hc_ffn,
                ffn,
            });
        }

        let mtp = if mtp_blocks == 1 {
            let layer = layers.pop().expect("MTP layer loaded");
            let il = layers_count;
            let enorm = gguf
                .tensor(&format!("blk.{il}.nextn.enorm.weight"), &[width])?
                .to_f32_vec()?;
            let hnorm = gguf
                .tensor(&format!("blk.{il}.nextn.hnorm.weight"), &[hc_dim])?
                .to_f32_vec()?;
            Some(Qwen4Mtp {
                layer,
                eh_proj: gguf.tensor(&format!("blk.{il}.nextn.eh_proj.weight"), &[2 * width, width])?,
                enorm,
                hnorm,
                head: Qwen4HcHead {
                    norm: load_hc_norm(
                        &mut gguf,
                        &format!("blk.{il}.nextn.hc_head_norm.weight"),
                        width,
                        hc,
                    )?,
                    down: gguf.tensor(&format!("blk.{il}.nextn.hc_head_down.weight"), &[hc_dim, hc_lr])?,
                    up: gguf.tensor(&format!("blk.{il}.nextn.hc_head_up.weight"), &[hc_lr, hc_dim])?,
                },
            })
        } else {
            None
        };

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
                "unsupported tensors remain in qwen4exp model: {leftover:?}"
            )));
        }

        let params = Qwen4ExpParams {
            layers: layers_count,
            vocab,
            width,
            hc,
            hc_lr,
            epsilon,
            heads,
            kv_heads,
            head_dim,
            rotary_dim,
            rope_base,
            idx_heads,
            idx_head_dim,
            idx_top_k,
            kpool,
            compress_ratios,
            ssm_conv_kernel,
            k_heads,
            v_heads,
            state_dim,
            inner,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            n_ff_dense,
            expert_weights_scale,
            ple,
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
            ple_table,
            hc_head,
            output,
            layers,
            tok_history: Vec::with_capacity(if host_state { context } else { 0 }),
            mtp,
        })
    }

    pub fn reset(&mut self) {
        self.tok_history.clear();
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                ple.conv_hist.fill(0.0);
            }
            match &mut layer.mixer {
                Qwen4Mixer::Qsa(q) => {
                    q.keys.fill(0.0);
                    q.values.fill(0.0);
                    q.idx_k_raw.fill(0.0);
                    q.idx_k_pooled.fill(0.0);
                }
                Qwen4Mixer::Gdn(g) => {
                    g.conv_hist.fill(0.0);
                    g.state.fill(0.0);
                }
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
        let hc = p.hc;
        let hc_dim = p.hc_dim();

        self.tok_history.truncate(pos);
        self.tok_history.extend_from_slice(tokens);

        // Gather lazy `pread` PLE embeddings once up-front (`O(n * 16)` rows!)
        let ple_emb: Option<Vec<f32>> = if let (Some(ps), Some(tbl)) = (&p.ple, &self.ple_table) {
            let mut row_ids = vec![0usize; n * ps.n_heads];
            ps.hash_rows(&self.tok_history, pos, n, &mut row_ids);
            let mut emb = vec![0.0f32; n * ps.emb_dim()];
            for (idx, &row) in row_ids.iter().enumerate() {
                let dst = &mut emb[idx * ps.head_dim..(idx + 1) * ps.head_dim];
                tbl.row(row, dst);
            }
            if emb.iter().any(|v| !v.is_finite()) {
                return Err(Error::Backend(
                    "non-finite weights in per_layer_token_embd.weight".into(),
                ));
            }
            if ps.scale != 1.0 {
                for v in &mut emb {
                    *v *= ps.scale;
                }
            }
            Some(emb)
        } else {
            None
        };

        // Initialize `res_hc` as `hc` identical copies of input token embeddings
        let mut res_hc = vec![0.0f32; n * hc_dim];
        let mut emb_row = vec![0.0f32; w];
        for (t, &tok) in tokens.iter().enumerate() {
            self.embedding.row(tok as usize, &mut emb_row);
            for c in 0..hc {
                res_hc[t * hc_dim + c * w..t * hc_dim + (c + 1) * w].copy_from_slice(&emb_row);
            }
        }

        let mut block_out = vec![0.0f32; n * w];

        for il in 0..p.layers {
            // Optional PLE injection before `hc_attn` (`qwen4exp.cpp:498-500`)
            if let (Some(ple_l), Some(ps), Some(emb)) = (
                self.layers[il].ple.as_mut(),
                p.ple.as_ref(),
                ple_emb.as_deref(),
            ) {
                let mut key = vec![0.0f32; n * hc_dim];
                let mut val = vec![0.0f32; n * w];
                ple_l.key.multiply_direct(emb, n, &mut key);
                ple_l.value.multiply_direct(emb, n, &mut val);

                let mut key_n = vec![0.0f32; n * hc_dim];
                let mut query_n = vec![0.0f32; n * hc_dim];
                grouped_rms_norm(&key, &ple_l.norm_key, w, hc, n, p.epsilon, &mut key_n);
                grouped_rms_norm(&res_hc, &ple_l.norm_query, w, hc, n, p.epsilon, &mut query_n);

                let inv_sqrt_w = (w as f32).sqrt().recip();
                let mut gated = vec![0.0f32; n * hc_dim];
                for t in 0..n {
                    let v_t = &val[t * w..(t + 1) * w];
                    for c in 0..hc {
                        let off = t * hc_dim + c * w;
                        let s = dot(&key_n[off..off + w], &query_n[off..off + w]) * inv_sqrt_w;
                        let sgn = if s > 0.0 {
                            1.0
                        } else if s < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        let mag = s.abs().max(1e-6).sqrt();
                        let gate = sigmoid(sgn * mag);
                        for (g_dst, &vv) in gated[off..off + w].iter_mut().zip(v_t) {
                            *g_dst = vv * gate;
                        }
                    }
                }

                let mut norm_c = vec![0.0f32; n * hc_dim];
                grouped_rms_norm(&gated, &ple_l.norm_conv, w, hc, n, p.epsilon, &mut norm_c);

                // Dilated causal depthwise Conv1d (`kern = 4, dil = ngram_size = 3, hist = 9`)
                let kern = ps.conv_kernel;
                let dil = ps.ngram_size;
                let hist_cols = ps.conv_hist_cols();
                let mut conv_out = vec![0.0f32; n * hc_dim];

                for ch in 0..hc_dim {
                    let h_slice = &mut ple_l.conv_hist[ch * hist_cols..(ch + 1) * hist_cols];
                    let w_slice = &ple_l.conv1d[ch * kern..(ch + 1) * kern];
                    for t in 0..n {
                        let mut acc = 0.0f32;
                        for k in 0..kern {
                            let lag = (kern - 1 - k) * dil;
                            let xv = if t >= lag {
                                norm_c[(t - lag) * hc_dim + ch]
                            } else {
                                h_slice[hist_cols - (lag - t)]
                            };
                            acc += xv * w_slice[k];
                        }
                        conv_out[t * hc_dim + ch] = silu(acc);
                    }
                    let mut new_h = vec![0.0f32; hist_cols];
                    for k in 0..hist_cols {
                        new_h[k] = if n + k < hist_cols {
                            h_slice[n + k]
                        } else {
                            norm_c[(n + k - hist_cols) * hc_dim + ch]
                        };
                    }
                    h_slice.copy_from_slice(&new_h);
                }

                for i in 0..n * hc_dim {
                    res_hc[i] += gated[i] + conv_out[i];
                }
            }

            // Token mixer HC pre-mix
            let (attn_in, attn_inject) = eval_hc_mix(
                &res_hc,
                &self.layers[il].hc_attn,
                w,
                hc,
                p.hc_lr,
                n,
                p.epsilon,
            );

            match &mut self.layers[il].mixer {
                Qwen4Mixer::Qsa(qsa) => {
                    eval_qsa_layer(qsa, &attn_in, n, pos, il, p, &mut block_out);
                }
                Qwen4Mixer::Gdn(gdn) => {
                    eval_gdn_layer(gdn, &attn_in, n, p, &mut block_out);
                }
            }

            eval_hc_combine(&mut res_hc, &block_out, &attn_inject, w, hc, n);

            // FFN HC pre-mix
            let (ffn_in, ffn_inject) = eval_hc_mix(
                &res_hc,
                &self.layers[il].hc_ffn,
                w,
                hc,
                p.hc_lr,
                n,
                p.epsilon,
            );

            eval_qwen4_ffn(&self.layers[il].ffn, &ffn_in, n, p, &mut block_out);

            eval_hc_combine(&mut res_hc, &block_out, &ffn_inject, w, hc, n);
        }

        let last_hc = &res_hc[(n - 1) * hc_dim..n * hc_dim];
        eval_hc_head(
            last_hc,
            &self.hc_head,
            w,
            hc,
            p.hc_lr,
            p.epsilon,
            last_hidden,
        );
        Ok(())
    }
}

fn eval_qsa_layer(
    qsa: &mut Qwen4QsaAttn,
    cur: &[f32],
    n: usize,
    pos: usize,
    il: usize,
    p: &Qwen4ExpParams,
    output: &mut [f32],
) {
    let q_w = p.q_width();
    let kv_w = p.kv_width();
    let idx_dim = p.idx_head_dim;
    let use_qsa = p.kpool > 0 && p.compress_ratios[il] == p.kpool;

    // 1. Update QSA indexer raw keys and any completed `kpool` blocks
    let mut idx_q_all = Vec::new();
    if use_qsa {
        let mut k_raw_batch = vec![0.0f32; n * idx_dim];
        qsa.idx_k_proj.multiply_direct(cur, n, &mut k_raw_batch);
        for t in 0..n {
            let cur_pos = pos + t;
            qsa.idx_k_raw[cur_pos * idx_dim..(cur_pos + 1) * idx_dim]
                .copy_from_slice(&k_raw_batch[t * idx_dim..(t + 1) * idx_dim]);

            // Whenever a block `[p_idx * kpool .. (p_idx + 1) * kpool]` completes, compute its pooled key
            if (cur_pos + 1) % p.kpool == 0 {
                let p_idx = cur_pos / p.kpool;
                let first_pos = p_idx * p.kpool;
                let mut mean_k = vec![0.0f32; idx_dim];
                let inv_kp = 1.0f32 / p.kpool as f32;
                for m in 0..p.kpool {
                    let member = &qsa.idx_k_raw[(first_pos + m) * idx_dim..(first_pos + m + 1) * idx_dim];
                    for (acc, &mv) in mean_k.iter_mut().zip(member) {
                        *acc += mv;
                    }
                }
                for acc in &mut mean_k {
                    *acc *= inv_kp;
                }
                let pooled_dst = &mut qsa.idx_k_pooled[p_idx * idx_dim..(p_idx + 1) * idx_dim];
                norm(&mean_k, &qsa.idx_k_norm, p.epsilon, pooled_dst);
                rotary(
                    &mut pooled_dst[..p.rotary_dim],
                    p.rotary_dim,
                    first_pos,
                    p.rope_base,
                    true,
                );
            }
        }

        let mut q_idx_raw = vec![0.0f32; n * p.idx_heads * idx_dim];
        qsa.idx_q_proj.multiply_direct(cur, n, &mut q_idx_raw);
        idx_q_all.resize(n * p.idx_heads * idx_dim, 0.0f32);
        for t in 0..n {
            let cur_pos = pos + t;
            for h in 0..p.idx_heads {
                let off = (t * p.idx_heads + h) * idx_dim;
                norm(
                    &q_idx_raw[off..off + idx_dim],
                    &qsa.idx_q_norm,
                    p.epsilon,
                    &mut idx_q_all[off..off + idx_dim],
                );
                rotary(
                    &mut idx_q_all[off..off + p.rotary_dim],
                    p.rotary_dim,
                    cur_pos,
                    p.rope_base,
                    true,
                );
            }
        }
    }

    // 2. Main attention QG / K / V projections + QK-RMSNorm + NeoX partial RoPE
    let mut qg = vec![0.0f32; n * 2 * q_w];
    let mut q = vec![0.0f32; n * q_w];
    let mut k_raw = vec![0.0f32; n * kv_w];
    let mut v_raw = vec![0.0f32; n * kv_w];
    Tensor::multiply_qkv(
        &qsa.wq_full,
        &qsa.wk,
        &qsa.wv,
        cur,
        n,
        &mut qg,
        &mut k_raw,
        &mut v_raw,
    );

    let mut k_normed = vec![0.0f32; kv_w];
    for t in 0..n {
        let cur_pos = pos + t;
        let qg_tok = &qg[t * 2 * q_w..(t + 1) * 2 * q_w];
        let q_tok = &mut q[t * q_w..(t + 1) * q_w];
        for (dst, src) in q_tok
            .chunks_exact_mut(p.head_dim)
            .zip(qg_tok.chunks_exact(2 * p.head_dim))
        {
            norm(&src[..p.head_dim], &qsa.q_norm, p.epsilon, dst);
            rotary(&mut dst[..p.rotary_dim], p.rotary_dim, cur_pos, p.rope_base, true);
        }
        let k_src = &k_raw[t * kv_width(p)..(t + 1) * kv_width(p)];
        for (dst, src) in k_normed
            .chunks_exact_mut(p.head_dim)
            .zip(k_src.chunks_exact(p.head_dim))
        {
            norm(src, &qsa.k_norm, p.epsilon, dst);
            rotary(&mut dst[..p.rotary_dim], p.rotary_dim, cur_pos, p.rope_base, true);
        }
        qsa.keys[cur_pos * kv_w..(cur_pos + 1) * kv_w].copy_from_slice(&k_normed);
        qsa.values[cur_pos * kv_w..(cur_pos + 1) * kv_w]
            .copy_from_slice(&v_raw[t * kv_w..(t + 1) * kv_w]);
    }

    // 3. QSA sparse selection + GQA attention
    let mut attended = vec![0.0f32; n * q_w];
    let inv_sqrt_hd = (p.head_dim as f32).sqrt().recip();
    let inv_sqrt_idx = (idx_dim as f32).sqrt().recip();
    let gqa_ratio = p.heads / p.kv_heads;
    let keys_ref = &qsa.keys;
    let values_ref = &qsa.values;
    let pooled_ref = &qsa.idx_k_pooled;

    attended
        .par_chunks_exact_mut(q_w)
        .enumerate()
        .for_each(|(t, att_tok)| {
            let cur_pos = pos + t;
            let n_vis = cur_pos + 1;

            // Build active KV positions via QSA Lightning Indexer
            let active_positions: Vec<usize> = if use_qsa {
                let n_pool_vis = n_vis / p.kpool;
                let max_pools = p.idx_top_k / p.kpool;
                if n_pool_vis <= max_pools {
                    (0..n_vis).collect()
                } else {
                    let mut pool_scores = vec![0.0f32; n_pool_vis];
                    for pi in 0..n_pool_vis {
                        let kp = &pooled_ref[pi * idx_dim..(pi + 1) * idx_dim];
                        let mut sc = 0.0f32;
                        for h in 0..p.idx_heads {
                            let q_idx = &idx_q_all
                                [(t * p.idx_heads + h) * idx_dim..(t * p.idx_heads + h + 1) * idx_dim];
                            let d = dot(q_idx, kp);
                            if d > 0.0 {
                                sc += d * inv_sqrt_idx;
                            }
                        }
                        pool_scores[pi] = sc;
                    }
                    let mut pool_ids: Vec<usize> = (0..n_pool_vis).collect();
                    pool_ids.sort_unstable_by(|&a, &b| {
                        pool_scores[b]
                            .partial_cmp(&pool_scores[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(a.cmp(&b))
                    });
                    pool_ids.truncate(max_pools);
                    pool_ids.sort_unstable();

                    let n_tail = n_vis % p.kpool;
                    let mut sel = Vec::with_capacity(max_pools * p.kpool + n_tail);
                    for pi in pool_ids {
                        for m in 0..p.kpool {
                            sel.push(pi * p.kpool + m);
                        }
                    }
                    for tk in (n_pool_vis * p.kpool)..n_vis {
                        sel.push(tk);
                    }
                    sel
                }
            } else {
                (0..n_vis).collect()
            };

            let mut scores = vec![0.0f32; active_positions.len()];
            for h in 0..p.heads {
                let kh = h / gqa_ratio;
                let qh = &q[(t * p.heads + h) * p.head_dim..(t * p.heads + h + 1) * p.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for (si, &tk) in active_positions.iter().enumerate() {
                    let kh_row = &keys_ref
                        [(tk * p.kv_heads + kh) * p.head_dim..(tk * p.kv_heads + kh + 1) * p.head_dim];
                    let sc = dot(qh, kh_row) * inv_sqrt_hd;
                    scores[si] = sc;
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
                let out_h = &mut att_tok[h * p.head_dim..(h + 1) * p.head_dim];
                for (si, &tk) in active_positions.iter().enumerate() {
                    let w_val = scores[si] * inv_e;
                    let vh_row = &values_ref
                        [(tk * p.kv_heads + kh) * p.head_dim..(tk * p.kv_heads + kh + 1) * p.head_dim];
                    for (o, &vv) in out_h.iter_mut().zip(vh_row) {
                        *o += w_val * vv;
                    }
                }
            }
        });

    // 4. Sigmoid gate + Wo
    for (att_tok, qg_tok) in attended
        .chunks_exact_mut(q_w)
        .zip(qg.chunks_exact(2 * q_w))
    {
        for (dst, src) in att_tok
            .chunks_exact_mut(p.head_dim)
            .zip(qg_tok.chunks_exact(2 * p.head_dim))
        {
            for (x, &g) in dst.iter_mut().zip(&src[p.head_dim..]) {
                *x *= sigmoid(g);
            }
        }
    }

    qsa.wo.multiply_direct(&attended, n, output);
}

#[inline]
fn kv_width(p: &Qwen4ExpParams) -> usize {
    p.kv_width()
}

fn eval_gdn_layer(
    gdn: &mut Qwen4Gdn,
    cur: &[f32],
    n: usize,
    p: &Qwen4ExpParams,
    output: &mut [f32],
) {
    let conv_ch = p.gdn_conv_channels();
    let d_qk = p.gdn_qk_dim();
    let mut qkv_all = vec![0.0f32; n * conv_ch];
    let mut z_all = vec![0.0f32; n * p.inner];
    match &gdn.qkvz {
        Qwen4GdnQkvz::Merged(wqkvz) => {
            let stride = conv_ch + p.inner;
            let mut merged = vec![0.0f32; n * stride];
            wqkvz.multiply_direct(cur, n, &mut merged);
            for t in 0..n {
                let row = &merged[t * stride..(t + 1) * stride];
                qkv_all[t * conv_ch..(t + 1) * conv_ch].copy_from_slice(&row[..conv_ch]);
                z_all[t * p.inner..(t + 1) * p.inner].copy_from_slice(&row[conv_ch..]);
            }
        }
        Qwen4GdnQkvz::Split { qkv, z } => {
            Tensor::multiply_pair(qkv, z, cur, n, &mut qkv_all, &mut z_all);
        }
    }

    let mut beta_all = vec![0.0f32; n * p.v_heads];
    let mut alpha_all = vec![0.0f32; n * p.v_heads];
    match &gdn.beta_alpha {
        Qwen4GdnBetaAlpha::Merged(wba) => {
            let stride = 2 * p.v_heads;
            let mut ba = vec![0.0f32; n * stride];
            wba.multiply_direct(cur, n, &mut ba);
            for t in 0..n {
                let row = &ba[t * stride..(t + 1) * stride];
                beta_all[t * p.v_heads..(t + 1) * p.v_heads].copy_from_slice(&row[..p.v_heads]);
                alpha_all[t * p.v_heads..(t + 1) * p.v_heads].copy_from_slice(&row[p.v_heads..]);
            }
        }
        Qwen4GdnBetaAlpha::Split { beta, alpha } => {
            Tensor::multiply_pair(beta, alpha, cur, n, &mut beta_all, &mut alpha_all);
        }
    }

    let kern = p.ssm_conv_kernel;
    let inv_sqrt_s = (p.state_dim as f32).sqrt().recip();
    let mut out_all = vec![0.0f32; n * p.inner];
    let mut mixed = vec![0.0f32; p.state_dim];

    for t in 0..n {
        let qkv = &mut qkv_all[t * conv_ch..(t + 1) * conv_ch];
        let z = &z_all[t * p.inner..(t + 1) * p.inner];
        let beta = &beta_all[t * p.v_heads..(t + 1) * p.v_heads];
        let alpha = &alpha_all[t * p.v_heads..(t + 1) * p.v_heads];
        let out = &mut out_all[t * p.inner..(t + 1) * p.inner];

        for ((x, hist), filt) in qkv
            .iter_mut()
            .zip(gdn.conv_hist.chunks_exact_mut(kern - 1))
            .zip(gdn.conv1d.chunks_exact(kern))
        {
            let sum = dot(hist, &filt[..kern - 1]) + *x * filt[kern - 1];
            hist.rotate_left(1);
            hist[kern - 2] = *x;
            *x = silu(sum);
        }

        for head in qkv[..2 * d_qk].chunks_exact_mut(p.state_dim) {
            let scale = (dot(head, head) + p.epsilon).sqrt().recip();
            for v in head {
                *v *= scale;
            }
        }

        for (h, state) in gdn
            .state
            .chunks_exact_mut(p.state_dim * p.state_dim)
            .enumerate()
        {
            let kh = h % p.k_heads;
            let qk_range = kh * p.state_dim..(kh + 1) * p.state_dim;
            let v_range = h * p.state_dim..(h + 1) * p.state_dim;
            let q = &qkv[qk_range.clone()];
            let k = &qkv[d_qk..][qk_range];
            let v = &qkv[2 * d_qk..][v_range.clone()];
            let a = alpha[h] + gdn.dt_bias[h];
            let softplus = if a > 20.0 { a } else { a.exp().ln_1p() };
            let decay = (softplus * gdn.ssm_a[h]).exp();
            let beta_h = sigmoid(beta[h]);
            for (j, row) in state.chunks_exact_mut(p.state_dim).enumerate() {
                for sv in row.iter_mut() {
                    *sv *= decay;
                }
                let delta = (v[j] - dot(row, k)) * beta_h;
                for (sv, &kv) in row.iter_mut().zip(k) {
                    *sv += delta * kv;
                }
                mixed[j] = dot(row, q) * inv_sqrt_s;
            }
            norm(&mixed, &gdn.ssm_norm, p.epsilon, &mut out[v_range.clone()]);
            // `qwen4exp.cpp:732`: sigmoid output gate (NOT silu!)
            for (ov, &zv) in out[v_range].iter_mut().zip(&z[h * p.state_dim..(h + 1) * p.state_dim]) {
                *ov *= sigmoid(zv);
            }
        }
    }

    gdn.ssm_out.multiply_direct(&out_all, n, output);
}

fn eval_qwen4_ffn(
    ffn: &Qwen4Ffn,
    cur: &[f32],
    n: usize,
    p: &Qwen4ExpParams,
    output: &mut [f32],
) {
    let w = p.width;
    match ffn {
        Qwen4Ffn::Dense { gate, up, down } => {
            let mut g = vec![0.0f32; n * p.n_ff_dense];
            let mut u = vec![0.0f32; n * p.n_ff_dense];
            Tensor::multiply_pair(gate, up, cur, n, &mut g, &mut u);
            for (gv, &uv) in g.iter_mut().zip(&u) {
                *gv = silu(*gv) * uv;
            }
            down.multiply_direct(&g, n, output);
        }
        Qwen4Ffn::Moe {
            router,
            experts,
            down_exps,
            shared,
        } => {
            let n_exp = p.n_expert;
            let k_used = p.n_expert_used;
            let n_ff_exp = p.n_ff_exp;
            let mut router_logits = vec![0.0f32; n * n_exp];
            router.multiply_direct(cur, n, &mut router_logits);
            output.fill(0.0);

            let mut probs = vec![0.0f32; n_exp];
            let mut ids: Vec<usize> = (0..n_exp).collect();
            let mut selected = Vec::with_capacity(k_used);
            let mut acts = vec![0.0f32; k_used * n_ff_exp];
            let mut ups = vec![0.0f32; k_used * n_ff_exp];
            let mut downs = vec![0.0f32; k_used * w];

            for t in 0..n {
                let tok_in = &cur[t * w..(t + 1) * w];
                let rl = &router_logits[t * n_exp..(t + 1) * n_exp];
                let max_l = rl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_all = 0.0f32;
                for (pr, &lv) in probs.iter_mut().zip(rl) {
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
                let norm_scale = p.expert_weights_scale / sum_sel.max(6.103_515_625e-5_f32);
                for &eid in &ids[..k_used] {
                    selected.push((eid, probs[eid] * norm_scale));
                }

                match experts {
                    Qwen4MoeExperts::FusedGateUp(gu) => {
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
                    Qwen4MoeExperts::Split { gate: ge, up: ue } => {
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

                Tensor::multiply_experts_down(down_exps, &selected, &acts, &mut downs);
                let dst = &mut output[t * w..(t + 1) * w];
                for (slot, &(_, w_prob)) in selected.iter().enumerate() {
                    for (acc, &dv) in dst.iter_mut().zip(&downs[slot * w..(slot + 1) * w]) {
                        *acc += w_prob * dv;
                    }
                }
            }

            if let Some(sh) = shared {
                let sh_len = n * p.n_ff_shexp;
                let mut sh_g = vec![0.0f32; sh_len];
                let mut sh_u = vec![0.0f32; sh_len];
                Tensor::multiply_pair(&sh.gate, &sh.up, cur, n, &mut sh_g, &mut sh_u);
                for (gv, &uv) in sh_g.iter_mut().zip(&sh_u) {
                    *gv = silu(*gv) * uv;
                }
                let mut sh_out = vec![0.0f32; n * w];
                sh.down.multiply_direct(&sh_g, n, &mut sh_out);
                let mut sh_gate_logits = vec![0.0f32; n];
                sh.gate_inp.multiply_direct(cur, n, &mut sh_gate_logits);
                for t in 0..n {
                    let sg = sigmoid(sh_gate_logits[t]);
                    for (dst, &sv) in output[t * w..(t + 1) * w]
                        .iter_mut()
                        .zip(&sh_out[t * w..(t + 1) * w])
                    {
                        *dst += sg * sv;
                    }
                }
            }
        }
    }
}
