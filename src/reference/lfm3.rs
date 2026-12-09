//! Native CPU reference execution for `general.architecture = "lfm3"` (Liquid AI LFM3).
//!
//! Matches upstream `llama.cpp` (`src/models/lfm3.cpp`, `src/models/lfm-base.cpp`):
//! - Hybrid ShortConv (`head_count_kv == 0`) + Gated Attention (`head_count_kv > 0`) stack.
//! - ShortConv (`l_cache`, rolling state `d_conv = l_cache - 1` per channel):
//!   `in_proj -> (B, C, x) -> bx = B * x -> causal depthwise conv1d(state ++ bx, conv.weight) -> C * conv_out -> out_proj`.
//! - Attention: QK-RMSNorm, dual RoPE (SWA layers use `rope.freq_base_swa` with full rotation;
//!   global layers use `rope.freq_base` with proportional `rope_freqs.weight`), causal SWA vs
//!   global GQA (`scale = 1 / sqrt(head_dim)`), and per-head sigmoid `attn_gate.weight`
//!   (`[width, heads]`) before `attn_output.weight`.
//! - Optional sandwich norms (`post_attention_norm`, `post_ffw_norm`) and SwiGLU FFN.

use crate::{
    Config, Result,
    backend::{Capabilities, ModelInfo, l2_normalize},
    cpu::{attend_with_divisor, norm, rotary_with_factors},
    gguf::{Gguf, Storage, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};
use rayon::prelude::*;

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[derive(Clone)]
pub(crate) struct Lfm3Params {
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: Vec<usize>,
    pub head_dim: usize,
    pub hidden: usize,
    pub l_cache: usize,
    pub sliding_window: usize,
    pub is_swa: Vec<bool>,
    pub epsilon: f32,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub vocab: usize,
}

impl Lfm3Params {
    #[inline]
    pub fn is_recr(&self, il: usize) -> bool {
        self.kv_heads[il] == 0
    }

    #[inline]
    pub fn d_conv(&self) -> usize {
        self.l_cache - 1
    }

    #[inline]
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    #[inline]
    pub fn kv_width(&self, il: usize) -> usize {
        self.kv_heads[il] * self.head_dim
    }
}

pub(crate) enum Lfm3Operator {
    ShortConv {
        in_proj: Tensor,
        conv: Vec<f32>,
        out_proj: Tensor,
        /// Channel-major `[width][d_conv]` oldest-to-newest rolling buffer.
        state: Vec<f32>,
    },
    Attention {
        wq: Tensor,
        wk: Tensor,
        wv: Tensor,
        wo: Tensor,
        wgate: Tensor,
        q_norm: Tensor,
        k_norm: Tensor,
        keys: Vec<f32>,
        values: Vec<f32>,
    },
}

pub(crate) struct Lfm3Layer {
    pub attn_norm: Tensor,
    pub post_attn_norm: Option<Tensor>,
    pub ffn_norm: Tensor,
    pub post_ffw_norm: Option<Tensor>,
    pub op: Lfm3Operator,
    pub ffn_gate: Tensor,
    pub ffn_up: Tensor,
    pub ffn_down: Tensor,
}

pub(crate) struct Lfm3 {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub params: Lfm3Params,
    pub embedding: Tensor,
    pub output_norm: Tensor,
    pub output: Option<Tensor>,
    pub rope_freqs: Option<Vec<f32>>,
    pub layers: Vec<Lfm3Layer>,
}

impl Lfm3 {
    pub(crate) fn load(mut gguf: Gguf, config: &Config, alloc_host_state: bool) -> Result<Self> {
        config.validate()?;
        if gguf.text("general.architecture")? != "lfm3" {
            return Err(invalid("expected general.architecture = 'lfm3'"));
        }
        if matches!(
            gguf.metadata.get("lfm3.attention.causal"),
            Some(Value::Bool(false))
        ) {
            return Err(invalid("non-causal lfm3 decision mode is not supported"));
        }
        if gguf.metadata.contains_key("prism.hadamard.block_size") {
            return Err(invalid("prism.hadamard is not supported on lfm3"));
        }

        let integer = |suffix: &str| gguf.integer(&format!("lfm3.{suffix}"));
        let layers = integer("block_count")?;
        let width = integer("embedding_length")?;
        let hidden = integer("feed_forward_length")?;
        let context = integer("context_length")?;
        let heads = integer("attention.head_count")?;
        let head_dim = integer("attention.key_length")?;
        let val_dim = integer("attention.value_length")?;
        let rope_dim = integer("rope.dimension_count")?;
        let l_cache = integer("shortconv.l_cache")?;
        let sliding_window = integer("attention.sliding_window")?;

        if layers == 0
            || width == 0
            || hidden == 0
            || heads == 0
            || head_dim == 0
            || head_dim % 2 != 0
            || head_dim != val_dim
            || rope_dim != head_dim
            || l_cache < 2
            || sliding_window == 0
            || sliding_window > i32::MAX as usize
            || config.context_tokens as usize > context
        {
            return Err(invalid("invalid lfm3 dimensions, l_cache, or context"));
        }

        let kv_heads: Vec<usize> = match gguf.metadata.get("lfm3.attention.head_count_kv") {
            Some(Value::Integer(v)) => vec![*v as usize; layers],
            Some(Value::Integers(vals)) if vals.len() == layers => {
                vals.iter().map(|&v| v as usize).collect()
            }
            _ => return Err(invalid("invalid lfm3.attention.head_count_kv")),
        };
        for &kvh in &kv_heads {
            if kvh != 0 && heads % kvh != 0 {
                return Err(invalid("lfm3 head_count must be divisible by head_count_kv"));
            }
        }

        let is_swa = match gguf.metadata.get("lfm3.attention.sliding_window_pattern") {
            Some(Value::Bools(b)) if b.len() == layers => b.clone(),
            _ => return Err(invalid("invalid lfm3.attention.sliding_window_pattern")),
        };
        if !is_swa.iter().any(|&s| s) {
            return Err(invalid("lfm3 requires sliding window attention layers"));
        }

        let epsilon = gguf.float("lfm3.attention.layer_norm_rms_epsilon")?;
        let rope_base = gguf.float("lfm3.rope.freq_base")?;
        let rope_base_swa = gguf.float("lfm3.rope.freq_base_swa")?;

        let vocab = gguf
            .tensors
            .get("token_embd.weight")
            .filter(|t| t.dims.len() == 2)
            .map(|t| t.dims[1])
            .ok_or_else(|| invalid("missing token_embd.weight"))?;
        if vocab == 0 || vocab > i32::MAX as usize {
            return Err(invalid("invalid lfm3 vocabulary size"));
        }

        let eos = i32::try_from(gguf.integer("tokenizer.ggml.eos_token_id")?)
            .map_err(|_| invalid("invalid eos_token_id"))?;
        if eos < 0 || eos as usize >= vocab {
            return Err(invalid("lfm3 eos_token_id exceeds vocabulary"));
        }
        let mut eog = vec![eos];
        if let Some(Value::Strings(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens")
            && let Some(Value::Integers(types)) = gguf.metadata.get("tokenizer.ggml.token_type")
        {
            for (id, (text, &kind)) in tokens.iter().zip(types).take(vocab).enumerate() {
                if kind == 3
                    && matches!(text.as_str(), "<|im_end|>" | "<|endoftext|>")
                    && !eog.contains(&(id as i32))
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
        let output = if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };

        let needs_global_rope = (0..layers).any(|il| kv_heads[il] > 0 && !is_swa[il]);
        let rope_freqs = if gguf.tensors.contains_key("rope_freqs.weight") {
            let t = gguf.tensor("rope_freqs.weight", &[head_dim / 2])?;
            let Storage::F32(vals) = t.storage else {
                return Err(invalid("rope_freqs.weight must be F32"));
            };
            if vals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
                return Err(invalid("invalid rope_freqs.weight values"));
            }
            Some(vals)
        } else if needs_global_rope {
            return Err(invalid("missing rope_freqs.weight for global lfm3 attention"));
        } else {
            None
        };

        let params = Lfm3Params {
            width,
            layers,
            heads,
            kv_heads,
            head_dim,
            hidden,
            l_cache,
            sliding_window,
            is_swa,
            epsilon,
            rope_base,
            rope_base_swa,
            vocab,
        };

        let ctx_cap = if alloc_host_state {
            config.context_tokens as usize
        } else {
            0
        };
        let d_conv = params.d_conv();
        let qw = params.q_width();
        let mut model_layers = Vec::with_capacity(layers);

        for il in 0..layers {
            let attn_norm = gguf.tensor(&format!("blk.{il}.attn_norm.weight"), &[width])?;
            let ffn_norm = gguf.tensor(&format!("blk.{il}.ffn_norm.weight"), &[width])?;

            let post_a_name = format!("blk.{il}.post_attention_norm.weight");
            let post_f_name = format!("blk.{il}.post_ffw_norm.weight");
            let post_attn_norm = if gguf.tensors.contains_key(&post_a_name) {
                Some(gguf.tensor(&post_a_name, &[width])?)
            } else {
                None
            };
            let post_ffw_norm = if gguf.tensors.contains_key(&post_f_name) {
                Some(gguf.tensor(&post_f_name, &[width])?)
            } else {
                None
            };
            if post_attn_norm.is_some() != post_ffw_norm.is_some() {
                return Err(invalid("lfm3 requires both post norms or neither"));
            }

            let ffn_gate = gguf.tensor(&format!("blk.{il}.ffn_gate.weight"), &[width, hidden])?;
            let ffn_up = gguf.tensor(&format!("blk.{il}.ffn_up.weight"), &[width, hidden])?;
            let ffn_down = gguf.tensor(&format!("blk.{il}.ffn_down.weight"), &[hidden, width])?;

            let op = if params.is_recr(il) {
                let in_proj = gguf.tensor(
                    &format!("blk.{il}.shortconv.in_proj.weight"),
                    &[width, 3 * width],
                )?;
                let out_proj = gguf.tensor(
                    &format!("blk.{il}.shortconv.out_proj.weight"),
                    &[width, width],
                )?;
                let conv_t = gguf.tensor(
                    &format!("blk.{il}.shortconv.conv.weight"),
                    &[l_cache, width],
                )?;
                let conv = match conv_t.storage {
                    Storage::F32(vals) => vals,
                    Storage::Packed { kind: 1, bytes } => bytes
                        .chunks_exact(2)
                        .map(|b| crate::gguf::half(b, 0))
                        .collect(),
                    Storage::DeferredPacked {
                        file,
                        kind: 1,
                        offset,
                        length,
                        ..
                    } => {
                        use std::io::{Read, Seek, SeekFrom};
                        let mut bytes = vec![0u8; length];
                        let mut f = file
                            .lock()
                            .map_err(|_| invalid("poisoned GGUF stream file lock"))?;
                        f.seek(SeekFrom::Start(offset))?;
                        f.read_exact(&mut bytes)?;
                        bytes
                            .chunks_exact(2)
                            .map(|b| crate::gguf::half(b, 0))
                            .collect()
                    }
                    _ => return Err(invalid("shortconv.conv.weight must be F32 or F16")),
                };
                let state_elems = if alloc_host_state { width * d_conv } else { 0 };
                Lfm3Operator::ShortConv {
                    in_proj,
                    conv,
                    out_proj,
                    state: vec![0.0; state_elems],
                }
            } else {
                let kvw = params.kv_width(il);
                let qkv_name = format!("blk.{il}.attn_qkv.weight");
                let (wq, wk, wv) = if gguf.tensors.contains_key(&qkv_name) {
                    let qkv = gguf.tensor(&qkv_name, &[width, qw + 2 * kvw])?;
                    let (wq, kv_rest) = qkv.split_rows(qw)?;
                    let (wk, wv) = kv_rest.split_rows(kvw)?;
                    (wq, wk, wv)
                } else {
                    let wq = gguf.tensor(&format!("blk.{il}.attn_q.weight"), &[width, qw])?;
                    let wk = gguf.tensor(&format!("blk.{il}.attn_k.weight"), &[width, kvw])?;
                    let wv = gguf.tensor(&format!("blk.{il}.attn_v.weight"), &[width, kvw])?;
                    (wq, wk, wv)
                };
                let wo = gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[qw, width])?;
                let wgate = gguf.tensor(&format!("blk.{il}.attn_gate.weight"), &[width, heads])?;
                let q_norm = gguf.tensor(&format!("blk.{il}.attn_q_norm.weight"), &[head_dim])?;
                let k_norm = gguf.tensor(&format!("blk.{il}.attn_k_norm.weight"), &[head_dim])?;
                let kv_elems = ctx_cap
                    .checked_mul(kvw)
                    .ok_or_else(|| invalid("lfm3 KV cache overflow"))?;
                Lfm3Operator::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    wgate,
                    q_norm,
                    k_norm,
                    keys: vec![0.0; kv_elems],
                    values: vec![0.0; kv_elems],
                }
            };

            model_layers.push(Lfm3Layer {
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffw_norm,
                op,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        gguf.tensors.retain(|name, _| {
            !name.starts_with("mm.") && !name.starts_with("v.") && !name.starts_with("a.")
        });
        if !gguf.tensors.is_empty() {
            let mut leftover: Vec<_> = gguf.tensors.keys().cloned().collect();
            leftover.sort();
            return Err(invalid(format!(
                "unsupported tensors remain in lfm3 model: {}",
                leftover.join(", ")
            )));
        }

        let info = ModelInfo {
            backend: "rust-cpu-transformer-reference".into(),
            revision: env!("CARGO_PKG_VERSION").into(),
            architecture: "lfm3".into(),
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
            layers: model_layers,
        })
    }

    pub(crate) fn reset(&mut self) {
        for layer in &mut self.layers {
            match &mut layer.op {
                Lfm3Operator::ShortConv { state, .. } => state.fill(0.0),
                Lfm3Operator::Attention { keys, values, .. } => {
                    keys.fill(0.0);
                    values.fill(0.0);
                }
            }
        }
    }

    pub(crate) fn evaluate_batch(&mut self, tokens: &[i32], start_pos: usize, logits: &mut [f32]) {
        let mut last_hidden = vec![0.0f32; self.params.width];
        self.evaluate_hidden_batch(tokens, start_pos, &mut last_hidden);
        let out_proj = self.output.as_ref().unwrap_or(&self.embedding);
        out_proj.multiply_direct(&last_hidden, 1, logits);
    }

    pub(crate) fn evaluate_hidden_batch(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        last_hidden: &mut [f32],
    ) {
        let count = tokens.len();
        let w = self.params.width;
        let eps = self.params.epsilon;
        let hidden = self.params.hidden;
        let heads = self.params.heads;
        let head_dim = self.params.head_dim;
        let qw = heads * head_dim;
        let l_cache = self.params.l_cache;
        let d_conv = self.params.d_conv();

        let mut x = vec![0.0f32; count * w];
        for (t, &tok) in tokens.iter().enumerate() {
            self.embedding.row(tok as usize, &mut x[t * w..(t + 1) * w]);
        }

        let mut normed = vec![0.0f32; count * w];
        let mut op_out = vec![0.0f32; count * w];
        let mut post_buf = vec![0.0f32; count * w];
        let mut gate = vec![0.0f32; count * hidden];
        let mut up = vec![0.0f32; count * hidden];

        for il in 0..self.params.layers {
            let is_swa = self.params.is_swa[il];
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
            let swa_win = self.params.sliding_window;
            let kv_heads = self.params.kv_heads[il];

            let layer = &mut self.layers[il];
            {
                let attn_norm_w = &layer.attn_norm;
                normed
                    .par_chunks_exact_mut(w)
                    .zip(x.par_chunks_exact(w))
                    .for_each(|(dst, src)| norm(src, attn_norm_w, eps, dst));
            }

            match &mut layer.op {
                Lfm3Operator::ShortConv {
                    in_proj,
                    conv,
                    out_proj,
                    state,
                } => {
                    let mut bcx = vec![0.0f32; count * 3 * w];
                    in_proj.multiply_direct(&normed, count, &mut bcx);
                    let y = vec![0.0f32; count * w];
                    state
                        .par_chunks_exact_mut(d_conv)
                        .enumerate()
                        .for_each(|(ch, st)| {
                            let cw = &conv[ch * l_cache..(ch + 1) * l_cache];
                            for t in 0..count {
                                let base = t * 3 * w;
                                let b_val = bcx[base + ch];
                                let c_val = bcx[base + w + ch];
                                let x_val = bcx[base + 2 * w + ch];
                                let bx = b_val * x_val;
                                let mut sum = 0.0f32;
                                for tap in 0..d_conv {
                                    sum += st[tap] * cw[tap];
                                }
                                sum += bx * cw[d_conv];
                                for tap in 0..(d_conv - 1) {
                                    st[tap] = st[tap + 1];
                                }
                                st[d_conv - 1] = bx;
                                unsafe {
                                    let ptr = y.as_ptr() as *mut f32;
                                    *ptr.add(t * w + ch) = c_val * sum;
                                }
                            }
                        });
                    out_proj.multiply_direct(&y, count, &mut op_out);
                }
                Lfm3Operator::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    wgate,
                    q_norm,
                    k_norm,
                    keys,
                    values,
                } => {
                    let kvw = kv_heads * head_dim;
                    let mut q = vec![0.0f32; count * qw];
                    let mut k = vec![0.0f32; count * kvw];
                    let mut v = vec![0.0f32; count * kvw];
                    let mut attn_gates = vec![0.0f32; count * heads];
                    Tensor::multiply_qkv(wq, wk, wv, &normed, count, &mut q, &mut k, &mut v);
                    wgate.multiply_direct(&normed, count, &mut attn_gates);

                    q.par_chunks_exact_mut(qw)
                        .zip(k.par_chunks_exact_mut(kvw))
                        .enumerate()
                        .for_each(|(t, (qt, kt))| {
                            let pos = start_pos + t;
                            let mut scratch = vec![0.0f32; head_dim];
                            for qh in qt.chunks_exact_mut(head_dim) {
                                norm(qh, q_norm, eps, &mut scratch);
                                qh.copy_from_slice(&scratch);
                                rotary_with_factors(
                                    qh, head_dim, pos, rope_base, true, factors, 1.0,
                                );
                            }
                            for kh in kt.chunks_exact_mut(head_dim) {
                                norm(kh, k_norm, eps, &mut scratch);
                                kh.copy_from_slice(&scratch);
                                rotary_with_factors(
                                    kh, head_dim, pos, rope_base, true, factors, 1.0,
                                );
                            }
                        });

                    let cache_start = start_pos * kvw;
                    let cache_end = (start_pos + count) * kvw;
                    keys[cache_start..cache_end].copy_from_slice(&k);
                    values[cache_start..cache_end].copy_from_slice(&v);

                    let divisor = (head_dim as f32).sqrt();
                    let mut attended = vec![0.0f32; count * qw];
                    {
                        let k_ref: &[f32] = keys;
                        let v_ref: &[f32] = values;
                        attended
                            .par_chunks_exact_mut(qw)
                            .zip(q.par_chunks_exact(qw))
                            .zip(attn_gates.par_chunks_exact(heads))
                            .enumerate()
                            .for_each(|(t, ((out_t, q_t), g_t))| {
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
                                    &k_ref[start * kvw..(pos + 1) * kvw],
                                    &v_ref[start * kvw..(pos + 1) * kvw],
                                    heads,
                                    kv_heads,
                                    head_dim,
                                    span,
                                    divisor,
                                    0.0,
                                    0.0,
                                    out_t,
                                    &mut scores,
                                );
                                for (h, head_slice) in out_t.chunks_exact_mut(head_dim).enumerate()
                                {
                                    let g = sigmoid(g_t[h]);
                                    for v in head_slice {
                                        *v *= g;
                                    }
                                }
                            });
                    }
                    wo.multiply_direct(&attended, count, &mut op_out);
                }
            }

            if let Some(post_a) = &layer.post_attn_norm {
                post_buf
                    .par_chunks_exact_mut(w)
                    .zip(op_out.par_chunks_exact(w))
                    .for_each(|(dst, src)| norm(src, post_a, eps, dst));
                for (xi, &pi) in x.iter_mut().zip(&post_buf) {
                    *xi += pi;
                }
            } else {
                for (xi, &oi) in x.iter_mut().zip(&op_out) {
                    *xi += oi;
                }
            }

            {
                let ffn_norm_w = &layer.ffn_norm;
                normed
                    .par_chunks_exact_mut(w)
                    .zip(x.par_chunks_exact(w))
                    .for_each(|(dst, src)| norm(src, ffn_norm_w, eps, dst));
            }
            Tensor::multiply_pair(
                &layer.ffn_gate,
                &layer.ffn_up,
                &normed,
                count,
                &mut gate,
                &mut up,
            );
            gate.par_iter_mut()
                .zip(up.par_iter())
                .for_each(|(g, &u)| *g = silu(*g) * u);
            layer.ffn_down.multiply_direct(&gate, count, &mut op_out);

            if let Some(post_f) = &layer.post_ffw_norm {
                post_buf
                    .par_chunks_exact_mut(w)
                    .zip(op_out.par_chunks_exact(w))
                    .for_each(|(dst, src)| norm(src, post_f, eps, dst));
                for (xi, &pi) in x.iter_mut().zip(&post_buf) {
                    *xi += pi;
                }
            } else {
                for (xi, &oi) in x.iter_mut().zip(&op_out) {
                    *xi += oi;
                }
            }
        }

        norm(
            &x[(count - 1) * w..count * w],
            &self.output_norm,
            eps,
            last_hidden,
        );
    }

    pub(crate) fn embed_sequence(&mut self, tokens: &[i32]) -> Vec<f32> {
        self.reset();
        let mut out = vec![0.0f32; self.params.width];
        self.evaluate_hidden_batch(tokens, 0, &mut out);
        l2_normalize(&mut out);
        self.reset();
        out
    }
}
