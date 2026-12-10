//! Bidirectional BERT (`bert`: `mxbai-embed-large`, `bge-*`, `all-minilm`) and
//! Nomic-BERT (`nomic-bert`: `nomic-embed-text`) embedding encoders for `/v1/embeddings`.

use crate::{
    Config, Error, Result,
    backend::{ModelInfo, l2_normalize},
    cpu::rotary,
    gguf::{Gguf, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};

enum BertQkv {
    Fused {
        w: Tensor,
        b: Option<Tensor>,
    },
    Split {
        wq: Tensor,
        bq: Option<Tensor>,
        wk: Tensor,
        bk: Option<Tensor>,
        wv: Tensor,
        bv: Option<Tensor>,
    },
}

enum BertFfn {
    Gelu {
        up: Tensor,
        up_b: Option<Tensor>,
        down: Tensor,
        down_b: Option<Tensor>,
    },
    Swiglu {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    },
}

struct BertLayer {
    qkv: BertQkv,
    wo: Tensor,
    bo: Option<Tensor>,
    attn_out_norm_w: Tensor,
    attn_out_norm_b: Option<Tensor>,
    ffn: BertFfn,
    layer_out_norm_w: Tensor,
    layer_out_norm_b: Option<Tensor>,
}

pub(crate) struct BertEncoder {
    pub(crate) info: ModelInfo,
    pub(crate) tokenizer: Result<Tokenizer>,
    pub(crate) eog: Vec<i32>,
    width: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    rope_base: Option<f32>,
    pooling_type: u32, // 1 = MEAN, 2 = CLS
    embedding: Tensor,
    token_types: Option<Tensor>,
    position_embd: Option<Tensor>,
    embd_norm_w: Tensor,
    embd_norm_b: Option<Tensor>,
    layers: Vec<BertLayer>,
}

fn layer_norm(x: &mut [f32], w: &[f32], b: Option<&[f32]>, eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().copied().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = (var + eps).sqrt().recip();
    for (i, v) in x.iter_mut().enumerate() {
        let norm = (*v - mean) * inv * w[i];
        *v = match b {
            Some(bias) => norm + bias[i],
            None => norm,
        };
    }
}

fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn opt_tensor(gguf: &mut Gguf, name: &str, dims: &[usize]) -> Result<Option<Tensor>> {
    if gguf.tensors.contains_key(name) {
        Ok(Some(gguf.tensor(name, dims)?))
    } else {
        Ok(None)
    }
}

impl BertEncoder {
    pub(crate) fn load(mut gguf: Gguf, config: &Config) -> Result<Self> {
        let arch = gguf.text("general.architecture")?.to_owned();
        if !matches!(arch.as_str(), "bert" | "nomic-bert") {
            return Err(invalid(format!("expected bert or nomic-bert, got {arch}")));
        }
        let is_nomic = arch == "nomic-bert";
        let int = |k: &str| gguf.integer(&format!("{arch}.{k}"));
        let context = int("context_length")?;
        let width = int("embedding_length")?;
        let hidden = int("feed_forward_length")?;
        let n_layers = int("block_count")?;
        let heads = int("attention.head_count")?;
        if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
            return Err(invalid("invalid bert width or head_count"));
        }
        let head_dim = width / heads;
        let eps = gguf
            .float(&format!("{arch}.attention.layer_norm_epsilon"))
            .or_else(|_| gguf.float(&format!("{arch}.attention.layer_norm_rms_epsilon")))
            .unwrap_or(1e-12);
        let rope_base = if is_nomic {
            Some(gguf.float(&format!("{arch}.rope.freq_base")).unwrap_or(1000.0))
        } else {
            None
        };
        let pooling_type = match gguf.metadata.get(&format!("{arch}.pooling_type")) {
            Some(Value::Integer(p)) => *p as u32,
            _ => if is_nomic { 1 } else { 2 }, // MEAN for nomic-bert, CLS for standard bert
        };
        let vocab = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|e| e.dims.get(1).copied())
            .ok_or_else(|| invalid("missing token_embd.weight"))?;

        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let token_types = if let Some(entry) = gguf.tensors.get("token_types.weight") {
            let rows = entry.dims.get(1).copied().unwrap_or(1);
            Some(gguf.tensor("token_types.weight", &[width, rows])?)
        } else {
            None
        };
        let position_embd = if !is_nomic && gguf.tensors.contains_key("position_embd.weight") {
            Some(gguf.tensor("position_embd.weight", &[width, context])?)
        } else {
            None
        };
        let embd_norm_w = gguf.tensor("token_embd_norm.weight", &[width])?;
        let embd_norm_b = opt_tensor(&mut gguf, "token_embd_norm.bias", &[width])?;

        let mut layers = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            let qkv = if gguf.tensors.contains_key(&format!("blk.{il}.attn_qkv.weight")) {
                BertQkv::Fused {
                    w: gguf.tensor(&format!("blk.{il}.attn_qkv.weight"), &[width, 3 * width])?,
                    b: opt_tensor(&mut gguf, &format!("blk.{il}.attn_qkv.bias"), &[3 * width])?,
                }
            } else {
                BertQkv::Split {
                    wq: gguf.tensor(&format!("blk.{il}.attn_q.weight"), &[width, width])?,
                    bq: opt_tensor(&mut gguf, &format!("blk.{il}.attn_q.bias"), &[width])?,
                    wk: gguf.tensor(&format!("blk.{il}.attn_k.weight"), &[width, width])?,
                    bk: opt_tensor(&mut gguf, &format!("blk.{il}.attn_k.bias"), &[width])?,
                    wv: gguf.tensor(&format!("blk.{il}.attn_v.weight"), &[width, width])?,
                    bv: opt_tensor(&mut gguf, &format!("blk.{il}.attn_v.bias"), &[width])?,
                }
            };
            let wo = gguf.tensor(&format!("blk.{il}.attn_output.weight"), &[width, width])?;
            let bo = opt_tensor(&mut gguf, &format!("blk.{il}.attn_output.bias"), &[width])?;
            let attn_out_norm_w =
                gguf.tensor(&format!("blk.{il}.attn_output_norm.weight"), &[width])?;
            let attn_out_norm_b =
                opt_tensor(&mut gguf, &format!("blk.{il}.attn_output_norm.bias"), &[width])?;

            let ffn = if gguf.tensors.contains_key(&format!("blk.{il}.ffn_gate.weight")) {
                BertFfn::Swiglu {
                    gate: gguf.tensor(&format!("blk.{il}.ffn_gate.weight"), &[width, hidden])?,
                    up: gguf.tensor(&format!("blk.{il}.ffn_up.weight"), &[width, hidden])?,
                    down: gguf.tensor(&format!("blk.{il}.ffn_down.weight"), &[hidden, width])?,
                }
            } else {
                BertFfn::Gelu {
                    up: gguf.tensor(&format!("blk.{il}.ffn_up.weight"), &[width, hidden])?,
                    up_b: opt_tensor(&mut gguf, &format!("blk.{il}.ffn_up.bias"), &[hidden])?,
                    down: gguf.tensor(&format!("blk.{il}.ffn_down.weight"), &[hidden, width])?,
                    down_b: opt_tensor(&mut gguf, &format!("blk.{il}.ffn_down.bias"), &[width])?,
                }
            };
            let layer_out_norm_w =
                gguf.tensor(&format!("blk.{il}.layer_output_norm.weight"), &[width])?;
            let layer_out_norm_b =
                opt_tensor(&mut gguf, &format!("blk.{il}.layer_output_norm.bias"), &[width])?;
            layers.push(BertLayer {
                qkv,
                wo,
                bo,
                attn_out_norm_w,
                attn_out_norm_b,
                ffn,
                layer_out_norm_w,
                layer_out_norm_b,
            });
        }

        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);
        let eos = gguf.integer("tokenizer.ggml.eos_token_id").unwrap_or(102) as i32;
        let ctx_tokens = config.context_tokens.min(context as u32);
        let info = ModelInfo {
            architecture: arch,
            backend: "rust-cpu".into(),
            parameters: gguf.parameters,
            weight_bytes: gguf.file_bytes,
            context_tokens: ctx_tokens,
            batch_tokens: config.batch_tokens.min(ctx_tokens),
            vocab_tokens: vocab as u32,
            tensor_types: gguf.tensor_types,
            capabilities: crate::backend::Capabilities {
                token_step: false,
                chunked_prefill: false,
            },
            revision: String::new(),
        };

        Ok(Self {
            info,
            tokenizer,
            eog: vec![eos],
            width,
            hidden,
            heads,
            head_dim,
            eps,
            rope_base,
            pooling_type,
            embedding,
            token_types,
            position_embd,
            embd_norm_w,
            embd_norm_b,
            layers,
        })
    }

    pub(crate) fn embed_sequence(&self, tokens: &[i32]) -> Result<Vec<f32>> {
        let n = tokens.len();
        if n == 0 || n > self.info.context_tokens as usize {
            return Err(Error::Invalid("invalid BERT embedding sequence length".into()));
        }
        let w = self.width;
        let mut x = vec![0.0f32; n * w];
        let mut type0 = vec![0.0f32; w];
        if let Some(tt) = &self.token_types {
            tt.row(0, &mut type0);
        }
        let mut pos_row = vec![0.0f32; w];
        for (t, &tok) in tokens.iter().enumerate() {
            let dst = &mut x[t * w..(t + 1) * w];
            self.embedding.row(tok as usize, dst);
            if self.token_types.is_some() {
                for (d, &ttv) in dst.iter_mut().zip(&type0) {
                    *d += ttv;
                }
            }
            if let Some(pe) = &self.position_embd {
                pe.row(t, &mut pos_row);
                for (d, &pv) in dst.iter_mut().zip(&pos_row) {
                    *d += pv;
                }
            }
            layer_norm(
                dst,
                self.embd_norm_w.floats(),
                self.embd_norm_b.as_ref().map(Tensor::floats),
                self.eps,
            );
        }

        let mut q = vec![0.0f32; n * w];
        let mut k = vec![0.0f32; n * w];
        let mut v = vec![0.0f32; n * w];
        let mut qkv_buf = vec![0.0f32; n * 3 * w];
        let mut attended = vec![0.0f32; n * w];
        let mut proj = vec![0.0f32; n * w];
        let mut gate_buf = vec![0.0f32; n * self.hidden];
        let mut up_buf = vec![0.0f32; n * self.hidden];
        let mut scores = vec![0.0f32; n];
        let attn_scale = (self.head_dim as f32).sqrt().recip();

        for layer in &self.layers {
            match &layer.qkv {
                BertQkv::Fused { w: wqkv, b } => {
                    wqkv.multiply_direct(&x, n, &mut qkv_buf);
                    if let Some(bias) = b {
                        let bf = bias.floats();
                        for t in 0..n {
                            for (o, &bv) in qkv_buf[t * 3 * w..(t + 1) * 3 * w].iter_mut().zip(bf) {
                                *o += bv;
                            }
                        }
                    }
                    for t in 0..n {
                        let src = &qkv_buf[t * 3 * w..(t + 1) * 3 * w];
                        q[t * w..(t + 1) * w].copy_from_slice(&src[0..w]);
                        k[t * w..(t + 1) * w].copy_from_slice(&src[w..2 * w]);
                        v[t * w..(t + 1) * w].copy_from_slice(&src[2 * w..3 * w]);
                    }
                }
                BertQkv::Split { wq, bq, wk, bk, wv, bv } => {
                    Tensor::multiply_qkv(wq, wk, wv, &x, n, &mut q, &mut k, &mut v);
                    for (buf, bias) in [(&mut q, bq), (&mut k, bk), (&mut v, bv)] {
                        if let Some(b) = bias {
                            let bf = b.floats();
                            for t in 0..n {
                                for (o, &bv) in buf[t * w..(t + 1) * w].iter_mut().zip(bf) {
                                    *o += bv;
                                }
                            }
                        }
                    }
                }
            }

            if let Some(base) = self.rope_base {
                for t in 0..n {
                    rotary(&mut q[t * w..(t + 1) * w], self.head_dim, t, base, true);
                    rotary(&mut k[t * w..(t + 1) * w], self.head_dim, t, base, true);
                }
            }

            attended.fill(0.0);
            for t in 0..n {
                for h in 0..self.heads {
                    let qh = &q[t * w + h * self.head_dim..t * w + (h + 1) * self.head_dim];
                    let mut m = f32::NEG_INFINITY;
                    for tk in 0..n {
                        let kh = &k[tk * w + h * self.head_dim..tk * w + (h + 1) * self.head_dim];
                        let s = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f32>() * attn_scale;
                        scores[tk] = s;
                        if s > m {
                            m = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores[..n] {
                        *s = (*s - m).exp();
                        sum += *s;
                    }
                    let inv = sum.recip();
                    let dst = &mut attended[t * w + h * self.head_dim..t * w + (h + 1) * self.head_dim];
                    for tk in 0..n {
                        let p = scores[tk] * inv;
                        let vh = &v[tk * w + h * self.head_dim..tk * w + (h + 1) * self.head_dim];
                        for (o, &vv) in dst.iter_mut().zip(vh) {
                            *o += p * vv;
                        }
                    }
                }
            }

            layer.wo.multiply_direct(&attended, n, &mut proj);
            let bo = layer.bo.as_ref().map(Tensor::floats);
            let anw = layer.attn_out_norm_w.floats();
            let anb = layer.attn_out_norm_b.as_ref().map(Tensor::floats);
            for t in 0..n {
                let xt = &mut x[t * w..(t + 1) * w];
                let pt = &proj[t * w..(t + 1) * w];
                for i in 0..w {
                    xt[i] += pt[i] + bo.map_or(0.0, |b| b[i]);
                }
                layer_norm(xt, anw, anb, self.eps);
            }

            match &layer.ffn {
                BertFfn::Gelu { up, up_b, down, down_b } => {
                    up.multiply_direct(&x, n, &mut up_buf);
                    let ub = up_b.as_ref().map(Tensor::floats);
                    for t in 0..n {
                        let row = &mut up_buf[t * self.hidden..(t + 1) * self.hidden];
                        for (i, val) in row.iter_mut().enumerate() {
                            *val = gelu_erf(*val + ub.map_or(0.0, |b| b[i]));
                        }
                    }
                    down.multiply_direct(&up_buf, n, &mut proj);
                    let db = down_b.as_ref().map(Tensor::floats);
                    let lnw = layer.layer_out_norm_w.floats();
                    let lnb = layer.layer_out_norm_b.as_ref().map(Tensor::floats);
                    for t in 0..n {
                        let xt = &mut x[t * w..(t + 1) * w];
                        let pt = &proj[t * w..(t + 1) * w];
                        for i in 0..w {
                            xt[i] += pt[i] + db.map_or(0.0, |b| b[i]);
                        }
                        layer_norm(xt, lnw, lnb, self.eps);
                    }
                }
                BertFfn::Swiglu { gate, up, down } => {
                    Tensor::multiply_pair(gate, up, &x, n, &mut gate_buf, &mut up_buf);
                    for (g, &u) in gate_buf.iter_mut().zip(&up_buf) {
                        *g = (*g / (1.0 + (-*g).exp())) * u;
                    }
                    down.multiply_direct(&gate_buf, n, &mut proj);
                    let lnw = layer.layer_out_norm_w.floats();
                    let lnb = layer.layer_out_norm_b.as_ref().map(Tensor::floats);
                    for t in 0..n {
                        let xt = &mut x[t * w..(t + 1) * w];
                        let pt = &proj[t * w..(t + 1) * w];
                        for i in 0..w {
                            xt[i] += pt[i];
                        }
                        layer_norm(xt, lnw, lnb, self.eps);
                    }
                }
            }
        }

        let mut pooled = vec![0.0f32; w];
        if self.pooling_type == 2 {
            // CLS pooling (token 0)
            pooled.copy_from_slice(&x[..w]);
        } else {
            // MEAN pooling across all tokens
            let inv_n = (n as f32).recip();
            for t in 0..n {
                for (dst, &v) in pooled.iter_mut().zip(&x[t * w..(t + 1) * w]) {
                    *dst += v * inv_n;
                }
            }
        }
        l2_normalize(&mut pooled);
        Ok(pooled)
    }
}
