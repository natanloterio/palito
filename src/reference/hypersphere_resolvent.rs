//! CPU reference & fallback execution for `general.architecture = "hypersphere_resolvent"`.
//!
//! Supports both pure Resolvent models and `5:1` Sink-Free Multi-Head Latent Attention (MLA)
//! hybrids, with either Riemannian hyperspherical residual transport (`S^{D-1}(sqrt(D))`)
//! or Pre-RMSNorm Euclidean residuals, over any packed or F32 GGUF tensor type.

use crate::{
    Config, Result,
    backend::{Capabilities, ModelInfo},
    cpu::norm,
    gguf::{Gguf, Tensor, Value},
    tokenizer::Tokenizer,
    transformer::invalid,
};

#[derive(Clone, Debug)]
pub(crate) struct HrParams {
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    pub d_head: usize,
    pub hidden: usize,
    pub chunk_size: usize,
    pub n_landmarks: usize,
    pub gamma_max: f32,
    pub use_hypersphere: bool,
    pub hybrid_mla_interval: usize,
    pub mla_kv_lora_rank: usize,
    pub mla_qk_rope_dim: usize,
    pub rope_theta: f32,
    pub epsilon: f32,
    pub max_cand: usize,
}

impl HrParams {
    pub fn is_mla_layer(&self, idx: usize) -> bool {
        self.hybrid_mla_interval > 0 && (idx + 1) % self.hybrid_mla_interval == 0
    }
}

pub(crate) struct ResolventLayer {
    pub conv_w0: Tensor,
    pub conv_w1: Tensor,
    pub gate_shift: Tensor,
    pub w_q: Tensor,
    pub w_k: Tensor,
    pub w_v: Tensor,
    pub w_o: Tensor,
    pub w_gates: Tensor,
    pub b_gates: Tensor,
    pub theta_s0: Tensor,
    pub theta_gamma: Tensor,
    pub landmark_queries: Tensor,
    pub theta_pool_sharp: Tensor,
    pub theta_ep_sharp: Tensor,
    pub theta_recency: Tensor,
    pub fast1_norm: Tensor,
    pub res_norm: Tensor,
    pub ep_norm: Tensor,
    // Mutable host state (only allocated when `host_state == true`)
    pub prev_x: Vec<f32>,
    pub prev_k: Vec<f32>,
    pub s_mat: Vec<f32>,
    pub r_bound: Vec<f32>,
    pub cand_k: Vec<f32>,
    pub cand_v: Vec<f32>,
}

pub(crate) struct MlaLayer {
    pub w_q_nope: Tensor,
    pub w_q_rope: Tensor,
    pub w_dkv: Tensor,
    pub kv_norm: Tensor,
    pub w_uk: Tensor,
    pub w_uv: Tensor,
    pub w_k_rope: Tensor,
    pub w_sink_gate: Tensor,
    pub b_sink_gate: Tensor,
    pub w_o: Tensor,
    // Mutable host KV cache (only allocated when `host_state == true`)
    pub cache_k_nope: Vec<f32>,
    pub cache_v: Vec<f32>,
    pub cache_k_rope: Vec<f32>,
}

pub(crate) enum HrMixer {
    Resolvent(Box<ResolventLayer>),
    Mla(Box<MlaLayer>),
}

pub(crate) struct HrLayer {
    pub mixer: HrMixer,
    pub eta_mix: Option<Tensor>,
    pub eta_ffn: Option<Tensor>,
    pub attn_norm: Option<Tensor>,
    pub ffn_norm: Option<Tensor>,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

pub(crate) struct HypersphereResolvent {
    pub info: ModelInfo,
    pub tokenizer: Result<Tokenizer>,
    pub eog: Vec<i32>,
    pub params: HrParams,
    pub embedding: Tensor,
    pub output_norm: Tensor,
    pub output: Option<Tensor>,
    pub layers: Vec<HrLayer>,
}

#[inline]
fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

#[inline]
fn silu(z: f32) -> f32 {
    z * sigmoid(z)
}

#[inline]
fn softplus(z: f32) -> f32 {
    if z > 20.0 {
        z
    } else {
        (1.0 + z.exp()).ln()
    }
}

/// Exact 32-hop Euler Neumann Resolvent `R = M(I+M)(I+M^2)(I+M^4)(I+M^8)(I+M^16)`
/// with Schatten-8 + Schur spectral guard `||M||_2 <= gamma < 1`.
pub(crate) fn compute_resolvent_euler32(
    s_all: &[f32],
    theta_gamma: &[f32],
    gamma_max: f32,
    heads: usize,
    d: usize,
) -> Vec<f32> {
    let mut r_out = vec![0.0f32; heads * d * d];
    let matmul = |a: &[f32], b: &[f32]| -> Vec<f32> {
        let mut c = vec![0.0f32; d * d];
        for i in 0..d {
            for k in 0..d {
                let aik = a[i * d + k];
                for j in 0..d {
                    c[i * d + j] += aik * b[k * d + j];
                }
            }
        }
        c
    };
    let add_eye = |a: &[f32]| -> Vec<f32> {
        let mut c = a.to_vec();
        for i in 0..d {
            c[i * d + i] += 1.0;
        }
        c
    };

    for h in 0..heads {
        let s = &s_all[h * d * d..(h + 1) * d * d];
        let mut norm_1 = 0.0f32;
        let mut norm_inf = 0.0f32;
        for i in 0..d {
            let mut row_s = 0.0f32;
            let mut col_s = 0.0f32;
            for j in 0..d {
                row_s += s[i * d + j].abs();
                col_s += s[j * d + i].abs();
            }
            norm_inf = norm_inf.max(row_s);
            norm_1 = norm_1.max(col_s);
        }
        let schur = (norm_1 * norm_inf + 1e-12).sqrt();

        let mut st = vec![0.0f32; d * d];
        for i in 0..d {
            for j in 0..d {
                st[i * d + j] = s[j * d + i];
            }
        }
        let gram = matmul(&st, s);
        let gram2 = matmul(&gram, &gram);
        let sum_sq: f32 = gram2.iter().map(|v| v * v).sum();
        let s8 = (sum_sq + 1e-12).powf(0.125);

        let rho = s8.min(schur).max(1.0);
        let gamma = gamma_max * sigmoid(theta_gamma[h]);
        let scale = gamma / rho;

        let m1: Vec<f32> = s.iter().map(|v| v * scale).collect();
        let m2 = matmul(&m1, &m1);
        let m4 = matmul(&m2, &m2);
        let m8 = matmul(&m4, &m4);
        let m16 = matmul(&m8, &m8);

        let mut p = add_eye(&m1);
        p = matmul(&p, &add_eye(&m2));
        p = matmul(&p, &add_eye(&m4));
        p = matmul(&p, &add_eye(&m8));
        p = matmul(&p, &add_eye(&m16));
        let r_h = matmul(&m1, &p);
        r_out[h * d * d..(h + 1) * d * d].copy_from_slice(&r_h);
    }
    r_out
}

pub(crate) fn initial_s0_and_r0(
    theta_s0: &[f32],
    theta_gamma: &[f32],
    gamma_max: f32,
    heads: usize,
    d_head: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut s0 = vec![0.0f32; heads * d_head * d_head];
    for h in 0..heads {
        let scale = theta_s0[h].tanh();
        for i in 0..d_head {
            s0[h * d_head * d_head + i * d_head + i] = scale;
        }
    }
    let r0 = compute_resolvent_euler32(&s0, theta_gamma, gamma_max, heads, d_head);
    (s0, r0)
}

fn sphere_project_inplace(h: &mut [f32]) {
    let d = h.len() as f32;
    let sum_sq: f32 = h.iter().map(|v| v * v).sum();
    let r = sum_sq.max(1e-12).sqrt();
    let scale = d.sqrt() / r;
    for v in h.iter_mut() {
        *v *= scale;
    }
}

fn sphere_step_inplace(h: &mut [f32], f: &[f32], raw_eta: f32) {
    let d = h.len() as f32;
    let dot_hf: f32 = h.iter().zip(f).map(|(a, b)| a * b).sum();
    let p = dot_hf / d;
    let eta = softplus(raw_eta);
    let mut sum_y2 = 0.0f32;
    for (hi, &fi) in h.iter_mut().zip(f) {
        let vi = fi - p * *hi;
        let yi = *hi + eta * vi;
        *hi = yi;
        sum_y2 += yi * yi;
    }
    let r = sum_y2.sqrt().max(1e-6);
    let scale = d.sqrt() / r;
    for hi in h.iter_mut() {
        *hi *= scale;
    }
}

fn rms_norm_slice(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let sum_sq: f32 = x.iter().map(|v| v * v).sum();
    let inv = (sum_sq / (x.len() as f32) + eps).sqrt().recip();
    for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(w) {
        *o = xi * inv * wi;
    }
}

impl HypersphereResolvent {
    pub fn load(mut gguf: Gguf, config: &Config, host_state: bool) -> Result<Self> {
        let integer = |key: &str| gguf.integer(&format!("hypersphere_resolvent.{key}"));
        let opt_integer = |key: &str, default: usize| -> Result<usize> {
            match gguf.metadata.get(&format!("hypersphere_resolvent.{key}")) {
                Some(Value::Integer(v)) => {
                    usize::try_from(*v).map_err(|_| invalid(format!("{key} overflow")))
                }
                None => Ok(default),
                _ => Err(invalid(format!("invalid integer {key}"))),
            }
        };
        let trained_ctx = integer("context_length")?;
        let context = config.context_tokens as usize;
        if context == 0 || context > trained_ctx {
            return Err(invalid("invalid hypersphere_resolvent context"));
        }

        let width = integer("embedding_length")?;
        let count = integer("block_count")?;
        let hidden = integer("feed_forward_length")?;
        let heads = integer("attention.head_count")?;
        let chunk_size = integer("chunk_size")?;
        let n_landmarks = integer("n_landmarks")?;
        let hybrid_mla_interval = opt_integer("hybrid_mla_interval", 0)?;
        let mla_kv_lora_rank = opt_integer("mla_kv_lora_rank", 192)?;
        let mla_qk_rope_dim = opt_integer("mla_qk_rope_dim", 32)?;

        if width == 0
            || heads == 0
            || width % heads != 0
            || hidden == 0
            || count == 0
            || chunk_size == 0
            || n_landmarks == 0
        {
            return Err(invalid("invalid hypersphere_resolvent dimensions"));
        }
        let d_head = width / heads;
        if !d_head.is_power_of_two() || !(16..=256).contains(&d_head) {
            return Err(invalid(
                "hypersphere_resolvent d_head must be a power of two in 16..=256",
            ));
        }
        if hybrid_mla_interval > 0
            && (mla_kv_lora_rank == 0 || mla_qk_rope_dim == 0 || mla_qk_rope_dim % 2 != 0)
        {
            return Err(invalid("invalid hypersphere_resolvent MLA dimensions"));
        }

        let epsilon = gguf.float("hypersphere_resolvent.attention.layer_norm_rms_epsilon")?;
        let rope_theta = gguf.float("hypersphere_resolvent.rope.freq_base")?;
        let gamma_max = gguf.float("hypersphere_resolvent.gamma_max")?;
        if gamma_max >= 1.0 {
            return Err(invalid("hypersphere_resolvent gamma_max must be < 1.0"));
        }
        let use_hypersphere = match gguf.metadata.get("hypersphere_resolvent.use_hypersphere") {
            Some(Value::Bool(v)) => *v,
            None => true,
            _ => return Err(invalid("invalid hypersphere_resolvent.use_hypersphere")),
        };

        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(tokens))
                if !tokens.is_empty() && tokens.len() <= i32::MAX as usize =>
            {
                tokens.len()
            }
            _ => return Err(invalid("invalid hypersphere_resolvent vocabulary")),
        };
        let eos = gguf.integer("tokenizer.ggml.eos_token_id")?;
        if eos >= vocab {
            return Err(invalid("hypersphere_resolvent EOS exceeds vocabulary"));
        }
        let mut eog = vec![eos as i32];
        if let (Some(Value::Strings(tokens)), Some(Value::Integers(types))) = (
            gguf.metadata.get("tokenizer.ggml.tokens"),
            gguf.metadata.get("tokenizer.ggml.token_type"),
        ) {
            for (id, (text, kind)) in tokens.iter().zip(types).enumerate() {
                if id != eos
                    && *kind == 3
                    && matches!(text.as_str(), "<|endoftext|>" | "<|im_end|>")
                {
                    eog.push(id as i32);
                }
            }
        }

        let max_chunks = context.div_ceil(chunk_size) + 2;
        let max_cand = 2 * chunk_size + max_chunks * n_landmarks;
        let params = HrParams {
            width,
            layers: count,
            heads,
            d_head,
            hidden,
            chunk_size,
            n_landmarks,
            gamma_max,
            use_hypersphere,
            hybrid_mla_interval,
            mla_kv_lora_rank,
            mla_qk_rope_dim,
            rope_theta,
            epsilon,
            max_cand,
        };

        let tokenizer = Tokenizer::from_metadata(&gguf.metadata);
        let embedding = gguf.tensor("token_embd.weight", &[width, vocab])?;
        let output_norm = gguf.tensor("output_norm.weight", &[width])?;
        let output = if gguf.tensors.contains_key("output.weight") {
            Some(gguf.tensor("output.weight", &[width, vocab])?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let mut tensor = |name: &str, shape: &[usize]| gguf.tensor(&format!("blk.{i}.{name}"), shape);
            let mixer = if params.is_mla_layer(i) {
                let d_c = mla_kv_lora_rank;
                let d_r = mla_qk_rope_dim;
                HrMixer::Mla(Box::new(MlaLayer {
                    w_q_nope: tensor("mla_q_nope.weight", &[width, width])?,
                    w_q_rope: tensor("mla_q_rope.weight", &[width, heads * d_r])?,
                    w_dkv: tensor("mla_dkv.weight", &[width, d_c])?,
                    kv_norm: tensor("mla_kv_norm.weight", &[d_c])?,
                    w_uk: tensor("mla_uk.weight", &[d_c, width])?,
                    w_uv: tensor("mla_uv.weight", &[d_c, width])?,
                    w_k_rope: tensor("mla_k_rope.weight", &[width, d_r])?,
                    w_sink_gate: tensor("mla_sink_gate.weight", &[width, heads])?,
                    b_sink_gate: tensor("mla_sink_gate.bias", &[heads])?,
                    w_o: tensor("attn_output.weight", &[width, width])?,
                    cache_k_nope: vec![0.0; if host_state { context * width } else { 0 }],
                    cache_v: vec![0.0; if host_state { context * width } else { 0 }],
                    cache_k_rope: vec![0.0; if host_state { context * d_r } else { 0 }],
                }))
            } else {
                let theta_s0 = tensor("theta_s0", &[heads])?;
                let theta_gamma = tensor("theta_gamma", &[heads])?;
                let (s0, r0) = if host_state {
                    initial_s0_and_r0(
                        theta_s0.floats(),
                        theta_gamma.floats(),
                        gamma_max,
                        heads,
                        d_head,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                HrMixer::Resolvent(Box::new(ResolventLayer {
                    conv_w0: tensor("conv_w0", &[width])?,
                    conv_w1: tensor("conv_w1", &[width])?,
                    gate_shift: tensor("gate_shift", &[width])?,
                    w_q: tensor("attn_q.weight", &[width, width])?,
                    w_k: tensor("attn_k.weight", &[width, width])?,
                    w_v: tensor("attn_v.weight", &[width, width])?,
                    w_o: tensor("attn_output.weight", &[width, width])?,
                    w_gates: tensor("ssm_gates.weight", &[width, 5 * heads])?,
                    b_gates: tensor("ssm_gates.bias", &[5 * heads])?,
                    theta_s0,
                    theta_gamma,
                    landmark_queries: tensor("landmark_queries", &[heads * n_landmarks * d_head])?,
                    theta_pool_sharp: tensor("theta_pool_sharp", &[heads])?,
                    theta_ep_sharp: tensor("theta_ep_sharp", &[heads])?,
                    theta_recency: tensor("theta_recency", &[heads])?,
                    fast1_norm: tensor("fast1_norm.weight", &[width])?,
                    res_norm: tensor("res_norm.weight", &[width])?,
                    ep_norm: tensor("ep_norm.weight", &[width])?,
                    prev_x: vec![0.0; if host_state { width } else { 0 }],
                    prev_k: vec![0.0; if host_state { width } else { 0 }],
                    s_mat: s0,
                    r_bound: r0,
                    cand_k: vec![0.0; if host_state { heads * max_cand * d_head } else { 0 }],
                    cand_v: vec![0.0; if host_state { heads * max_cand * d_head } else { 0 }],
                }))
            };

            let (eta_mix, eta_ffn, attn_norm, ffn_norm) = if use_hypersphere {
                (
                    Some(tensor("eta_mix", &[1])?),
                    Some(tensor("eta_ffn", &[1])?),
                    None,
                    None,
                )
            } else {
                (
                    None,
                    None,
                    Some(tensor("attn_norm.weight", &[width])?),
                    Some(tensor("ffn_norm.weight", &[width])?),
                )
            };

            layers.push(HrLayer {
                mixer,
                eta_mix,
                eta_ffn,
                attn_norm,
                ffn_norm,
                gate: tensor("ffn_gate.weight", &[width, hidden])?,
                up: tensor("ffn_up.weight", &[width, hidden])?,
                down: tensor("ffn_down.weight", &[hidden, width])?,
            });
        }

        if !gguf.tensors.is_empty() {
            return Err(invalid(
                "unsupported extra tensors remain in hypersphere_resolvent GGUF",
            ));
        }

        Ok(Self {
            info: ModelInfo {
                backend: "rust-cpu-transformer-reference".into(),
                revision: env!("CARGO_PKG_VERSION").into(),
                architecture: "hypersphere_resolvent".into(),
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
        let p = &self.params;
        for layer in &mut self.layers {
            match &mut layer.mixer {
                HrMixer::Resolvent(r) => {
                    r.prev_x.fill(0.0);
                    r.prev_k.fill(0.0);
                    let (s0, r0) = initial_s0_and_r0(
                        r.theta_s0.floats(),
                        r.theta_gamma.floats(),
                        p.gamma_max,
                        p.heads,
                        p.d_head,
                    );
                    r.s_mat.copy_from_slice(&s0);
                    r.r_bound.copy_from_slice(&r0);
                    r.cand_k.fill(0.0);
                    r.cand_v.fill(0.0);
                }
                HrMixer::Mla(m) => {
                    m.cache_k_nope.fill(0.0);
                    m.cache_v.fill(0.0);
                    m.cache_k_rope.fill(0.0);
                }
            }
        }
    }

    pub fn step(&mut self, token: i32, pos: usize, logits: &mut [f32]) {
        let mut x_in = vec![0.0f32; self.params.width];
        self.step_hidden(token, pos, &mut x_in);
        if let Some(out_w) = &self.output {
            out_w.multiply_columns(&x_in, 1, logits);
        } else {
            self.embedding.multiply_columns(&x_in, 1, logits);
        }
    }

    pub fn step_hidden(&mut self, token: i32, pos: usize, hidden_out: &mut [f32]) {
        let p = &self.params;
        assert_eq!(self.layers.len(), p.layers);
        let w = p.width;
        let mut h_cur = vec![0.0f32; w];
        let mut x_in = vec![0.0f32; w];
        let mut mix_out = vec![0.0f32; w];
        let mut gate_buf = vec![0.0f32; p.hidden];
        let mut up_buf = vec![0.0f32; p.hidden];
        let mut ffn_out = vec![0.0f32; w];

        self.embedding.row(token as usize, &mut h_cur);
        if p.use_hypersphere {
            sphere_project_inplace(&mut h_cur);
        }

        for layer in &mut self.layers {
            if p.use_hypersphere {
                x_in.copy_from_slice(&h_cur);
            } else {
                norm(
                    &h_cur,
                    layer.attn_norm.as_ref().expect("attn_norm"),
                    p.epsilon,
                    &mut x_in,
                );
            }

            match &mut layer.mixer {
                HrMixer::Resolvent(r) => {
                    step_resolvent_cpu(r, p, &x_in, pos, &mut mix_out);
                }
                HrMixer::Mla(m) => {
                    step_mla_cpu(m, p, &x_in, pos, &mut mix_out);
                }
            }

            if p.use_hypersphere {
                let raw_eta = layer.eta_mix.as_ref().expect("eta_mix").floats()[0];
                sphere_step_inplace(&mut h_cur, &mix_out, raw_eta);
                x_in.copy_from_slice(&h_cur);
            } else {
                for (a, b) in h_cur.iter_mut().zip(&mix_out) {
                    *a += b;
                }
                norm(
                    &h_cur,
                    layer.ffn_norm.as_ref().expect("ffn_norm"),
                    p.epsilon,
                    &mut x_in,
                );
            }

            layer.gate.multiply_columns(&x_in, 1, &mut gate_buf);
            layer.up.multiply_columns(&x_in, 1, &mut up_buf);
            for (g, &u) in gate_buf.iter_mut().zip(&up_buf) {
                *g = silu(*g) * u;
            }
            layer.down.multiply_columns(&gate_buf, 1, &mut ffn_out);

            if p.use_hypersphere {
                let raw_eta = layer.eta_ffn.as_ref().expect("eta_ffn").floats()[0];
                sphere_step_inplace(&mut h_cur, &ffn_out, raw_eta);
            } else {
                for (a, b) in h_cur.iter_mut().zip(&ffn_out) {
                    *a += b;
                }
            }
        }

        norm(&h_cur, &self.output_norm, p.epsilon, hidden_out);
    }
}

fn step_resolvent_cpu(
    r: &mut ResolventLayer,
    p: &HrParams,
    x_in: &[f32],
    pos: usize,
    mix_out: &mut [f32],
) {
    let w = p.width;
    let heads = p.heads;
    let d_h = p.d_head;
    let c = p.chunk_size;
    let m_s = p.n_landmarks;
    let max_cand = p.max_cand;

    let mut q = vec![0.0f32; w];
    let mut k_raw = vec![0.0f32; w];
    let mut k_blend = vec![0.0f32; w];
    let mut v = vec![0.0f32; w];
    let mut gate_in = vec![0.0f32; w];
    let mut gates_raw = vec![0.0f32; 5 * heads];

    r.w_q.multiply_columns(x_in, 1, &mut q);
    r.w_k.multiply_columns(x_in, 1, &mut k_raw);
    r.w_v.multiply_columns(x_in, 1, &mut v);

    let w0 = r.conv_w0.floats();
    let w1 = r.conv_w1.floats();
    let gs = r.gate_shift.floats();
    for i in 0..w {
        k_blend[i] = w0[i] * k_raw[i] + w1[i] * r.prev_k[i];
        r.prev_k[i] = k_raw[i];
        gate_in[i] = x_in[i] + gs[i] * r.prev_x[i];
        r.prev_x[i] = x_in[i];
    }

    r.w_gates.multiply_columns(&gate_in, 1, &mut gates_raw);
    let b_gates = r.b_gates.floats();
    let f1_w = r.fast1_norm.floats();
    let res_w = r.res_norm.floats();
    let ep_w = r.ep_norm.floats();
    let ep_sharp_arr = r.theta_ep_sharp.floats();
    let recency_arr = r.theta_recency.floats();

    let chunk_idx = pos / c;
    let in_chunk = pos % c;
    let cur_slot = c + in_chunk;

    let mut y_comb = vec![0.0f32; w];

    for h in 0..heads {
        let q_h = &q[h * d_h..(h + 1) * d_h];
        let k_h = &k_blend[h * d_h..(h + 1) * d_h];
        let v_h = &v[h * d_h..(h + 1) * d_h];

        let k_norm = k_h.iter().map(|x| x * x).sum::<f32>().max(1e-12).sqrt();
        let q_norm = q_h.iter().map(|x| x * x).sum::<f32>().max(1e-12).sqrt();
        let mut k_hat = vec![0.0f32; d_h];
        let mut q_hat = vec![0.0f32; d_h];
        for i in 0..d_h {
            k_hat[i] = k_h[i] / k_norm;
            q_hat[i] = q_h[i] / q_norm;
        }

        let alpha = sigmoid(gates_raw[0 * heads + h] + b_gates[0 * heads + h]);
        let beta = 2.0 * sigmoid(gates_raw[1 * heads + h] + b_gates[1 * heads + h]);
        let g_res = sigmoid(gates_raw[2 * heads + h] + b_gates[2 * heads + h]);
        let g_fast = sigmoid(gates_raw[3 * heads + h] + b_gates[3 * heads + h]);
        let g_ep = sigmoid(gates_raw[4 * heads + h] + b_gates[4 * heads + h]);

        // Path A: Reflective Householder-Delta update + 1-hop & Resolvent readouts
        let s_slice = &mut r.s_mat[h * d_h * d_h..(h + 1) * d_h * d_h];
        let rb_slice = &r.r_bound[h * d_h * d_h..(h + 1) * d_h * d_h];

        let mut q_res = vec![0.0f32; d_h];
        let mut sk = vec![0.0f32; d_h];
        for i in 0..d_h {
            let mut sk_i = 0.0f32;
            let mut qr_i = 0.0f32;
            for j in 0..d_h {
                sk_i += s_slice[i * d_h + j] * k_hat[j];
                qr_i += rb_slice[i * d_h + j] * q_h[j];
            }
            sk[i] = sk_i;
            q_res[i] = qr_i;
        }

        let mut y1 = vec![0.0f32; d_h];
        let mut yres = vec![0.0f32; d_h];
        for i in 0..d_h {
            let u_i = beta * (v_h[i] - alpha * sk[i]);
            let mut y1_i = 0.0f32;
            let mut yr_i = 0.0f32;
            for j in 0..d_h {
                let s_new = alpha * s_slice[i * d_h + j] + u_i * k_hat[j];
                s_slice[i * d_h + j] = s_new;
                y1_i += s_new * q_h[j];
                yr_i += s_new * q_res[j];
            }
            y1[i] = y1_i;
            yres[i] = yr_i;
        }

        let mut y1_n = vec![0.0f32; d_h];
        let mut yr_n = vec![0.0f32; d_h];
        rms_norm_slice(&y1, &f1_w[h * d_h..(h + 1) * d_h], 1e-6, &mut y1_n);
        rms_norm_slice(&yres, &res_w[h * d_h..(h + 1) * d_h], 1e-6, &mut yr_n);

        // Path B: Dual-Scale Wave-Chunk Episodic Memory
        let dst = (h * max_cand + cur_slot) * d_h;
        r.cand_k[dst..dst + d_h].copy_from_slice(&k_hat);
        r.cand_v[dst..dst + d_h].copy_from_slice(v_h);

        let sharp = softplus(ep_sharp_arr[h]) + 1.0;
        let recency = softplus(recency_arr[h]) * 0.1;

        let mut m_val = -1.0e30f32;
        let mut l_sum = 0.0f32;
        let mut acc_v = vec![0.0f32; d_h];

        let mut attend_slot = |s_idx: usize, ts: f32| {
            let k_cand = &r.cand_k[(h * max_cand + s_idx) * d_h..(h * max_cand + s_idx + 1) * d_h];
            let v_cand = &r.cand_v[(h * max_cand + s_idx) * d_h..(h * max_cand + s_idx + 1) * d_h];
            let dot: f32 = q_hat.iter().zip(k_cand).map(|(a, b)| a * b).sum();
            let dist = ((pos as f32) - ts) / (c as f32);
            let score = dot * sharp - recency * dist;
            let m_new = m_val.max(score);
            let a_sc = (m_val - m_new).exp();
            let p_w = (score - m_new).exp();
            l_sum = l_sum * a_sc + p_w;
            for d in 0..d_h {
                acc_v[d] = acc_v[d] * a_sc + p_w * v_cand[d];
            }
            m_val = m_new;
        };

        // 1. Landmarks from chunks 0 .. chunk_idx - 2
        if chunk_idx >= 2 {
            let n_land = (chunk_idx - 1) * m_s;
            for l in 0..n_land {
                let land_c = l / m_s;
                let ts = ((land_c + 1) * c - 1) as f32;
                attend_slot(2 * c + l, ts);
            }
        }
        // 2. Previous chunk
        if chunk_idx >= 1 {
            for j in 0..c {
                let ts = ((chunk_idx - 1) * c + j) as f32;
                attend_slot(j, ts);
            }
        }
        // 3. Active chunk [0 ..= in_chunk]
        for j in 0..=in_chunk {
            let ts = (chunk_idx * c + j) as f32;
            attend_slot(c + j, ts);
        }

        let inv_l = l_sum.max(1e-12).recip();
        for v_d in &mut acc_v {
            *v_d *= inv_l;
        }
        let mut yep_n = vec![0.0f32; d_h];
        rms_norm_slice(&acc_v, &ep_w[h * d_h..(h + 1) * d_h], 1e-6, &mut yep_n);

        for d in 0..d_h {
            let yf = y1_n[d] + g_res * yr_n[d];
            y_comb[h * d_h + d] = g_fast * yf + g_ep * yep_n[d];
        }
    }

    r.w_o.multiply_columns(&y_comb, 1, mix_out);

    // At chunk boundary, roll landmarks & refresh Euler-32 Neumann Resolvent
    if (pos + 1) % c == 0 {
        if chunk_idx >= 1 {
            let start_slot = 2 * c + (chunk_idx - 1) * m_s;
            let pool_sharp = r.theta_pool_sharp.floats();
            let lq = r.landmark_queries.floats();
            for h in 0..heads {
                let sharp = softplus(pool_sharp[h]) + 1.0;
                for m in 0..m_s {
                    let q_slice = &lq[(h * m_s + m) * d_h..(h * m_s + m + 1) * d_h];
                    let q_norm = q_slice.iter().map(|x| x * x).sum::<f32>().max(1e-12).sqrt();
                    let mut logits = vec![0.0f32; c];
                    let mut max_l = -1.0e30f32;
                    for tok_i in 0..c {
                        let k_sl = &r.cand_k[(h * max_cand + tok_i) * d_h..(h * max_cand + tok_i + 1) * d_h];
                        let dot: f32 = q_slice.iter().zip(k_sl).map(|(a, b)| (a / q_norm) * b).sum();
                        let l = dot * sharp;
                        logits[tok_i] = l;
                        max_l = max_l.max(l);
                    }
                    let mut denom = 0.0f32;
                    for l in &mut logits {
                        *l = (*l - max_l).exp();
                        denom += *l;
                    }
                    let mut k_bar = vec![0.0f32; d_h];
                    let mut v_bar = vec![0.0f32; d_h];
                    for tok_i in 0..c {
                        let wt = logits[tok_i] / denom.max(1e-12);
                        let k_sl = &r.cand_k[(h * max_cand + tok_i) * d_h..(h * max_cand + tok_i + 1) * d_h];
                        let v_sl = &r.cand_v[(h * max_cand + tok_i) * d_h..(h * max_cand + tok_i + 1) * d_h];
                        for d in 0..d_h {
                            k_bar[d] += wt * k_sl[d];
                            v_bar[d] += wt * v_sl[d];
                        }
                    }
                    let kb_norm = k_bar.iter().map(|x| x * x).sum::<f32>().max(1e-12).sqrt();
                    let dst = (h * max_cand + start_slot + m) * d_h;
                    for d in 0..d_h {
                        r.cand_k[dst + d] = k_bar[d] / kb_norm;
                        r.cand_v[dst + d] = v_bar[d];
                    }
                }
            }
        }
        // Shift active chunk [c..2c-1] -> [0..c-1]
        for h in 0..heads {
            for tok_i in 0..c {
                let src = (h * max_cand + c + tok_i) * d_h;
                let dst = (h * max_cand + tok_i) * d_h;
                r.cand_k.copy_within(src..src + d_h, dst);
                r.cand_v.copy_within(src..src + d_h, dst);
            }
        }
        r.r_bound = compute_resolvent_euler32(
            &r.s_mat,
            r.theta_gamma.floats(),
            p.gamma_max,
            heads,
            d_h,
        );
    }
}

fn apply_split_half_rope(x: &mut [f32], pos: usize, rope_theta: f32) {
    let d_r = x.len();
    let half = d_r / 2;
    for i in 0..half {
        let freq = rope_theta.powf(-((2 * i) as f32) / (d_r as f32));
        let ang = (pos as f32) * freq;
        let (sn, cs) = ang.sin_cos();
        let x1 = x[i];
        let x2 = x[i + half];
        x[i] = x1 * cs - x2 * sn;
        x[i + half] = x1 * sn + x2 * cs;
    }
}

fn step_mla_cpu(
    m: &mut MlaLayer,
    p: &HrParams,
    x_in: &[f32],
    pos: usize,
    mix_out: &mut [f32],
) {
    let w = p.width;
    let heads = p.heads;
    let d_n = p.d_head;
    let d_c = p.mla_kv_lora_rank;
    let d_r = p.mla_qk_rope_dim;

    let mut q_nope = vec![0.0f32; w];
    let mut q_rope = vec![0.0f32; heads * d_r];
    let mut c_kv_raw = vec![0.0f32; d_c];
    let mut c_kv_norm = vec![0.0f32; d_c];
    let mut k_rope_new = vec![0.0f32; d_r];
    let mut sink_raw = vec![0.0f32; heads];

    m.w_q_nope.multiply_columns(x_in, 1, &mut q_nope);
    m.w_q_rope.multiply_columns(x_in, 1, &mut q_rope);
    m.w_dkv.multiply_columns(x_in, 1, &mut c_kv_raw);
    norm(&c_kv_raw, &m.kv_norm, p.epsilon, &mut c_kv_norm);
    m.w_k_rope.multiply_columns(x_in, 1, &mut k_rope_new);
    m.w_sink_gate.multiply_columns(x_in, 1, &mut sink_raw);

    for h in 0..heads {
        apply_split_half_rope(&mut q_rope[h * d_r..(h + 1) * d_r], pos, p.rope_theta);
    }
    apply_split_half_rope(&mut k_rope_new, pos, p.rope_theta);

    m.w_uk
        .multiply_columns(&c_kv_norm, 1, &mut m.cache_k_nope[pos * w..(pos + 1) * w]);
    m.w_uv
        .multiply_columns(&c_kv_norm, 1, &mut m.cache_v[pos * w..(pos + 1) * w]);
    m.cache_k_rope[pos * d_r..(pos + 1) * d_r].copy_from_slice(&k_rope_new);

    let scale = ((d_n + d_r) as f32).sqrt().recip();
    let b_sink = m.b_sink_gate.floats();
    let count = pos + 1;

    let mut out_gated = vec![0.0f32; w];
    for h in 0..heads {
        let qn_h = &q_nope[h * d_n..(h + 1) * d_n];
        let qr_h = &q_rope[h * d_r..(h + 1) * d_r];
        let mut m_val = -1.0e30f32;
        let mut l_sum = 0.0f32;
        let mut acc = vec![0.0f32; d_n];

        for s in 0..count {
            let kn_s = &m.cache_k_nope[s * w + h * d_n..s * w + (h + 1) * d_n];
            let kr_s = &m.cache_k_rope[s * d_r..(s + 1) * d_r];
            let dot_n: f32 = qn_h.iter().zip(kn_s).map(|(a, b)| a * b).sum();
            let dot_r: f32 = qr_h.iter().zip(kr_s).map(|(a, b)| a * b).sum();
            let score = (dot_n + dot_r) * scale;

            let m_new = m_val.max(score);
            let a_sc = (m_val - m_new).exp();
            let p_w = (score - m_new).exp();
            l_sum = l_sum * a_sc + p_w;
            let v_s = &m.cache_v[s * w + h * d_n..s * w + (h + 1) * d_n];
            for d in 0..d_n {
                acc[d] = acc[d] * a_sc + p_w * v_s[d];
            }
            m_val = m_new;
        }

        let inv_l = l_sum.max(1e-12).recip();
        let gate = sigmoid(sink_raw[h] + b_sink[h]);
        for d in 0..d_n {
            out_gated[h * d_n + d] = acc[d] * inv_l * gate;
        }
    }

    m.w_o.multiply_columns(&out_gated, 1, mix_out);
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::{Config, Result, backend::Backend, reference::ReferenceBackend};
    use std::{fs, io::Write, path::Path};

    fn pack_str(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    pub(crate) fn write_synthetic_hr_gguf(path: &Path) {
        let vocab = 260usize;
        let width = 32usize;
        let heads = 2usize;
        let d_head = 16usize;
        let hidden = 64usize;
        let chunk_size = 4usize;
        let n_landmarks = 2usize;
        let d_c = 16usize;
        let d_r = 8usize;

        let mut extra = 256u32;
        let mut tokens = Vec::with_capacity(vocab);
        let mut types = Vec::with_capacity(vocab);
        for b in 0..256u32 {
            let code = if matches!(b as u8, 33..=126 | 161..=172 | 174..=255) {
                b
            } else {
                let c = extra;
                extra += 1;
                c
            };
            tokens.push(char::from_u32(code).unwrap().to_string());
            types.push(1i32);
        }
        tokens.push("<|endoftext|>".to_string());
        types.push(3i32);
        for i in 257..vocab {
            tokens.push(format!("<|pad_{i}|>"));
            types.push(5i32);
        }

        let mut kvs: Vec<Vec<u8>> = Vec::new();
        let add_str = |kvs: &mut Vec<Vec<u8>>, k: &str, v: &str| {
            let mut b = Vec::new();
            pack_str(&mut b, k);
            b.extend(8u32.to_le_bytes());
            pack_str(&mut b, v);
            kvs.push(b);
        };
        let add_u32 = |kvs: &mut Vec<Vec<u8>>, k: &str, v: u32| {
            let mut b = Vec::new();
            pack_str(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
            kvs.push(b);
        };
        let add_f32 = |kvs: &mut Vec<Vec<u8>>, k: &str, v: f32| {
            let mut b = Vec::new();
            pack_str(&mut b, k);
            b.extend(6u32.to_le_bytes());
            b.extend(v.to_le_bytes());
            kvs.push(b);
        };
        let add_bool = |kvs: &mut Vec<Vec<u8>>, k: &str, v: bool| {
            let mut b = Vec::new();
            pack_str(&mut b, k);
            b.extend(7u32.to_le_bytes());
            b.push(u8::from(v));
            kvs.push(b);
        };

        add_str(&mut kvs, "general.architecture", "hypersphere_resolvent");
        add_u32(&mut kvs, "general.alignment", 32);
        add_u32(&mut kvs, "hypersphere_resolvent.context_length", 128);
        add_u32(&mut kvs, "hypersphere_resolvent.embedding_length", width as u32);
        add_u32(&mut kvs, "hypersphere_resolvent.block_count", 2);
        add_u32(&mut kvs, "hypersphere_resolvent.feed_forward_length", hidden as u32);
        add_u32(&mut kvs, "hypersphere_resolvent.attention.head_count", heads as u32);
        add_f32(&mut kvs, "hypersphere_resolvent.attention.layer_norm_rms_epsilon", 1e-6);
        add_f32(&mut kvs, "hypersphere_resolvent.rope.freq_base", 10000.0);
        add_u32(&mut kvs, "hypersphere_resolvent.chunk_size", chunk_size as u32);
        add_u32(&mut kvs, "hypersphere_resolvent.n_landmarks", n_landmarks as u32);
        add_f32(&mut kvs, "hypersphere_resolvent.gamma_max", 0.85);
        add_bool(&mut kvs, "hypersphere_resolvent.use_hypersphere", true);
        add_u32(&mut kvs, "hypersphere_resolvent.hybrid_mla_interval", 2);
        add_u32(&mut kvs, "hypersphere_resolvent.mla_kv_lora_rank", d_c as u32);
        add_u32(&mut kvs, "hypersphere_resolvent.mla_qk_rope_dim", d_r as u32);
        add_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
        add_str(&mut kvs, "tokenizer.ggml.pre", "gpt-2");
        add_u32(&mut kvs, "tokenizer.ggml.eos_token_id", 256);
        add_bool(&mut kvs, "tokenizer.ggml.add_bos_token", false);
        add_bool(&mut kvs, "tokenizer.ggml.add_eos_token", false);

        {
            let mut b = Vec::new();
            pack_str(&mut b, "tokenizer.ggml.tokens");
            b.extend(9u32.to_le_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend((tokens.len() as u64).to_le_bytes());
            for t in &tokens {
                pack_str(&mut b, t);
            }
            kvs.push(b);
        }
        {
            let mut b = Vec::new();
            pack_str(&mut b, "tokenizer.ggml.token_type");
            b.extend(9u32.to_le_bytes());
            b.extend(5u32.to_le_bytes());
            b.extend((types.len() as u64).to_le_bytes());
            for &ty in &types {
                b.extend(ty.to_le_bytes());
            }
            kvs.push(b);
        }
        {
            let mut b = Vec::new();
            pack_str(&mut b, "tokenizer.ggml.merges");
            b.extend(9u32.to_le_bytes());
            b.extend(8u32.to_le_bytes());
            b.extend(0u64.to_le_bytes());
            kvs.push(b);
        }

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut make_f32 = |dims: &[usize], scale: f32| -> (Vec<usize>, Vec<u8>) {
            let n: usize = dims.iter().product();
            let mut bytes = Vec::with_capacity(n * 4);
            for _ in 0..n {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed & 0xffff) as f32 / 32768.0) - 1.0;
                bytes.extend((u * scale).to_le_bytes());
            }
            (dims.to_vec(), bytes)
        };

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: &str, dims: &[usize], scale: f32| {
            let (d, raw) = make_f32(dims, scale);
            tensors.push((name.to_string(), d, raw));
        };

        push("token_embd.weight", &[width, vocab], 0.15);
        push("output_norm.weight", &[width], 1.0);

        push("blk.0.conv_w0", &[width], 0.5);
        push("blk.0.conv_w1", &[width], 0.5);
        push("blk.0.gate_shift", &[width], 0.25);
        push("blk.0.attn_q.weight", &[width, width], 0.15);
        push("blk.0.attn_k.weight", &[width, width], 0.15);
        push("blk.0.attn_v.weight", &[width, width], 0.15);
        push("blk.0.attn_output.weight", &[width, width], 0.15);
        push("blk.0.ssm_gates.weight", &[width, 5 * heads], 0.2);
        push("blk.0.ssm_gates.bias", &[5 * heads], 0.5);
        push("blk.0.theta_s0", &[heads], 0.3);
        push("blk.0.theta_gamma", &[heads], 0.5);
        push("blk.0.landmark_queries", &[heads * n_landmarks * d_head], 0.3);
        push("blk.0.theta_pool_sharp", &[heads], 1.5);
        push("blk.0.theta_ep_sharp", &[heads], 1.5);
        push("blk.0.theta_recency", &[heads], 0.2);
        push("blk.0.fast1_norm.weight", &[width], 1.0);
        push("blk.0.res_norm.weight", &[width], 1.0);
        push("blk.0.ep_norm.weight", &[width], 1.0);
        push("blk.0.eta_mix", &[1], 0.1);
        push("blk.0.eta_ffn", &[1], 0.1);
        push("blk.0.ffn_gate.weight", &[width, hidden], 0.15);
        push("blk.0.ffn_up.weight", &[width, hidden], 0.15);
        push("blk.0.ffn_down.weight", &[hidden, width], 0.15);

        push("blk.1.mla_q_nope.weight", &[width, width], 0.15);
        push("blk.1.mla_q_rope.weight", &[width, heads * d_r], 0.15);
        push("blk.1.mla_dkv.weight", &[width, d_c], 0.15);
        push("blk.1.mla_kv_norm.weight", &[d_c], 1.0);
        push("blk.1.mla_uk.weight", &[d_c, width], 0.15);
        push("blk.1.mla_uv.weight", &[d_c, width], 0.15);
        push("blk.1.mla_k_rope.weight", &[width, d_r], 0.15);
        push("blk.1.mla_sink_gate.weight", &[width, heads], 0.2);
        push("blk.1.mla_sink_gate.bias", &[heads], 0.5);
        push("blk.1.attn_output.weight", &[width, width], 0.15);
        push("blk.1.eta_mix", &[1], 0.1);
        push("blk.1.eta_ffn", &[1], 0.1);
        push("blk.1.ffn_gate.weight", &[width, hidden], 0.15);
        push("blk.1.ffn_up.weight", &[width, hidden], 0.15);
        push("blk.1.ffn_down.weight", &[hidden, width], 0.15);

        let align = |n: usize| (n + 31) & !31;
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend((tensors.len() as u64).to_le_bytes());
        header.extend((kvs.len() as u64).to_le_bytes());
        for kv in &kvs {
            header.extend(kv);
        }
        let mut offset = 0usize;
        for (name, dims, raw) in &tensors {
            pack_str(&mut header, name);
            header.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                header.extend((d as u64).to_le_bytes());
            }
            header.extend(0u32.to_le_bytes());
            header.extend((offset as u64).to_le_bytes());
            offset = align(offset + raw.len());
        }
        header.resize(align(header.len()), 0);
        let mut f = fs::File::create(path).unwrap();
        f.write_all(&header).unwrap();
        for (_, _, raw) in &tensors {
            f.write_all(raw).unwrap();
            let pad = align(raw.len()) - raw.len();
            if pad > 0 {
                f.write_all(&vec![0u8; pad]).unwrap();
            }
        }
    }

    #[test]
    fn hypersphere_resolvent_cpu_reference_runs_and_resets_cleanly() -> Result<()> {
        let gguf_path = std::env::temp_dir().join(format!(
            "palito-hr-cpu-test-{}.gguf",
            std::process::id()
        ));
        write_synthetic_hr_gguf(&gguf_path);

        let config = Config {
            context_tokens: 64,
            batch_tokens: 32,
            prefill_chunk: 8,
            threads: 2,
        };
        let seq = [5, 19, 42, 7, 88, 12, 63, 101, 4, 77, 29, 14, 91];

        let mut cpu = ReferenceBackend::open(&gguf_path, &config)?;
        cpu.evaluate(&seq, 0)?;
        let first = cpu.logits()?.to_vec();
        assert!(first.iter().all(|x| x.is_finite()));

        // Reset + step-by-step evaluation must reproduce batched evaluation identically
        cpu.reset()?;
        for (pos, &tok) in seq.iter().enumerate() {
            cpu.evaluate(&[tok], pos as u32)?;
        }
        let stepped = cpu.logits()?.to_vec();
        assert_eq!(first, stepped);

        let _ = fs::remove_file(&gguf_path);
        Ok(())
    }
}
