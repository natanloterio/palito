//! Shared vision transformer tensor operations: Conv2D patch embedding,
//! ClippableLinear GEMM, LayerNorm/RMSNorm, 2D M-RoPE / NeoX RoPE, and
//! Rayon-parallelized bidirectional multi-head attention.

use crate::gguf::Tensor;
use rayon::prelude::*;

/// Activation function used in ViT and projector MLPs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnOp {
    Gelu,
    GeluErf,
    GeluQuick,
    Silu,
}

/// Optional input/output value clamping for `Gemma4ClippableLinear`.
#[derive(Clone, Copy, Debug)]
pub struct ClampInfo {
    pub input_min: f32,
    pub input_max: f32,
    pub output_min: f32,
    pub output_max: f32,
}

impl Default for ClampInfo {
    fn default() -> Self {
        Self {
            input_min: f32::NEG_INFINITY,
            input_max: f32::INFINITY,
            output_min: f32::NEG_INFINITY,
            output_max: f32::INFINITY,
        }
    }
}

#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}

#[inline(always)]
pub fn gelu_quick(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

#[inline(always)]
pub fn gelu_erf(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = z.signum();
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t
        * (0.254_829_59
            + t * (-0.284_496_74
                + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf)
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn apply_activation(op: FfnOp, x: f32) -> f32 {
    match op {
        FfnOp::Gelu => gelu_tanh(x),
        FfnOp::GeluErf => gelu_erf(x),
        FfnOp::GeluQuick => gelu_quick(x),
        FfnOp::Silu => silu(x),
    }
}

/// Non-overlapping 2D patch convolution (`stride = patch_size`, `pad = 0`).
///
/// - `chw`: `[3, height, width]` channel-first image.
/// - `kernel`: GGUF `[patch_size, patch_size, 3, n_embd]` flattened (`oc` is outermost).
/// - Returns `[n_patches_y * n_patches_x, n_embd]` in row-major `(py, px)` patch order.
pub fn conv2d_patch_embed(
    chw: &[f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    patch_size: usize,
    n_embd: usize,
) -> Vec<f32> {
    let nx = width / patch_size;
    let ny = height / patch_size;
    let n_patches = nx * ny;
    let patch_dim = 3 * patch_size * patch_size;
    let plane = width * height;

    // Extract patches into contiguous `[n_patches, 3 * ps * ps]` rows.
    let mut patches = vec![0.0f32; n_patches * patch_dim];
    patches
        .par_chunks_mut(patch_dim)
        .enumerate()
        .for_each(|(p_idx, dst)| {
            let py = p_idx / nx;
            let px = p_idx % nx;
            let y0 = py * patch_size;
            let x0 = px * patch_size;
            let mut k = 0;
            for c in 0..3 {
                let c_base = c * plane;
                for ky in 0..patch_size {
                    let row_base = c_base + (y0 + ky) * width + x0;
                    dst[k..k + patch_size].copy_from_slice(&chw[row_base..row_base + patch_size]);
                    k += patch_size;
                }
            }
        });

    let mut out = vec![0.0f32; n_patches * n_embd];
    out.par_chunks_mut(n_embd)
        .enumerate()
        .for_each(|(p_idx, out_row)| {
            let patch = &patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            for (oc, slot) in out_row.iter_mut().enumerate() {
                let k_row = &kernel[oc * patch_dim..(oc + 1) * patch_dim];
                let mut sum = 0.0f32;
                for (&a, &b) in patch.iter().zip(k_row) {
                    sum += a * b;
                }
                *slot = sum;
            }
        });
    out
}

/// Batched linear projection `out = x @ weight^T + bias` with optional ClippableLinear clamping.
pub(crate) fn linear_batch(
    x: &[f32],
    n_tok: usize,
    weight: &Tensor,
    bias: Option<&Tensor>,
    clamp: Option<ClampInfo>,
    out: &mut [f32],
) {
    let out_dim = weight.dims[1];
    debug_assert_eq!(out.len(), n_tok * out_dim);
    let clamped_buf;
    let x_in = if let Some(c) = clamp {
        if c.input_min.is_finite() || c.input_max.is_finite() {
            clamped_buf = x
                .iter()
                .map(|&v| v.clamp(c.input_min, c.input_max))
                .collect::<Vec<_>>();
            clamped_buf.as_slice()
        } else {
            x
        }
    } else {
        x
    };

    weight.multiply_direct(x_in, n_tok, out);

    if let Some(b) = bias {
        let b_vals = b.floats();
        out.par_chunks_mut(out_dim).for_each(|row| {
            for (o, &bv) in row.iter_mut().zip(b_vals) {
                *o += bv;
            }
        });
    }

    if let Some(c) = clamp
        && (c.output_min.is_finite() || c.output_max.is_finite())
    {
        out.par_iter_mut().for_each(|v| {
            *v = v.clamp(c.output_min, c.output_max);
        });
    }
}

/// LayerNorm across each row of length `width`.
pub(crate) fn layer_norm_rows(
    x: &[f32],
    width: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f32,
    out: &mut [f32],
) {
    let w = weight.map(Tensor::floats);
    let b = bias.map(Tensor::floats);
    out.par_chunks_mut(width)
        .zip(x.par_chunks(width))
        .for_each(|(dst, src)| {
            let mean = (src.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64) as f32;
            let var = (src
                .iter()
                .map(|&v| {
                    let d = f64::from(v - mean);
                    d * d
                })
                .sum::<f64>()
                / width as f64) as f32;
            let inv = (var + eps).sqrt().recip();
            match (w, b) {
                (Some(wv), Some(bv)) => {
                    for i in 0..width {
                        dst[i] = (src[i] - mean) * inv * wv[i] + bv[i];
                    }
                }
                (Some(wv), None) => {
                    for i in 0..width {
                        dst[i] = (src[i] - mean) * inv * wv[i];
                    }
                }
                (None, Some(bv)) => {
                    for i in 0..width {
                        dst[i] = (src[i] - mean) * inv + bv[i];
                    }
                }
                (None, None) => {
                    for i in 0..width {
                        dst[i] = (src[i] - mean) * inv;
                    }
                }
            }
        });
}

/// RMSNorm across each row of length `width` (`weight = None` is unit-scale RMSNorm).
pub(crate) fn rms_norm_rows(
    x: &[f32],
    width: usize,
    weight: Option<&Tensor>,
    eps: f32,
    out: &mut [f32],
) {
    let w = weight.map(Tensor::floats);
    out.par_chunks_mut(width)
        .zip(x.par_chunks(width))
        .for_each(|(dst, src)| {
            let mean_sq =
                (src.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / width as f64)
                    as f32;
            let inv = (mean_sq + eps).sqrt().recip();
            if let Some(wv) = w {
                for i in 0..width {
                    dst[i] = src[i] * inv * wv[i];
                }
            } else {
                for i in 0..width {
                    dst[i] = src[i] * inv;
                }
            }
        });
}

/// Applies Qwen2/2.5/3-VL 2D vision M-RoPE (`GGML_ROPE_TYPE_VISION`, `theta = 10000`).
///
/// Each head vector `v` of length `d_head` is split in half (`half = d_head / 2`):
/// - Channels `0..d_head/4` pair with `half..half+d_head/4` using row coordinate `y`.
/// - Channels `d_head/4..half` pair with `half+d_head/4..d_head` using col coordinate `x`.
pub fn apply_qwen_vision_rope(
    buf: &mut [f32],
    n_tok: usize,
    n_head: usize,
    d_head: usize,
    pos_y: &[i32],
    pos_x: &[i32],
    theta: f32,
) {
    let half = d_head / 2;
    let quarter = d_head / 4;
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| theta.powf(-2.0 * (i as f32) / (half as f32)))
        .collect();
    let row_stride = n_head * d_head;
    debug_assert_eq!(buf.len(), n_tok * row_stride);

    buf.par_chunks_mut(row_stride)
        .enumerate()
        .for_each(|(t, tok_buf)| {
            let y = pos_y[t] as f32;
            let x = pos_x[t] as f32;
            for h in 0..n_head {
                let v = &mut tok_buf[h * d_head..(h + 1) * d_head];
                for i in 0..quarter {
                    let ang_y = y * freqs[i];
                    let (sy, cy) = ang_y.sin_cos();
                    let a = v[i];
                    let b = v[i + half];
                    v[i] = a * cy - b * sy;
                    v[i + half] = a * sy + b * cy;

                    let j = i + quarter;
                    let ang_x = x * freqs[i];
                    let (sx, cx) = ang_x.sin_cos();
                    let c = v[j];
                    let d = v[j + half];
                    v[j] = c * cx - d * sx;
                    v[j + half] = c * sx + d * cx;
                }
            }
        });
}

/// Applies Gemma 4 2D NeoX RoPE (`theta = 100.0`):
/// - First half `[0, d_head/2)` uses NeoX pairs `(i, i + d_head/4)` with `pos_x`.
/// - Second half `[d_head/2, d_head)` uses NeoX pairs `(half + i, half + i + d_head/4)` with `pos_y`.
pub fn apply_gemma4_vision_rope(
    buf: &mut [f32],
    n_tok: usize,
    n_head: usize,
    d_head: usize,
    pos_x: &[i32],
    pos_y: &[i32],
    theta: f32,
) {
    let half = d_head / 2;
    let quarter = d_head / 4;
    let freqs: Vec<f32> = (0..quarter)
        .map(|i| theta.powf(-2.0 * (i as f32) / (half as f32)))
        .collect();
    let row_stride = n_head * d_head;
    debug_assert_eq!(buf.len(), n_tok * row_stride);

    buf.par_chunks_mut(row_stride)
        .enumerate()
        .for_each(|(t, tok_buf)| {
            let x = pos_x[t] as f32;
            let y = pos_y[t] as f32;
            for h in 0..n_head {
                let v = &mut tok_buf[h * d_head..(h + 1) * d_head];
                for i in 0..quarter {
                    let (sx, cx) = (x * freqs[i]).sin_cos();
                    let x0 = v[i];
                    let x1 = v[i + quarter];
                    v[i] = x0 * cx - x1 * sx;
                    v[i + quarter] = x0 * sx + x1 * cx;

                    let (sy, cy) = (y * freqs[i]).sin_cos();
                    let y0 = v[half + i];
                    let y1 = v[half + i + quarter];
                    v[half + i] = y0 * cy - y1 * sy;
                    v[half + i + quarter] = y0 * sy + y1 * cy;
                }
            }
        });
}

/// Bidirectional multi-head (or GQA) self-attention over `[n_tok, n_head * d_head]`.
///
/// When `window_ids` is `Some`, token `i` attends only to tokens `j` with
/// `window_ids[i] == window_ids[j]` (Qwen2.5-VL windowed attention).
pub fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_tok: usize,
    n_head: usize,
    n_head_kv: usize,
    d_head: usize,
    kq_scale: f32,
    window_ids: Option<&[usize]>,
    out: &mut [f32],
) {
    let q_stride = n_head * d_head;
    let kv_stride = n_head_kv * d_head;
    let group = (n_head / n_head_kv).max(1);

    out.par_chunks_mut(q_stride)
        .enumerate()
        .for_each(|(qi, out_row)| {
            let mut scores = vec![0.0f32; n_tok];
            let q_win = window_ids.map(|w| w[qi]);
            for h in 0..n_head {
                let kvh = h / group;
                let qh = &q[qi * q_stride + h * d_head..qi * q_stride + (h + 1) * d_head];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, score) in scores.iter_mut().enumerate() {
                    if let (Some(qw), Some(w)) = (q_win, window_ids)
                        && w[ki] != qw
                    {
                        *score = f32::NEG_INFINITY;
                        continue;
                    }
                    let kh = &k[ki * kv_stride + kvh * d_head..ki * kv_stride + (kvh + 1) * d_head];
                    let mut dot = 0.0f32;
                    for d in 0..d_head {
                        dot += qh[d] * kh[d];
                    }
                    let s = dot * kq_scale;
                    *score = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    if s.is_finite() {
                        let e = (*s - max_s).exp();
                        *s = e;
                        sum_exp += e;
                    } else {
                        *s = 0.0;
                    }
                }
                let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };
                let oh = &mut out_row[h * d_head..(h + 1) * d_head];
                oh.fill(0.0);
                for (ki, &w) in scores.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let p = w * inv_sum;
                    let vh = &v[ki * kv_stride + kvh * d_head..ki * kv_stride + (kvh + 1) * d_head];
                    for d in 0..d_head {
                        oh[d] += p * vh[d];
                    }
                }
            }
        });
}
