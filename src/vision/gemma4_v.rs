//! Native Gemma 4 Vision (`gemma4v` and `gemma4uv`) encoder:
//! - Conv2D patch embedding on `2 * px - 1` scaled RGB
//! - Separable 2D learned position lookup tables (`tbl_x[x] + tbl_y[y]`)
//! - `Gemma4ClippableLinear` input/output scalar clamping
//! - Per-head Q/K RMSNorm, parameterless V RMSNorm, 2D NeoX RoPE (`theta = 100.0`), `kq_scale = 1.0`
//! - `Gemma4VisionPooler` (`n_merge x n_merge` average pool scaled by `sqrt(n_embd)`)
//! - Optional standardization `(x - std_bias) * std_scale`
//! - `Gemma4MultimodalEmbedder` (parameterless RMSNorm + `mm.input_projection.weight`).

use super::{
    EncodedImage, VisionMetadata,
    ops::{
        ClampInfo, apply_activation, apply_gemma4_vision_rope, bidirectional_attention,
        conv2d_patch_embed, linear_batch, rms_norm_rows,
    },
    preproc::{ImageData, ResizeAlgo, resize_and_normalize_chw, resize_gemma4},
};
use crate::{
    Error, Result,
    gguf::{Gguf, Tensor},
};
use rayon::prelude::*;
use std::collections::HashMap;

struct LinearWithClamp {
    w: Tensor,
    b: Option<Tensor>,
    clamp: Option<ClampInfo>,
}

enum Gemma4Qkv {
    Fused(LinearWithClamp),
    Split {
        q: LinearWithClamp,
        k: LinearWithClamp,
        v: LinearWithClamp,
    },
}

struct Gemma4VisionLayer {
    ln1_w: Tensor,
    qkv: Gemma4Qkv,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    o: LinearWithClamp,
    attn_post_norm: Option<Tensor>,
    ln2_w: Tensor,
    ff_up: LinearWithClamp,
    ff_gate: Option<LinearWithClamp>,
    ff_down: LinearWithClamp,
    ff_post_norm: Option<Tensor>,
    out_scale: Option<Vec<f32>>,
}

pub(crate) struct Gemma4VisionEncoder {
    meta: VisionMetadata,
    /// Flattened Conv2D kernel `[n_embd, 3 * ps * ps]`.
    patch_kernel: Vec<f32>,
    /// Separable 2D positional lookup tables: `(tbl_x, tbl_y)`, each `[pos_size, n_embd]`.
    pos_tbl_x: Vec<f32>,
    pos_tbl_y: Vec<f32>,
    pos_size: usize,
    pre_ln_w: Option<Tensor>,
    layers: Vec<Gemma4VisionLayer>,
    post_ln_w: Option<Tensor>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    mm_input_proj: LinearWithClamp,
}

fn read_clamp_map(gguf: &mut Gguf) -> HashMap<String, ClampInfo> {
    let scalar_names: Vec<String> = gguf
        .tensors
        .keys()
        .filter(|name| {
            name.ends_with(".input_min")
                || name.ends_with(".input_max")
                || name.ends_with(".output_min")
                || name.ends_with(".output_max")
        })
        .cloned()
        .collect();
    let mut map: HashMap<String, ClampInfo> = HashMap::new();
    for name in scalar_names {
        let Some(tensor) = gguf.tensors.remove(&name) else {
            continue;
        };
        let Ok(vals) = tensor.to_f32_vec() else {
            continue;
        };
        let Some(&val) = vals.first() else {
            continue;
        };
        for (suffix, field) in [
            (".input_min", 0usize),
            (".input_max", 1),
            (".output_min", 2),
            (".output_max", 3),
        ] {
            if let Some(stem) = name.strip_suffix(suffix) {
                let key = format!("{stem}.weight");
                let entry = map.entry(key).or_default();
                match field {
                    0 => entry.input_min = val,
                    1 => entry.input_max = val,
                    2 => entry.output_min = val,
                    _ => entry.output_max = val,
                }
                break;
            }
        }
    }
    map
}

fn take_linear(
    gguf: &mut Gguf,
    clamps: &HashMap<String, ClampInfo>,
    weight_name: &str,
    bias_name: Option<&str>,
    dims: &[usize],
) -> Result<LinearWithClamp> {
    let w = gguf.tensor(weight_name, dims)?;
    let b = match bias_name {
        Some(bn) => gguf.tensor_optional(bn, &[dims[1]])?,
        None => None,
    };
    Ok(LinearWithClamp {
        w,
        b,
        clamp: clamps.get(weight_name).copied(),
    })
}

impl Gemma4VisionEncoder {
    pub(crate) fn load(gguf: &mut Gguf, meta: VisionMetadata) -> Result<Self> {
        let clamps = read_clamp_map(gguf);
        let ps = meta.patch_size;
        let n_embd = meta.n_embd;
        let n_head = meta.n_head;
        let n_head_kv = meta.n_head_kv;
        let d_head = meta.d_head;
        let q_dim = n_head * d_head;
        let kv_dim = n_head_kv * d_head;
        let n_ff = meta.n_ff;
        let proj_dim = meta.projection_dim;

        let patch_kernel = gguf
            .tensor("v.patch_embd.weight", &[ps, ps, 3, n_embd])?
            .to_f32_vec()?;

        let pos_tensor = gguf
            .tensors
            .remove("v.position_embd.weight")
            .ok_or_else(|| Error::Invalid("GGUF: missing v.position_embd.weight".into()))?;
        let (pos_size, pos_vals) = match pos_tensor.dims.as_slice() {
            &[d0, d1, 2] if d0 == n_embd => (d1, pos_tensor.to_f32_vec()?),
            &[d0, d1] if d0 == n_embd && d1 % 2 == 0 => (d1 / 2, pos_tensor.to_f32_vec()?),
            other => {
                return Err(Error::Invalid(format!(
                    "v.position_embd.weight: unexpected shape {other:?} for n_embd={n_embd}"
                )));
            }
        };
        let half = pos_size * n_embd;
        let pos_tbl_x = pos_vals[..half].to_vec();
        let pos_tbl_y = pos_vals[half..2 * half].to_vec();

        let pre_ln_w = gguf.tensor_optional("v.pre_ln.weight", &[n_embd])?;
        let post_ln_w = gguf.tensor_optional("v.post_ln.weight", &[n_embd])?;
        let std_bias = gguf
            .tensor_optional("v.std_bias", &[n_embd])?
            .map(|t| t.floats().to_vec());
        let std_scale = gguf
            .tensor_optional("v.std_scale", &[n_embd])?
            .map(|t| t.floats().to_vec());

        let mut layers = Vec::with_capacity(meta.n_layer);
        for il in 0..meta.n_layer {
            let ln1_w = gguf.tensor(&format!("v.blk.{il}.ln1.weight"), &[n_embd])?;

            let qkv_name = format!("v.blk.{il}.attn_qkv.weight");
            let qkv = if gguf.tensors.contains_key(&qkv_name) {
                Gemma4Qkv::Fused(take_linear(
                    gguf,
                    &clamps,
                    &qkv_name,
                    Some(&format!("v.blk.{il}.attn_qkv.bias")),
                    &[n_embd, q_dim + 2 * kv_dim],
                )?)
            } else {
                let q = take_linear(
                    gguf,
                    &clamps,
                    &format!("v.blk.{il}.attn_q.weight"),
                    Some(&format!("v.blk.{il}.attn_q.bias")),
                    &[n_embd, q_dim],
                )?;
                let k = take_linear(
                    gguf,
                    &clamps,
                    &format!("v.blk.{il}.attn_k.weight"),
                    Some(&format!("v.blk.{il}.attn_k.bias")),
                    &[n_embd, kv_dim],
                )?;
                let v = take_linear(
                    gguf,
                    &clamps,
                    &format!("v.blk.{il}.attn_v.weight"),
                    Some(&format!("v.blk.{il}.attn_v.bias")),
                    &[n_embd, kv_dim],
                )?;
                Gemma4Qkv::Split { q, k, v }
            };

            let q_norm = gguf.tensor_optional(&format!("v.blk.{il}.attn_q_norm.weight"), &[d_head])?;
            let k_norm = gguf.tensor_optional(&format!("v.blk.{il}.attn_k_norm.weight"), &[d_head])?;
            let o = take_linear(
                gguf,
                &clamps,
                &format!("v.blk.{il}.attn_out.weight"),
                Some(&format!("v.blk.{il}.attn_out.bias")),
                &[q_dim, n_embd],
            )?;
            let attn_post_norm =
                gguf.tensor_optional(&format!("v.blk.{il}.attn_post_norm.weight"), &[n_embd])?;
            let ln2_w = gguf.tensor(&format!("v.blk.{il}.ln2.weight"), &[n_embd])?;
            let ff_up = take_linear(
                gguf,
                &clamps,
                &format!("v.blk.{il}.ffn_up.weight"),
                Some(&format!("v.blk.{il}.ffn_up.bias")),
                &[n_embd, n_ff],
            )?;
            let gate_name = format!("v.blk.{il}.ffn_gate.weight");
            let ff_gate = if gguf.tensors.contains_key(&gate_name) {
                Some(take_linear(
                    gguf,
                    &clamps,
                    &gate_name,
                    Some(&format!("v.blk.{il}.ffn_gate.bias")),
                    &[n_embd, n_ff],
                )?)
            } else {
                None
            };
            let ff_down = take_linear(
                gguf,
                &clamps,
                &format!("v.blk.{il}.ffn_down.weight"),
                Some(&format!("v.blk.{il}.ffn_down.bias")),
                &[n_ff, n_embd],
            )?;
            let ff_post_norm =
                gguf.tensor_optional(&format!("v.blk.{il}.ffn_post_norm.weight"), &[n_embd])?;
            let out_scale = gguf
                .tensors
                .remove(&format!("v.blk.{il}.out_scale.weight"))
                .map(|t| t.floats().to_vec());

            layers.push(Gemma4VisionLayer {
                ln1_w,
                qkv,
                q_norm,
                k_norm,
                o,
                attn_post_norm,
                ln2_w,
                ff_up,
                ff_gate,
                ff_down,
                ff_post_norm,
                out_scale,
            });
        }

        let mm_input_proj = take_linear(
            gguf,
            &clamps,
            "mm.input_projection.weight",
            None,
            &[n_embd, proj_dim],
        )?;

        Ok(Self {
            meta,
            patch_kernel,
            pos_tbl_x,
            pos_tbl_y,
            pos_size,
            pre_ln_w,
            layers,
            post_ln_w,
            std_bias,
            std_scale,
            mm_input_proj,
        })
    }

    pub(crate) fn metadata(&self) -> &VisionMetadata {
        &self.meta
    }

    pub(crate) fn encode(&self, img: &ImageData) -> Result<EncodedImage> {
        let ps = self.meta.patch_size;
        let merge = self.meta.n_merge.max(1);
        let align = (ps * merge) as u32;
        let (out_w, out_h) = resize_gemma4(
            img.width,
            img.height,
            align,
            self.meta.image_min_pixels,
            self.meta.image_max_pixels,
        );
        // Gemma 4 scales pixels from [0, 1] to [-1, 1]: `2 * (px / 255) - 1`.
        let mut chw = resize_and_normalize_chw(
            img,
            out_w,
            out_h,
            ResizeAlgo::Bicubic,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        );
        chw.par_iter_mut().for_each(|v| *v = 2.0 * *v - 1.0);

        let nx = out_w as usize / ps;
        let ny = out_h as usize / ps;
        let n_patches = nx * ny;
        if nx > self.pos_size || ny > self.pos_size {
            return Err(Error::Invalid(format!(
                "image patch grid ({nx}x{ny}) exceeds Gemma 4 vision position table ({})",
                self.pos_size
            )));
        }

        let n_embd = self.meta.n_embd;
        let n_head = self.meta.n_head;
        let n_head_kv = self.meta.n_head_kv;
        let d_head = self.meta.d_head;
        let q_dim = n_head * d_head;
        let kv_dim = n_head_kv * d_head;
        let n_ff = self.meta.n_ff;

        // 1. Patch Conv2D + separable (x, y) positional embeddings.
        let mut hidden =
            conv2d_patch_embed(&chw, out_w as usize, out_h as usize, &self.patch_kernel, ps, n_embd);
        let mut pos_x = Vec::with_capacity(n_patches);
        let mut pos_y = Vec::with_capacity(n_patches);
        for p in 0..n_patches {
            let x = p % nx;
            let y = p / nx;
            pos_x.push(x as i32);
            pos_y.push(y as i32);
            let ex = &self.pos_tbl_x[x * n_embd..(x + 1) * n_embd];
            let ey = &self.pos_tbl_y[y * n_embd..(y + 1) * n_embd];
            let dst = &mut hidden[p * n_embd..(p + 1) * n_embd];
            for d in 0..n_embd {
                dst[d] += ex[d] + ey[d];
            }
        }

        let mut normed = vec![0.0f32; n_patches * n_embd];
        if let Some(pre_w) = &self.pre_ln_w {
            rms_norm_rows(&hidden, n_embd, Some(pre_w), self.meta.eps, &mut normed);
            std::mem::swap(&mut hidden, &mut normed);
        }

        let mut qkv_buf = vec![0.0f32; n_patches * (q_dim + 2 * kv_dim)];
        let mut q_buf = vec![0.0f32; n_patches * q_dim];
        let mut k_buf = vec![0.0f32; n_patches * kv_dim];
        let mut v_buf = vec![0.0f32; n_patches * kv_dim];
        let mut q_normed = vec![0.0f32; n_patches * q_dim];
        let mut k_normed = vec![0.0f32; n_patches * kv_dim];
        let mut v_normed = vec![0.0f32; n_patches * kv_dim];
        let mut attn_out = vec![0.0f32; n_patches * q_dim];
        let mut proj_out = vec![0.0f32; n_patches * n_embd];
        let mut post_normed = vec![0.0f32; n_patches * n_embd];
        let mut ff_up = vec![0.0f32; n_patches * n_ff];
        let mut ff_gate = vec![0.0f32; n_patches * n_ff];

        for layer in &self.layers {
            rms_norm_rows(&hidden, n_embd, Some(&layer.ln1_w), self.meta.eps, &mut normed);

            match &layer.qkv {
                Gemma4Qkv::Fused(lin) => {
                    linear_batch(
                        &normed,
                        n_patches,
                        &lin.w,
                        lin.b.as_ref(),
                        lin.clamp,
                        &mut qkv_buf,
                    );
                    let stride = q_dim + 2 * kv_dim;
                    for t in 0..n_patches {
                        let base = t * stride;
                        q_buf[t * q_dim..(t + 1) * q_dim]
                            .copy_from_slice(&qkv_buf[base..base + q_dim]);
                        k_buf[t * kv_dim..(t + 1) * kv_dim]
                            .copy_from_slice(&qkv_buf[base + q_dim..base + q_dim + kv_dim]);
                        v_buf[t * kv_dim..(t + 1) * kv_dim]
                            .copy_from_slice(&qkv_buf[base + q_dim + kv_dim..base + stride]);
                    }
                }
                Gemma4Qkv::Split { q, k, v } => {
                    linear_batch(&normed, n_patches, &q.w, q.b.as_ref(), q.clamp, &mut q_buf);
                    linear_batch(&normed, n_patches, &k.w, k.b.as_ref(), k.clamp, &mut k_buf);
                    linear_batch(&normed, n_patches, &v.w, v.b.as_ref(), v.clamp, &mut v_buf);
                }
            }

            if let Some(qn) = &layer.q_norm {
                rms_norm_rows(&q_buf, d_head, Some(qn), self.meta.eps, &mut q_normed);
                std::mem::swap(&mut q_buf, &mut q_normed);
            }
            if let Some(kn) = &layer.k_norm {
                rms_norm_rows(&k_buf, d_head, Some(kn), self.meta.eps, &mut k_normed);
                std::mem::swap(&mut k_buf, &mut k_normed);
            }

            apply_gemma4_vision_rope(
                &mut q_buf,
                n_patches,
                n_head,
                d_head,
                &pos_x,
                &pos_y,
                self.meta.rope_theta,
            );
            apply_gemma4_vision_rope(
                &mut k_buf,
                n_patches,
                n_head_kv,
                d_head,
                &pos_x,
                &pos_y,
                self.meta.rope_theta,
            );

            // Gemma 4 applies parameterless RMSNorm to V and uses kq_scale = 1.0.
            rms_norm_rows(&v_buf, d_head, None, self.meta.eps, &mut v_normed);

            bidirectional_attention(
                &q_buf,
                &k_buf,
                &v_normed,
                n_patches,
                n_head,
                n_head_kv,
                d_head,
                1.0,
                None,
                &mut attn_out,
            );

            linear_batch(
                &attn_out,
                n_patches,
                &layer.o.w,
                layer.o.b.as_ref(),
                layer.o.clamp,
                &mut proj_out,
            );
            if let Some(post_n) = &layer.attn_post_norm {
                rms_norm_rows(&proj_out, n_embd, Some(post_n), self.meta.eps, &mut post_normed);
                for (h, &p) in hidden.iter_mut().zip(&post_normed) {
                    *h += p;
                }
            } else {
                for (h, &p) in hidden.iter_mut().zip(&proj_out) {
                    *h += p;
                }
            }

            rms_norm_rows(&hidden, n_embd, Some(&layer.ln2_w), self.meta.eps, &mut normed);
            linear_batch(
                &normed,
                n_patches,
                &layer.ff_up.w,
                layer.ff_up.b.as_ref(),
                layer.ff_up.clamp,
                &mut ff_up,
            );
            if let Some(gate) = &layer.ff_gate {
                linear_batch(
                    &normed,
                    n_patches,
                    &gate.w,
                    gate.b.as_ref(),
                    gate.clamp,
                    &mut ff_gate,
                );
                let op = self.meta.ffn_op;
                ff_up
                    .par_iter_mut()
                    .zip(ff_gate.par_iter())
                    .for_each(|(u, &g)| {
                        *u *= apply_activation(op, g);
                    });
            } else {
                let op = self.meta.ffn_op;
                ff_up.par_iter_mut().for_each(|u| {
                    *u = apply_activation(op, *u);
                });
            }
            linear_batch(
                &ff_up,
                n_patches,
                &layer.ff_down.w,
                layer.ff_down.b.as_ref(),
                layer.ff_down.clamp,
                &mut proj_out,
            );
            if let Some(post_n) = &layer.ff_post_norm {
                rms_norm_rows(&proj_out, n_embd, Some(post_n), self.meta.eps, &mut post_normed);
                for (h, &p) in hidden.iter_mut().zip(&post_normed) {
                    *h += p;
                }
            } else {
                for (h, &p) in hidden.iter_mut().zip(&proj_out) {
                    *h += p;
                }
            }

            if let Some(scale) = &layer.out_scale {
                if scale.len() == 1 {
                    let s = scale[0];
                    hidden.par_iter_mut().for_each(|v| *v *= s);
                } else if scale.len() == n_embd {
                    hidden.par_chunks_mut(n_embd).for_each(|row| {
                        for (v, &s) in row.iter_mut().zip(scale) {
                            *v *= s;
                        }
                    });
                }
            }
        }

        if let Some(post_w) = &self.post_ln_w {
            rms_norm_rows(&hidden, n_embd, Some(post_w), self.meta.eps, &mut normed);
            std::mem::swap(&mut hidden, &mut normed);
        }

        // 2. Gemma4VisionPooler: 2D average pool (`merge x merge`), scaled by `sqrt(n_embd)`.
        let grid_w = nx / merge;
        let grid_h = ny / merge;
        let n_tokens = grid_w * grid_h;
        let pool_scale = (n_embd as f32).sqrt() / (merge * merge) as f32;
        let mut pooled = vec![0.0f32; n_tokens * n_embd];
        pooled
            .par_chunks_mut(n_embd)
            .enumerate()
            .for_each(|(idx, dst)| {
                let oy = idx / grid_w;
                let ox = idx % grid_w;
                for dy in 0..merge {
                    for dx in 0..merge {
                        let py = oy * merge + dy;
                        let px = ox * merge + dx;
                        let src = &hidden[(py * nx + px) * n_embd..(py * nx + px + 1) * n_embd];
                        for d in 0..n_embd {
                            dst[d] += src[d];
                        }
                    }
                }
                for d in dst.iter_mut() {
                    *d *= pool_scale;
                }
            });

        // 3. Optional standardization `(x - std_bias) * std_scale`.
        if let (Some(bias), Some(scale)) = (&self.std_bias, &self.std_scale) {
            pooled.par_chunks_mut(n_embd).for_each(|row| {
                for d in 0..n_embd {
                    row[d] = (row[d] - bias[d]) * scale[d];
                }
            });
        }

        // 4. Gemma4MultimodalEmbedder: parameterless RMSNorm + `mm.input_projection.weight`.
        let mut embed_in = vec![0.0f32; n_tokens * n_embd];
        rms_norm_rows(&pooled, n_embd, None, self.meta.eps, &mut embed_in);
        let mut embeddings = vec![0.0f32; n_tokens * self.meta.projection_dim];
        linear_batch(
            &embed_in,
            n_tokens,
            &self.mm_input_proj.w,
            self.mm_input_proj.b.as_ref(),
            self.mm_input_proj.clamp,
            &mut embeddings,
        );
        if embeddings.iter().any(|v| !v.is_finite()) {
            return Err(Error::Backend(
                "non-finite vision embeddings from Gemma 4 encoder".into(),
            ));
        }

        Ok(EncodedImage {
            embeddings,
            n_tokens,
            n_embd: self.meta.projection_dim,
            grid_w,
            grid_h,
            deepstack: Vec::new(),
        })
    }
}
