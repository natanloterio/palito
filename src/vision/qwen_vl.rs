//! Native Qwen3-VL / Qwen3.5-VL / Qwen4-VL (`qwen3vl_merger`) and Qwen2/2.5-VL
//! (`qwen2vl_merger`, `qwen2.5vl_merger`) vision transformer & spatial merger encoder.

use super::{
    EncodedImage, VisionMetadata,
    ops::{
        apply_activation, apply_qwen_vision_rope, bidirectional_attention, conv2d_patch_embed,
        gelu_tanh, layer_norm_rows, linear_batch, rms_norm_rows,
    },
    preproc::{ImageData, ResizeAlgo, resize_and_normalize_chw, smart_resize_qwen_vl},
};
use crate::{
    Error, Result,
    gguf::{Gguf, Storage, Tensor},
};
use rayon::prelude::*;

/// Host-side FP32 weights for a Qwen3-VL Deepstack spatial merger head.
#[derive(Clone, Debug)]
pub struct VisionDeepstackWeights {
    pub norm_w: Vec<f32>,
    pub norm_b: Option<Vec<f32>>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Option<Vec<f32>>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Option<Vec<f32>>,
}

/// Host-side FP32 attention QKV projection weights (fused or split).
#[derive(Clone, Debug)]
pub enum VisionQkvWeights {
    Fused {
        /// Row-major `[3 * n_embd, n_embd]`.
        w: Vec<f32>,
        b: Option<Vec<f32>>,
    },
    Split {
        /// Row-major `[n_embd, n_embd]`.
        q_w: Vec<f32>,
        q_b: Option<Vec<f32>>,
        k_w: Vec<f32>,
        k_b: Option<Vec<f32>>,
        v_w: Vec<f32>,
        v_b: Option<Vec<f32>>,
    },
}

/// Host-side FP32 weights for a single Qwen-VL ViT transformer block.
#[derive(Clone, Debug)]
pub struct VisionLayerWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Option<Vec<f32>>,
    pub qkv: VisionQkvWeights,
    pub o_w: Vec<f32>,
    pub o_b: Option<Vec<f32>>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Option<Vec<f32>>,
    pub ff_up_w: Vec<f32>,
    pub ff_up_b: Option<Vec<f32>>,
    pub ff_gate_w: Option<Vec<f32>>,
    pub ff_gate_b: Option<Vec<f32>>,
    pub ff_down_w: Vec<f32>,
    pub ff_down_b: Option<Vec<f32>>,
    pub deepstack: Option<VisionDeepstackWeights>,
}

/// Complete host-side FP32 weights for a Qwen2/2.5/3-VL vision encoder + spatial merger.
#[derive(Clone, Debug)]
pub struct VisionWeights {
    pub meta: VisionMetadata,
    pub use_rms_norm: bool,
    pub n_wa_pattern: usize,
    /// Fused Conv2D patch kernel `[n_embd, 3 * patch_size * patch_size]`.
    pub patch_kernel: Vec<f32>,
    pub patch_bias: Option<Vec<f32>>,
    /// Learned 2D position table `(data: [side * side * n_embd], side)`.
    pub pos_embd: Option<(Vec<f32>, usize)>,
    pub pre_ln_w: Option<Vec<f32>>,
    pub pre_ln_b: Option<Vec<f32>>,
    pub layers: Vec<VisionLayerWeights>,
    pub post_ln_w: Option<Vec<f32>>,
    pub post_ln_b: Option<Vec<f32>>,
    pub mm_0_w: Vec<f32>,
    pub mm_0_b: Option<Vec<f32>>,
    pub mm_1_w: Vec<f32>,
    pub mm_1_b: Option<Vec<f32>>,
}

fn tensor_from_f32(dims: &[usize], values: Vec<f32>, name: &str) -> Result<Tensor> {
    let expected: usize = dims.iter().product();
    if values.len() != expected {
        return Err(Error::Invalid(format!(
            "{name}: expected {expected} elements for dims {dims:?}, got {}",
            values.len()
        )));
    }
    Ok(Tensor {
        dims: dims.to_vec(),
        storage: Storage::F32(values),
        accelerated: false,
        int8_kernels: false,
        block_elements: 1,
    })
}

fn opt_tensor_from_f32(
    dims: &[usize],
    values: &Option<Vec<f32>>,
    name: &str,
) -> Result<Option<Tensor>> {
    match values {
        Some(v) => Ok(Some(tensor_from_f32(dims, v.clone(), name)?)),
        None => Ok(None),
    }
}

struct DeepstackMerger {
    norm_w: Tensor,
    norm_b: Option<Tensor>,
    fc1_w: Tensor,
    fc1_b: Option<Tensor>,
    fc2_w: Tensor,
    fc2_b: Option<Tensor>,
}

enum QkvWeights {
    Fused {
        w: Tensor,
        b: Option<Tensor>,
    },
    Split {
        q_w: Tensor,
        q_b: Option<Tensor>,
        k_w: Tensor,
        k_b: Option<Tensor>,
        v_w: Tensor,
        v_b: Option<Tensor>,
    },
}

struct QwenVlLayer {
    ln1_w: Tensor,
    ln1_b: Option<Tensor>,
    qkv: QkvWeights,
    o_w: Tensor,
    o_b: Option<Tensor>,
    ln2_w: Tensor,
    ln2_b: Option<Tensor>,
    ff_up_w: Tensor,
    ff_up_b: Option<Tensor>,
    ff_gate_w: Option<Tensor>,
    ff_gate_b: Option<Tensor>,
    ff_down_w: Tensor,
    ff_down_b: Option<Tensor>,
    deepstack: Option<DeepstackMerger>,
}

pub(crate) struct QwenVlEncoder {
    meta: VisionMetadata,
    use_rms_norm: bool,
    n_wa_pattern: usize,
    /// Fused temporal-merge Conv2D kernel (`patch_embd.0 + patch_embd.1`), flattened `[n_embd, 3*ps*ps]`.
    patch_kernel: Vec<f32>,
    patch_bias: Option<Vec<f32>>,
    /// Learned 2D position table `[side * side, n_embd]` (Qwen3-VL / Qwen3.5 / Qwen4-VL).
    pos_embd: Option<(Vec<f32>, usize)>,
    pre_ln_w: Option<Tensor>,
    pre_ln_b: Option<Tensor>,
    layers: Vec<QwenVlLayer>,
    post_ln_w: Option<Tensor>,
    post_ln_b: Option<Tensor>,
    mm_0_w: Tensor,
    mm_0_b: Option<Tensor>,
    mm_1_w: Tensor,
    mm_1_b: Option<Tensor>,
}

impl QwenVlEncoder {
    pub(crate) fn load(gguf: &mut Gguf, meta: VisionMetadata, is_qwen25: bool) -> Result<Self> {
        let ps = meta.patch_size;
        let n_embd = meta.n_embd;
        let n_ff = meta.n_ff;
        let n_merge = meta.n_merge;
        let proj_dim = meta.projection_dim;
        let n_wa_pattern = gguf
            .metadata
            .get("clip.vision.n_wa_pattern")
            .and_then(|v| match v {
                crate::gguf::Value::Integer(n) => usize::try_from(*n).ok(),
                _ => None,
            })
            .unwrap_or(0);

        let k0_tensor = gguf.tensor("v.patch_embd.weight", &[ps, ps, 3, n_embd])?;
        let mut patch_kernel = k0_tensor.to_f32_vec()?;
        if let Some(k1_tensor) = gguf.tensor_optional("v.patch_embd.weight.1", &[ps, ps, 3, n_embd])?
        {
            let k1 = k1_tensor.to_f32_vec()?;
            for (a, b) in patch_kernel.iter_mut().zip(k1) {
                *a += b;
            }
        }
        let patch_bias = gguf
            .tensor_optional("v.patch_embd.bias", &[n_embd])?
            .map(|t| t.floats().to_vec());

        let pos_embd = if let Some(t) = gguf.tensors.remove("v.position_embd.weight") {
            if t.dims.len() != 2 || t.dims[0] != n_embd {
                return Err(Error::Invalid(format!(
                    "v.position_embd.weight: expected [{n_embd}, N], got {:?}",
                    t.dims
                )));
            }
            let n_pos = t.dims[1];
            let side = (n_pos as f64).sqrt().round() as usize;
            if side * side != n_pos {
                return Err(Error::Invalid(format!(
                    "v.position_embd.weight: expected square grid, got {n_pos} positions"
                )));
            }
            Some((t.to_f32_vec()?, side))
        } else {
            None
        };

        let pre_ln_w = gguf.tensor_optional("v.pre_ln.weight", &[n_embd])?;
        let pre_ln_b = gguf.tensor_optional("v.pre_ln.bias", &[n_embd])?;
        let post_ln_w = gguf.tensor_optional("v.post_ln.weight", &[n_embd])?;
        let post_ln_b = gguf.tensor_optional("v.post_ln.bias", &[n_embd])?;

        let merge_dim = n_embd * n_merge * n_merge;
        let mut layers = Vec::with_capacity(meta.n_layer);
        for il in 0..meta.n_layer {
            let ln1_w = gguf.tensor(&format!("v.blk.{il}.ln1.weight"), &[n_embd])?;
            let ln1_b = gguf.tensor_optional(&format!("v.blk.{il}.ln1.bias"), &[n_embd])?;

            let qkv_name = format!("v.blk.{il}.attn_qkv.weight");
            let qkv = if gguf.tensors.contains_key(&qkv_name) {
                let w = gguf.tensor(&qkv_name, &[n_embd, 3 * n_embd])?;
                let b =
                    gguf.tensor_optional(&format!("v.blk.{il}.attn_qkv.bias"), &[3 * n_embd])?;
                QkvWeights::Fused { w, b }
            } else {
                let q_w = gguf.tensor(&format!("v.blk.{il}.attn_q.weight"), &[n_embd, n_embd])?;
                let q_b = gguf.tensor_optional(&format!("v.blk.{il}.attn_q.bias"), &[n_embd])?;
                let k_w = gguf.tensor(&format!("v.blk.{il}.attn_k.weight"), &[n_embd, n_embd])?;
                let k_b = gguf.tensor_optional(&format!("v.blk.{il}.attn_k.bias"), &[n_embd])?;
                let v_w = gguf.tensor(&format!("v.blk.{il}.attn_v.weight"), &[n_embd, n_embd])?;
                let v_b = gguf.tensor_optional(&format!("v.blk.{il}.attn_v.bias"), &[n_embd])?;
                QkvWeights::Split {
                    q_w,
                    q_b,
                    k_w,
                    k_b,
                    v_w,
                    v_b,
                }
            };

            let o_w = gguf.tensor(&format!("v.blk.{il}.attn_out.weight"), &[n_embd, n_embd])?;
            let o_b = gguf.tensor_optional(&format!("v.blk.{il}.attn_out.bias"), &[n_embd])?;

            let ln2_w = gguf.tensor(&format!("v.blk.{il}.ln2.weight"), &[n_embd])?;
            let ln2_b = gguf.tensor_optional(&format!("v.blk.{il}.ln2.bias"), &[n_embd])?;

            let ff_up_w = gguf.tensor(&format!("v.blk.{il}.ffn_up.weight"), &[n_embd, n_ff])?;
            let ff_up_b = gguf.tensor_optional(&format!("v.blk.{il}.ffn_up.bias"), &[n_ff])?;
            let ff_gate_w =
                gguf.tensor_optional(&format!("v.blk.{il}.ffn_gate.weight"), &[n_embd, n_ff])?;
            let ff_gate_b =
                gguf.tensor_optional(&format!("v.blk.{il}.ffn_gate.bias"), &[n_ff])?;
            let ff_down_w =
                gguf.tensor(&format!("v.blk.{il}.ffn_down.weight"), &[n_ff, n_embd])?;
            let ff_down_b =
                gguf.tensor_optional(&format!("v.blk.{il}.ffn_down.bias"), &[n_embd])?;

            let ds_norm_name = format!("v.deepstack.{il}.norm.weight");
            let deepstack = if gguf.tensors.contains_key(&ds_norm_name) {
                let norm_w = gguf.tensor(&ds_norm_name, &[merge_dim])?;
                let norm_b =
                    gguf.tensor_optional(&format!("v.deepstack.{il}.norm.bias"), &[merge_dim])?;
                let fc1_w = gguf.tensor(
                    &format!("v.deepstack.{il}.fc1.weight"),
                    &[merge_dim, merge_dim],
                )?;
                let fc1_b =
                    gguf.tensor_optional(&format!("v.deepstack.{il}.fc1.bias"), &[merge_dim])?;
                let fc2_w = gguf.tensor(
                    &format!("v.deepstack.{il}.fc2.weight"),
                    &[merge_dim, proj_dim],
                )?;
                let fc2_b =
                    gguf.tensor_optional(&format!("v.deepstack.{il}.fc2.bias"), &[proj_dim])?;
                Some(DeepstackMerger {
                    norm_w,
                    norm_b,
                    fc1_w,
                    fc1_b,
                    fc2_w,
                    fc2_b,
                })
            } else {
                None
            };

            layers.push(QwenVlLayer {
                ln1_w,
                ln1_b,
                qkv,
                o_w,
                o_b,
                ln2_w,
                ln2_b,
                ff_up_w,
                ff_up_b,
                ff_gate_w,
                ff_gate_b,
                ff_down_w,
                ff_down_b,
                deepstack,
            });
        }

        let mm_0_w = gguf.tensor("mm.0.weight", &[merge_dim, merge_dim])?;
        let mm_0_b = gguf.tensor_optional("mm.0.bias", &[merge_dim])?;
        let mm_1_w = gguf.tensor("mm.2.weight", &[merge_dim, proj_dim])?;
        let mm_1_b = gguf.tensor_optional("mm.2.bias", &[proj_dim])?;

        Ok(Self {
            meta,
            use_rms_norm: is_qwen25,
            n_wa_pattern,
            patch_kernel,
            patch_bias,
            pos_embd,
            pre_ln_w,
            pre_ln_b,
            layers,
            post_ln_w,
            post_ln_b,
            mm_0_w,
            mm_0_b,
            mm_1_w,
            mm_1_b,
        })
    }

    pub(crate) fn metadata(&self) -> &VisionMetadata {
        &self.meta
    }

    pub(crate) fn extract_weights(&self) -> Result<VisionWeights> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let qkv = match &layer.qkv {
                QkvWeights::Fused { w, b } => VisionQkvWeights::Fused {
                    w: w.to_f32_vec()?,
                    b: b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                },
                QkvWeights::Split {
                    q_w,
                    q_b,
                    k_w,
                    k_b,
                    v_w,
                    v_b,
                } => VisionQkvWeights::Split {
                    q_w: q_w.to_f32_vec()?,
                    q_b: q_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                    k_w: k_w.to_f32_vec()?,
                    k_b: k_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                    v_w: v_w.to_f32_vec()?,
                    v_b: v_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                },
            };
            let deepstack = match &layer.deepstack {
                Some(ds) => Some(VisionDeepstackWeights {
                    norm_w: ds.norm_w.to_f32_vec()?,
                    norm_b: ds.norm_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                    fc1_w: ds.fc1_w.to_f32_vec()?,
                    fc1_b: ds.fc1_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                    fc2_w: ds.fc2_w.to_f32_vec()?,
                    fc2_b: ds.fc2_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                }),
                None => None,
            };
            layers.push(VisionLayerWeights {
                ln1_w: layer.ln1_w.to_f32_vec()?,
                ln1_b: layer.ln1_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                qkv,
                o_w: layer.o_w.to_f32_vec()?,
                o_b: layer.o_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                ln2_w: layer.ln2_w.to_f32_vec()?,
                ln2_b: layer.ln2_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                ff_up_w: layer.ff_up_w.to_f32_vec()?,
                ff_up_b: layer.ff_up_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                ff_gate_w: layer.ff_gate_w.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                ff_gate_b: layer.ff_gate_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                ff_down_w: layer.ff_down_w.to_f32_vec()?,
                ff_down_b: layer.ff_down_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
                deepstack,
            });
        }
        Ok(VisionWeights {
            meta: self.meta.clone(),
            use_rms_norm: self.use_rms_norm,
            n_wa_pattern: self.n_wa_pattern,
            patch_kernel: self.patch_kernel.clone(),
            patch_bias: self.patch_bias.clone(),
            pos_embd: self.pos_embd.clone(),
            pre_ln_w: self.pre_ln_w.as_ref().map(|t| t.to_f32_vec()).transpose()?,
            pre_ln_b: self.pre_ln_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
            layers,
            post_ln_w: self.post_ln_w.as_ref().map(|t| t.to_f32_vec()).transpose()?,
            post_ln_b: self.post_ln_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
            mm_0_w: self.mm_0_w.to_f32_vec()?,
            mm_0_b: self.mm_0_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
            mm_1_w: self.mm_1_w.to_f32_vec()?,
            mm_1_b: self.mm_1_b.as_ref().map(|t| t.to_f32_vec()).transpose()?,
        })
    }

    pub(crate) fn from_weights(weights: &VisionWeights) -> Result<Self> {
        let meta = weights.meta.clone();
        let n_embd = meta.n_embd;
        let n_ff = meta.n_ff;
        let merge_dim = n_embd * meta.n_merge * meta.n_merge;
        let proj_dim = meta.projection_dim;
        let patch_dim = 3 * meta.patch_size * meta.patch_size;

        if weights.patch_kernel.len() != n_embd * patch_dim {
            return Err(Error::Invalid(format!(
                "patch_kernel: expected {} elements, got {}",
                n_embd * patch_dim,
                weights.patch_kernel.len()
            )));
        }
        if let Some(pb) = &weights.patch_bias
            && pb.len() != n_embd
        {
            return Err(Error::Invalid(format!(
                "patch_bias: expected {n_embd} elements, got {}",
                pb.len()
            )));
        }
        if let Some((pos, side)) = &weights.pos_embd
            && pos.len() != side * side * n_embd
        {
            return Err(Error::Invalid(format!(
                "pos_embd: expected {} elements for side={side}, got {}",
                side * side * n_embd,
                pos.len()
            )));
        }

        let mut layers = Vec::with_capacity(weights.layers.len());
        for (il, l) in weights.layers.iter().enumerate() {
            let qkv = match &l.qkv {
                VisionQkvWeights::Fused { w, b } => QkvWeights::Fused {
                    w: tensor_from_f32(&[n_embd, 3 * n_embd], w.clone(), &format!("blk.{il}.qkv.w"))?,
                    b: opt_tensor_from_f32(&[3 * n_embd], b, &format!("blk.{il}.qkv.b"))?,
                },
                VisionQkvWeights::Split {
                    q_w,
                    q_b,
                    k_w,
                    k_b,
                    v_w,
                    v_b,
                } => QkvWeights::Split {
                    q_w: tensor_from_f32(&[n_embd, n_embd], q_w.clone(), &format!("blk.{il}.q.w"))?,
                    q_b: opt_tensor_from_f32(&[n_embd], q_b, &format!("blk.{il}.q.b"))?,
                    k_w: tensor_from_f32(&[n_embd, n_embd], k_w.clone(), &format!("blk.{il}.k.w"))?,
                    k_b: opt_tensor_from_f32(&[n_embd], k_b, &format!("blk.{il}.k.b"))?,
                    v_w: tensor_from_f32(&[n_embd, n_embd], v_w.clone(), &format!("blk.{il}.v.w"))?,
                    v_b: opt_tensor_from_f32(&[n_embd], v_b, &format!("blk.{il}.v.b"))?,
                },
            };
            let deepstack = match &l.deepstack {
                Some(ds) => Some(DeepstackMerger {
                    norm_w: tensor_from_f32(&[merge_dim], ds.norm_w.clone(), &format!("ds.{il}.norm.w"))?,
                    norm_b: opt_tensor_from_f32(&[merge_dim], &ds.norm_b, &format!("ds.{il}.norm.b"))?,
                    fc1_w: tensor_from_f32(
                        &[merge_dim, merge_dim],
                        ds.fc1_w.clone(),
                        &format!("ds.{il}.fc1.w"),
                    )?,
                    fc1_b: opt_tensor_from_f32(&[merge_dim], &ds.fc1_b, &format!("ds.{il}.fc1.b"))?,
                    fc2_w: tensor_from_f32(
                        &[merge_dim, proj_dim],
                        ds.fc2_w.clone(),
                        &format!("ds.{il}.fc2.w"),
                    )?,
                    fc2_b: opt_tensor_from_f32(&[proj_dim], &ds.fc2_b, &format!("ds.{il}.fc2.b"))?,
                }),
                None => None,
            };
            layers.push(QwenVlLayer {
                ln1_w: tensor_from_f32(&[n_embd], l.ln1_w.clone(), &format!("blk.{il}.ln1.w"))?,
                ln1_b: opt_tensor_from_f32(&[n_embd], &l.ln1_b, &format!("blk.{il}.ln1.b"))?,
                qkv,
                o_w: tensor_from_f32(&[n_embd, n_embd], l.o_w.clone(), &format!("blk.{il}.o.w"))?,
                o_b: opt_tensor_from_f32(&[n_embd], &l.o_b, &format!("blk.{il}.o.b"))?,
                ln2_w: tensor_from_f32(&[n_embd], l.ln2_w.clone(), &format!("blk.{il}.ln2.w"))?,
                ln2_b: opt_tensor_from_f32(&[n_embd], &l.ln2_b, &format!("blk.{il}.ln2.b"))?,
                ff_up_w: tensor_from_f32(&[n_embd, n_ff], l.ff_up_w.clone(), &format!("blk.{il}.up.w"))?,
                ff_up_b: opt_tensor_from_f32(&[n_ff], &l.ff_up_b, &format!("blk.{il}.up.b"))?,
                ff_gate_w: opt_tensor_from_f32(
                    &[n_embd, n_ff],
                    &l.ff_gate_w,
                    &format!("blk.{il}.gate.w"),
                )?,
                ff_gate_b: opt_tensor_from_f32(&[n_ff], &l.ff_gate_b, &format!("blk.{il}.gate.b"))?,
                ff_down_w: tensor_from_f32(
                    &[n_ff, n_embd],
                    l.ff_down_w.clone(),
                    &format!("blk.{il}.down.w"),
                )?,
                ff_down_b: opt_tensor_from_f32(&[n_embd], &l.ff_down_b, &format!("blk.{il}.down.b"))?,
                deepstack,
            });
        }

        Ok(Self {
            meta,
            use_rms_norm: weights.use_rms_norm,
            n_wa_pattern: weights.n_wa_pattern,
            patch_kernel: weights.patch_kernel.clone(),
            patch_bias: weights.patch_bias.clone(),
            pos_embd: weights.pos_embd.clone(),
            pre_ln_w: opt_tensor_from_f32(&[n_embd], &weights.pre_ln_w, "pre_ln.w")?,
            pre_ln_b: opt_tensor_from_f32(&[n_embd], &weights.pre_ln_b, "pre_ln.b")?,
            layers,
            post_ln_w: opt_tensor_from_f32(&[n_embd], &weights.post_ln_w, "post_ln.w")?,
            post_ln_b: opt_tensor_from_f32(&[n_embd], &weights.post_ln_b, "post_ln.b")?,
            mm_0_w: tensor_from_f32(&[merge_dim, merge_dim], weights.mm_0_w.clone(), "mm.0.w")?,
            mm_0_b: opt_tensor_from_f32(&[merge_dim], &weights.mm_0_b, "mm.0.b")?,
            mm_1_w: tensor_from_f32(&[merge_dim, proj_dim], weights.mm_1_w.clone(), "mm.2.w")?,
            mm_1_b: opt_tensor_from_f32(&[proj_dim], &weights.mm_1_b, "mm.2.b")?,
        })
    }

    fn apply_norm(
        &self,
        x: &[f32],
        width: usize,
        w: Option<&Tensor>,
        b: Option<&Tensor>,
        out: &mut [f32],
    ) {
        if self.use_rms_norm {
            rms_norm_rows(x, width, w, self.meta.eps, out);
        } else {
            layer_norm_rows(x, width, w, b, self.meta.eps, out);
        }
    }

    pub(crate) fn encode(&self, img: &ImageData) -> Result<EncodedImage> {
        let ps = self.meta.patch_size;
        let merge = self.meta.n_merge;
        let factor = (ps * merge) as u32;
        let (out_w, out_h) = smart_resize_qwen_vl(
            img.width,
            img.height,
            factor,
            self.meta.image_min_pixels,
            self.meta.image_max_pixels,
        );
        let chw = resize_and_normalize_chw(
            img,
            out_w,
            out_h,
            ResizeAlgo::Bicubic,
            self.meta.image_mean,
            self.meta.image_std,
        );

        let nx = out_w as usize / ps;
        let ny = out_h as usize / ps;
        let n_patches = nx * ny;
        let n_embd = self.meta.n_embd;
        let n_head = self.meta.n_head;
        let d_head = self.meta.d_head;
        let n_ff = self.meta.n_ff;
        let grid_w = nx / merge;
        let grid_h = ny / merge;
        let n_tokens = grid_w * grid_h;

        // 1. Patch Conv2D in row-major `(py, px)` order, then reorder into `merge x merge` blocks.
        let raw_patches =
            conv2d_patch_embed(&chw, out_w as usize, out_h as usize, &self.patch_kernel, ps, n_embd);

        let mut hidden = vec![0.0f32; n_patches * n_embd];
        let mut pos_y = Vec::with_capacity(n_patches);
        let mut pos_x = Vec::with_capacity(n_patches);
        let mut dst_idx = 0usize;
        for ty in 0..grid_h {
            for tx in 0..grid_w {
                for dy in 0..merge {
                    for dx in 0..merge {
                        let y = ty * merge + dy;
                        let x = tx * merge + dx;
                        let src_idx = y * nx + x;
                        hidden[dst_idx * n_embd..(dst_idx + 1) * n_embd]
                            .copy_from_slice(&raw_patches[src_idx * n_embd..(src_idx + 1) * n_embd]);
                        pos_y.push(y as i32);
                        pos_x.push(x as i32);
                        dst_idx += 1;
                    }
                }
            }
        }

        if let Some(bias) = &self.patch_bias {
            hidden.par_chunks_mut(n_embd).for_each(|row| {
                for (v, &b) in row.iter_mut().zip(bias) {
                    *v += b;
                }
            });
        }

        // 2. Bilinear-interpolated learned 2D position embeddings (align_corners = true).
        if let Some((pos_tbl, side)) = &self.pos_embd {
            let resized_pos = resize_pos_embd_bilinear(pos_tbl, *side, nx, ny, n_embd);
            let mut ptr = 0usize;
            for ty in 0..grid_h {
                for tx in 0..grid_w {
                    for dy in 0..merge {
                        for dx in 0..merge {
                            let y = ty * merge + dy;
                            let x = tx * merge + dx;
                            let src = &resized_pos[(y * nx + x) * n_embd..(y * nx + x + 1) * n_embd];
                            let dst = &mut hidden[ptr * n_embd..(ptr + 1) * n_embd];
                            for (d, &p) in dst.iter_mut().zip(src) {
                                *d += p;
                            }
                            ptr += 1;
                        }
                    }
                }
            }
        }

        let mut normed = vec![0.0f32; n_patches * n_embd];
        if let Some(pre_w) = &self.pre_ln_w {
            self.apply_norm(&hidden, n_embd, Some(pre_w), self.pre_ln_b.as_ref(), &mut normed);
            std::mem::swap(&mut hidden, &mut normed);
        }

        // Optional Qwen2.5-VL window IDs (8x8 patches = 4x4 merged blocks per window).
        let window_ids = if self.n_wa_pattern > 0 {
            let mut ids = Vec::with_capacity(n_patches);
            let win_blocks = 4usize;
            let win_cols = grid_w.div_ceil(win_blocks);
            for ty in 0..grid_h {
                for tx in 0..grid_w {
                    let wid = (ty / win_blocks) * win_cols + (tx / win_blocks);
                    for _ in 0..(merge * merge) {
                        ids.push(wid);
                    }
                }
            }
            Some(ids)
        } else {
            None
        };

        let mut qkv_buf = vec![0.0f32; n_patches * 3 * n_embd];
        let mut q_buf = vec![0.0f32; n_patches * n_embd];
        let mut k_buf = vec![0.0f32; n_patches * n_embd];
        let mut v_buf = vec![0.0f32; n_patches * n_embd];
        let mut attn_out = vec![0.0f32; n_patches * n_embd];
        let mut proj_out = vec![0.0f32; n_patches * n_embd];
        let mut ff_up = vec![0.0f32; n_patches * n_ff];
        let mut ff_gate = vec![0.0f32; n_patches * n_ff];
        let kq_scale = (d_head as f32).sqrt().recip();
        let mut deepstack = Vec::new();

        for (il, layer) in self.layers.iter().enumerate() {
            self.apply_norm(
                &hidden,
                n_embd,
                Some(&layer.ln1_w),
                layer.ln1_b.as_ref(),
                &mut normed,
            );

            match &layer.qkv {
                QkvWeights::Fused { w, b } => {
                    linear_batch(&normed, n_patches, w, b.as_ref(), None, &mut qkv_buf);
                    for t in 0..n_patches {
                        let base = t * 3 * n_embd;
                        q_buf[t * n_embd..(t + 1) * n_embd]
                            .copy_from_slice(&qkv_buf[base..base + n_embd]);
                        k_buf[t * n_embd..(t + 1) * n_embd]
                            .copy_from_slice(&qkv_buf[base + n_embd..base + 2 * n_embd]);
                        v_buf[t * n_embd..(t + 1) * n_embd]
                            .copy_from_slice(&qkv_buf[base + 2 * n_embd..base + 3 * n_embd]);
                    }
                }
                QkvWeights::Split {
                    q_w,
                    q_b,
                    k_w,
                    k_b,
                    v_w,
                    v_b,
                } => {
                    linear_batch(&normed, n_patches, q_w, q_b.as_ref(), None, &mut q_buf);
                    linear_batch(&normed, n_patches, k_w, k_b.as_ref(), None, &mut k_buf);
                    linear_batch(&normed, n_patches, v_w, v_b.as_ref(), None, &mut v_buf);
                }
            }

            apply_qwen_vision_rope(
                &mut q_buf,
                n_patches,
                n_head,
                d_head,
                &pos_y,
                &pos_x,
                self.meta.rope_theta,
            );
            apply_qwen_vision_rope(
                &mut k_buf,
                n_patches,
                n_head,
                d_head,
                &pos_y,
                &pos_x,
                self.meta.rope_theta,
            );

            let full_attn = self.n_wa_pattern == 0 || (il + 1) % self.n_wa_pattern == 0;
            let mask = if full_attn {
                None
            } else {
                window_ids.as_deref()
            };

            bidirectional_attention(
                &q_buf, &k_buf, &v_buf, n_patches, n_head, n_head, d_head, kq_scale, mask,
                &mut attn_out,
            );
            linear_batch(
                &attn_out,
                n_patches,
                &layer.o_w,
                layer.o_b.as_ref(),
                None,
                &mut proj_out,
            );
            for (h, &p) in hidden.iter_mut().zip(&proj_out) {
                *h += p;
            }

            self.apply_norm(
                &hidden,
                n_embd,
                Some(&layer.ln2_w),
                layer.ln2_b.as_ref(),
                &mut normed,
            );
            linear_batch(
                &normed,
                n_patches,
                &layer.ff_up_w,
                layer.ff_up_b.as_ref(),
                None,
                &mut ff_up,
            );
            if let Some(gate_w) = &layer.ff_gate_w {
                linear_batch(
                    &normed,
                    n_patches,
                    gate_w,
                    layer.ff_gate_b.as_ref(),
                    None,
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
                &layer.ff_down_w,
                layer.ff_down_b.as_ref(),
                None,
                &mut proj_out,
            );
            for (h, &p) in hidden.iter_mut().zip(&proj_out) {
                *h += p;
            }

            if let Some(ds) = &layer.deepstack {
                let merge_dim = n_embd * merge * merge;
                let mut ds_normed = vec![0.0f32; n_tokens * merge_dim];
                layer_norm_rows(
                    &hidden,
                    merge_dim,
                    Some(&ds.norm_w),
                    ds.norm_b.as_ref(),
                    self.meta.eps,
                    &mut ds_normed,
                );
                let mut ds_mid = vec![0.0f32; n_tokens * merge_dim];
                linear_batch(
                    &ds_normed,
                    n_tokens,
                    &ds.fc1_w,
                    ds.fc1_b.as_ref(),
                    None,
                    &mut ds_mid,
                );
                ds_mid.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
                let mut ds_out = vec![0.0f32; n_tokens * self.meta.projection_dim];
                linear_batch(
                    &ds_mid,
                    n_tokens,
                    &ds.fc2_w,
                    ds.fc2_b.as_ref(),
                    None,
                    &mut ds_out,
                );
                deepstack.push(ds_out);
            }
        }

        if let Some(post_w) = &self.post_ln_w {
            self.apply_norm(
                &hidden,
                n_embd,
                Some(post_w),
                self.post_ln_b.as_ref(),
                &mut normed,
            );
            std::mem::swap(&mut hidden, &mut normed);
        }

        // 3. Spatial 2x2 merger MLP: `[n_tokens, n_embd * merge^2] -> mm.0 -> GELU -> mm.2`.
        let merge_dim = n_embd * merge * merge;
        let mut mid = vec![0.0f32; n_tokens * merge_dim];
        linear_batch(
            &hidden,
            n_tokens,
            &self.mm_0_w,
            self.mm_0_b.as_ref(),
            None,
            &mut mid,
        );
        mid.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));

        let mut embeddings = vec![0.0f32; n_tokens * self.meta.projection_dim];
        linear_batch(
            &mid,
            n_tokens,
            &self.mm_1_w,
            self.mm_1_b.as_ref(),
            None,
            &mut embeddings,
        );
        if embeddings.iter().any(|v| !v.is_finite()) {
            return Err(Error::Backend(
                "non-finite vision embeddings from Qwen-VL encoder".into(),
            ));
        }

        Ok(EncodedImage {
            embeddings,
            n_tokens,
            n_embd: self.meta.projection_dim,
            grid_w,
            grid_h,
            deepstack,
        })
    }
}

/// Bilinear interpolation with `align_corners = true` matching `ggml_interpolate`
/// for resizing `(side, side, n_embd)` learned 2D position embeddings to `(nx, ny, n_embd)`.
fn resize_pos_embd_bilinear(
    src: &[f32],
    side: usize,
    nx: usize,
    ny: usize,
    n_embd: usize,
) -> Vec<f32> {
    if side == nx && side == ny {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; nx * ny * n_embd];
    let sy_scale = if ny > 1 {
        (side - 1) as f32 / (ny - 1) as f32
    } else {
        0.0
    };
    let sx_scale = if nx > 1 {
        (side - 1) as f32 / (nx - 1) as f32
    } else {
        0.0
    };

    for y in 0..ny {
        let fy = y as f32 * sy_scale;
        let y0 = (fy.floor() as usize).min(side - 1);
        let y1 = (y0 + 1).min(side - 1);
        let wy = fy - y0 as f32;
        for x in 0..nx {
            let fx = x as f32 * sx_scale;
            let x0 = (fx.floor() as usize).min(side - 1);
            let x1 = (x0 + 1).min(side - 1);
            let wx = fx - x0 as f32;

            let w00 = (1.0 - wy) * (1.0 - wx);
            let w01 = (1.0 - wy) * wx;
            let w10 = wy * (1.0 - wx);
            let w11 = wy * wx;

            let r00 = &src[(y0 * side + x0) * n_embd..(y0 * side + x0 + 1) * n_embd];
            let r01 = &src[(y0 * side + x1) * n_embd..(y0 * side + x1 + 1) * n_embd];
            let r10 = &src[(y1 * side + x0) * n_embd..(y1 * side + x0 + 1) * n_embd];
            let r11 = &src[(y1 * side + x1) * n_embd..(y1 * side + x1 + 1) * n_embd];
            let dst = &mut out[(y * nx + x) * n_embd..(y * nx + x + 1) * n_embd];
            for d in 0..n_embd {
                dst[d] = w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
            }
        }
    }
    out
}
