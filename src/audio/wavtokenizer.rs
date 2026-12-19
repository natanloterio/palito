//! Native GGUF `WavTokenizer` (`wavtokenizer-dec`) 24 kHz ConvNeXt + PosNet + iSTFT vocoder.
//!
//! Implements the exact `llama.cpp` `wavtokenizer-dec` decoder graph:
//! - Token embedding lookup (`[vocab_size, features_length]`)
//! - Input `Conv1d(k=7, pad=3)` (`features_length -> hidden_size`)
//! - 6-layer PosNet (`0,1,3,4`: GroupNorm + SiLU + Conv1d(k=3) ResBlocks; `2`: GroupNorm +
//!   1-head non-causal self-attention; `5`: GroupNorm without residual)
//! - Per-frame `token_embd_norm` LayerNorm
//! - 12-layer ConvNeXt (`dw Conv1d(k=7, pad=3)` -> LayerNorm -> `pw1` -> exact `GELU` ->
//!   `pw2` -> `* gamma` -> `+ residual`)
//! - `output_norm` LayerNorm -> `output` Linear (`hidden_size -> n_fft + 2`)
//! - Fast `O(N log N)` mixed-radix `5 * 2^8 = 1280` Hann-windowed iSTFT (`hop = 320`, `24_000 Hz`)

use std::{
    collections::HashMap,
    f64::consts::PI,
    path::Path,
    sync::Arc,
};

#[cfg(feature = "cuda")]
use std::sync::Mutex;

use rayon::prelude::*;

use crate::{
    Error, Result,
    gguf::{Gguf, Storage, Tensor, Value},
    slots::CancelFlag,
    vision::ops::gelu_erf,
};

#[cfg(feature = "cuda")]
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};

#[cfg(feature = "cuda")]
use crate::manager::GpuRuntime;

/// Output PCM sample rate of `WavTokenizer` (24 kHz mono).
pub const WAVTOKENIZER_SAMPLE_RATE_HZ: u32 = 24_000;

/// Hyperparameters for a `WavTokenizer` (`wavtokenizer-dec`) GGUF vocoder.
#[derive(Clone, Debug, PartialEq)]
pub struct WavTokenizerConfig {
    pub vocab_size: usize,
    pub features_length: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub posnet_blocks: usize,
    pub convnext_blocks: usize,
    pub group_norm_groups: usize,
    pub group_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub n_fft: usize,
    pub hop_length: usize,
}

/// 1D affine normalization parameters (`weight`, `bias`) of length `channels`.
#[derive(Clone, Debug)]
pub struct WavNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// 1D convolution weights in GGUF `[kernel_size, in_channels, out_channels]` contiguous layout
/// (`weight[(oc * in_channels + ic) * kernel_size + k]`) + `bias [out_channels]`.
#[derive(Clone, Debug)]
pub struct WavConv1dWeights {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub padding: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// Linear layer weights in GGUF `[in_dim, out_dim]` layout (`weight[o * in_dim + i]`) + `bias [out_dim]`.
#[derive(Clone, Debug)]
pub struct WavLinearWeights {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// PosNet residual block (layers `0, 1, 3, 4`).
#[derive(Clone, Debug)]
pub struct WavPosNetResBlock {
    pub norm1: WavNormWeights,
    pub conv1: WavConv1dWeights,
    pub norm2: WavNormWeights,
    pub conv2: WavConv1dWeights,
}

/// PosNet non-causal self-attention block (layer `2`).
#[derive(Clone, Debug)]
pub struct WavPosNetAttnBlock {
    pub attn_norm: WavNormWeights,
    pub attn_q: WavConv1dWeights,
    pub attn_k: WavConv1dWeights,
    pub attn_v: WavConv1dWeights,
    pub attn_output: WavConv1dWeights,
}

/// PosNet layer variant matching `llama.cpp`'s `wavtokenizer-dec.cpp`.
#[derive(Clone, Debug)]
pub enum WavPosNetLayer {
    ResBlock(WavPosNetResBlock),
    Attn(WavPosNetAttnBlock),
    NormOnly(WavNormWeights),
}

/// ConvNeXt 1D block (`dw` depthwise conv -> LayerNorm -> `pw1` -> GELU -> `pw2` -> `* gamma` + residual).
#[derive(Clone, Debug)]
pub struct WavConvNeXtBlock {
    /// Depthwise kernel `[hidden_size * dw_kernel_size]` (`weight[c * k + ki]`).
    pub dw_weight: Vec<f32>,
    /// Depthwise bias `[hidden_size]`.
    pub dw_bias: Vec<f32>,
    pub dw_kernel_size: usize,
    pub dw_padding: usize,
    pub norm: WavNormWeights,
    pub pw1: WavLinearWeights,
    pub pw2: WavLinearWeights,
    pub gamma: Vec<f32>,
}

/// Complete host-side FP32 weights for a `WavTokenizer` (`wavtokenizer-dec`) vocoder.
#[derive(Clone, Debug)]
pub struct WavTokenizerWeights {
    pub config: WavTokenizerConfig,
    /// `[vocab_size * features_length]` (`token_embd[tok * features_length + c]`).
    pub token_embd: Vec<f32>,
    pub conv1d: WavConv1dWeights,
    pub posnet: Vec<WavPosNetLayer>,
    pub token_embd_norm: WavNormWeights,
    pub convnext: Vec<WavConvNeXtBlock>,
    pub output_norm: WavNormWeights,
    pub output: WavLinearWeights,
}

fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(format!("wavtokenizer: {}", msg.into()))
}

fn check_finite_slice(vals: &[f32], name: &str) -> Result<()> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!("non-finite weight detected in '{name}'")));
    }
    Ok(())
}

fn validate_norm(norm: &WavNormWeights, expected: usize, name: &str) -> Result<()> {
    if norm.weight.len() != expected || norm.bias.len() != expected {
        return Err(invalid(format!(
            "norm '{name}' length mismatch: expected {expected}, got weight={} bias={}",
            norm.weight.len(),
            norm.bias.len()
        )));
    }
    check_finite_slice(&norm.weight, &format!("{name}.weight"))?;
    check_finite_slice(&norm.bias, &format!("{name}.bias"))
}

fn validate_conv1d(
    conv: &WavConv1dWeights,
    expected_in: usize,
    expected_out: usize,
    name: &str,
) -> Result<()> {
    if conv.in_channels != expected_in
        || conv.out_channels != expected_out
        || conv.kernel_size == 0
    {
        return Err(invalid(format!(
            "conv1d '{name}' shape mismatch: expected ({expected_in} -> {expected_out}), got ({} -> {}, k={})",
            conv.in_channels, conv.out_channels, conv.kernel_size
        )));
    }
    let expected_w = conv.out_channels * conv.in_channels * conv.kernel_size;
    if conv.weight.len() != expected_w || conv.bias.len() != conv.out_channels {
        return Err(invalid(format!(
            "conv1d '{name}' buffer mismatch: weight={} (expected {expected_w}), bias={} (expected {})",
            conv.weight.len(),
            conv.bias.len(),
            conv.out_channels
        )));
    }
    check_finite_slice(&conv.weight, &format!("{name}.weight"))?;
    check_finite_slice(&conv.bias, &format!("{name}.bias"))
}

fn validate_linear(
    lin: &WavLinearWeights,
    expected_in: usize,
    expected_out: usize,
    name: &str,
) -> Result<()> {
    if lin.in_dim != expected_in || lin.out_dim != expected_out {
        return Err(invalid(format!(
            "linear '{name}' shape mismatch: expected ({expected_in} -> {expected_out}), got ({} -> {})",
            lin.in_dim, lin.out_dim
        )));
    }
    let expected_w = lin.out_dim * lin.in_dim;
    if lin.weight.len() != expected_w || lin.bias.len() != lin.out_dim {
        return Err(invalid(format!(
            "linear '{name}' buffer mismatch: weight={} (expected {expected_w}), bias={} (expected {})",
            lin.weight.len(),
            lin.bias.len(),
            lin.out_dim
        )));
    }
    check_finite_slice(&lin.weight, &format!("{name}.weight"))?;
    check_finite_slice(&lin.bias, &format!("{name}.bias"))
}

fn meta_str<'a>(meta: &'a HashMap<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(Value::Text(s)) = meta.get(k) {
            return Some(s.as_str());
        }
    }
    None
}

fn meta_usize(meta: &HashMap<String, Value>, keys: &[&str]) -> Result<Option<usize>> {
    for &k in keys {
        if let Some(Value::Integer(n)) = meta.get(k) {
            let v = usize::try_from(*n)
                .map_err(|_| invalid(format!("metadata '{k}' ({n}) exceeds usize")))?;
            return Ok(Some(v));
        }
    }
    Ok(None)
}

fn meta_f32(meta: &HashMap<String, Value>, keys: &[&str]) -> Option<f32> {
    for &k in keys {
        match meta.get(k) {
            Some(Value::Float(f)) => return Some(*f),
            Some(Value::Integer(n)) => return Some(*n as f32),
            _ => {}
        }
    }
    None
}

fn tensor_into_f32(name: &str, tensor: Tensor) -> Result<(Vec<usize>, Vec<f32>)> {
    let dims = tensor.dims.clone();
    let values = match tensor.storage {
        Storage::F32(v) => v,
        _ => tensor
            .to_f32_vec()
            .map_err(|e| invalid(format!("failed to decode tensor '{name}': {e}")))?,
    };
    Ok((dims, values))
}

fn take_tensor(tensors: &mut HashMap<String, Tensor>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let tensor = tensors
        .remove(name)
        .ok_or_else(|| invalid(format!("missing required GGUF tensor '{name}'")))?;
    tensor_into_f32(name, tensor)
}

/// Loads a 1D tensor `[expected_len]` or normalizes a singleton 2D tensor `[1, expected_len]` / `[expected_len, 1]`.
fn take_1d_or_singleton(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>> {
    let (dims, values) = take_tensor(tensors, name)?;
    let shape_ok = match dims.as_slice() {
        [c] => *c == expected_len,
        [1, c] => *c == expected_len,
        [c, 1] => *c == expected_len,
        _ => false,
    };
    if !shape_ok || values.len() != expected_len {
        return Err(invalid(format!(
            "tensor '{name}' shape mismatch: expected [{expected_len}] or [1, {expected_len}], got dims={dims:?} (len={})",
            values.len()
        )));
    }
    Ok(values)
}

fn take_2d(
    tensors: &mut HashMap<String, Tensor>,
    name: &str,
    expected_ne0: usize,
    expected_ne1: usize,
) -> Result<Vec<f32>> {
    let (dims, values) = take_tensor(tensors, name)?;
    let expected = expected_ne0 * expected_ne1;
    if dims != [expected_ne0, expected_ne1] || values.len() != expected {
        return Err(invalid(format!(
            "tensor '{name}' shape mismatch: expected [{expected_ne0}, {expected_ne1}], got dims={dims:?} (len={})",
            values.len()
        )));
    }
    Ok(values)
}

fn take_norm(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    channels: usize,
) -> Result<WavNormWeights> {
    let weight = take_1d_or_singleton(tensors, &format!("{prefix}.weight"), channels)?;
    let bias = take_1d_or_singleton(tensors, &format!("{prefix}.bias"), channels)?;
    Ok(WavNormWeights { weight, bias })
}

fn take_conv1d(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    expected_k: usize,
    expected_in_c: usize,
    expected_out_c: usize,
    padding: usize,
) -> Result<WavConv1dWeights> {
    let w_name = format!("{prefix}.weight");
    let (dims, weight) = take_tensor(tensors, &w_name)?;
    let expected = expected_k * expected_in_c * expected_out_c;
    if dims != [expected_k, expected_in_c, expected_out_c] || weight.len() != expected {
        return Err(invalid(format!(
            "tensor '{w_name}' shape mismatch: expected [{expected_k}, {expected_in_c}, {expected_out_c}], got dims={dims:?} (len={})",
            weight.len()
        )));
    }
    let bias = take_1d_or_singleton(tensors, &format!("{prefix}.bias"), expected_out_c)?;
    Ok(WavConv1dWeights {
        in_channels: expected_in_c,
        out_channels: expected_out_c,
        kernel_size: expected_k,
        padding,
        weight,
        bias,
    })
}

fn take_linear(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<WavLinearWeights> {
    let weight = take_2d(tensors, &format!("{prefix}.weight"), in_dim, out_dim)?;
    let bias = take_1d_or_singleton(tensors, &format!("{prefix}.bias"), out_dim)?;
    Ok(WavLinearWeights {
        in_dim,
        out_dim,
        weight,
        bias,
    })
}

/// Returns `true` if `path` is a GGUF file with `general.architecture == "wavtokenizer-dec"`.
pub fn is_wavtokenizer_gguf(path: &Path) -> bool {
    let Ok(meta) = Gguf::read_scalar_metadata(path) else {
        return false;
    };
    matches!(
        meta.get("general.architecture"),
        Some(Value::Text(arch)) if arch == "wavtokenizer-dec"
    )
}

impl WavTokenizerWeights {
    /// Loads a `WavTokenizer` (`wavtokenizer-dec`) vocoder from a GGUF file.
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let mut gguf = Gguf::open(path, true)?;
        let meta = &gguf.metadata;

        let arch = meta_str(meta, &["general.architecture"]).unwrap_or("");
        if arch != "wavtokenizer-dec" {
            return Err(invalid(format!(
                "expected general.architecture='wavtokenizer-dec', got '{arch}'"
            )));
        }

        let embd_dims = gguf.tensors.get("token_embd.weight").map(|t| t.dims.clone());
        let conv1d_dims = gguf.tensors.get("conv1d.weight").map(|t| t.dims.clone());
        let pw1_dims = gguf
            .tensors
            .get("convnext.0.pw1.weight")
            .map(|t| t.dims.clone());
        let out_dims = gguf.tensors.get("output.weight").map(|t| t.dims.clone());

        let vocab_size = meta_usize(meta, &["wavtokenizer-dec.vocab_size"])?
            .or_else(|| embd_dims.as_ref().and_then(|d| d.get(1).copied()))
            .ok_or_else(|| invalid("missing wavtokenizer-dec.vocab_size"))?;
        let features_length = meta_usize(meta, &["wavtokenizer-dec.features_length"])?
            .or_else(|| embd_dims.as_ref().and_then(|d| d.first().copied()))
            .ok_or_else(|| invalid("missing wavtokenizer-dec.features_length"))?;

        let posnet_embd = meta_usize(meta, &["wavtokenizer-dec.posnet.embedding_length"])?;
        let convnext_embd = meta_usize(meta, &["wavtokenizer-dec.convnext.embedding_length"])?;
        if let (Some(p), Some(c)) = (posnet_embd, convnext_embd)
            && p != c
        {
            return Err(invalid(format!(
                "posnet.embedding_length ({p}) != convnext.embedding_length ({c})"
            )));
        }
        let hidden_size = posnet_embd
            .or(convnext_embd)
            .or_else(|| conv1d_dims.as_ref().and_then(|d| d.get(2).copied()))
            .ok_or_else(|| invalid("missing wavtokenizer-dec.posnet.embedding_length"))?;

        let ffn_size = meta_usize(meta, &["wavtokenizer-dec.feed_forward_length"])?
            .or_else(|| pw1_dims.as_ref().and_then(|d| d.get(1).copied()))
            .ok_or_else(|| invalid("missing wavtokenizer-dec.feed_forward_length"))?;

        let posnet_blocks =
            meta_usize(meta, &["wavtokenizer-dec.posnet.block_count"])?.unwrap_or(6);
        let convnext_blocks = meta_usize(
            meta,
            &[
                "wavtokenizer-dec.convnext.block_count",
                "wavtokenizer-dec.block_count",
            ],
        )?
        .unwrap_or(12);

        let group_norm_groups =
            meta_usize(meta, &["wavtokenizer-dec.attention.group_norm_groups"])?.unwrap_or(32);
        let group_norm_eps =
            meta_f32(meta, &["wavtokenizer-dec.attention.group_norm_epsilon"]).unwrap_or(1e-6);
        let layer_norm_eps =
            meta_f32(meta, &["wavtokenizer-dec.attention.layer_norm_epsilon"]).unwrap_or(1e-6);

        let out_bins = meta_usize(meta, &["wavtokenizer-dec.embedding_length"])?
            .or_else(|| out_dims.as_ref().and_then(|d| d.get(1).copied()))
            .ok_or_else(|| invalid("missing wavtokenizer-dec.embedding_length"))?;
        if out_bins < 6 || out_bins % 2 != 0 {
            return Err(invalid(format!(
                "invalid output spectral bin count {out_bins} (expected even >= 6)"
            )));
        }
        let n_fft = out_bins - 2;
        let hop_length =
            meta_usize(meta, &["wavtokenizer-dec.hop_length"])?.unwrap_or(n_fft / 4);

        let config = WavTokenizerConfig {
            vocab_size,
            features_length,
            hidden_size,
            ffn_size,
            posnet_blocks,
            convnext_blocks,
            group_norm_groups,
            group_norm_eps,
            layer_norm_eps,
            n_fft,
            hop_length,
        };

        let t = &mut gguf.tensors;
        let token_embd = take_2d(t, "token_embd.weight", features_length, vocab_size)?;
        let conv1d = take_conv1d(t, "conv1d", 7, features_length, hidden_size, 3)?;

        let mut posnet = Vec::with_capacity(posnet_blocks);
        for i in 0..posnet_blocks {
            let p = format!("posnet.{i}");
            match i {
                0 | 1 | 3 | 4 => {
                    let norm1 = take_norm(t, &format!("{p}.norm1"), hidden_size)?;
                    let conv1 = take_conv1d(t, &format!("{p}.conv1"), 3, hidden_size, hidden_size, 1)?;
                    let norm2 = take_norm(t, &format!("{p}.norm2"), hidden_size)?;
                    let conv2 = take_conv1d(t, &format!("{p}.conv2"), 3, hidden_size, hidden_size, 1)?;
                    posnet.push(WavPosNetLayer::ResBlock(WavPosNetResBlock {
                        norm1,
                        conv1,
                        norm2,
                        conv2,
                    }));
                }
                2 => {
                    let attn_norm = take_norm(t, &format!("{p}.attn_norm"), hidden_size)?;
                    let attn_q =
                        take_conv1d(t, &format!("{p}.attn_q"), 1, hidden_size, hidden_size, 0)?;
                    let attn_k =
                        take_conv1d(t, &format!("{p}.attn_k"), 1, hidden_size, hidden_size, 0)?;
                    let attn_v =
                        take_conv1d(t, &format!("{p}.attn_v"), 1, hidden_size, hidden_size, 0)?;
                    let attn_output = take_conv1d(
                        t,
                        &format!("{p}.attn_output"),
                        1,
                        hidden_size,
                        hidden_size,
                        0,
                    )?;
                    posnet.push(WavPosNetLayer::Attn(WavPosNetAttnBlock {
                        attn_norm,
                        attn_q,
                        attn_k,
                        attn_v,
                        attn_output,
                    }));
                }
                5 => {
                    let norm = take_norm(t, &format!("{p}.attn_norm"), hidden_size)?;
                    posnet.push(WavPosNetLayer::NormOnly(norm));
                }
                _ => {
                    return Err(invalid(format!("unsupported posnet layer index {i}")));
                }
            }
        }

        let token_embd_norm = take_norm(t, "token_embd_norm", hidden_size)?;

        let mut convnext = Vec::with_capacity(convnext_blocks);
        for i in 0..convnext_blocks {
            let p = format!("convnext.{i}");
            let dw_w_name = format!("{p}.dw.weight");
            let (dw_dims, dw_weight) = take_tensor(t, &dw_w_name)?;
            if dw_dims != [7, 1, hidden_size] || dw_weight.len() != 7 * hidden_size {
                return Err(invalid(format!(
                    "tensor '{dw_w_name}' shape mismatch: expected [7, 1, {hidden_size}], got dims={dw_dims:?}"
                )));
            }
            let dw_bias = take_1d_or_singleton(t, &format!("{p}.dw.bias"), hidden_size)?;
            let norm = take_norm(t, &format!("{p}.norm"), hidden_size)?;
            let pw1 = take_linear(t, &format!("{p}.pw1"), hidden_size, ffn_size)?;
            let pw2 = take_linear(t, &format!("{p}.pw2"), ffn_size, hidden_size)?;
            let gamma = take_1d_or_singleton(t, &format!("{p}.gamma.weight"), hidden_size)?;
            convnext.push(WavConvNeXtBlock {
                dw_weight,
                dw_bias,
                dw_kernel_size: 7,
                dw_padding: 3,
                norm,
                pw1,
                pw2,
                gamma,
            });
        }

        let output_norm = take_norm(t, "output_norm", hidden_size)?;
        let output = take_linear(t, "output", hidden_size, out_bins)?;

        let weights = Self {
            config,
            token_embd,
            conv1d,
            posnet,
            token_embd_norm,
            convnext,
            output_norm,
            output,
        };
        weights.validate()?;
        Ok(weights)
    }

    /// Validates all hyperparameter invariants and tensor shapes/finiteness.
    pub fn validate(&self) -> Result<()> {
        let c = &self.config;
        if c.vocab_size == 0
            || c.features_length == 0
            || c.hidden_size == 0
            || c.ffn_size == 0
            || c.posnet_blocks == 0
            || c.convnext_blocks == 0
            || c.group_norm_groups == 0
        {
            return Err(invalid("all WavTokenizerConfig dimensions must be > 0"));
        }
        if !c.hidden_size.is_multiple_of(c.group_norm_groups) {
            return Err(invalid(format!(
                "hidden_size ({}) must be divisible by group_norm_groups ({})",
                c.hidden_size, c.group_norm_groups
            )));
        }
        if !c.group_norm_eps.is_finite()
            || c.group_norm_eps <= 0.0
            || !c.layer_norm_eps.is_finite()
            || c.layer_norm_eps <= 0.0
        {
            return Err(invalid("normalization epsilons must be finite and > 0"));
        }
        if c.n_fft < 4
            || !c.n_fft.is_multiple_of(2)
            || c.hop_length == 0
            || c.hop_length > c.n_fft
            || !(c.n_fft - c.hop_length).is_multiple_of(2)
        {
            return Err(invalid(format!(
                "invalid iSTFT params: n_fft={}, hop_length={}",
                c.n_fft, c.hop_length
            )));
        }

        if self.token_embd.len() != c.vocab_size * c.features_length {
            return Err(invalid(format!(
                "token_embd length mismatch: got {}, expected {}",
                self.token_embd.len(),
                c.vocab_size * c.features_length
            )));
        }
        check_finite_slice(&self.token_embd, "token_embd")?;

        validate_conv1d(&self.conv1d, c.features_length, c.hidden_size, "conv1d")?;

        if self.posnet.len() != c.posnet_blocks {
            return Err(invalid(format!(
                "posnet layer count mismatch: got {}, expected {}",
                self.posnet.len(),
                c.posnet_blocks
            )));
        }
        for (i, layer) in self.posnet.iter().enumerate() {
            match layer {
                WavPosNetLayer::ResBlock(b) => {
                    validate_norm(&b.norm1, c.hidden_size, &format!("posnet.{i}.norm1"))?;
                    validate_conv1d(
                        &b.conv1,
                        c.hidden_size,
                        c.hidden_size,
                        &format!("posnet.{i}.conv1"),
                    )?;
                    validate_norm(&b.norm2, c.hidden_size, &format!("posnet.{i}.norm2"))?;
                    validate_conv1d(
                        &b.conv2,
                        c.hidden_size,
                        c.hidden_size,
                        &format!("posnet.{i}.conv2"),
                    )?;
                }
                WavPosNetLayer::Attn(a) => {
                    validate_norm(&a.attn_norm, c.hidden_size, &format!("posnet.{i}.attn_norm"))?;
                    validate_conv1d(
                        &a.attn_q,
                        c.hidden_size,
                        c.hidden_size,
                        &format!("posnet.{i}.attn_q"),
                    )?;
                    validate_conv1d(
                        &a.attn_k,
                        c.hidden_size,
                        c.hidden_size,
                        &format!("posnet.{i}.attn_k"),
                    )?;
                    validate_conv1d(
                        &a.attn_v,
                        c.hidden_size,
                        c.hidden_size,
                        &format!("posnet.{i}.attn_v"),
                    )?;
                    validate_conv1d(
                        &a.attn_output,
                        c.hidden_size,
                        c.hidden_size,
                        &format!("posnet.{i}.attn_output"),
                    )?;
                }
                WavPosNetLayer::NormOnly(n) => {
                    validate_norm(n, c.hidden_size, &format!("posnet.{i}.attn_norm"))?;
                }
            }
        }

        validate_norm(&self.token_embd_norm, c.hidden_size, "token_embd_norm")?;

        if self.convnext.len() != c.convnext_blocks {
            return Err(invalid(format!(
                "convnext layer count mismatch: got {}, expected {}",
                self.convnext.len(),
                c.convnext_blocks
            )));
        }
        for (i, b) in self.convnext.iter().enumerate() {
            if b.dw_kernel_size == 0
                || b.dw_weight.len() != c.hidden_size * b.dw_kernel_size
                || b.dw_bias.len() != c.hidden_size
                || b.gamma.len() != c.hidden_size
            {
                return Err(invalid(format!("convnext.{i} depthwise/gamma shape mismatch")));
            }
            check_finite_slice(&b.dw_weight, &format!("convnext.{i}.dw.weight"))?;
            check_finite_slice(&b.dw_bias, &format!("convnext.{i}.dw.bias"))?;
            check_finite_slice(&b.gamma, &format!("convnext.{i}.gamma.weight"))?;
            validate_norm(&b.norm, c.hidden_size, &format!("convnext.{i}.norm"))?;
            validate_linear(&b.pw1, c.hidden_size, c.ffn_size, &format!("convnext.{i}.pw1"))?;
            validate_linear(&b.pw2, c.ffn_size, c.hidden_size, &format!("convnext.{i}.pw2"))?;
        }

        validate_norm(&self.output_norm, c.hidden_size, "output_norm")?;
        validate_linear(&self.output, c.hidden_size, c.n_fft + 2, "output")?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fast Mixed-Radix iSTFT (O(N log N) for n_fft = 1280 = 5 * 256 and powers of 2)
// ---------------------------------------------------------------------------

/// Unnormalized in-place radix-2 inverse FFT (`exp(+2*pi*i*k*m/n)`).
fn ifft_radix2_unnorm(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = 2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                let next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Real output of inverse FFT of a Hermitian-symmetric complex spectrum `spec_re, spec_im` of length `n`.
fn ifft_real_into(spec_re: &[f64], spec_im: &[f64], out: &mut [f64]) {
    let n = spec_re.len();
    let inv_n = 1.0 / (n as f64);

    if n.is_power_of_two() {
        let mut re = spec_re.to_vec();
        let mut im = spec_im.to_vec();
        ifft_radix2_unnorm(&mut re, &mut im);
        for (dst, &v) in out.iter_mut().zip(re.iter()) {
            *dst = v * inv_n;
        }
    } else if n.is_multiple_of(5) && (n / 5).is_power_of_two() {
        // Cooley-Tukey mixed-radix 5 * M (M = 2^k, e.g. 1280 = 5 * 256).
        let m = n / 5;
        let mut sub_re = vec![vec![0.0f64; m]; 5];
        let mut sub_im = vec![vec![0.0f64; m]; 5];
        for r in 0..5 {
            for q in 0..m {
                sub_re[r][q] = spec_re[5 * q + r];
                sub_im[r][q] = spec_im[5 * q + r];
            }
            ifft_radix2_unnorm(&mut sub_re[r], &mut sub_im[r]);
        }

        // Precompute 5-point inverse DFT twiddles exp(+2*pi*i*r*s/5).
        let mut w5_re = [[0.0f64; 5]; 5];
        let mut w5_im = [[0.0f64; 5]; 5];
        for s in 0..5 {
            for r in 0..5 {
                let ang = 2.0 * PI * ((r * s) as f64) / 5.0;
                w5_re[s][r] = ang.cos();
                w5_im[s][r] = ang.sin();
            }
        }

        let tw_step = 2.0 * PI / (n as f64);
        let mut z_re = [0.0f64; 5];
        let mut z_im = [0.0f64; 5];
        for j in 0..m {
            z_re[0] = sub_re[0][j];
            z_im[0] = sub_im[0][j];
            for r in 1..5 {
                let ang = tw_step * ((r * j) as f64);
                let tr = ang.cos();
                let ti = ang.sin();
                let yr = sub_re[r][j];
                let yi = sub_im[r][j];
                z_re[r] = yr * tr - yi * ti;
                z_im[r] = yr * ti + yi * tr;
            }
            for s in 0..5 {
                let mut acc = 0.0f64;
                for r in 0..5 {
                    acc += z_re[r] * w5_re[s][r] - z_im[r] * w5_im[s][r];
                }
                out[s * m + j] = acc * inv_n;
            }
        }
    } else {
        // Exact general inverse DFT fallback for arbitrary even n_fft.
        let step = 2.0 * PI / (n as f64);
        for (k, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for m in 0..n {
                let ang = step * ((k * m) as f64);
                acc += spec_re[m] * ang.cos() - spec_im[m] * ang.sin();
            }
            *dst = acc * inv_n;
        }
    }
}

/// Converts `[n_codes, n_fft + 2]` log-magnitude + phase frames into mono `f32` PCM in `[-1.0, 1.0]`.
pub fn embd_to_audio_istft(
    embd: &[f32],
    n_codes: usize,
    n_fft: usize,
    hop_length: usize,
) -> Result<Vec<f32>> {
    if n_codes == 0 {
        return Err(invalid("n_codes must be > 0 for iSTFT"));
    }
    if n_fft < 4
        || !n_fft.is_multiple_of(2)
        || hop_length == 0
        || hop_length > n_fft
        || !(n_fft - hop_length).is_multiple_of(2)
    {
        return Err(invalid(format!(
            "invalid iSTFT parameters: n_fft={n_fft}, hop_length={hop_length}"
        )));
    }
    let n_embd = n_fft + 2;
    if embd.len() != n_codes * n_embd {
        return Err(invalid(format!(
            "iSTFT input length mismatch: got {}, expected {}",
            embd.len(),
            n_codes * n_embd
        )));
    }

    let half = n_embd / 2; // n_fft / 2 + 1
    let pad = (n_fft - hop_length) / 2;
    let n_out = (n_codes - 1) * hop_length + n_fft;

    let hann: Vec<f64> = (0..n_fft)
        .map(|j| 0.5 * (1.0 - (2.0 * PI * (j as f64) / (n_fft as f64)).cos()))
        .collect();
    let hann2: Vec<f64> = hann.iter().map(|&h| h * h).collect();

    let mut full_audio = vec![0.0f64; n_out];
    let mut full_env = vec![0.0f64; n_out];
    let mut spec_re = vec![0.0f64; n_fft];
    let mut spec_im = vec![0.0f64; n_fft];
    let mut frame_real = vec![0.0f64; n_fft];

    for l in 0..n_codes {
        let row = &embd[l * n_embd..(l + 1) * n_embd];
        for k in 0..half {
            let log_mag = row[k];
            let phi = row[half + k];
            let mag = if log_mag.is_nan() {
                0.0f64
            } else if log_mag >= 4.605_170_2 {
                100.0f64
            } else {
                f64::from(log_mag).exp().min(100.0)
            };
            let phi64 = if phi.is_finite() { f64::from(phi) } else { 0.0 };
            spec_re[k] = mag * phi64.cos();
            spec_im[k] = mag * phi64.sin();
        }
        // Hermitian conjugate symmetry for real-valued time-domain signal.
        for k in 1..(n_fft / 2) {
            spec_re[n_fft - k] = spec_re[k];
            spec_im[n_fft - k] = -spec_im[k];
        }

        ifft_real_into(&spec_re, &spec_im, &mut frame_real);

        let base = l * hop_length;
        for j in 0..n_fft {
            full_audio[base + j] += frame_real[j] * hann[j];
            full_env[base + j] += hann2[j];
        }
    }

    let (start, end) = if n_out > 2 * pad {
        (pad, n_out - pad)
    } else {
        (0, n_out)
    };

    let mut audio = Vec::with_capacity(end - start);
    for i in start..end {
        let env = full_env[i];
        let s = if env > 1e-8 {
            (full_audio[i] / env) as f32
        } else {
            0.0f32
        };
        audio.push(if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        });
    }
    Ok(audio)
}

// ---------------------------------------------------------------------------
// CPU Reference & Fallback Engine
// ---------------------------------------------------------------------------

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn conv1d_cpu(x: &[f32], t_len: usize, conv: &WavConv1dWeights) -> Vec<f32> {
    let in_c = conv.in_channels;
    let out_c = conv.out_channels;
    let k_size = conv.kernel_size;
    let pad = conv.padding as isize;
    let mut out = vec![0.0f32; out_c * t_len];

    out.par_chunks_mut(t_len).enumerate().for_each(|(oc, out_row)| {
        let bias = conv.bias[oc];
        for (t, dst) in out_row.iter_mut().enumerate() {
            let mut acc = bias;
            let in_start = t as isize - pad;
            for ic in 0..in_c {
                let w_base = (oc * in_c + ic) * k_size;
                let x_base = ic * t_len;
                for k in 0..k_size {
                    let ti = in_start + k as isize;
                    if ti >= 0 && (ti as usize) < t_len {
                        acc += x[x_base + ti as usize] * conv.weight[w_base + k];
                    }
                }
            }
            *dst = acc;
        }
    });
    out
}

fn depthwise_conv1d_cpu(x: &[f32], t_len: usize, block: &WavConvNeXtBlock) -> Vec<f32> {
    let c_len = block.dw_bias.len();
    let k_size = block.dw_kernel_size;
    let pad = block.dw_padding as isize;
    let mut out = vec![0.0f32; c_len * t_len];

    out.par_chunks_mut(t_len).enumerate().for_each(|(c, out_row)| {
        let bias = block.dw_bias[c];
        let w_base = c * k_size;
        let x_base = c * t_len;
        for (t, dst) in out_row.iter_mut().enumerate() {
            let mut acc = bias;
            let in_start = t as isize - pad;
            for k in 0..k_size {
                let ti = in_start + k as isize;
                if ti >= 0 && (ti as usize) < t_len {
                    acc += x[x_base + ti as usize] * block.dw_weight[w_base + k];
                }
            }
            *dst = acc;
        }
    });
    out
}

/// GroupNorm matching `ggml_group_norm`: normalizes over `(C / n_groups) * T` elements per group.
fn group_norm_cpu(
    x: &[f32],
    channels: usize,
    t_len: usize,
    n_groups: usize,
    eps: f32,
    norm: &WavNormWeights,
) -> Vec<f32> {
    let c_per_g = channels / n_groups;
    let group_elems = (c_per_g * t_len) as f32;
    let mut out = vec![0.0f32; channels * t_len];

    for g in 0..n_groups {
        let c_start = g * c_per_g;
        let c_end = c_start + c_per_g;
        let slice = &x[c_start * t_len..c_end * t_len];
        let sum: f32 = slice.iter().copied().sum();
        let mean = sum / group_elems;
        let var: f32 = slice.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / group_elems;
        let inv_std = 1.0 / (var + eps).sqrt();

        for c in c_start..c_end {
            let w = norm.weight[c];
            let b = norm.bias[c];
            let in_row = &x[c * t_len..(c + 1) * t_len];
            let out_row = &mut out[c * t_len..(c + 1) * t_len];
            for (dst, &src) in out_row.iter_mut().zip(in_row.iter()) {
                *dst = ((src - mean) * inv_std) * w + b;
            }
        }
    }
    out
}

fn transpose_ct_to_tc(x: &[f32], channels: usize, t_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * channels];
    for c in 0..channels {
        let row = &x[c * t_len..(c + 1) * t_len];
        for t in 0..t_len {
            out[t * channels + c] = row[t];
        }
    }
    out
}

fn transpose_tc_to_ct(x: &[f32], t_len: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * t_len];
    for t in 0..t_len {
        let row = &x[t * channels..(t + 1) * channels];
        for c in 0..channels {
            out[c * t_len + t] = row[c];
        }
    }
    out
}

/// Per-frame LayerNorm across `channels` on `[T, C]` layout.
fn layer_norm_rows_inplace_cpu(x: &mut [f32], channels: usize, eps: f32, norm: &WavNormWeights) {
    let c_f = channels as f32;
    for row in x.chunks_exact_mut(channels) {
        let mean = row.iter().copied().sum::<f32>() / c_f;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / c_f;
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..channels {
            row[c] = ((row[c] - mean) * inv_std) * norm.weight[c] + norm.bias[c];
        }
    }
}

/// Linear projection `[T, in_dim]` -> `[T, out_dim]` using GGUF `[in_dim, out_dim]` weight layout.
fn linear_cpu(x: &[f32], t_len: usize, lin: &WavLinearWeights) -> Vec<f32> {
    let in_d = lin.in_dim;
    let out_d = lin.out_dim;
    let mut out = vec![0.0f32; t_len * out_d];

    out.par_chunks_mut(out_d).enumerate().for_each(|(t, out_row)| {
        let x_row = &x[t * in_d..(t + 1) * in_d];
        for o in 0..out_d {
            let w_row = &lin.weight[o * in_d..(o + 1) * in_d];
            let mut acc = lin.bias[o];
            for i in 0..in_d {
                acc += x_row[i] * w_row[i];
            }
            out_row[o] = acc;
        }
    });
    out
}

fn posnet_attn_cpu(
    x: &[f32],
    channels: usize,
    t_len: usize,
    n_groups: usize,
    eps: f32,
    attn: &WavPosNetAttnBlock,
) -> Vec<f32> {
    let normed = group_norm_cpu(x, channels, t_len, n_groups, eps, &attn.attn_norm);
    let q = conv1d_cpu(&normed, t_len, &attn.attn_q);
    let k = conv1d_cpu(&normed, t_len, &attn.attn_k);
    let v = conv1d_cpu(&normed, t_len, &attn.attn_v);

    let scale = 1.0 / (channels as f32).sqrt();
    let mut probs = vec![0.0f32; t_len * t_len];
    for tq in 0..t_len {
        let row = &mut probs[tq * t_len..(tq + 1) * t_len];
        let mut max_s = f32::NEG_INFINITY;
        for (tk, dst) in row.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            for c in 0..channels {
                dot += q[c * t_len + tq] * k[c * t_len + tk];
            }
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            *dst = s;
        }
        let mut sum_e = 0.0f32;
        for s in row.iter_mut() {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let inv = 1.0 / sum_e;
        for s in row.iter_mut() {
            *s *= inv;
        }
    }

    let mut weighted = vec![0.0f32; channels * t_len];
    for c in 0..channels {
        let v_row = &v[c * t_len..(c + 1) * t_len];
        let out_row = &mut weighted[c * t_len..(c + 1) * t_len];
        for tq in 0..t_len {
            let p_row = &probs[tq * t_len..(tq + 1) * t_len];
            let mut acc = 0.0f32;
            for tk in 0..t_len {
                acc += p_row[tk] * v_row[tk];
            }
            out_row[tq] = acc;
        }
    }

    let mut out = conv1d_cpu(&weighted, t_len, &attn.attn_output);
    for (o, &skip) in out.iter_mut().zip(x.iter()) {
        *o += skip;
    }
    out
}

/// FP32 CPU `WavTokenizer` vocoder (reference implementation and 8 GB GPU fallback).
#[derive(Clone)]
pub struct CpuWavTokenizer {
    weights: Arc<WavTokenizerWeights>,
}

impl CpuWavTokenizer {
    pub fn new(weights: WavTokenizerWeights) -> Result<Self> {
        weights.validate()?;
        Ok(Self {
            weights: Arc::new(weights),
        })
    }

    pub fn config(&self) -> &WavTokenizerConfig {
        &self.weights.config
    }

    /// Decodes `WavTokenizer` codebook indices (`0..vocab_size`) into 24 kHz mono `f32` PCM in `[-1.0, 1.0]`.
    pub fn decode_codes(&self, codes: &[u32], cancel: &CancelFlag) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if codes.is_empty() {
            return Err(invalid("codes must not be empty"));
        }
        let c = &self.weights.config;
        for &code in codes {
            if (code as usize) >= c.vocab_size {
                return Err(invalid(format!(
                    "code {code} out of range for vocab_size {}",
                    c.vocab_size
                )));
            }
        }

        let t_len = codes.len();
        let feat = c.features_length;
        let hidden = c.hidden_size;

        // 1. Embedding lookup -> [features_length, T].
        let mut h = vec![0.0f32; feat * t_len];
        for (t, &code) in codes.iter().enumerate() {
            let emb = &self.weights.token_embd[(code as usize) * feat..((code as usize) + 1) * feat];
            for ch in 0..feat {
                h[ch * t_len + t] = emb[ch];
            }
        }

        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }

        // 2. Input Conv1d(k=7, pad=3) -> [hidden_size, T].
        let mut cur = conv1d_cpu(&h, t_len, &self.weights.conv1d);

        // 3. PosNet 0..posnet_blocks.
        for layer in &self.weights.posnet {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            match layer {
                WavPosNetLayer::ResBlock(b) => {
                    let mut y = group_norm_cpu(
                        &cur,
                        hidden,
                        t_len,
                        c.group_norm_groups,
                        c.group_norm_eps,
                        &b.norm1,
                    );
                    for v in &mut y {
                        *v = silu_scalar(*v);
                    }
                    y = conv1d_cpu(&y, t_len, &b.conv1);
                    y = group_norm_cpu(
                        &y,
                        hidden,
                        t_len,
                        c.group_norm_groups,
                        c.group_norm_eps,
                        &b.norm2,
                    );
                    for v in &mut y {
                        *v = silu_scalar(*v);
                    }
                    y = conv1d_cpu(&y, t_len, &b.conv2);
                    for (dst, &src) in cur.iter_mut().zip(y.iter()) {
                        *dst += src;
                    }
                }
                WavPosNetLayer::Attn(a) => {
                    cur = posnet_attn_cpu(
                        &cur,
                        hidden,
                        t_len,
                        c.group_norm_groups,
                        c.group_norm_eps,
                        a,
                    );
                }
                WavPosNetLayer::NormOnly(norm) => {
                    cur = group_norm_cpu(
                        &cur,
                        hidden,
                        t_len,
                        c.group_norm_groups,
                        c.group_norm_eps,
                        norm,
                    );
                }
            }
        }

        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }

        // 4. token_embd_norm (per-frame LayerNorm).
        let mut tc = transpose_ct_to_tc(&cur, hidden, t_len);
        layer_norm_rows_inplace_cpu(&mut tc, hidden, c.layer_norm_eps, &self.weights.token_embd_norm);
        cur = transpose_tc_to_ct(&tc, t_len, hidden);

        // 5. ConvNeXt 0..convnext_blocks.
        for block in &self.weights.convnext {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            let dw = depthwise_conv1d_cpu(&cur, t_len, block);
            let mut dw_tc = transpose_ct_to_tc(&dw, hidden, t_len);
            layer_norm_rows_inplace_cpu(&mut dw_tc, hidden, c.layer_norm_eps, &block.norm);
            let mut pw1 = linear_cpu(&dw_tc, t_len, &block.pw1);
            for v in &mut pw1 {
                *v = gelu_erf(*v);
            }
            let pw2 = linear_cpu(&pw1, t_len, &block.pw2);
            for ch in 0..hidden {
                let g = block.gamma[ch];
                let dst_row = &mut cur[ch * t_len..(ch + 1) * t_len];
                for t in 0..t_len {
                    dst_row[t] += pw2[t * hidden + ch] * g;
                }
            }
        }

        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }

        // 6. output_norm -> output linear -> [T, n_fft + 2].
        let mut out_tc = transpose_ct_to_tc(&cur, hidden, t_len);
        layer_norm_rows_inplace_cpu(&mut out_tc, hidden, c.layer_norm_eps, &self.weights.output_norm);
        let embd = linear_cpu(&out_tc, t_len, &self.weights.output);

        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }

        // 7. 24 kHz Hann-windowed iSTFT.
        embd_to_audio_istft(&embd, t_len, c.n_fft, c.hop_length)
    }
}

// ---------------------------------------------------------------------------
// Native CUDA WavTokenizer Engine (NVRTC Kernels on GpuRuntime)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
const WAVTOKENIZER_CUDA_SOURCE: &str = r#"
extern "C" {

// Token embedding lookup: codes [T], token_embd [vocab, feat] -> out [feat, T]
__global__ void wt_embed(
    const int* __restrict__ codes,
    const float* __restrict__ token_embd,
    float* __restrict__ out,
    int feat,
    int t_len
) {
    int t  = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || ch >= feat) return;
    int code = codes[t];
    out[ch * t_len + t] = token_embd[code * feat + ch];
}

// Conv1d (stride=1) + bias: x [in_c, T], w [out_c, in_c, k], b [out_c] -> y [out_c, T]
__global__ void wt_conv1d(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int in_c,
    int out_c,
    int t_len,
    int k_size,
    int pad
) {
    int t  = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || oc >= out_c) return;

    float acc = b[oc];
    int in_start = t - pad;
    for (int ic = 0; ic < in_c; ++ic) {
        int w_base = (oc * in_c + ic) * k_size;
        int x_base = ic * t_len;
        for (int k = 0; k < k_size; ++k) {
            int ti = in_start + k;
            if (ti >= 0 && ti < t_len) {
                acc += x[x_base + ti] * w[w_base + k];
            }
        }
    }
    y[oc * t_len + t] = acc;
}

// Depthwise Conv1d (stride=1) + bias: x [C, T], w [C, k], b [C] -> y [C, T]
__global__ void wt_dw_conv1d(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int channels,
    int t_len,
    int k_size,
    int pad
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || c >= channels) return;

    float acc = b[c];
    int in_start = t - pad;
    int w_base = c * k_size;
    int x_base = c * t_len;
    for (int k = 0; k < k_size; ++k) {
        int ti = in_start + k;
        if (ti >= 0 && ti < t_len) {
            acc += x[x_base + ti] * w[w_base + k];
        }
    }
    y[c * t_len + t] = acc;
}

// GroupNorm: 1 block per group g in 0..n_groups, 256 threads per block.
__global__ void wt_group_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int c_per_g,
    int t_len,
    float eps
) {
    __shared__ float sdata[256];
    int g = blockIdx.x;
    int tid = threadIdx.x;
    int group_elems = c_per_g * t_len;
    int base = g * group_elems;

    float local_sum = 0.0f;
    for (int i = tid; i < group_elems; i += blockDim.x) {
        local_sum += x[base + i];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / (float)group_elems;
    __syncthreads();

    float local_var = 0.0f;
    for (int i = tid; i < group_elems; i += blockDim.x) {
        float d = x[base + i] - mean;
        local_var += d * d;
    }
    sdata[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sdata[0] / (float)group_elems + eps);
    __syncthreads();

    int c_start = g * c_per_g;
    for (int i = tid; i < group_elems; i += blockDim.x) {
        int c = c_start + (i / t_len);
        y[base + i] = ((x[base + i] - mean) * inv_std) * w[c] + b[c];
    }
}

// In-place SiLU: x[i] = v / (1 + exp(-v))
__global__ void wt_silu_inplace(float* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    x[idx] = v / (1.0f + expf(-v));
}

// Attention scores: Q [C, T], K [C, T] -> scores [T, T] where scores[tq * T + tk] = dot(Q[:,tq], K[:,tk]) * scale
__global__ void wt_attn_scores(
    const float* __restrict__ q,
    const float* __restrict__ k,
    float* __restrict__ scores,
    int channels,
    int t_len,
    float scale
) {
    int tk = blockIdx.x * blockDim.x + threadIdx.x;
    int tq = blockIdx.y * blockDim.y + threadIdx.y;
    if (tk >= t_len || tq >= t_len) return;
    float dot = 0.0f;
    for (int c = 0; c < channels; ++c) {
        dot += q[c * t_len + tq] * k[c * t_len + tk];
    }
    scores[tq * t_len + tk] = dot * scale;
}

// Row-wise softmax in-place on [T, T]: 1 block per row, 256 threads.
__global__ void wt_softmax_rows(float* __restrict__ scores, int t_len) {
    __shared__ float sdata[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int base = row * t_len;

    float local_max = -3.402823466e+38f;
    for (int i = tid; i < t_len; i += blockDim.x) {
        float v = scores[base + i];
        if (v > local_max) local_max = v;
    }
    sdata[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && sdata[tid + s] > sdata[tid]) sdata[tid] = sdata[tid + s];
        __syncthreads();
    }
    float row_max = sdata[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < t_len; i += blockDim.x) {
        float e = expf(scores[base + i] - row_max);
        scores[base + i] = e;
        local_sum += e;
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / sdata[0];
    __syncthreads();

    for (int i = tid; i < t_len; i += blockDim.x) {
        scores[base + i] *= inv_sum;
    }
}

// Attention weighted sum: probs [T, T], V [C, T] -> out [C, T]
__global__ void wt_attn_weighted_v(
    const float* __restrict__ probs,
    const float* __restrict__ v,
    float* __restrict__ out,
    int channels,
    int t_len
) {
    int tq = blockIdx.x * blockDim.x + threadIdx.x;
    int c  = blockIdx.y * blockDim.y + threadIdx.y;
    if (tq >= t_len || c >= channels) return;
    float acc = 0.0f;
    int p_base = tq * t_len;
    int v_base = c * t_len;
    for (int tk = 0; tk < t_len; ++tk) {
        acc += probs[p_base + tk] * v[v_base + tk];
    }
    out[c * t_len + tq] = acc;
}

// Transpose [C, T] -> [T, C]
__global__ void wt_transpose_ct_to_tc(
    const float* __restrict__ x,
    float* __restrict__ y,
    int channels,
    int t_len
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || c >= channels) return;
    y[t * channels + c] = x[c * t_len + t];
}

// Transpose [T, C] -> [C, T]
__global__ void wt_transpose_tc_to_ct(
    const float* __restrict__ x,
    float* __restrict__ y,
    int channels,
    int t_len
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || c >= channels) return;
    y[c * t_len + t] = x[t * channels + c];
}

// Per-frame LayerNorm on [T, C]: 1 block per frame t, 256 threads.
__global__ void wt_layer_norm_rows(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    int channels,
    float eps
) {
    __shared__ float sdata[256];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int base = t * channels;

    float local_sum = 0.0f;
    for (int c = tid; c < channels; c += blockDim.x) {
        local_sum += x[base + c];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / (float)channels;
    __syncthreads();

    float local_var = 0.0f;
    for (int c = tid; c < channels; c += blockDim.x) {
        float d = x[base + c] - mean;
        local_var += d * d;
    }
    sdata[tid] = local_var;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sdata[0] / (float)channels + eps);
    __syncthreads();

    for (int c = tid; c < channels; c += blockDim.x) {
        x[base + c] = ((x[base + c] - mean) * inv_std) * w[c] + b[c];
    }
}

// Linear projection: x [T, in_d], w [out_d, in_d], b [out_d] -> y [T, out_d]
__global__ void wt_linear(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int t_len,
    int in_d,
    int out_d
) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (o >= out_d || t >= t_len) return;
    float acc = b[o];
    int x_base = t * in_d;
    int w_base = o * in_d;
    for (int i = 0; i < in_d; ++i) {
        acc += x[x_base + i] * w[w_base + i];
    }
    y[t * out_d + o] = acc;
}

// Exact GELU in-place: 0.5 * x * (1 + erf(x / sqrt(2)))
__global__ void wt_gelu_inplace(float* __restrict__ x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

// Fused gamma scale + transpose + residual add: dst[c, t] += pw2[t, c] * gamma[c]
__global__ void wt_gamma_add_transpose(
    const float* __restrict__ pw2,
    const float* __restrict__ gamma,
    float* __restrict__ dst,
    int channels,
    int t_len
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= t_len || c >= channels) return;
    dst[c * t_len + t] += pw2[t * channels + c] * gamma[c];
}

// Elementwise residual add: dst[i] += src[i]
__global__ void wt_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

} // extern "C"
"#;

#[cfg(feature = "cuda")]
fn cuda_err(err: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA WavTokenizer: {err}"))
}

#[cfg(feature = "cuda")]
fn to_i32(v: usize, label: &str) -> Result<i32> {
    i32::try_from(v)
        .map_err(|_| Error::Invalid(format!("CUDA WavTokenizer {label} ({v}) exceeds i32::MAX")))
}

#[cfg(feature = "cuda")]
fn to_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v)
        .map_err(|_| Error::Invalid(format!("CUDA WavTokenizer {label} ({v}) exceeds u32::MAX")))
}

#[cfg(feature = "cuda")]
struct WavTokenizerKernels {
    embed: CudaFunction,
    conv1d: CudaFunction,
    dw_conv1d: CudaFunction,
    group_norm: CudaFunction,
    silu_inplace: CudaFunction,
    attn_scores: CudaFunction,
    softmax_rows: CudaFunction,
    attn_weighted_v: CudaFunction,
    transpose_ct_to_tc: CudaFunction,
    transpose_tc_to_ct: CudaFunction,
    layer_norm_rows: CudaFunction,
    linear: CudaFunction,
    gelu_inplace: CudaFunction,
    gamma_add_transpose: CudaFunction,
    add_inplace: CudaFunction,
}

#[cfg(feature = "cuda")]
impl WavTokenizerKernels {
    fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(cuda_err)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(cuda_err)?;
        let ptx = compile_ptx_with_opts(
            WAVTOKENIZER_CUDA_SOURCE,
            CompileOptions {
                fmad: Some(true),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(cuda_err)?;
        let module = ctx.load_module(ptx).map_err(cuda_err)?;
        let load = |name: &str| module.load_function(name).map_err(cuda_err);
        Ok(Self {
            embed: load("wt_embed")?,
            conv1d: load("wt_conv1d")?,
            dw_conv1d: load("wt_dw_conv1d")?,
            group_norm: load("wt_group_norm")?,
            silu_inplace: load("wt_silu_inplace")?,
            attn_scores: load("wt_attn_scores")?,
            softmax_rows: load("wt_softmax_rows")?,
            attn_weighted_v: load("wt_attn_weighted_v")?,
            transpose_ct_to_tc: load("wt_transpose_ct_to_tc")?,
            transpose_tc_to_ct: load("wt_transpose_tc_to_ct")?,
            layer_norm_rows: load("wt_layer_norm_rows")?,
            linear: load("wt_linear")?,
            gelu_inplace: load("wt_gelu_inplace")?,
            gamma_add_transpose: load("wt_gamma_add_transpose")?,
            add_inplace: load("wt_add_inplace")?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevNorm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevNorm {
    fn upload(stream: &Arc<CudaStream>, n: &WavNormWeights) -> Result<Self> {
        Ok(Self {
            weight: stream.clone_htod(&n.weight).map_err(cuda_err)?,
            bias: stream.clone_htod(&n.bias).map_err(cuda_err)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevConv1d {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    padding: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevConv1d {
    fn upload(stream: &Arc<CudaStream>, c: &WavConv1dWeights) -> Result<Self> {
        Ok(Self {
            in_channels: c.in_channels,
            out_channels: c.out_channels,
            kernel_size: c.kernel_size,
            padding: c.padding,
            weight: stream.clone_htod(&c.weight).map_err(cuda_err)?,
            bias: stream.clone_htod(&c.bias).map_err(cuda_err)?,
        })
    }
}

#[cfg(feature = "cuda")]
struct DevLinear {
    in_dim: usize,
    out_dim: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
impl DevLinear {
    fn upload(stream: &Arc<CudaStream>, l: &WavLinearWeights) -> Result<Self> {
        Ok(Self {
            in_dim: l.in_dim,
            out_dim: l.out_dim,
            weight: stream.clone_htod(&l.weight).map_err(cuda_err)?,
            bias: stream.clone_htod(&l.bias).map_err(cuda_err)?,
        })
    }
}

#[cfg(feature = "cuda")]
enum DevPosNetLayer {
    ResBlock {
        norm1: DevNorm,
        conv1: DevConv1d,
        norm2: DevNorm,
        conv2: DevConv1d,
    },
    Attn {
        attn_norm: DevNorm,
        attn_q: DevConv1d,
        attn_k: DevConv1d,
        attn_v: DevConv1d,
        attn_output: DevConv1d,
    },
    NormOnly(DevNorm),
}

#[cfg(feature = "cuda")]
struct DevConvNeXtBlock {
    dw_weight: CudaSlice<f32>,
    dw_bias: CudaSlice<f32>,
    dw_kernel_size: usize,
    dw_padding: usize,
    norm: DevNorm,
    pw1: DevLinear,
    pw2: DevLinear,
    gamma: CudaSlice<f32>,
}

#[cfg(feature = "cuda")]
struct CudaWavTokenizerInner {
    runtime: Arc<GpuRuntime>,
    stream: Arc<CudaStream>,
    stream_lock: Mutex<()>,
    kernels: WavTokenizerKernels,
    config: WavTokenizerConfig,
    token_embd: CudaSlice<f32>,
    conv1d: DevConv1d,
    posnet: Vec<DevPosNetLayer>,
    token_embd_norm: DevNorm,
    convnext: Vec<DevConvNeXtBlock>,
    output_norm: DevNorm,
    output: DevLinear,
}

#[cfg(feature = "cuda")]
impl CudaWavTokenizerInner {
    fn alloc_f32(&self, len: usize) -> Result<CudaSlice<f32>> {
        // SAFETY: Every allocated buffer is fully written by a kernel before being read.
        unsafe { self.stream.alloc::<f32>(len) }.map_err(cuda_err)
    }

    fn launch_embed(
        &self,
        d_codes: &CudaSlice<i32>,
        feat: usize,
        t_len: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let feat_i = to_i32(feat, "embed.feat")?;
        let t_i = to_i32(t_len, "embed.t_len")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "embed.gx")?,
                to_u32(feat.div_ceil(16), "embed.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.embed);
        launch
            .arg(d_codes)
            .arg(&self.token_embd)
            .arg(out)
            .arg(&feat_i)
            .arg(&t_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_conv1d(
        &self,
        x: &CudaSlice<f32>,
        conv: &DevConv1d,
        t_len: usize,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let in_c = to_i32(conv.in_channels, "conv.in_c")?;
        let out_c = to_i32(conv.out_channels, "conv.out_c")?;
        let t_i = to_i32(t_len, "conv.t")?;
        let k = to_i32(conv.kernel_size, "conv.k")?;
        let pad = to_i32(conv.padding, "conv.pad")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "conv.gx")?,
                to_u32(conv.out_channels.div_ceil(16), "conv.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.conv1d);
        launch
            .arg(x)
            .arg(&conv.weight)
            .arg(&conv.bias)
            .arg(y)
            .arg(&in_c)
            .arg(&out_c)
            .arg(&t_i)
            .arg(&k)
            .arg(&pad);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_dw_conv1d(
        &self,
        x: &CudaSlice<f32>,
        block: &DevConvNeXtBlock,
        channels: usize,
        t_len: usize,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let c_i = to_i32(channels, "dw.c")?;
        let t_i = to_i32(t_len, "dw.t")?;
        let k = to_i32(block.dw_kernel_size, "dw.k")?;
        let pad = to_i32(block.dw_padding, "dw.pad")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "dw.gx")?,
                to_u32(channels.div_ceil(16), "dw.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.dw_conv1d);
        launch
            .arg(x)
            .arg(&block.dw_weight)
            .arg(&block.dw_bias)
            .arg(y)
            .arg(&c_i)
            .arg(&t_i)
            .arg(&k)
            .arg(&pad);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_group_norm(
        &self,
        x: &CudaSlice<f32>,
        norm: &DevNorm,
        y: &mut CudaSlice<f32>,
        t_len: usize,
    ) -> Result<()> {
        let n_groups = self.config.group_norm_groups;
        let c_per_g = to_i32(self.config.hidden_size / n_groups, "gn.c_per_g")?;
        let t_i = to_i32(t_len, "gn.t")?;
        let eps = self.config.group_norm_eps;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n_groups, "gn.gx")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.group_norm);
        launch
            .arg(x)
            .arg(&norm.weight)
            .arg(&norm.bias)
            .arg(y)
            .arg(&c_per_g)
            .arg(&t_i)
            .arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_silu_inplace(&self, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let n_i = to_i32(n, "silu.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "silu.gx")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.silu_inplace);
        launch.arg(x).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_gelu_inplace(&self, x: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let n_i = to_i32(n, "gelu.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "gelu.gx")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.gelu_inplace);
        launch.arg(x).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_add_inplace(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let n_i = to_i32(n, "add.n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "add.gx")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.add_inplace);
        launch.arg(dst).arg(src).arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_transpose_ct_to_tc(
        &self,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        channels: usize,
        t_len: usize,
    ) -> Result<()> {
        let c_i = to_i32(channels, "tr.c")?;
        let t_i = to_i32(t_len, "tr.t")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "tr.gx")?,
                to_u32(channels.div_ceil(16), "tr.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.transpose_ct_to_tc);
        launch.arg(x).arg(y).arg(&c_i).arg(&t_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_transpose_tc_to_ct(
        &self,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        channels: usize,
        t_len: usize,
    ) -> Result<()> {
        let c_i = to_i32(channels, "tr2.c")?;
        let t_i = to_i32(t_len, "tr2.t")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "tr2.gx")?,
                to_u32(channels.div_ceil(16), "tr2.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.transpose_tc_to_ct);
        launch.arg(x).arg(y).arg(&c_i).arg(&t_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_layer_norm_rows(
        &self,
        x: &mut CudaSlice<f32>,
        norm: &DevNorm,
        channels: usize,
        t_len: usize,
    ) -> Result<()> {
        let c_i = to_i32(channels, "ln.c")?;
        let eps = self.config.layer_norm_eps;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(t_len, "ln.gx")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.layer_norm_rows);
        launch
            .arg(x)
            .arg(&norm.weight)
            .arg(&norm.bias)
            .arg(&c_i)
            .arg(&eps);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_linear(
        &self,
        x: &CudaSlice<f32>,
        lin: &DevLinear,
        t_len: usize,
        y: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let t_i = to_i32(t_len, "lin.t")?;
        let in_d = to_i32(lin.in_dim, "lin.in_d")?;
        let out_d = to_i32(lin.out_dim, "lin.out_d")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(lin.out_dim.div_ceil(16), "lin.gx")?,
                to_u32(t_len.div_ceil(16), "lin.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.linear);
        launch
            .arg(x)
            .arg(&lin.weight)
            .arg(&lin.bias)
            .arg(y)
            .arg(&t_i)
            .arg(&in_d)
            .arg(&out_d);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_gamma_add_transpose(
        &self,
        pw2: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        dst: &mut CudaSlice<f32>,
        channels: usize,
        t_len: usize,
    ) -> Result<()> {
        let c_i = to_i32(channels, "gat.c")?;
        let t_i = to_i32(t_len, "gat.t")?;
        let cfg = LaunchConfig {
            grid_dim: (
                to_u32(t_len.div_ceil(16), "gat.gx")?,
                to_u32(channels.div_ceil(16), "gat.gy")?,
                1,
            ),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.gamma_add_transpose);
        launch.arg(pw2).arg(gamma).arg(dst).arg(&c_i).arg(&t_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn decode_codes(&self, codes: &[u32], cancel: &CancelFlag) -> Result<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if codes.is_empty() {
            return Err(invalid("codes must not be empty"));
        }
        let c = &self.config;
        let mut host_codes = Vec::with_capacity(codes.len());
        for &code in codes {
            if (code as usize) >= c.vocab_size {
                return Err(invalid(format!(
                    "code {code} out of range for vocab_size {}",
                    c.vocab_size
                )));
            }
            host_codes.push(code as i32);
        }

        let _guard = self
            .stream_lock
            .lock()
            .map_err(|_| Error::Backend("CUDA WavTokenizer stream lock poisoned".into()))?;
        self.runtime.context().bind_to_thread().map_err(cuda_err)?;

        let t_len = codes.len();
        let feat = c.features_length;
        let hidden = c.hidden_size;
        let hidden_t = hidden * t_len;

        // 1. Embedding lookup -> [feat, T].
        let d_codes = self.stream.clone_htod(&host_codes).map_err(cuda_err)?;
        let mut d_emb = self.alloc_f32(feat * t_len)?;
        self.launch_embed(&d_codes, feat, t_len, &mut d_emb)?;

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        // 2. Input Conv1d -> [hidden, T].
        let mut d_cur = self.alloc_f32(hidden_t)?;
        self.launch_conv1d(&d_emb, &self.conv1d, t_len, &mut d_cur)?;

        // Reusable scratch buffers for PosNet & ConvNeXt.
        let mut d_buf1 = self.alloc_f32(hidden_t)?;
        let mut d_buf2 = self.alloc_f32(hidden_t)?;

        // 3. PosNet 0..posnet_blocks.
        for layer in &self.posnet {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            match layer {
                DevPosNetLayer::ResBlock {
                    norm1,
                    conv1,
                    norm2,
                    conv2,
                } => {
                    self.launch_group_norm(&d_cur, norm1, &mut d_buf1, t_len)?;
                    self.launch_silu_inplace(&mut d_buf1, hidden_t)?;
                    self.launch_conv1d(&d_buf1, conv1, t_len, &mut d_buf2)?;
                    self.launch_group_norm(&d_buf2, norm2, &mut d_buf1, t_len)?;
                    self.launch_silu_inplace(&mut d_buf1, hidden_t)?;
                    self.launch_conv1d(&d_buf1, conv2, t_len, &mut d_buf2)?;
                    self.launch_add_inplace(&mut d_cur, &d_buf2, hidden_t)?;
                }
                DevPosNetLayer::Attn {
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                } => {
                    self.launch_group_norm(&d_cur, attn_norm, &mut d_buf1, t_len)?;
                    let mut d_q = self.alloc_f32(hidden_t)?;
                    let mut d_k = self.alloc_f32(hidden_t)?;
                    let mut d_v = self.alloc_f32(hidden_t)?;
                    self.launch_conv1d(&d_buf1, attn_q, t_len, &mut d_q)?;
                    self.launch_conv1d(&d_buf1, attn_k, t_len, &mut d_k)?;
                    self.launch_conv1d(&d_buf1, attn_v, t_len, &mut d_v)?;

                    let mut d_scores = self.alloc_f32(t_len * t_len)?;
                    let c_i = to_i32(hidden, "attn.c")?;
                    let t_i = to_i32(t_len, "attn.t")?;
                    let scale = 1.0f32 / (hidden as f32).sqrt();
                    let sc_cfg = LaunchConfig {
                        grid_dim: (
                            to_u32(t_len.div_ceil(16), "attn.gx")?,
                            to_u32(t_len.div_ceil(16), "attn.gy")?,
                            1,
                        ),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut sc_launch = self.stream.launch_builder(&self.kernels.attn_scores);
                    sc_launch
                        .arg(&d_q)
                        .arg(&d_k)
                        .arg(&mut d_scores)
                        .arg(&c_i)
                        .arg(&t_i)
                        .arg(&scale);
                    unsafe { sc_launch.launch(sc_cfg) }.map_err(cuda_err)?;

                    let sm_cfg = LaunchConfig {
                        grid_dim: (to_u32(t_len, "sm.gx")?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut sm_launch = self.stream.launch_builder(&self.kernels.softmax_rows);
                    sm_launch.arg(&mut d_scores).arg(&t_i);
                    unsafe { sm_launch.launch(sm_cfg) }.map_err(cuda_err)?;

                    let wv_cfg = LaunchConfig {
                        grid_dim: (
                            to_u32(t_len.div_ceil(16), "wv.gx")?,
                            to_u32(hidden.div_ceil(16), "wv.gy")?,
                            1,
                        ),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut wv_launch = self.stream.launch_builder(&self.kernels.attn_weighted_v);
                    wv_launch
                        .arg(&d_scores)
                        .arg(&d_v)
                        .arg(&mut d_buf1)
                        .arg(&c_i)
                        .arg(&t_i);
                    unsafe { wv_launch.launch(wv_cfg) }.map_err(cuda_err)?;

                    self.launch_conv1d(&d_buf1, attn_output, t_len, &mut d_buf2)?;
                    self.launch_add_inplace(&mut d_cur, &d_buf2, hidden_t)?;
                }
                DevPosNetLayer::NormOnly(norm) => {
                    self.launch_group_norm(&d_cur, norm, &mut d_buf1, t_len)?;
                    std::mem::swap(&mut d_cur, &mut d_buf1);
                }
            }
        }

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        // 4. token_embd_norm (per-frame LayerNorm).
        self.launch_transpose_ct_to_tc(&d_cur, &mut d_buf1, hidden, t_len)?;
        self.launch_layer_norm_rows(&mut d_buf1, &self.token_embd_norm, hidden, t_len)?;
        self.launch_transpose_tc_to_ct(&d_buf1, &mut d_cur, hidden, t_len)?;

        // 5. ConvNeXt 0..convnext_blocks.
        let mut d_pw1 = self.alloc_f32(t_len * c.ffn_size)?;
        for block in &self.convnext {
            if cancel.is_cancelled() {
                let _ = self.stream.synchronize();
                return Err(Error::Cancelled);
            }
            self.launch_dw_conv1d(&d_cur, block, hidden, t_len, &mut d_buf1)?;
            self.launch_transpose_ct_to_tc(&d_buf1, &mut d_buf2, hidden, t_len)?;
            self.launch_layer_norm_rows(&mut d_buf2, &block.norm, hidden, t_len)?;
            self.launch_linear(&d_buf2, &block.pw1, t_len, &mut d_pw1)?;
            self.launch_gelu_inplace(&mut d_pw1, t_len * c.ffn_size)?;
            self.launch_linear(&d_pw1, &block.pw2, t_len, &mut d_buf2)?;
            self.launch_gamma_add_transpose(&d_buf2, &block.gamma, &mut d_cur, hidden, t_len)?;
        }

        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }

        // 6. output_norm -> output linear -> [T, n_fft + 2].
        self.launch_transpose_ct_to_tc(&d_cur, &mut d_buf1, hidden, t_len)?;
        self.launch_layer_norm_rows(&mut d_buf1, &self.output_norm, hidden, t_len)?;
        let out_bins = c.n_fft + 2;
        let mut d_out = self.alloc_f32(t_len * out_bins)?;
        self.launch_linear(&d_buf1, &self.output, t_len, &mut d_out)?;

        let host_embd = self.stream.clone_dtoh(&d_out).map_err(cuda_err)?;
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }

        // 7. Fast O(N log N) Hann-windowed iSTFT on CPU.
        embd_to_audio_istft(&host_embd, t_len, c.n_fft, c.hop_length)
    }
}

/// Native CUDA `WavTokenizer` vocoder executing on [`GpuRuntime`]'s shared `CudaContext`
/// and a dedicated `CU_STREAM_NON_BLOCKING` stream.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct CudaWavTokenizer {
    inner: Arc<CudaWavTokenizerInner>,
}

#[cfg(feature = "cuda")]
impl CudaWavTokenizer {
    /// Uploads `WavTokenizer` weights and compiles NVRTC kernels on `runtime`.
    pub fn new(runtime: Arc<GpuRuntime>, weights: &WavTokenizerWeights) -> Result<Self> {
        weights.validate()?;
        runtime.context().bind_to_thread().map_err(cuda_err)?;
        let stream = runtime.new_non_blocking_stream()?;
        let kernels = WavTokenizerKernels::compile(runtime.context())?;

        let token_embd = stream.clone_htod(&weights.token_embd).map_err(cuda_err)?;
        let conv1d = DevConv1d::upload(&stream, &weights.conv1d)?;

        let mut posnet = Vec::with_capacity(weights.posnet.len());
        for layer in &weights.posnet {
            match layer {
                WavPosNetLayer::ResBlock(b) => posnet.push(DevPosNetLayer::ResBlock {
                    norm1: DevNorm::upload(&stream, &b.norm1)?,
                    conv1: DevConv1d::upload(&stream, &b.conv1)?,
                    norm2: DevNorm::upload(&stream, &b.norm2)?,
                    conv2: DevConv1d::upload(&stream, &b.conv2)?,
                }),
                WavPosNetLayer::Attn(a) => posnet.push(DevPosNetLayer::Attn {
                    attn_norm: DevNorm::upload(&stream, &a.attn_norm)?,
                    attn_q: DevConv1d::upload(&stream, &a.attn_q)?,
                    attn_k: DevConv1d::upload(&stream, &a.attn_k)?,
                    attn_v: DevConv1d::upload(&stream, &a.attn_v)?,
                    attn_output: DevConv1d::upload(&stream, &a.attn_output)?,
                }),
                WavPosNetLayer::NormOnly(n) => {
                    posnet.push(DevPosNetLayer::NormOnly(DevNorm::upload(&stream, n)?));
                }
            }
        }

        let token_embd_norm = DevNorm::upload(&stream, &weights.token_embd_norm)?;

        let mut convnext = Vec::with_capacity(weights.convnext.len());
        for b in &weights.convnext {
            convnext.push(DevConvNeXtBlock {
                dw_weight: stream.clone_htod(&b.dw_weight).map_err(cuda_err)?,
                dw_bias: stream.clone_htod(&b.dw_bias).map_err(cuda_err)?,
                dw_kernel_size: b.dw_kernel_size,
                dw_padding: b.dw_padding,
                norm: DevNorm::upload(&stream, &b.norm)?,
                pw1: DevLinear::upload(&stream, &b.pw1)?,
                pw2: DevLinear::upload(&stream, &b.pw2)?,
                gamma: stream.clone_htod(&b.gamma).map_err(cuda_err)?,
            });
        }

        let output_norm = DevNorm::upload(&stream, &weights.output_norm)?;
        let output = DevLinear::upload(&stream, &weights.output)?;
        stream.synchronize().map_err(cuda_err)?;

        Ok(Self {
            inner: Arc::new(CudaWavTokenizerInner {
                runtime,
                stream,
                stream_lock: Mutex::new(()),
                kernels,
                config: weights.config.clone(),
                token_embd,
                conv1d,
                posnet,
                token_embd_norm,
                convnext,
                output_norm,
                output,
            }),
        })
    }

    pub fn config(&self) -> &WavTokenizerConfig {
        &self.inner.config
    }

    /// Decodes `WavTokenizer` codebook indices (`0..vocab_size`) into 24 kHz mono `f32` PCM in `[-1.0, 1.0]`.
    pub fn decode_codes(&self, codes: &[u32], cancel: &CancelFlag) -> Result<Vec<f32>> {
        self.inner.decode_codes(codes, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, scale: f32, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i + seed * 31) % 97) as f32 - 48.0;
                (x / 48.0) * scale
            })
            .collect()
    }

    fn synthetic_weights() -> WavTokenizerWeights {
        let vocab_size = 16;
        let features_length = 8;
        let hidden_size = 16;
        let ffn_size = 32;
        let posnet_blocks = 6;
        let convnext_blocks = 2;
        let group_norm_groups = 4;
        let n_fft = 64;
        let hop_length = 16;
        let out_bins = n_fft + 2;

        let mk_norm = |seed: usize| WavNormWeights {
            weight: (0..hidden_size)
                .map(|i| 0.9 + 0.02 * ((i + seed) % 7) as f32)
                .collect(),
            bias: det_vec(hidden_size, 0.05, seed + 1),
        };
        let mk_conv = |in_c: usize, out_c: usize, k: usize, pad: usize, seed: usize| {
            WavConv1dWeights {
                in_channels: in_c,
                out_channels: out_c,
                kernel_size: k,
                padding: pad,
                weight: det_vec(out_c * in_c * k, 0.08, seed),
                bias: det_vec(out_c, 0.02, seed + 3),
            }
        };
        let mk_lin = |in_d: usize, out_d: usize, seed: usize| WavLinearWeights {
            in_dim: in_d,
            out_dim: out_d,
            weight: det_vec(out_d * in_d, 0.08, seed),
            bias: det_vec(out_d, 0.02, seed + 5),
        };

        let mut posnet = Vec::with_capacity(posnet_blocks);
        for i in 0..posnet_blocks {
            match i {
                0 | 1 | 3 | 4 => posnet.push(WavPosNetLayer::ResBlock(WavPosNetResBlock {
                    norm1: mk_norm(10 + i * 10),
                    conv1: mk_conv(hidden_size, hidden_size, 3, 1, 12 + i * 10),
                    norm2: mk_norm(14 + i * 10),
                    conv2: mk_conv(hidden_size, hidden_size, 3, 1, 16 + i * 10),
                })),
                2 => posnet.push(WavPosNetLayer::Attn(WavPosNetAttnBlock {
                    attn_norm: mk_norm(200),
                    attn_q: mk_conv(hidden_size, hidden_size, 1, 0, 202),
                    attn_k: mk_conv(hidden_size, hidden_size, 1, 0, 204),
                    attn_v: mk_conv(hidden_size, hidden_size, 1, 0, 206),
                    attn_output: mk_conv(hidden_size, hidden_size, 1, 0, 208),
                })),
                5 => posnet.push(WavPosNetLayer::NormOnly(mk_norm(500))),
                _ => unreachable!(),
            }
        }

        let mut convnext = Vec::with_capacity(convnext_blocks);
        for i in 0..convnext_blocks {
            convnext.push(WavConvNeXtBlock {
                dw_weight: det_vec(hidden_size * 7, 0.1, 600 + i * 20),
                dw_bias: det_vec(hidden_size, 0.02, 602 + i * 20),
                dw_kernel_size: 7,
                dw_padding: 3,
                norm: mk_norm(604 + i * 20),
                pw1: mk_lin(hidden_size, ffn_size, 606 + i * 20),
                pw2: mk_lin(ffn_size, hidden_size, 608 + i * 20),
                gamma: (0..hidden_size)
                    .map(|c| 0.5 + 0.05 * ((c + i) % 5) as f32)
                    .collect(),
            });
        }

        WavTokenizerWeights {
            config: WavTokenizerConfig {
                vocab_size,
                features_length,
                hidden_size,
                ffn_size,
                posnet_blocks,
                convnext_blocks,
                group_norm_groups,
                group_norm_eps: 1e-6,
                layer_norm_eps: 1e-6,
                n_fft,
                hop_length,
            },
            token_embd: det_vec(vocab_size * features_length, 0.3, 1),
            conv1d: mk_conv(features_length, hidden_size, 7, 3, 2),
            posnet,
            token_embd_norm: mk_norm(3),
            convnext,
            output_norm: mk_norm(4),
            output: mk_lin(hidden_size, out_bins, 5),
        }
    }

    #[test]
    fn test_istft_1280_hann_reconstruction_finite() {
        let n_fft = 1280;
        let hop = 320;
        let n_codes = 5;
        let n_embd = n_fft + 2;

        // Reject n_codes == 0 cleanly.
        assert!(embd_to_audio_istft(&[], 0, n_fft, hop).is_err());

        let mut embd = vec![0.0f32; n_codes * n_embd];
        let half = n_embd / 2;
        for l in 0..n_codes {
            for k in 0..half {
                // Inject a huge magnitude spike exp(50.0) on one bin to verify 100.0 clamp.
                let log_mag = if l == 2 && k == 10 {
                    50.0
                } else {
                    -4.0 + 0.01 * ((k % 17) as f32)
                };
                let phase = ((l * 13 + k) % 31) as f32 * 0.2;
                embd[l * n_embd + k] = log_mag;
                embd[l * n_embd + half + k] = phase;
            }
        }

        let audio = embd_to_audio_istft(&embd, n_codes, n_fft, hop).expect("istft succeeds");
        let expected_len = (n_codes - 1) * hop + n_fft - (n_fft - hop);
        assert_eq!(audio.len(), expected_len);
        assert!(audio.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        assert!(audio.iter().any(|s| s.abs() > 1e-4));

        // Verify mixed-radix 5 * 256 = 1280 iFFT matches direct inverse DFT to < 1e-10.
        let mut spec_re = vec![0.0f64; n_fft];
        let mut spec_im = vec![0.0f64; n_fft];
        for k in 0..half {
            spec_re[k] = ((k % 11) as f64 - 5.0) * 0.1;
            spec_im[k] = if k == 0 || k == n_fft / 2 {
                0.0
            } else {
                ((k % 7) as f64 - 3.0) * 0.1
            };
        }
        for k in 1..(n_fft / 2) {
            spec_re[n_fft - k] = spec_re[k];
            spec_im[n_fft - k] = -spec_im[k];
        }
        let mut fast_out = vec![0.0f64; n_fft];
        ifft_real_into(&spec_re, &spec_im, &mut fast_out);
        let step = 2.0 * PI / (n_fft as f64);
        for &idx in &[0usize, 1, 17, 255, 256, 777, 1279] {
            let mut ref_v = 0.0f64;
            for m in 0..n_fft {
                let ang = step * ((idx * m) as f64);
                ref_v += spec_re[m] * ang.cos() - spec_im[m] * ang.sin();
            }
            ref_v /= n_fft as f64;
            assert!(
                (fast_out[idx] - ref_v).abs() < 1e-10,
                "mixed-radix 1280 iFFT mismatch at {idx}: fast={} ref={ref_v}",
                fast_out[idx]
            );
        }
    }

    #[test]
    fn test_cpu_wavtokenizer_synthetic_forward_and_cancel() {
        let weights = synthetic_weights();
        let engine = CpuWavTokenizer::new(weights).expect("cpu wavtokenizer init");
        let cancel = CancelFlag::new();

        let pcm = engine
            .decode_codes(&[1, 5, 9, 2], &cancel)
            .expect("decode synthetic codes");
        assert!(!pcm.is_empty());
        assert!(pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

        // Out-of-range code must be rejected.
        let err = engine.decode_codes(&[1, 16], &cancel).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));

        // Pre-cancelled flag must return Error::Cancelled.
        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let err = engine.decode_codes(&[1, 5, 9, 2], &cancelled).unwrap_err();
        assert!(matches!(err, Error::Cancelled));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_cuda_wavtokenizer_matches_cpu_within_1e3() {
        let runtime = match GpuRuntime::new(0, None) {
            Ok(rt) => Arc::new(rt),
            Err(_) => return,
        };
        let weights = synthetic_weights();
        let cpu = CpuWavTokenizer::new(weights.clone()).expect("cpu init");
        let cuda = CudaWavTokenizer::new(runtime, &weights).expect("cuda init");
        let cancel = CancelFlag::new();

        let codes = [1, 5, 9, 2, 11, 3];
        let cpu_pcm = cpu.decode_codes(&codes, &cancel).expect("cpu decode");
        let cuda_pcm = cuda.decode_codes(&codes, &cancel).expect("cuda decode");
        assert_eq!(cpu_pcm.len(), cuda_pcm.len());

        let max_diff = cpu_pcm
            .iter()
            .zip(cuda_pcm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "CUDA WavTokenizer diverged from CPU: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_load_real_wavtokenizer_gguf_if_present() {
        let path = Path::new("/tmp/opencode/WavTokenizer-Large-75-F16.gguf");
        if !path.exists() {
            return;
        }
        assert!(is_wavtokenizer_gguf(path));
        let weights = WavTokenizerWeights::from_gguf(path).expect("load real wavtokenizer gguf");
        assert_eq!(weights.config.vocab_size, 4096);
        assert_eq!(weights.config.features_length, 512);
        assert_eq!(weights.config.hidden_size, 768);
        assert_eq!(weights.config.convnext_blocks, 12);

        let codes = [257, 740, 636, 913, 788, 1703, 127, 201, 191, 774, 700, 532];
        let cancel = CancelFlag::new();
        let cpu = CpuWavTokenizer::new(weights.clone()).expect("cpu real init");
        let cpu_pcm = cpu.decode_codes(&codes, &cancel).expect("cpu real decode");
        assert_eq!(cpu_pcm.len(), codes.len() * 320);
        assert!(cpu_pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        let rms = (cpu_pcm.iter().map(|s| s * s).sum::<f32>() / cpu_pcm.len() as f32).sqrt();
        assert!(rms > 1e-4, "expected non-silent PCM, got rms={rms}");

        #[cfg(feature = "cuda")]
        if let Ok(rt) = GpuRuntime::new(0, None) {
            let cuda = CudaWavTokenizer::new(Arc::new(rt), &weights).expect("cuda real init");
            let cuda_pcm = cuda
                .decode_codes(&codes, &cancel)
                .expect("cuda real decode");
            assert_eq!(cuda_pcm.len(), cpu_pcm.len());
            assert!(cuda_pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
            let max_diff = cpu_pcm
                .iter()
                .zip(cuda_pcm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "CUDA real WavTokenizer diverged from CPU: max_diff={max_diff}"
            );
        }
    }
}
