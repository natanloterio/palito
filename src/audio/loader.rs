//! Real GGUF weight loaders for native Speech-to-Text (`SttWeights`) and
//! Text-to-Speech (`TtsWeights`) engines.
//!
//! Uses `palito`'s existing [`crate::gguf::Gguf`] reader (`Gguf::open(path, true)`) so all
//! supported GGUF quantization and floating-point tensor types (F32, F16, BF16, Q4_0..Q8_0,
//! K-quants, IQ4, MXFP4, etc.) are decoded and finiteness-checked into FP32 host weights
//! ready for [`crate::audio::CpuSttEngine`], [`crate::audio::CudaSttEngine`],
//! [`crate::audio::CpuTtsEngine`], and [`crate::audio::CudaTtsEngine`].

use std::{
    collections::HashMap,
    fs,
    io::{self, Read},
    path::Path,
};

use crate::{
    Error, Result,
    audio::{
        MelConfig, SttConfig, SttConv1dWeights, SttDecoderLayerWeights, SttEncoderLayerWeights,
        SttLayerNormWeights, SttLinearWeights, SttWeights, TtsActivation, TtsConfig,
        TtsConv1dWeights, TtsConvTranspose1dWeights, TtsResidualBlockWeights,
        TtsUpsampleStageWeights, TtsWeights,
    },
    gguf::{Gguf, Storage, Tensor, Value},
};

// ---------------------------------------------------------------------------
// Metadata & Tensor Extraction Helpers
// ---------------------------------------------------------------------------

fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(format!("audio loader: {}", msg.into()))
}

fn meta_str<'a>(meta: &'a HashMap<String, Value>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(Value::Text(s)) = meta.get(k) {
            return Some(s.as_str());
        }
    }
    None
}

fn meta_u64(meta: &HashMap<String, Value>, keys: &[&str]) -> Option<u64> {
    for &k in keys {
        if let Some(Value::Integer(n)) = meta.get(k) {
            return Some(*n);
        }
    }
    None
}

fn meta_usize(meta: &HashMap<String, Value>, keys: &[&str]) -> Result<Option<usize>> {
    match meta_u64(meta, keys) {
        Some(n) => usize::try_from(n)
            .map(Some)
            .map_err(|_| invalid(format!("metadata key {} ({n}) exceeds usize", keys[0]))),
        None => Ok(None),
    }
}

fn meta_u32(meta: &HashMap<String, Value>, keys: &[&str]) -> Result<Option<u32>> {
    match meta_u64(meta, keys) {
        Some(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| invalid(format!("metadata key {} ({n}) exceeds u32", keys[0]))),
        None => Ok(None),
    }
}

fn meta_i32(meta: &HashMap<String, Value>, keys: &[&str]) -> Result<Option<i32>> {
    match meta_u64(meta, keys) {
        Some(n) => i32::try_from(n)
            .map(Some)
            .map_err(|_| invalid(format!("metadata key {} ({n}) exceeds i32", keys[0]))),
        None => Ok(None),
    }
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

fn meta_strings(meta: &HashMap<String, Value>, keys: &[&str]) -> Vec<String> {
    for &k in keys {
        if let Some(Value::Strings(v)) = meta.get(k) {
            return v.clone();
        }
    }
    Vec::new()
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

fn take_tensor(
    tensors: &mut HashMap<String, Tensor>,
    names: &[&str],
) -> Result<(String, Vec<usize>, Vec<f32>)> {
    for &name in names {
        if let Some(t) = tensors.remove(name) {
            let (dims, values) = tensor_into_f32(name, t)?;
            return Ok((name.to_string(), dims, values));
        }
    }
    Err(invalid(format!(
        "missing required GGUF tensor '{}'",
        names.join("' (or '")
    )))
}

fn take_optional_tensor(
    tensors: &mut HashMap<String, Tensor>,
    names: &[&str],
) -> Result<Option<(String, Vec<usize>, Vec<f32>)>> {
    for &name in names {
        if let Some(t) = tensors.remove(name) {
            let (dims, values) = tensor_into_f32(name, t)?;
            return Ok(Some((name.to_string(), dims, values)));
        }
    }
    Ok(None)
}

fn take_1d(
    tensors: &mut HashMap<String, Tensor>,
    names: &[&str],
    expected_len: usize,
) -> Result<Vec<f32>> {
    let (name, dims, values) = take_tensor(tensors, names)?;
    if dims.len() != 1 || dims[0] != expected_len || values.len() != expected_len {
        return Err(invalid(format!(
            "tensor '{name}' shape mismatch: expected [{expected_len}], got dims={dims:?} (len={})",
            values.len()
        )));
    }
    Ok(values)
}

fn take_2d(
    tensors: &mut HashMap<String, Tensor>,
    names: &[&str],
    expected_cols: usize,
    expected_rows: usize,
) -> Result<Vec<f32>> {
    let (name, dims, values) = take_tensor(tensors, names)?;
    let expected_elems = expected_cols * expected_rows;
    if dims.len() != 2
        || dims[0] != expected_cols
        || dims[1] != expected_rows
        || values.len() != expected_elems
    {
        return Err(invalid(format!(
            "tensor '{name}' shape mismatch: expected GGUF dims [{expected_cols}, {expected_rows}], got dims={dims:?} (len={})",
            values.len()
        )));
    }
    Ok(values)
}

fn take_stt_ln(
    tensors: &mut HashMap<String, Tensor>,
    weight_names: &[&str],
    bias_names: &[&str],
    d_model: usize,
) -> Result<SttLayerNormWeights> {
    let weight = take_1d(tensors, weight_names, d_model)?;
    let bias = take_1d(tensors, bias_names, d_model)?;
    Ok(SttLayerNormWeights { weight, bias })
}

fn take_stt_linear(
    tensors: &mut HashMap<String, Tensor>,
    weight_name: &str,
    bias_name: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<SttLinearWeights> {
    let weight = take_2d(tensors, &[weight_name], in_dim, out_dim)?;
    let bias = match take_optional_tensor(tensors, &[bias_name])? {
        Some((name, dims, values)) => {
            if dims.len() != 1 || dims[0] != out_dim || values.len() != out_dim {
                return Err(invalid(format!(
                    "tensor '{name}' shape mismatch: expected [{out_dim}], got dims={dims:?}"
                )));
            }
            Some(values)
        }
        None => None,
    };
    Ok(SttLinearWeights {
        in_dim,
        out_dim,
        weight,
        bias,
    })
}

fn take_stt_conv1d(
    tensors: &mut HashMap<String, Tensor>,
    weight_name: &str,
    bias_name: &str,
    in_channels: usize,
    out_channels: usize,
    stride: usize,
    padding: usize,
) -> Result<SttConv1dWeights> {
    let (name, dims, weight) = take_tensor(tensors, &[weight_name])?;
    if dims.len() != 3 || dims[1] != in_channels || dims[2] != out_channels {
        return Err(invalid(format!(
            "tensor '{name}' shape mismatch: expected GGUF dims [kernel_size, {in_channels}, {out_channels}], got dims={dims:?}"
        )));
    }
    let kernel_size = dims[0];
    if weight.len() != out_channels * in_channels * kernel_size {
        return Err(invalid(format!(
            "tensor '{name}' element count mismatch: got {}, expected {}",
            weight.len(),
            out_channels * in_channels * kernel_size
        )));
    }
    let bias = take_1d(tensors, &[bias_name], out_channels)?;
    Ok(SttConv1dWeights {
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        weight,
        bias,
    })
}

// ---------------------------------------------------------------------------
// whisper.cpp GGML (.bin) Loader Helpers
// ---------------------------------------------------------------------------

/// Official `whisper.cpp` GGML `.bin` magic (`b"lmgg"` little-endian).
const WHISPER_GGML_MAGIC: u32 = 0x6767_6d6c;

fn is_whisper_ggml_file(path: &Path) -> Result<bool> {
    let mut file = fs::File::open(path)?;
    let mut magic = [0u8; 4];
    match file.read_exact(&mut magic) {
        Ok(()) => Ok(u32::from_le_bytes(magic) == WHISPER_GGML_MAGIC),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn read_u32_le(reader: &mut impl Read, field: &str) -> Result<u32> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|_| invalid(format!("truncated whisper GGML {field}")))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_i32_le(reader: &mut impl Read, field: &str) -> Result<i32> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .map_err(|_| invalid(format!("truncated whisper GGML {field}")))?;
    Ok(i32::from_le_bytes(buf))
}

fn read_optional_i32_le(reader: &mut impl Read, field: &str) -> Result<Option<i32>> {
    let mut buf = [0u8; 4];
    let mut read = 0usize;
    while read < 4 {
        match reader.read(&mut buf[read..]) {
            Ok(0) => {
                if read == 0 {
                    return Ok(None);
                }
                return Err(invalid(format!("truncated whisper GGML {field}")));
            }
            Ok(n) => read += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Some(i32::from_le_bytes(buf)))
}

fn read_positive_i32_as_usize(reader: &mut impl Read, field: &str) -> Result<usize> {
    let v = read_i32_le(reader, field)?;
    if v <= 0 {
        return Err(invalid(format!(
            "whisper GGML {field} must be > 0, got {v}"
        )));
    }
    usize::try_from(v)
        .map_err(|_| invalid(format!("whisper GGML {field} ({v}) exceeds usize")))
}

fn read_nonneg_i32_as_usize(reader: &mut impl Read, field: &str) -> Result<usize> {
    let v = read_i32_le(reader, field)?;
    if v < 0 {
        return Err(invalid(format!(
            "whisper GGML {field} must be >= 0, got {v}"
        )));
    }
    usize::try_from(v)
        .map_err(|_| invalid(format!("whisper GGML {field} ({v}) exceeds usize")))
}

fn skip_exact_bytes(reader: &mut impl Read, mut remaining: usize, field: &str) -> Result<()> {
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let to_read = remaining.min(scratch.len());
        reader
            .read_exact(&mut scratch[..to_read])
            .map_err(|_| invalid(format!("truncated whisper GGML {field}")))?;
        remaining -= to_read;
    }
    Ok(())
}

/// Decodes raw token bytes from a `whisper.cpp` GGML `.bin` vocabulary entry into a string
/// piece compatible with [`crate::audio::WhisperTokenizer`].
///
/// Valid UTF-8 entries (including GPT-2 BPE strings and `<|...|>` special tokens) are kept
/// verbatim; raw non-UTF-8 byte pieces (such as partial UTF-8 sequences in `tiktoken` tables)
/// are losslessly mapped to GPT-2 byte-level BPE characters so `WhisperTokenizer::decode`
/// reassembles the exact UTF-8 bytes without `U+FFFD` replacement artifacts.
fn decode_whisper_ggml_vocab_piece(tok_bytes: &[u8]) -> String {
    if let Ok(valid) = std::str::from_utf8(tok_bytes) {
        return valid.to_string();
    }
    if tok_bytes.len() == 1 {
        return format!("<0x{:02X}>", tok_bytes[0]);
    }
    let mut table = ['\0'; 256];
    let mut extra = 256u32;
    for byte in 0usize..256 {
        let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            byte as u32
        } else {
            let c = extra;
            extra += 1;
            c
        };
        table[byte] = char::from_u32(code).expect("GPT-2 byte alphabet is valid Unicode");
    }
    tok_bytes.iter().map(|&b| table[b as usize]).collect()
}

/// Loads Speech-to-Text weights from an official `whisper.cpp` GGML `.bin` file
/// (magic `0x67676d6c`, e.g. `ggml-small-q8_0.bin`, `ggml-small-q5_1.bin`, `ggml-tiny.bin`).
fn load_stt_weights_from_whisper_ggml(path: &Path) -> Result<SttWeights> {
    let file = fs::File::open(path)?;
    let mut reader = io::BufReader::new(file);

    let magic = read_u32_le(&mut reader, "magic")?;
    if magic != WHISPER_GGML_MAGIC {
        return Err(invalid(format!(
            "unexpected whisper GGML magic 0x{magic:08x}, expected 0x{WHISPER_GGML_MAGIC:08x}"
        )));
    }

    // 1. Parse the 11 little-endian i32 whisper_hparams fields.
    let n_vocab = read_positive_i32_as_usize(&mut reader, "n_vocab")?;
    let n_audio_ctx = read_positive_i32_as_usize(&mut reader, "n_audio_ctx")?;
    let n_audio_state = read_positive_i32_as_usize(&mut reader, "n_audio_state")?;
    let n_audio_head = read_positive_i32_as_usize(&mut reader, "n_audio_head")?;
    let n_audio_layer = read_nonneg_i32_as_usize(&mut reader, "n_audio_layer")?;
    let n_text_ctx = read_positive_i32_as_usize(&mut reader, "n_text_ctx")?;
    let n_text_state = read_positive_i32_as_usize(&mut reader, "n_text_state")?;
    let n_text_head = read_positive_i32_as_usize(&mut reader, "n_text_head")?;
    let n_text_layer = read_nonneg_i32_as_usize(&mut reader, "n_text_layer")?;
    let n_mels = read_positive_i32_as_usize(&mut reader, "n_mels")?;
    let _ftype = read_i32_le(&mut reader, "ftype")?;

    if n_audio_state != n_text_state {
        return Err(invalid(format!(
            "whisper GGML n_audio_state ({n_audio_state}) != n_text_state ({n_text_state})"
        )));
    }
    if n_audio_head != n_text_head {
        return Err(invalid(format!(
            "whisper GGML n_audio_head ({n_audio_head}) != n_text_head ({n_text_head})"
        )));
    }

    // 2. Skip the mel filters section (n_mel_filters * n_fft_bins f32 values).
    let n_mel_filters = read_nonneg_i32_as_usize(&mut reader, "n_mel_filters")?;
    let n_fft_bins = read_nonneg_i32_as_usize(&mut reader, "n_fft_bins")?;
    let mel_filter_bytes = n_mel_filters
        .checked_mul(n_fft_bins)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("whisper GGML mel filters size overflow"))?;
    skip_exact_bytes(&mut reader, mel_filter_bytes, "mel filters")?;

    let n_fft = if n_fft_bins > 1 {
        (n_fft_bins - 1) * 2
    } else {
        400
    };

    // 3. Parse the vocabulary section (n_vocab_tokens entries of len: i32 + bytes).
    let n_vocab_tokens = read_nonneg_i32_as_usize(&mut reader, "n_vocab_tokens")?;
    let mut vocab_pieces = Vec::with_capacity(n_vocab_tokens.min(131_072));
    for idx in 0..n_vocab_tokens {
        let tok_len = read_nonneg_i32_as_usize(&mut reader, "vocab token len")?;
        if tok_len > 1024 * 1024 {
            return Err(invalid(format!(
                "whisper GGML vocab token {idx} length {tok_len} exceeds 1 MiB"
            )));
        }
        let mut tok_bytes = vec![0u8; tok_len];
        reader
            .read_exact(&mut tok_bytes)
            .map_err(|_| invalid(format!("truncated whisper GGML vocab token {idx}")))?;
        vocab_pieces.push(decode_whisper_ggml_vocab_piece(&tok_bytes));
    }

    // 4. Parse the tensor stream until clean EOF. Extra/unknown tensors are kept in the
    //    map and safely ignored during SttWeights extraction.
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    loop {
        let Some(n_dims_i32) = read_optional_i32_le(&mut reader, "tensor n_dims")? else {
            break;
        };
        let n_dims = usize::try_from(n_dims_i32)
            .ok()
            .filter(|&d| (1..=4).contains(&d))
            .ok_or_else(|| invalid(format!("invalid whisper GGML tensor n_dims {n_dims_i32}")))?;
        let name_len = read_nonneg_i32_as_usize(&mut reader, "tensor name_len")?;
        if name_len == 0 || name_len > 4096 {
            return Err(invalid(format!(
                "invalid whisper GGML tensor name_len {name_len}"
            )));
        }
        let ftype_i32 = read_i32_le(&mut reader, "tensor ftype")?;
        let kind = u32::try_from(ftype_i32)
            .map_err(|_| invalid(format!("negative whisper GGML tensor ftype {ftype_i32}")))?;

        let mut dims = Vec::with_capacity(n_dims);
        let mut total_elems: usize = 1;
        for d in 0..n_dims {
            let ne = read_positive_i32_as_usize(&mut reader, &format!("tensor ne[{d}]"))?;
            total_elems = total_elems
                .checked_mul(ne)
                .ok_or_else(|| invalid("whisper GGML tensor element count overflow"))?;
            dims.push(ne);
        }

        let mut name_bytes = vec![0u8; name_len];
        reader
            .read_exact(&mut name_bytes)
            .map_err(|_| invalid("truncated whisper GGML tensor name"))?;
        let name = String::from_utf8(name_bytes)
            .map_err(|_| invalid("non-UTF-8 whisper GGML tensor name"))?;

        let (block_elems, block_bytes, _) = crate::gguf::layout(kind).map_err(|_| {
            invalid(format!(
                "unsupported whisper GGML tensor type {kind} for '{name}'"
            ))
        })?;
        if !dims[0].is_multiple_of(block_elems) || !total_elems.is_multiple_of(block_elems) {
            return Err(invalid(format!(
                "whisper GGML tensor '{name}' dims={dims:?} not divisible by block size {block_elems}"
            )));
        }
        let nbytes = (total_elems / block_elems)
            .checked_mul(block_bytes)
            .ok_or_else(|| invalid(format!("whisper GGML tensor '{name}' byte length overflow")))?;

        let mut raw = vec![0u8; nbytes];
        reader
            .read_exact(&mut raw)
            .map_err(|_| invalid(format!("truncated whisper GGML tensor payload for '{name}'")))?;

        // whisper.cpp stores 1D conv biases (encoder.conv1.bias, encoder.conv2.bias) with
        // 2D shape ne = [1, n_audio_state]. Normalize singleton-wrapped biases to 1D.
        if name.ends_with(".bias") && dims.len() == 2 && (dims[0] == 1 || dims[1] == 1) {
            dims = vec![total_elems];
        }

        let storage = if kind == 0 {
            let mut vals = Vec::with_capacity(total_elems);
            for chunk in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !v.is_finite() {
                    return Err(invalid(format!(
                        "whisper GGML tensor '{name}' contains non-finite F32 value"
                    )));
                }
                vals.push(v);
            }
            Storage::F32(vals)
        } else {
            if !crate::gguf::all_finite_packed(kind, &raw, block_bytes) {
                return Err(invalid(format!(
                    "whisper GGML tensor '{name}' contains non-finite quantized/F16 value"
                )));
            }
            Storage::Packed { kind, bytes: raw }
        };

        tensors.insert(
            name,
            Tensor {
                dims,
                storage,
                accelerated: false,
                int8_kernels: false,
                block_elements: block_elems,
            },
        );
    }

    let d_model = n_audio_state;
    let n_head = n_audio_head;
    let d_ff = tensors
        .get("encoder.blocks.0.mlp.0.weight")
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(d_model * 4);

    let sot_token_id = vocab_pieces
        .iter()
        .position(|p| p == "<|startoftranscript|>" || p == "<|sot|>")
        .map(|i| i as i32)
        .unwrap_or_else(|| {
            if n_vocab > 50_258 {
                50_258
            } else if n_vocab > 50_257 {
                50_257
            } else {
                1usize.min(n_vocab - 1) as i32
            }
        });
    let eot_token_id = vocab_pieces
        .iter()
        .position(|p| p == "<|endoftext|>" || p == "<|eot|>")
        .map(|i| i as i32)
        .unwrap_or_else(|| {
            if n_vocab > 50_258 {
                50_257
            } else if n_vocab > 50_256 {
                50_256
            } else {
                2usize.min(n_vocab - 1) as i32
            }
        });

    let config = SttConfig {
        mel: MelConfig {
            sample_rate_hz: 16_000,
            n_fft,
            hop_length: 160,
            n_mels,
            f_min: 0.0,
            f_max: 8_000.0,
        },
        d_model,
        n_head,
        d_ff,
        n_encoder_layers: n_audio_layer,
        n_decoder_layers: n_text_layer,
        vocab_size: n_vocab,
        max_source_positions: n_audio_ctx,
        max_target_positions: n_text_ctx,
        sot_token_id,
        eot_token_id,
        max_decode_tokens: 64,
        eps: 1e-5,
    };

    let t = &mut tensors;
    let conv1 = take_stt_conv1d(
        t,
        "encoder.conv1.weight",
        "encoder.conv1.bias",
        n_mels,
        d_model,
        1,
        1,
    )?;
    let conv2 = take_stt_conv1d(
        t,
        "encoder.conv2.weight",
        "encoder.conv2.bias",
        d_model,
        d_model,
        2,
        1,
    )?;
    let enc_pos_embd = take_2d(
        t,
        &["encoder.positional_embedding", "encoder.pos_embd.weight"],
        d_model,
        n_audio_ctx,
    )?;

    let mut encoder_layers = Vec::with_capacity(n_audio_layer);
    for i in 0..n_audio_layer {
        let p = format!("encoder.blocks.{i}");
        encoder_layers.push(SttEncoderLayerWeights {
            self_attn_ln: take_stt_ln(
                t,
                &[&format!("{p}.attn_ln.weight")],
                &[&format!("{p}.attn_ln.bias")],
                d_model,
            )?,
            q_proj: take_stt_linear(
                t,
                &format!("{p}.attn.query.weight"),
                &format!("{p}.attn.query.bias"),
                d_model,
                d_model,
            )?,
            k_proj: take_stt_linear(
                t,
                &format!("{p}.attn.key.weight"),
                &format!("{p}.attn.key.bias"),
                d_model,
                d_model,
            )?,
            v_proj: take_stt_linear(
                t,
                &format!("{p}.attn.value.weight"),
                &format!("{p}.attn.value.bias"),
                d_model,
                d_model,
            )?,
            o_proj: take_stt_linear(
                t,
                &format!("{p}.attn.out.weight"),
                &format!("{p}.attn.out.bias"),
                d_model,
                d_model,
            )?,
            ffn_ln: take_stt_ln(
                t,
                &[&format!("{p}.mlp_ln.weight")],
                &[&format!("{p}.mlp_ln.bias")],
                d_model,
            )?,
            fc1: take_stt_linear(
                t,
                &format!("{p}.mlp.0.weight"),
                &format!("{p}.mlp.0.bias"),
                d_model,
                d_ff,
            )?,
            fc2: take_stt_linear(
                t,
                &format!("{p}.mlp.2.weight"),
                &format!("{p}.mlp.2.bias"),
                d_ff,
                d_model,
            )?,
        });
    }
    let enc_ln_post = take_stt_ln(
        t,
        &["encoder.ln_post.weight"],
        &["encoder.ln_post.bias"],
        d_model,
    )?;

    let token_embd = take_2d(
        t,
        &["decoder.token_embedding.weight", "token_embd.weight"],
        d_model,
        n_vocab,
    )?;
    let dec_pos_embd = take_2d(
        t,
        &["decoder.positional_embedding", "decoder.pos_embd.weight"],
        d_model,
        n_text_ctx,
    )?;

    let mut decoder_layers = Vec::with_capacity(n_text_layer);
    for i in 0..n_text_layer {
        let p = format!("decoder.blocks.{i}");
        decoder_layers.push(SttDecoderLayerWeights {
            self_attn_ln: take_stt_ln(
                t,
                &[&format!("{p}.attn_ln.weight")],
                &[&format!("{p}.attn_ln.bias")],
                d_model,
            )?,
            self_q_proj: take_stt_linear(
                t,
                &format!("{p}.attn.query.weight"),
                &format!("{p}.attn.query.bias"),
                d_model,
                d_model,
            )?,
            self_k_proj: take_stt_linear(
                t,
                &format!("{p}.attn.key.weight"),
                &format!("{p}.attn.key.bias"),
                d_model,
                d_model,
            )?,
            self_v_proj: take_stt_linear(
                t,
                &format!("{p}.attn.value.weight"),
                &format!("{p}.attn.value.bias"),
                d_model,
                d_model,
            )?,
            self_o_proj: take_stt_linear(
                t,
                &format!("{p}.attn.out.weight"),
                &format!("{p}.attn.out.bias"),
                d_model,
                d_model,
            )?,
            cross_attn_ln: take_stt_ln(
                t,
                &[&format!("{p}.cross_attn_ln.weight")],
                &[&format!("{p}.cross_attn_ln.bias")],
                d_model,
            )?,
            cross_q_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.query.weight"),
                &format!("{p}.cross_attn.query.bias"),
                d_model,
                d_model,
            )?,
            cross_k_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.key.weight"),
                &format!("{p}.cross_attn.key.bias"),
                d_model,
                d_model,
            )?,
            cross_v_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.value.weight"),
                &format!("{p}.cross_attn.value.bias"),
                d_model,
                d_model,
            )?,
            cross_o_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.out.weight"),
                &format!("{p}.cross_attn.out.bias"),
                d_model,
                d_model,
            )?,
            ffn_ln: take_stt_ln(
                t,
                &[&format!("{p}.mlp_ln.weight")],
                &[&format!("{p}.mlp_ln.bias")],
                d_model,
            )?,
            fc1: take_stt_linear(
                t,
                &format!("{p}.mlp.0.weight"),
                &format!("{p}.mlp.0.bias"),
                d_model,
                d_ff,
            )?,
            fc2: take_stt_linear(
                t,
                &format!("{p}.mlp.2.weight"),
                &format!("{p}.mlp.2.bias"),
                d_ff,
                d_model,
            )?,
        });
    }
    let dec_ln_post = take_stt_ln(
        t,
        &["decoder.ln.weight", "decoder.ln_post.weight"],
        &["decoder.ln.bias", "decoder.ln_post.bias"],
        d_model,
    )?;

    let weights = SttWeights {
        config,
        conv1,
        conv2,
        enc_pos_embd,
        encoder_layers,
        enc_ln_post,
        token_embd,
        dec_pos_embd,
        decoder_layers,
        dec_ln_post,
        vocab_pieces,
    };
    weights.validate()?;
    Ok(weights)
}

// ---------------------------------------------------------------------------
// Public STT GGUF / GGML Loader
// ---------------------------------------------------------------------------

/// Loads encoder-decoder Speech-to-Text weights (Whisper / Moonshine-style) from a GGUF file
/// or an official `whisper.cpp` GGML `.bin` file.
pub fn load_stt_weights_from_gguf(path: &Path) -> Result<SttWeights> {
    if is_whisper_ggml_file(path)? {
        return load_stt_weights_from_whisper_ggml(path);
    }
    let mut gguf = Gguf::open(path, true)?;
    let meta = &gguf.metadata;
    let arch = meta_str(meta, &["general.architecture"]).unwrap_or("whisper");

    let key = |suffix: &str| format!("{arch}.{suffix}");
    let wkey = |suffix: &str| format!("whisper.{suffix}");

    // Infer core dimensions from metadata with tensor-shape fallback where possible.
    let conv1_dims = gguf.tensors.get("encoder.conv1.weight").map(|t| t.dims.clone());
    let enc_pos_dims = gguf
        .tensors
        .get("encoder.positional_embedding")
        .or_else(|| gguf.tensors.get("encoder.pos_embd.weight"))
        .map(|t| t.dims.clone());
    let tok_embd_dims = gguf
        .tensors
        .get("decoder.token_embedding.weight")
        .or_else(|| gguf.tensors.get("token_embd.weight"))
        .map(|t| t.dims.clone());
    let dec_pos_dims = gguf
        .tensors
        .get("decoder.positional_embedding")
        .or_else(|| gguf.tensors.get("decoder.pos_embd.weight"))
        .map(|t| t.dims.clone());
    let enc_fc1_dims = gguf
        .tensors
        .get("encoder.blocks.0.mlp.0.weight")
        .map(|t| t.dims.clone());

    let n_mels = meta_usize(meta, &[&key("audio.n_mels"), &wkey("audio.n_mels")])?
        .or_else(|| conv1_dims.as_ref().and_then(|d| d.get(1).copied()))
        .unwrap_or(80);
    let sample_rate_hz =
        meta_u32(meta, &[&key("audio.sample_rate"), &wkey("audio.sample_rate")])?.unwrap_or(16_000);
    let n_fft = meta_usize(meta, &[&key("audio.n_fft"), &wkey("audio.n_fft")])?.unwrap_or(400);
    let hop_length =
        meta_usize(meta, &[&key("audio.hop_length"), &wkey("audio.hop_length")])?.unwrap_or(160);
    let f_min = meta_f32(meta, &[&key("audio.f_min"), &wkey("audio.f_min")]).unwrap_or(0.0);
    let f_max = meta_f32(meta, &[&key("audio.f_max"), &wkey("audio.f_max")])
        .unwrap_or(sample_rate_hz as f32 * 0.5);

    let d_model = meta_usize(meta, &[&key("embedding_length"), &wkey("embedding_length")])?
        .or_else(|| enc_pos_dims.as_ref().and_then(|d| d.first().copied()))
        .or_else(|| conv1_dims.as_ref().and_then(|d| d.get(2).copied()))
        .ok_or_else(|| invalid(format!("missing metadata '{arch}.embedding_length'")))?;

    let n_head = meta_usize(
        meta,
        &[&key("attention.head_count"), &wkey("attention.head_count")],
    )?
    .ok_or_else(|| invalid(format!("missing metadata '{arch}.attention.head_count'")))?;

    let d_ff = meta_usize(
        meta,
        &[&key("feed_forward_length"), &wkey("feed_forward_length")],
    )?
    .or_else(|| enc_fc1_dims.as_ref().and_then(|d| d.get(1).copied()))
    .unwrap_or(d_model * 4);

    let n_encoder_layers = meta_usize(
        meta,
        &[&key("encoder.block_count"), &wkey("encoder.block_count")],
    )?
    .ok_or_else(|| invalid(format!("missing metadata '{arch}.encoder.block_count'")))?;

    let n_decoder_layers = meta_usize(
        meta,
        &[&key("decoder.block_count"), &wkey("decoder.block_count")],
    )?
    .ok_or_else(|| invalid(format!("missing metadata '{arch}.decoder.block_count'")))?;

    let vocab_size = meta_usize(meta, &[&key("vocab_size"), &wkey("vocab_size")])?
        .or_else(|| tok_embd_dims.as_ref().and_then(|d| d.get(1).copied()))
        .ok_or_else(|| invalid(format!("missing metadata '{arch}.vocab_size'")))?;

    let max_source_positions = meta_usize(
        meta,
        &[
            &key("encoder.max_source_positions"),
            &wkey("encoder.max_source_positions"),
        ],
    )?
    .or_else(|| enc_pos_dims.as_ref().and_then(|d| d.get(1).copied()))
    .ok_or_else(|| {
        invalid(format!(
            "missing metadata '{arch}.encoder.max_source_positions'"
        ))
    })?;

    let max_target_positions = meta_usize(
        meta,
        &[
            &key("decoder.max_target_positions"),
            &wkey("decoder.max_target_positions"),
        ],
    )?
    .or_else(|| dec_pos_dims.as_ref().and_then(|d| d.get(1).copied()))
    .ok_or_else(|| {
        invalid(format!(
            "missing metadata '{arch}.decoder.max_target_positions'"
        ))
    })?;

    let sot_token_id = meta_i32(
        meta,
        &[
            &key("sot_token_id"),
            &wkey("sot_token_id"),
            "tokenizer.ggml.bos_token_id",
        ],
    )?
    .unwrap_or(1);
    let eot_token_id = meta_i32(
        meta,
        &[
            &key("eot_token_id"),
            &wkey("eot_token_id"),
            "tokenizer.ggml.eos_token_id",
        ],
    )?
    .unwrap_or(2);
    let max_decode_tokens = meta_usize(
        meta,
        &[&key("max_decode_tokens"), &wkey("max_decode_tokens")],
    )?
    .unwrap_or(64);
    let eps = meta_f32(
        meta,
        &[
            &key("attention.layer_norm_epsilon"),
            &wkey("attention.layer_norm_epsilon"),
        ],
    )
    .unwrap_or(1e-5);

    let conv1_stride = meta_usize(
        meta,
        &[&key("encoder.conv1.stride"), &wkey("encoder.conv1.stride")],
    )?
    .unwrap_or(1);
    let conv1_padding = meta_usize(
        meta,
        &[&key("encoder.conv1.padding"), &wkey("encoder.conv1.padding")],
    )?
    .unwrap_or(1);
    let conv2_stride = meta_usize(
        meta,
        &[&key("encoder.conv2.stride"), &wkey("encoder.conv2.stride")],
    )?
    .unwrap_or(2);
    let conv2_padding = meta_usize(
        meta,
        &[&key("encoder.conv2.padding"), &wkey("encoder.conv2.padding")],
    )?
    .unwrap_or(1);

    let vocab_pieces = meta_strings(meta, &["tokenizer.ggml.tokens", "whisper.tokenizer.tokens"]);

    let config = SttConfig {
        mel: MelConfig {
            sample_rate_hz,
            n_fft,
            hop_length,
            n_mels,
            f_min,
            f_max,
        },
        d_model,
        n_head,
        d_ff,
        n_encoder_layers,
        n_decoder_layers,
        vocab_size,
        max_source_positions,
        max_target_positions,
        sot_token_id,
        eot_token_id,
        max_decode_tokens,
        eps,
    };

    let t = &mut gguf.tensors;
    let conv1 = take_stt_conv1d(
        t,
        "encoder.conv1.weight",
        "encoder.conv1.bias",
        n_mels,
        d_model,
        conv1_stride,
        conv1_padding,
    )?;
    let conv2 = take_stt_conv1d(
        t,
        "encoder.conv2.weight",
        "encoder.conv2.bias",
        d_model,
        d_model,
        conv2_stride,
        conv2_padding,
    )?;
    let enc_pos_embd = take_2d(
        t,
        &["encoder.positional_embedding", "encoder.pos_embd.weight"],
        d_model,
        max_source_positions,
    )?;

    let mut encoder_layers = Vec::with_capacity(n_encoder_layers);
    for i in 0..n_encoder_layers {
        let p = format!("encoder.blocks.{i}");
        encoder_layers.push(SttEncoderLayerWeights {
            self_attn_ln: take_stt_ln(
                t,
                &[&format!("{p}.attn_ln.weight")],
                &[&format!("{p}.attn_ln.bias")],
                d_model,
            )?,
            q_proj: take_stt_linear(
                t,
                &format!("{p}.attn.query.weight"),
                &format!("{p}.attn.query.bias"),
                d_model,
                d_model,
            )?,
            k_proj: take_stt_linear(
                t,
                &format!("{p}.attn.key.weight"),
                &format!("{p}.attn.key.bias"),
                d_model,
                d_model,
            )?,
            v_proj: take_stt_linear(
                t,
                &format!("{p}.attn.value.weight"),
                &format!("{p}.attn.value.bias"),
                d_model,
                d_model,
            )?,
            o_proj: take_stt_linear(
                t,
                &format!("{p}.attn.out.weight"),
                &format!("{p}.attn.out.bias"),
                d_model,
                d_model,
            )?,
            ffn_ln: take_stt_ln(
                t,
                &[&format!("{p}.mlp_ln.weight")],
                &[&format!("{p}.mlp_ln.bias")],
                d_model,
            )?,
            fc1: take_stt_linear(
                t,
                &format!("{p}.mlp.0.weight"),
                &format!("{p}.mlp.0.bias"),
                d_model,
                d_ff,
            )?,
            fc2: take_stt_linear(
                t,
                &format!("{p}.mlp.2.weight"),
                &format!("{p}.mlp.2.bias"),
                d_ff,
                d_model,
            )?,
        });
    }
    let enc_ln_post = take_stt_ln(
        t,
        &["encoder.ln_post.weight"],
        &["encoder.ln_post.bias"],
        d_model,
    )?;

    let token_embd = take_2d(
        t,
        &["decoder.token_embedding.weight", "token_embd.weight"],
        d_model,
        vocab_size,
    )?;
    let dec_pos_embd = take_2d(
        t,
        &["decoder.positional_embedding", "decoder.pos_embd.weight"],
        d_model,
        max_target_positions,
    )?;

    let mut decoder_layers = Vec::with_capacity(n_decoder_layers);
    for i in 0..n_decoder_layers {
        let p = format!("decoder.blocks.{i}");
        decoder_layers.push(SttDecoderLayerWeights {
            self_attn_ln: take_stt_ln(
                t,
                &[&format!("{p}.attn_ln.weight")],
                &[&format!("{p}.attn_ln.bias")],
                d_model,
            )?,
            self_q_proj: take_stt_linear(
                t,
                &format!("{p}.attn.query.weight"),
                &format!("{p}.attn.query.bias"),
                d_model,
                d_model,
            )?,
            self_k_proj: take_stt_linear(
                t,
                &format!("{p}.attn.key.weight"),
                &format!("{p}.attn.key.bias"),
                d_model,
                d_model,
            )?,
            self_v_proj: take_stt_linear(
                t,
                &format!("{p}.attn.value.weight"),
                &format!("{p}.attn.value.bias"),
                d_model,
                d_model,
            )?,
            self_o_proj: take_stt_linear(
                t,
                &format!("{p}.attn.out.weight"),
                &format!("{p}.attn.out.bias"),
                d_model,
                d_model,
            )?,
            cross_attn_ln: take_stt_ln(
                t,
                &[&format!("{p}.cross_attn_ln.weight")],
                &[&format!("{p}.cross_attn_ln.bias")],
                d_model,
            )?,
            cross_q_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.query.weight"),
                &format!("{p}.cross_attn.query.bias"),
                d_model,
                d_model,
            )?,
            cross_k_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.key.weight"),
                &format!("{p}.cross_attn.key.bias"),
                d_model,
                d_model,
            )?,
            cross_v_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.value.weight"),
                &format!("{p}.cross_attn.value.bias"),
                d_model,
                d_model,
            )?,
            cross_o_proj: take_stt_linear(
                t,
                &format!("{p}.cross_attn.out.weight"),
                &format!("{p}.cross_attn.out.bias"),
                d_model,
                d_model,
            )?,
            ffn_ln: take_stt_ln(
                t,
                &[&format!("{p}.mlp_ln.weight")],
                &[&format!("{p}.mlp_ln.bias")],
                d_model,
            )?,
            fc1: take_stt_linear(
                t,
                &format!("{p}.mlp.0.weight"),
                &format!("{p}.mlp.0.bias"),
                d_model,
                d_ff,
            )?,
            fc2: take_stt_linear(
                t,
                &format!("{p}.mlp.2.weight"),
                &format!("{p}.mlp.2.bias"),
                d_ff,
                d_model,
            )?,
        });
    }
    let dec_ln_post = take_stt_ln(
        t,
        &["decoder.ln.weight", "decoder.ln_post.weight"],
        &["decoder.ln.bias", "decoder.ln_post.bias"],
        d_model,
    )?;

    let weights = SttWeights {
        config,
        conv1,
        conv2,
        enc_pos_embd,
        encoder_layers,
        enc_ln_post,
        token_embd,
        dec_pos_embd,
        decoder_layers,
        dec_ln_post,
        vocab_pieces,
    };
    weights.validate()?;
    Ok(weights)
}

// ---------------------------------------------------------------------------
// TTS GGUF Helpers & Public Loader
// ---------------------------------------------------------------------------

fn parse_tts_activation(
    meta: &HashMap<String, Value>,
    keys: &[&str],
    has_snake_tensor: bool,
) -> Result<TtsActivation> {
    match meta_str(meta, keys) {
        Some("silu") => Ok(TtsActivation::Silu),
        Some("snake") => Ok(TtsActivation::Snake),
        Some(other) => Err(invalid(format!(
            "unsupported TTS activation '{other}' for metadata key '{}'",
            keys[0]
        ))),
        None => Ok(if has_snake_tensor {
            TtsActivation::Snake
        } else {
            TtsActivation::Silu
        }),
    }
}

fn take_tts_conv1d(
    meta: &HashMap<String, Value>,
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    expected_in_c: Option<usize>,
    expected_out_c: Option<usize>,
) -> Result<TtsConv1dWeights> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let (name, dims, weight) = take_tensor(tensors, &[&w_name])?;
    if dims.len() != 3 {
        return Err(invalid(format!(
            "tensor '{name}' must be 3D [kernel_size, in_channels, out_channels], got dims={dims:?}"
        )));
    }
    let (kernel_size, in_channels, out_channels) = (dims[0], dims[1], dims[2]);
    if let Some(exp_in) = expected_in_c
        && in_channels != exp_in
    {
        return Err(invalid(format!(
            "tensor '{name}' in_channels mismatch: expected {exp_in}, got {in_channels}"
        )));
    }
    if let Some(exp_out) = expected_out_c
        && out_channels != exp_out
    {
        return Err(invalid(format!(
            "tensor '{name}' out_channels mismatch: expected {exp_out}, got {out_channels}"
        )));
    }
    let bias = take_1d(tensors, &[&b_name], out_channels)?;

    let stride = meta_usize(meta, &[&format!("{prefix}.stride")])?.unwrap_or(1);
    let dilation = meta_usize(meta, &[&format!("{prefix}.dilation")])?.unwrap_or(1);
    let default_pad = (dilation * kernel_size.saturating_sub(1)) / 2;
    let padding = meta_usize(meta, &[&format!("{prefix}.padding")])?.unwrap_or(default_pad);

    Ok(TtsConv1dWeights {
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        weight,
        bias,
    })
}

fn take_tts_conv_transpose1d(
    meta: &HashMap<String, Value>,
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    expected_in_c: usize,
) -> Result<TtsConvTranspose1dWeights> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let (name, dims, weight) = take_tensor(tensors, &[&w_name])?;
    if dims.len() != 3 {
        return Err(invalid(format!(
            "tensor '{name}' must be 3D [kernel_size, out_channels, in_channels], got dims={dims:?}"
        )));
    }
    let (kernel_size, out_channels, in_channels) = (dims[0], dims[1], dims[2]);
    if in_channels != expected_in_c {
        return Err(invalid(format!(
            "tensor '{name}' in_channels mismatch: expected {expected_in_c}, got {in_channels}"
        )));
    }
    let bias = take_1d(tensors, &[&b_name], out_channels)?;

    let default_stride = (kernel_size / 2).max(1);
    let stride = meta_usize(meta, &[&format!("{prefix}.stride")])?.unwrap_or(default_stride);
    let default_pad = kernel_size.saturating_sub(stride) / 2;
    let padding = meta_usize(meta, &[&format!("{prefix}.padding")])?.unwrap_or(default_pad);

    Ok(TtsConvTranspose1dWeights {
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        weight,
        bias,
    })
}

fn take_tts_res_block(
    meta: &HashMap<String, Value>,
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    channels: usize,
) -> Result<TtsResidualBlockWeights> {
    let a1_name = format!("{prefix}.snake_alpha1");
    let a2_name = format!("{prefix}.snake_alpha2");
    let has_snake = tensors.contains_key(&a1_name) || tensors.contains_key(&a2_name);
    let activation = parse_tts_activation(
        meta,
        &[&format!("{prefix}.activation")],
        has_snake,
    )?;

    let (snake_alpha1, snake_alpha2) = match activation {
        TtsActivation::Silu => (Vec::new(), Vec::new()),
        TtsActivation::Snake => (
            take_1d(tensors, &[&a1_name], channels)?,
            take_1d(tensors, &[&a2_name], channels)?,
        ),
    };
    let conv1 = take_tts_conv1d(
        meta,
        tensors,
        &format!("{prefix}.conv1"),
        Some(channels),
        Some(channels),
    )?;
    let conv2 = take_tts_conv1d(
        meta,
        tensors,
        &format!("{prefix}.conv2"),
        Some(channels),
        Some(channels),
    )?;

    Ok(TtsResidualBlockWeights {
        channels,
        activation,
        snake_alpha1,
        conv1,
        snake_alpha2,
        conv2,
    })
}

/// Loads acoustic + neural vocoder Text-to-Speech weights (Kokoro / HiFi-GAN-style) from a GGUF file.
pub fn load_tts_weights_from_gguf(path: &Path) -> Result<TtsWeights> {
    let mut gguf = Gguf::open(path, true)?;
    let meta = &gguf.metadata;
    let arch = meta_str(meta, &["general.architecture"]).unwrap_or("kokoro");

    let key = |suffix: &str| format!("{arch}.{suffix}");
    let kkey = |suffix: &str| format!("kokoro.{suffix}");

    let tok_dims = gguf.tensors.get("token_embd.weight").map(|t| t.dims.clone());
    let voice_dims = gguf.tensors.get("voice_embd.weight").map(|t| t.dims.clone());
    let out_conv_dims = gguf
        .tensors
        .get("acoustic.out_conv.weight")
        .map(|t| t.dims.clone());

    let sample_rate_hz =
        meta_u32(meta, &[&key("sample_rate"), &kkey("sample_rate")])?.unwrap_or(24_000);
    let d_acoustic = meta_usize(meta, &[&key("d_acoustic"), &kkey("d_acoustic")])?
        .or_else(|| tok_dims.as_ref().and_then(|d| d.first().copied()))
        .ok_or_else(|| invalid(format!("missing metadata '{arch}.d_acoustic'")))?;
    let vocab_size = meta_usize(meta, &[&key("vocab_size"), &kkey("vocab_size")])?
        .or_else(|| tok_dims.as_ref().and_then(|d| d.get(1).copied()))
        .ok_or_else(|| invalid(format!("missing metadata '{arch}.vocab_size'")))?;
    let n_voices = meta_usize(meta, &[&key("n_voices"), &kkey("n_voices")])?
        .or_else(|| voice_dims.as_ref().and_then(|d| d.get(1).copied()))
        .ok_or_else(|| invalid(format!("missing metadata '{arch}.n_voices'")))?;
    let mel_channels = meta_usize(meta, &[&key("mel_channels"), &kkey("mel_channels")])?
        .or_else(|| out_conv_dims.as_ref().and_then(|d| d.get(2).copied()))
        .ok_or_else(|| invalid(format!("missing metadata '{arch}.mel_channels'")))?;
    let base_frames_per_token = meta_usize(
        meta,
        &[
            &key("base_frames_per_token"),
            &kkey("base_frames_per_token"),
        ],
    )?
    .unwrap_or(4);
    let chunk_samples =
        meta_usize(meta, &[&key("chunk_samples"), &kkey("chunk_samples")])?.unwrap_or(4_800);
    let stream_channel_capacity = meta_usize(
        meta,
        &[
            &key("stream_channel_capacity"),
            &kkey("stream_channel_capacity"),
        ],
    )?
    .unwrap_or(8);

    let voice_names = meta_strings(meta, &[&key("voice_names"), &kkey("voice_names")]);

    let acoustic_block_count = meta_usize(
        meta,
        &[
            &key("acoustic.block_count"),
            &kkey("acoustic.block_count"),
        ],
    )?
    .ok_or_else(|| invalid(format!("missing metadata '{arch}.acoustic.block_count'")))?;
    let vocoder_stage_count = meta_usize(
        meta,
        &[
            &key("vocoder.stage_count"),
            &kkey("vocoder.stage_count"),
        ],
    )?
    .ok_or_else(|| invalid(format!("missing metadata '{arch}.vocoder.stage_count'")))?;

    let config = TtsConfig {
        sample_rate_hz,
        vocab_size,
        n_voices,
        d_acoustic,
        mel_channels,
        base_frames_per_token,
        chunk_samples,
        stream_channel_capacity,
    };

    let t = &mut gguf.tensors;
    let token_embd = take_2d(t, &["token_embd.weight"], d_acoustic, vocab_size)?;
    let voice_embd = take_2d(t, &["voice_embd.weight"], d_acoustic, n_voices)?;

    let acoustic_in_conv = take_tts_conv1d(
        meta,
        t,
        "acoustic.in_conv",
        Some(d_acoustic),
        Some(d_acoustic),
    )?;
    let mut acoustic_blocks = Vec::with_capacity(acoustic_block_count);
    for i in 0..acoustic_block_count {
        acoustic_blocks.push(take_tts_res_block(
            meta,
            t,
            &format!("acoustic.blocks.{i}"),
            d_acoustic,
        )?);
    }
    let acoustic_out_conv = take_tts_conv1d(
        meta,
        t,
        "acoustic.out_conv",
        Some(d_acoustic),
        Some(mel_channels),
    )?;

    let vocoder_conv_pre = take_tts_conv1d(
        meta,
        t,
        "vocoder.conv_pre",
        Some(mel_channels),
        None,
    )?;
    let mut cur_ch = vocoder_conv_pre.out_channels;

    let mut vocoder_stages = Vec::with_capacity(vocoder_stage_count);
    for s in 0..vocoder_stage_count {
        let sp = format!("vocoder.stages.{s}");
        let snake_name = format!("{sp}.snake_alpha");
        let stage_act = parse_tts_activation(
            meta,
            &[&format!("{sp}.activation")],
            t.contains_key(&snake_name),
        )?;
        let snake_alpha = match stage_act {
            TtsActivation::Silu => Vec::new(),
            TtsActivation::Snake => take_1d(t, &[&snake_name], cur_ch)?,
        };
        let upsample = take_tts_conv_transpose1d(meta, t, &format!("{sp}.upsample"), cur_ch)?;
        cur_ch = upsample.out_channels;

        let res_block_count = meta_usize(meta, &[&format!("{sp}.res_block_count")])?
            .ok_or_else(|| invalid(format!("missing metadata '{sp}.res_block_count'")))?;
        let mut res_blocks = Vec::with_capacity(res_block_count);
        for r in 0..res_block_count {
            res_blocks.push(take_tts_res_block(
                meta,
                t,
                &format!("{sp}.res_blocks.{r}"),
                cur_ch,
            )?);
        }
        vocoder_stages.push(TtsUpsampleStageWeights {
            activation: stage_act,
            snake_alpha,
            upsample,
            res_blocks,
        });
    }

    let vocoder_post_activation = parse_tts_activation(
        meta,
        &[
            &key("vocoder.post_activation"),
            &kkey("vocoder.post_activation"),
        ],
        t.contains_key("vocoder.post.snake_alpha"),
    )?;
    let vocoder_post_snake_alpha = match vocoder_post_activation {
        TtsActivation::Silu => Vec::new(),
        TtsActivation::Snake => take_1d(t, &["vocoder.post.snake_alpha"], cur_ch)?,
    };
    let vocoder_conv_post = take_tts_conv1d(
        meta,
        t,
        "vocoder.conv_post",
        Some(cur_ch),
        Some(1),
    )?;

    let weights = TtsWeights {
        config,
        token_embd,
        voice_embd,
        voice_names,
        acoustic_in_conv,
        acoustic_blocks,
        acoustic_out_conv,
        vocoder_conv_pre,
        vocoder_stages,
        vocoder_post_activation,
        vocoder_post_snake_alpha,
        vocoder_conv_post,
    };
    weights.validate()?;
    Ok(weights)
}
