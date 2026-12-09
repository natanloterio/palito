//! OpenAI-compatible `POST /v1/embeddings` endpoint.
//!
//! Supports string, string-batch, token-array, and token-array-batch inputs,
//! `"float"` and zero-dependency RFC-4648 `"base64"` encodings, and Matryoshka
//! `dimensions` prefix truncation with L2 re-normalization.

use super::worker::ModelReport;
use palito::backend::l2_normalize;
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Deserialize)]
pub struct EmbeddingsRequest {
    pub model: Option<String>,
    pub input: Option<Value>,
    pub encoding_format: Option<String>,
    pub dimensions: Option<usize>,
    #[allow(dead_code)]
    pub user: Option<String>,
}

pub struct PreparedEmbeddings {
    pub model: Arc<str>,
    pub inputs: Vec<Vec<i32>>,
    pub prompt_tokens: usize,
    pub encoding: EncodingFormat,
    pub dimensions: Option<usize>,
}

impl EmbeddingsRequest {
    pub fn prepare(
        &self,
        default_model: &Arc<str>,
        report: &ModelReport,
    ) -> Result<PreparedEmbeddings, String> {
        let model: Arc<str> = match self.model.as_deref().map(str::trim) {
            Some("") => return Err("model must not be empty".into()),
            Some(name) => Arc::from(name),
            None => default_model.clone(),
        };
        let encoding = match self.encoding_format.as_deref() {
            None | Some("float") => EncodingFormat::Float,
            Some("base64") => EncodingFormat::Base64,
            Some(other) => {
                return Err(format!(
                    "unsupported encoding_format {other:?} (expected \"float\" or \"base64\")"
                ));
            }
        };
        if self.dimensions == Some(0) {
            return Err("dimensions must be greater than 0".into());
        }
        let raw_input = self
            .input
            .as_ref()
            .filter(|v| !v.is_null())
            .ok_or("input is required")?;
        let inputs = parse_inputs(raw_input, report)?;
        let prompt_tokens = inputs.iter().map(Vec::len).sum();
        Ok(PreparedEmbeddings {
            model,
            inputs,
            prompt_tokens,
            encoding,
            dimensions: self.dimensions,
        })
    }
}

fn parse_inputs(input: &Value, report: &ModelReport) -> Result<Vec<Vec<i32>>, String> {
    let context = report.context_tokens as usize;
    let vocab = report.vocab_tokens;
    let tokenize_one = |text: &str| -> Result<Vec<i32>, String> {
        if text.is_empty() {
            return Err("input must not be empty".into());
        }
        let ids = report
            .tokenizer
            .tokenize(text)
            .map_err(|e| e.to_string())?;
        if ids.is_empty() {
            return Err("input tokenized to zero tokens".into());
        }
        if ids.len() > context {
            return Err(format!(
                "input of {} tokens exceeds the {context}-token context",
                ids.len()
            ));
        }
        Ok(ids)
    };
    let parse_token_array = |items: &[Value]| -> Result<Vec<i32>, String> {
        if items.is_empty() {
            return Err("token array in input must not be empty".into());
        }
        if items.len() > context {
            return Err(format!(
                "input of {} tokens exceeds the {context}-token context",
                items.len()
            ));
        }
        let mut ids = Vec::with_capacity(items.len());
        for item in items {
            let id = item
                .as_i64()
                .ok_or("token IDs must be integers")?;
            let id_i32 = i32::try_from(id).map_err(|_| "token ID out of range")?;
            if id_i32 < 0 || (id_i32 as u32) >= vocab {
                return Err(format!(
                    "token ID {id} is outside vocabulary 0..{vocab}"
                ));
            }
            ids.push(id_i32);
        }
        Ok(ids)
    };

    match input {
        Value::String(text) => Ok(vec![tokenize_one(text)?]),
        Value::Array(items) => {
            if items.is_empty() {
                return Err("input array must not be empty".into());
            }
            if items.iter().all(Value::is_string) {
                items
                    .iter()
                    .map(|v| tokenize_one(v.as_str().unwrap_or_default()))
                    .collect()
            } else if items.iter().all(|v| v.as_i64().is_some()) {
                Ok(vec![parse_token_array(items)?])
            } else if items.iter().all(Value::is_array) {
                items
                    .iter()
                    .map(|v| parse_token_array(v.as_array().unwrap()))
                    .collect()
            } else {
                Err(
                    "input array must contain strings, integers, or arrays of integers".into(),
                )
            }
        }
        _ => Err("input must be a string, array of strings, or array of token IDs".into()),
    }
}

pub fn build_response(
    prepared: &PreparedEmbeddings,
    mut vectors: Vec<Vec<f32>>,
) -> Result<Value, String> {
    if let Some(dims) = prepared.dimensions {
        for vec in &mut vectors {
            if dims > vec.len() {
                return Err(format!(
                    "dimensions ({dims}) exceeds model embedding size ({})",
                    vec.len()
                ));
            }
            if dims < vec.len() {
                vec.truncate(dims);
                l2_normalize(vec);
            }
        }
    }
    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, vec)| {
            let embedding = match prepared.encoding {
                EncodingFormat::Float => json!(vec),
                EncodingFormat::Base64 => Value::String(encode_f32_le_base64(&vec)),
            };
            json!({
                "object": "embedding",
                "index": index,
                "embedding": embedding,
            })
        })
        .collect();
    Ok(json!({
        "object": "list",
        "data": data,
        "model": &*prepared.model,
        "usage": {
            "prompt_tokens": prepared.prompt_tokens,
            "total_tokens": prepared.prompt_tokens,
        }
    }))
}

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes `bytes` using standard RFC-4648 Base64 with `=` padding.
pub fn encode_base64(bytes: &[u8]) -> String {
    let out_len = bytes.len().div_ceil(3) * 4;
    let mut out = Vec::with_capacity(out_len);
    let mut chunks = bytes.chunks_exact(3);
    for c in &mut chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        out.push(BASE64_ALPHABET[((n >> 18) & 0x3F) as usize]);
        out.push(BASE64_ALPHABET[((n >> 12) & 0x3F) as usize]);
        out.push(BASE64_ALPHABET[((n >> 6) & 0x3F) as usize]);
        out.push(BASE64_ALPHABET[(n & 0x3F) as usize]);
    }
    match chunks.remainder() {
        [b0] => {
            let n = u32::from(*b0) << 16;
            out.push(BASE64_ALPHABET[((n >> 18) & 0x3F) as usize]);
            out.push(BASE64_ALPHABET[((n >> 12) & 0x3F) as usize]);
            out.push(b'=');
            out.push(b'=');
        }
        [b0, b1] => {
            let n = (u32::from(*b0) << 16) | (u32::from(*b1) << 8);
            out.push(BASE64_ALPHABET[((n >> 18) & 0x3F) as usize]);
            out.push(BASE64_ALPHABET[((n >> 12) & 0x3F) as usize]);
            out.push(BASE64_ALPHABET[((n >> 6) & 0x3F) as usize]);
            out.push(b'=');
        }
        _ => {}
    }
    // SAFETY: every byte in `out` comes from ASCII `BASE64_ALPHABET` or `b'='`.
    String::from_utf8(out).expect("base64 output is ASCII")
}

/// Encodes `floats` as little-endian IEEE-754 `f32` bytes in RFC-4648 Base64.
pub fn encode_f32_le_base64(floats: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for &f in floats {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    encode_base64(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_base64(s: &str) -> Vec<u8> {
        let val = |b: u8| -> u8 {
            match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => panic!("bad b64 char"),
            }
        };
        let mut out = Vec::new();
        for chunk in s.as_bytes().chunks_exact(4) {
            let c0 = val(chunk[0]);
            let c1 = val(chunk[1]);
            out.push((c0 << 2) | (c1 >> 4));
            if chunk[2] != b'=' {
                let c2 = val(chunk[2]);
                out.push((c1 << 4) | (c2 >> 2));
                if chunk[3] != b'=' {
                    let c3 = val(chunk[3]);
                    out.push((c2 << 6) | c3);
                }
            }
        }
        out
    }

    #[test]
    fn rfc4648_vectors_and_f32_le_roundtrip() {
        for (plain, expected) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(encode_base64(plain.as_bytes()), expected);
        }
        let sample = [1.0f32, -0.5, 0.25, 0.0, 3.125];
        let encoded = encode_f32_le_base64(&sample);
        let raw = decode_base64(&encoded);
        let decoded: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(decoded, sample);
    }

    #[test]
    fn matryoshka_truncation_renormalizes_and_rejects_oversize() {
        let prepared = PreparedEmbeddings {
            model: Arc::from("m"),
            inputs: vec![vec![1, 2]],
            prompt_tokens: 2,
            encoding: EncodingFormat::Float,
            dimensions: Some(2),
        };
        let resp = build_response(&prepared, vec![vec![0.6, 0.0, 0.8]]).unwrap();
        let emb: Vec<f32> = resp["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(emb.len(), 2);
        assert!((emb[0] - 1.0).abs() < 1e-6 && emb[1].abs() < 1e-6);

        let too_big = PreparedEmbeddings {
            dimensions: Some(4),
            ..prepared
        };
        assert!(build_response(&too_big, vec![vec![0.6, 0.0, 0.8]]).is_err());
    }
}
