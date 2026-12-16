//! Whisper byte-level BPE tokenizer and special/timestamp token handling.
//!
//! Decodes token ID sequences emitted by Whisper/Moonshine-style encoder-decoder STT engines
//! (`CpuSttEngine` / `CudaSttEngine`) using the GGUF vocabulary table (`tokenizer.ggml.tokens`),
//! stripping special control tokens (`<|startoftranscript|>`, `<|endoftext|>`, `<|transcribe|>`,
//! `<|notimestamps|>`, language tags, etc.) and suppressing/filtering timestamp tokens
//! (`<|0.00|>` .. `<|30.00|>`).

use std::{collections::HashMap, path::Path};

use crate::{
    Error, Result,
    gguf::{Gguf, Value},
};

/// Canonical Whisper special token strings.
pub const TOKEN_SOT: &str = "<|startoftranscript|>";
pub const TOKEN_EOT: &str = "<|endoftext|>";
pub const TOKEN_TRANSCRIBE: &str = "<|transcribe|>";
pub const TOKEN_TRANSLATE: &str = "<|translate|>";
pub const TOKEN_NOTIMESTAMPS: &str = "<|notimestamps|>";
pub const TOKEN_NOSPEECH: &str = "<|nospeech|>";
pub const TOKEN_TIMESTAMP_BEGIN: &str = "<|0.00|>";

/// Builds the GPT-2 / Whisper byte-level BPE Unicode-char -> raw-byte lookup table.
///
/// Printable bytes in `33..=126`, `161..=172`, and `174..=255` map to themselves;
/// all other 68 bytes (`0..=32`, `127..=160`, `173`) map sequentially to `U+0100..=U+0143`
/// (e.g., `'Ġ'` `U+0120` -> `0x20` ASCII space, `'Ċ'` `U+010A` -> `0x0A` newline).
fn build_byte_decoder() -> HashMap<char, u8> {
    let mut map = HashMap::with_capacity(256);
    let mut extra = 256u32;
    for byte in 0u8..=255u8 {
        let code = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
            u32::from(byte)
        } else {
            let c = extra;
            extra += 1;
            c
        };
        let ch = char::from_u32(code).expect("GPT-2 byte alphabet is valid Unicode");
        map.insert(ch, byte);
    }
    map
}

/// Returns `true` if `piece` has the Whisper special-token envelope `<|...|>`.
pub fn is_whisper_special_piece(piece: &str) -> bool {
    piece.len() > 4 && piece.starts_with("<|") && piece.ends_with("|>")
}

/// Returns `true` if `piece` is a Whisper timestamp token such as `<|0.00|>` or `<|12.34|>`.
pub fn is_whisper_timestamp_piece(piece: &str) -> bool {
    let Some(inner) = piece
        .strip_prefix("<|")
        .and_then(|s| s.strip_suffix("|>"))
    else {
        return false;
    };
    let Some((secs, frac)) = inner.split_once('.') else {
        return false;
    };
    !secs.is_empty()
        && !frac.is_empty()
        && secs.bytes().all(|b| b.is_ascii_digit())
        && frac.bytes().all(|b| b.is_ascii_digit())
}

/// Parses a GGUF byte-fallback token of the form `<0xHH>` into its raw byte.
fn parse_hex_byte_token(piece: &str) -> Option<u8> {
    let hex = piece
        .strip_prefix("<0x")
        .and_then(|s| s.strip_suffix('>'))?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Offline Whisper byte-level BPE tokenizer backed by a GGUF vocabulary table.
#[derive(Clone, Debug)]
pub struct WhisperTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    sot_id: Option<u32>,
    eot_id: Option<u32>,
    transcribe_id: Option<u32>,
    translate_id: Option<u32>,
    notimestamps_id: Option<u32>,
    nospeech_id: Option<u32>,
    timestamp_begin: Option<u32>,
    byte_decoder: HashMap<char, u8>,
}

impl WhisperTokenizer {
    /// Canonical Whisper multilingual `<|endoftext|>` (EOT) token ID.
    pub const EOT: u32 = 50_257;
    /// Canonical Whisper multilingual `<|startoftranscript|>` (SOT) token ID.
    pub const SOT: u32 = 50_258;
    /// Canonical Whisper multilingual first timestamp token ID (`<|0.00|>`).
    pub const TIMESTAMP_BEGIN: u32 = 50_364;

    /// Constructs a [`WhisperTokenizer`] from a GGUF vocabulary piece table (`token_id -> piece`).
    pub fn from_vocab(vocab: Vec<String>) -> Result<Self> {
        if vocab.is_empty() {
            return Err(Error::Invalid(
                "WhisperTokenizer requires a non-empty vocabulary".into(),
            ));
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut first_timestamp_id: Option<u32> = None;

        for (idx, piece) in vocab.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| {
                Error::Invalid(format!("WhisperTokenizer vocab index {idx} exceeds u32::MAX"))
            })?;
            token_to_id.entry(piece.clone()).or_insert(id);
            if first_timestamp_id.is_none() && is_whisper_timestamp_piece(piece) {
                first_timestamp_id = Some(id);
            }
        }

        let sot_id = token_to_id.get(TOKEN_SOT).copied();
        let eot_id = token_to_id.get(TOKEN_EOT).copied();
        let transcribe_id = token_to_id.get(TOKEN_TRANSCRIBE).copied();
        let translate_id = token_to_id.get(TOKEN_TRANSLATE).copied();
        let notimestamps_id = token_to_id.get(TOKEN_NOTIMESTAMPS).copied();
        let nospeech_id = token_to_id.get(TOKEN_NOSPEECH).copied();
        let timestamp_begin = token_to_id
            .get(TOKEN_TIMESTAMP_BEGIN)
            .copied()
            .or(first_timestamp_id);

        Ok(Self {
            vocab,
            token_to_id,
            sot_id,
            eot_id,
            transcribe_id,
            translate_id,
            notimestamps_id,
            nospeech_id,
            timestamp_begin,
            byte_decoder: build_byte_decoder(),
        })
    }

    /// Extracts the vocabulary table from GGUF metadata (`tokenizer.ggml.tokens`).
    pub(crate) fn from_gguf_metadata(meta: &HashMap<String, Value>) -> Result<Self> {
        for key in ["tokenizer.ggml.tokens", "whisper.tokenizer.tokens"] {
            if let Some(Value::Strings(tokens)) = meta.get(key) {
                return Self::from_vocab(tokens.clone());
            }
        }
        Err(Error::Invalid(
            "WhisperTokenizer: missing tokenizer.ggml.tokens in GGUF metadata".into(),
        ))
    }

    /// Loads the Whisper vocabulary directly from a GGUF file header without loading weights.
    pub fn from_gguf_path(path: impl AsRef<Path>) -> Result<Self> {
        let meta = Gguf::read_metadata(path.as_ref())?;
        Self::from_gguf_metadata(&meta)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.token_to_id.get(piece).copied()
    }

    pub fn piece(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(String::as_str)
    }

    pub fn sot_id(&self) -> Option<u32> {
        self.sot_id
    }

    pub fn eot_id(&self) -> Option<u32> {
        self.eot_id
    }

    pub fn transcribe_id(&self) -> Option<u32> {
        self.transcribe_id
    }

    pub fn translate_id(&self) -> Option<u32> {
        self.translate_id
    }

    pub fn notimestamps_id(&self) -> Option<u32> {
        self.notimestamps_id
    }

    pub fn nospeech_id(&self) -> Option<u32> {
        self.nospeech_id
    }

    pub fn timestamp_begin(&self) -> Option<u32> {
        self.timestamp_begin
    }

    /// Returns `true` if `id` is a Whisper timestamp token (`<|0.00|>`, `<|0.02|>`, ...).
    pub fn is_timestamp_token(&self, id: u32) -> bool {
        if let Some(piece) = self.piece(id) {
            return is_whisper_timestamp_piece(piece);
        }
        self.timestamp_begin
            .map_or(id >= Self::TIMESTAMP_BEGIN, |tb| id >= tb)
    }

    /// Returns `true` if `id` is any Whisper special token (`<|...|>`, including SOT/EOT/timestamps).
    pub fn is_special_token(&self, id: u32) -> bool {
        if Some(id) == self.sot_id
            || Some(id) == self.eot_id
            || Some(id) == self.transcribe_id
            || Some(id) == self.translate_id
            || Some(id) == self.notimestamps_id
            || Some(id) == self.nospeech_id
        {
            return true;
        }
        if let Some(piece) = self.piece(id) {
            return is_whisper_special_piece(piece);
        }
        id >= Self::EOT
    }

    /// Builds the Whisper decoder prompt prefix:
    /// `[<|startoftranscript|>, <|lang|>?, <|transcribe|>/<|translate|>?, <|notimestamps|>?]`.
    pub fn initial_prompt_tokens(
        &self,
        language: Option<&str>,
        task_transcribe: bool,
        no_timestamps: bool,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(4);
        if let Some(sot) = self.sot_id {
            out.push(sot);
        }
        if let Some(lang) = language {
            let tag = format!("<|{lang}|>");
            if let Some(id) = self.token_id(&tag) {
                out.push(id);
            }
        }
        let task_id = if task_transcribe {
            self.transcribe_id
        } else {
            self.translate_id
        };
        if let Some(id) = task_id {
            out.push(id);
        }
        if no_timestamps
            && let Some(id) = self.notimestamps_id
        {
            out.push(id);
        }
        out
    }

    /// Masks all timestamp token logits to `-inf` in-place to suppress timestamp generation.
    pub fn suppress_timestamp_logits(&self, logits: &mut [f32]) {
        for (idx, logit) in logits.iter_mut().enumerate() {
            if let Ok(id) = u32::try_from(idx)
                && self.is_timestamp_token(id)
            {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Stops at `<|endoftext|>` and filters out all special tokens and timestamp tokens.
    pub fn filter_tokens(&self, tokens: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(tokens.len());
        for &id in tokens {
            if Some(id) == self.eot_id || (self.eot_id.is_none() && id == Self::EOT) {
                break;
            }
            if self.is_timestamp_token(id) || self.is_special_token(id) {
                continue;
            }
            out.push(id);
        }
        out
    }

    /// Decodes a sequence of Whisper token IDs into clean UTF-8 text:
    /// stops at `<|endoftext|>`, strips special & timestamp tokens, and performs byte-level BPE decoding.
    pub fn decode(&self, tokens: &[u32]) -> String {
        self.decode_with_options(tokens, true, true)
    }

    /// Convenience wrapper accepting `i32` token IDs (e.g., from [`crate::audio::SttTranscript`]).
    pub fn decode_i32(&self, tokens: &[i32]) -> String {
        let ids: Vec<u32> = tokens
            .iter()
            .filter_map(|&t| u32::try_from(t).ok())
            .collect();
        self.decode(&ids)
    }

    /// Decodes token IDs with explicit control over skipping special and timestamp tokens.
    pub fn decode_with_options(
        &self,
        tokens: &[u32],
        skip_special: bool,
        skip_timestamps: bool,
    ) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        let mut utf8_buf = [0u8; 4];

        for &id in tokens {
            if skip_special && (Some(id) == self.eot_id || (self.eot_id.is_none() && id == Self::EOT))
            {
                break;
            }
            let is_ts = self.is_timestamp_token(id);
            if skip_timestamps && is_ts {
                continue;
            }
            if skip_special && self.is_special_token(id) {
                continue;
            }

            let Some(piece) = self.piece(id) else {
                continue;
            };

            if is_whisper_special_piece(piece) {
                bytes.extend_from_slice(piece.as_bytes());
                continue;
            }

            if let Some(raw) = parse_hex_byte_token(piece) {
                bytes.push(raw);
                continue;
            }

            for ch in piece.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes.push(b);
                } else {
                    bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                }
            }
        }

        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}
