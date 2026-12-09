use super::{Segmenter, Tokenizer, invalid};
use crate::{Result, gguf::Value};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrependScheme {
    Never,
    First,
    Always,
}

pub(super) struct Gemma4Bpe {
    vocab: HashMap<String, i32>,
    bytes: [i32; 256],
    merges: HashMap<(i32, i32), (usize, i32)>,
    prepend_scheme: PrependScheme,
}

struct Node {
    id: Option<i32>,
    start: usize,
    end: usize,
    previous: Option<usize>,
    next: Option<usize>,
    active: bool,
}

impl Gemma4Bpe {
    pub(super) fn from_metadata(
        metadata: &HashMap<String, Value>,
        tokens: &[String],
        types: &[u64],
        bos: Option<i32>,
        eos: Option<i32>,
        unused: Vec<bool>,
    ) -> Result<Tokenizer> {
        let prepend_scheme = match metadata.get("tokenizer.ggml.metaspace.prepend_scheme") {
            None => {
                if matches!(
                    metadata.get("tokenizer.ggml.add_space_prefix"),
                    Some(Value::Bool(true))
                ) {
                    PrependScheme::First
                } else {
                    PrependScheme::Never
                }
            }
            Some(Value::Text(s)) if s == "never" => PrependScheme::Never,
            Some(Value::Text(s)) if s == "first" => PrependScheme::First,
            Some(Value::Text(s)) if s == "always" => PrependScheme::Always,
            _ => return Err(invalid("invalid tokenizer.ggml.metaspace.prepend_scheme")),
        };

        let mut seen = HashMap::with_capacity(tokens.len());
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut bytes = [-1i32; 256];
        let mut special = Vec::new();
        let mut decoded = Vec::with_capacity(tokens.len());

        for (index, (token, &kind)) in tokens.iter().zip(types).enumerate() {
            let id = i32::try_from(index).map_err(invalid)?;
            if token.is_empty() || seen.insert(token.as_str(), id).is_some() {
                return Err(invalid("empty or duplicate vocabulary token"));
            }
            let piece = match kind {
                1 => {
                    vocab.insert(token.clone(), id);
                    Some(token.replace('\u{2581}', " ").into_bytes())
                }
                2 | 5 => None,
                3 | 4 => {
                    special.push((token.clone(), id));
                    (kind == 4
                        && !matches!(
                            token.as_str(),
                            "<end_of_turn>" | "<turn|>" | "<|tool_response>"
                        ))
                    .then(|| token.as_bytes().to_vec())
                }
                6 => {
                    let byte = token
                        .strip_prefix("<0x")
                        .and_then(|s| s.strip_suffix('>'))
                        .filter(|s| s.len() == 2)
                        .and_then(|s| u8::from_str_radix(s, 16).ok())
                        .filter(|&b| bytes[b as usize] == -1)
                        .ok_or_else(|| invalid("invalid or duplicate Gemma4 byte token"))?;
                    bytes[byte as usize] = id;
                    Some(vec![byte])
                }
                _ => return Err(invalid(format!("unsupported Gemma4 token type {kind}"))),
            };
            decoded.push(piece);
        }
        if bytes.contains(&-1) {
            return Err(invalid("Gemma4 BPE requires all 256 <0xXX> byte tokens"));
        }

        let merge_strings = match metadata.get("tokenizer.ggml.merges") {
            Some(Value::Strings(values)) => values,
            _ => return Err(invalid("missing BPE merges")),
        };
        let mut merges = HashMap::with_capacity(merge_strings.len());
        for (rank, merge) in merge_strings.iter().enumerate() {
            let (left, right) = merge
                .split_once(' ')
                .filter(|(l, r)| !l.is_empty() && !r.is_empty() && !r.contains(' '))
                .ok_or_else(|| invalid("malformed Gemma4 BPE merge"))?;
            let id = |piece: &str| {
                vocab
                    .get(piece)
                    .copied()
                    .ok_or_else(|| invalid(format!("merge references non-normal token {piece:?}")))
            };
            let pair = (id(left)?, id(right)?);
            let merged = id(&format!("{left}{right}"))?;
            if merges.insert(pair, (rank, merged)).is_some() {
                return Err(invalid("duplicate Gemma4 BPE merge"));
            }
        }

        Ok(Tokenizer {
            segmenter: Segmenter::Gemma4Bpe(Box::new(Self {
                vocab,
                bytes,
                merges,
                prepend_scheme,
            })),
            decoded,
            unused,
            special,
            bos,
            eos,
        })
    }

    pub(super) fn encode(&self, text: &str, is_first_fragment: bool, output: &mut Vec<i32>) {
        if text.is_empty() {
            return;
        }
        let mut escaped = text.replace(' ', "\u{2581}");
        if self.prepend_scheme == PrependScheme::First
            && is_first_fragment
            && !escaped.starts_with('\u{2581}')
        {
            escaped.insert(0, '\u{2581}');
        }

        // Split on `[^\n]+|[\n]+` matching LLAMA_VOCAB_PRE_TYPE_GEMMA4.
        let mut start = 0;
        let bytes = escaped.as_bytes();
        while start < bytes.len() {
            let is_nl = bytes[start] == b'\n';
            let mut end = start + 1;
            while end < bytes.len() && (bytes[end] == b'\n') == is_nl {
                end += 1;
            }
            let chunk = &escaped[start..end];
            if self.prepend_scheme == PrependScheme::Always && !is_nl {
                let owned;
                let word = if chunk.starts_with('\u{2581}') {
                    chunk
                } else {
                    owned = format!("\u{2581}{chunk}");
                    owned.as_str()
                };
                let esc_len = '\u{2581}'.len_utf8();
                let mut pos = 0;
                while pos < word.len() {
                    let next = word[pos + esc_len..]
                        .find('\u{2581}')
                        .map_or(word.len(), |off| pos + esc_len + off);
                    self.bpe_word(&word[pos..next], false, output);
                    pos = next;
                }
            } else {
                self.bpe_word(chunk, is_nl, output);
            }
            start = end;
        }
    }

    pub(super) fn encode_fragment(&self, text: &str, output: &mut Vec<i32>) {
        if text.is_empty() {
            return;
        }
        let escaped = text.replace(' ', "\u{2581}");
        let mut start = 0;
        let bytes = escaped.as_bytes();
        while start < bytes.len() {
            let is_nl = bytes[start] == b'\n';
            let mut end = start + 1;
            while end < bytes.len() && (bytes[end] == b'\n') == is_nl {
                end += 1;
            }
            self.bpe_word(&escaped[start..end], is_nl, output);
            start = end;
        }
    }

    fn bpe_word(&self, word: &str, is_all_newlines: bool, output: &mut Vec<i32>) {
        if word.is_empty() {
            return;
        }
        // llama.cpp PR #21343: direct lookup for pure-newline runs in Gemma 4.
        if is_all_newlines && let Some(&id) = self.vocab.get(word) {
            output.push(id);
            return;
        }

        let mut nodes: Vec<Node> = word
            .char_indices()
            .enumerate()
            .map(|(idx, (start, ch))| {
                let end = start + ch.len_utf8();
                Node {
                    id: self.vocab.get(&word[start..end]).copied(),
                    start,
                    end,
                    previous: idx.checked_sub(1),
                    next: (end < word.len()).then_some(idx + 1),
                    active: true,
                }
            })
            .collect();

        let mut candidates = BinaryHeap::new();
        let enqueue = |left: usize, right: usize, nodes: &[Node], heap: &mut BinaryHeap<_>| {
            if let (Some(lid), Some(rid)) = (nodes[left].id, nodes[right].id)
                && let Some(&(rank, _)) = self.merges.get(&(lid, rid))
            {
                heap.push(Reverse((rank, left, right)));
            }
        };
        for left in 0..nodes.len().saturating_sub(1) {
            enqueue(left, left + 1, &nodes, &mut candidates);
        }
        while let Some(Reverse((rank, left, right))) = candidates.pop() {
            if !nodes[left].active || !nodes[right].active || nodes[left].next != Some(right) {
                continue;
            }
            let (Some(lid), Some(rid)) = (nodes[left].id, nodes[right].id) else {
                continue;
            };
            let Some(&(current_rank, merged)) = self.merges.get(&(lid, rid)) else {
                continue;
            };
            if rank != current_rank {
                continue;
            }
            nodes[left].id = Some(merged);
            nodes[left].end = nodes[right].end;
            nodes[left].next = nodes[right].next;
            nodes[right].active = false;
            if let Some(next) = nodes[right].next {
                nodes[next].previous = Some(left);
                enqueue(left, next, &nodes, &mut candidates);
            }
            if let Some(previous) = nodes[left].previous {
                enqueue(previous, left, &nodes, &mut candidates);
            }
        }

        for node in nodes.iter().filter(|n| n.active) {
            if let Some(id) = node.id {
                output.push(id);
            } else {
                output.extend(word[node.start..node.end].bytes().map(|b| self.bytes[b as usize]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_raw_utf8_bpe_handles_spaces_newlines_and_byte_fallback() {
        let mut tokens: Vec<String> = (0..256).map(|b| format!("<0x{b:02X}>")).collect();
        let mut types = vec![6u64; 256];
        for (tok, kind) in [
            ("<pad>", 3),
            ("<eos>", 3),
            ("<bos>", 3),
            ("<|turn>", 3),
            ("<turn|>", 3),
            ("<|tool_response>", 4),
            ("\u{2581}", 1),
            ("H", 1),
            ("i", 1),
            ("Hi", 1),
            ("\u{2581}Hi", 1),
            ("\n", 1),
            ("\n\n", 1),
        ] {
            tokens.push(tok.into());
            types.push(kind);
        }
        let merges = vec!["H i".to_string(), "\u{2581} Hi".to_string()];
        let meta = HashMap::from([
            ("tokenizer.ggml.model".into(), Value::Text("gemma4".into())),
            ("tokenizer.ggml.tokens".into(), Value::Strings(tokens)),
            ("tokenizer.ggml.token_type".into(), Value::Integers(types)),
            ("tokenizer.ggml.merges".into(), Value::Strings(merges)),
            ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
            ("tokenizer.ggml.bos_token_id".into(), Value::Integer(258)),
            ("tokenizer.ggml.eos_token_id".into(), Value::Integer(257)),
        ]);
        let tok = Tokenizer::from_metadata(&meta).unwrap();
        let ids = tok.tokenize("<|turn>user\nHi \u{1F98E}\n\n<turn|>").unwrap();
        assert_eq!(ids[0], 258); // <bos>
        assert_eq!(ids[1], 259); // <|turn>
        assert_eq!(*ids.last().unwrap(), 260); // <turn|>
        // Roundtrip detokenize strips control tokens (<bos>, <|turn>, <turn|>) and decodes <0xXX> UTF-8 emoji!
        assert_eq!(tok.detokenize(&ids).unwrap(), "user\nHi \u{1F98E}\n\n");
        // <|tool_response> is suppressed on detokenize like <turn|>.
        assert_eq!(tok.detokenize(&[261]).unwrap(), "");
    }
}
