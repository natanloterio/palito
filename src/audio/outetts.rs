//! OuteTTS v0.2 / v0.3 prompt processor, speaker profile formatter, and WavTokenizer code extractor.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use serde::Deserialize;

use crate::gguf::{Gguf, Value};
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// Supported OuteTTS prompt/vocabulary versions compatible with 1-codebook `WavTokenizer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OuteTtsVersion {
    V0_2,
    V0_3,
}

impl OuteTtsVersion {
    /// Word separator token between normalized text words.
    pub const fn separator(self) -> &'static str {
        match self {
            Self::V0_2 => "<|text_sep|>",
            Self::V0_3 => "<|space|>",
        }
    }

    const fn code_start(self) -> &'static str {
        match self {
            Self::V0_2 => "<|code_start|>",
            Self::V0_3 => "",
        }
    }

    const fn code_end(self) -> &'static str {
        match self {
            Self::V0_2 => "<|code_end|>",
            Self::V0_3 => "<|space|>",
        }
    }
}

const WAVTOKENIZER_CODEBOOK_SIZE: usize = 4096;

#[derive(Debug, Deserialize)]
struct SpeakerProfileJson {
    words: Vec<SpeakerWordJson>,
}

#[derive(Debug, Deserialize)]
struct SpeakerWordJson {
    word: String,
    duration: f32,
    codes: Vec<u32>,
}

struct StaticSpeakerWord {
    word: &'static str,
    duration: f32,
    codes: &'static [u32],
}

/// Default `en_male_1` reference speaker profile from OuteTTS / `llama.cpp`.
const DEFAULT_SPEAKER_EN_MALE_1: &[StaticSpeakerWord] = &[
    StaticSpeakerWord {
        word: "the",
        duration: 0.08,
        codes: &[257, 740, 636, 913, 788, 1703],
    },
    StaticSpeakerWord {
        word: "overall",
        duration: 0.36,
        codes: &[
            127, 201, 191, 774, 700, 532, 1056, 557, 798, 298, 1741, 747, 1662, 1617, 1702, 1527,
            368, 1588, 1049, 1008, 1625, 747, 1576, 728, 1019, 1696, 1765,
        ],
    },
    StaticSpeakerWord {
        word: "package",
        duration: 0.56,
        codes: &[
            935, 584, 1319, 627, 1016, 1491, 1344, 1117, 1526, 1040, 239, 1435, 951, 498, 723,
            1180, 535, 789, 1649, 1637, 78, 465, 1668, 901, 595, 1675, 117, 1009, 1667, 320, 840,
            79, 507, 1762, 1508, 1228, 1768, 802, 1450, 1457, 232, 639,
        ],
    },
    StaticSpeakerWord {
        word: "from",
        duration: 0.19,
        codes: &[
            604, 782, 1682, 872, 1532, 1600, 1036, 1761, 647, 1554, 1371, 653, 1595, 950,
        ],
    },
    StaticSpeakerWord {
        word: "just",
        duration: 0.25,
        codes: &[
            1782, 1670, 317, 786, 1748, 631, 599, 1155, 1364, 1524, 36, 1591, 889, 1535, 541, 440,
            1532, 50, 870,
        ],
    },
    StaticSpeakerWord {
        word: "two",
        duration: 0.24,
        codes: &[
            1681, 1510, 673, 799, 805, 1342, 330, 519, 62, 640, 1138, 565, 1552, 1497, 1552, 572,
            1715, 1732,
        ],
    },
    StaticSpeakerWord {
        word: "people",
        duration: 0.39,
        codes: &[
            593, 274, 136, 740, 691, 633, 1484, 1061, 1138, 1485, 344, 428, 397, 1562, 645, 917,
            1035, 1449, 1669, 487, 442, 1484, 1329, 1832, 1704, 600, 761, 653, 269,
        ],
    },
    StaticSpeakerWord {
        word: "is",
        duration: 0.16,
        codes: &[
            566, 583, 1755, 646, 1337, 709, 802, 1008, 485, 1583, 652, 10,
        ],
    },
    StaticSpeakerWord {
        word: "pretty",
        duration: 0.32,
        codes: &[
            1818, 1747, 692, 733, 1010, 534, 406, 1697, 1053, 1521, 1355, 1274, 816, 1398, 211,
            1218, 817, 1472, 1703, 686, 13, 822, 445, 1068,
        ],
    },
    StaticSpeakerWord {
        word: "remarkable",
        duration: 0.68,
        codes: &[
            230, 1048, 1705, 355, 706, 1149, 1535, 1787, 1356, 1396, 835, 1583, 486, 1249, 286,
            937, 1076, 1150, 614, 42, 1058, 705, 681, 798, 934, 490, 514, 1399, 572, 1446, 1703,
            1346, 1040, 1426, 1304, 664, 171, 1530, 625, 64, 1708, 1830, 1030, 443, 1509, 1063,
            1605, 1785, 721, 1440, 923,
        ],
    },
    StaticSpeakerWord {
        word: "sure",
        duration: 0.36,
        codes: &[
            792, 1780, 923, 1640, 265, 261, 1525, 567, 1491, 1250, 1730, 362, 919, 1766, 543, 1,
            333, 113, 970, 252, 1606, 133, 302, 1810, 1046, 1190, 1675,
        ],
    },
    StaticSpeakerWord {
        word: "i",
        duration: 0.08,
        codes: &[123, 439, 1074, 705, 1799, 637],
    },
    StaticSpeakerWord {
        word: "have",
        duration: 0.16,
        codes: &[1509, 599, 518, 1170, 552, 1029, 1267, 864, 419, 143, 1061, 0],
    },
    StaticSpeakerWord {
        word: "some",
        duration: 0.16,
        codes: &[
            619, 400, 1270, 62, 1370, 1832, 917, 1661, 167, 269, 1366, 1508,
        ],
    },
    StaticSpeakerWord {
        word: "critiques",
        duration: 0.60,
        codes: &[
            559, 584, 1163, 1129, 1313, 1728, 721, 1146, 1093, 577, 928, 27, 630, 1080, 1346, 1337,
            320, 1382, 1175, 1682, 1556, 990, 1683, 860, 1721, 110, 786, 376, 1085, 756, 1523, 234,
            1334, 1506, 1578, 659, 612, 1108, 1466, 1647, 308, 1470, 746, 556, 1061,
        ],
    },
    StaticSpeakerWord {
        word: "about",
        duration: 0.29,
        codes: &[
            26, 1649, 545, 1367, 1263, 1728, 450, 859, 1434, 497, 1220, 1285, 179, 755, 1154, 779,
            179, 1229, 1213, 922, 1774, 1408,
        ],
    },
    StaticSpeakerWord {
        word: "some",
        duration: 0.23,
        codes: &[
            986, 28, 1649, 778, 858, 1519, 1, 18, 26, 1042, 1174, 1309, 1499, 1712, 1692, 1516,
            1574,
        ],
    },
    StaticSpeakerWord {
        word: "of",
        duration: 0.07,
        codes: &[197, 716, 1039, 1662, 64],
    },
    StaticSpeakerWord {
        word: "the",
        duration: 0.08,
        codes: &[1811, 1568, 569, 886, 1025, 1374],
    },
    StaticSpeakerWord {
        word: "gameplay",
        duration: 0.48,
        codes: &[
            1269, 1092, 933, 1362, 1762, 1700, 1675, 215, 781, 1086, 461, 838, 1022, 759, 649,
            1416, 1004, 551, 909, 787, 343, 830, 1391, 1040, 1622, 1779, 1360, 1231, 1187, 1317,
            76, 997, 989, 978, 737, 189,
        ],
    },
    StaticSpeakerWord {
        word: "aspects",
        duration: 0.56,
        codes: &[
            1423, 797, 1316, 1222, 147, 719, 1347, 386, 1390, 1558, 154, 440, 634, 592, 1097, 1718,
            712, 763, 1118, 1721, 1311, 868, 580, 362, 1435, 868, 247, 221, 886, 1145, 1274, 1284,
            457, 1043, 1459, 1818, 62, 599, 1035, 62, 1649, 778,
        ],
    },
    StaticSpeakerWord {
        word: "but",
        duration: 0.20,
        codes: &[
            780, 1825, 1681, 1007, 861, 710, 702, 939, 1669, 1491, 613, 1739, 823, 1469, 648,
        ],
    },
    StaticSpeakerWord {
        word: "its",
        duration: 0.09,
        codes: &[92, 688, 1623, 962, 1670, 527, 599],
    },
    StaticSpeakerWord {
        word: "still",
        duration: 0.27,
        codes: &[
            636, 10, 1217, 344, 713, 957, 823, 154, 1649, 1286, 508, 214, 1760, 1250, 456, 1352,
            1368, 921, 615, 5,
        ],
    },
    StaticSpeakerWord {
        word: "really",
        duration: 0.36,
        codes: &[
            55, 420, 1008, 1659, 27, 644, 1266, 617, 761, 1712, 109, 1465, 1587, 503, 1541, 619,
            197, 1019, 817, 269, 377, 362, 1381, 507, 1488, 4, 1695,
        ],
    },
    StaticSpeakerWord {
        word: "enjoyable",
        duration: 0.49,
        codes: &[
            678, 501, 864, 319, 288, 1472, 1341, 686, 562, 1463, 619, 1563, 471, 911, 730, 1811,
            1006, 520, 861, 1274, 125, 1431, 638, 621, 153, 876, 1770, 437, 987, 1653, 1109, 898,
            1285, 80, 593, 1709, 843,
        ],
    },
    StaticSpeakerWord {
        word: "and",
        duration: 0.15,
        codes: &[1285, 987, 303, 1037, 730, 1164, 502, 120, 1737, 1655, 1318],
    },
    StaticSpeakerWord {
        word: "it",
        duration: 0.09,
        codes: &[848, 1366, 395, 1601, 1513, 593, 1302],
    },
    StaticSpeakerWord {
        word: "looks",
        duration: 0.27,
        codes: &[
            1281, 1266, 1755, 572, 248, 1751, 1257, 695, 1380, 457, 659, 585, 1315, 1105, 1776,
            736, 24, 736, 654, 1027,
        ],
    },
    StaticSpeakerWord {
        word: "lovely",
        duration: 0.56,
        codes: &[
            634, 596, 1766, 1556, 1306, 1285, 1481, 1721, 1123, 438, 1246, 1251, 795, 659, 1381,
            1658, 217, 1772, 562, 952, 107, 1129, 1112, 467, 550, 1079, 840, 1615, 1469, 1380, 168,
            917, 836, 1827, 437, 583, 67, 595, 1087, 1646, 1493, 1677,
        ],
    },
];

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn convert_less_than_thousand(mut num: u64, out: &mut String) {
    num %= 1000;
    if num >= 100 {
        if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(ONES[(num / 100) as usize]);
        out.push_str(" hundred");
        num %= 100;
    }
    if num >= 20 {
        if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(TENS[(num / 10) as usize]);
        if num % 10 > 0 {
            out.push('-');
            out.push_str(ONES[(num % 10) as usize]);
        }
    } else if num > 0 {
        if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(ONES[num as usize]);
    }
}

fn number_to_words(number_str: &str) -> String {
    let (integer_part, decimal_part) = match number_str.split_once('.') {
        Some((i, d)) => (i, Some(d)),
        None => (number_str, None),
    };

    let Ok(mut int_number) = integer_part.parse::<u64>() else {
        // Fallback: spell out digits individually if it overflows u64.
        let mut out = String::new();
        for b in number_str.bytes() {
            if b == b'.' {
                out.push_str(" point");
            } else if b.is_ascii_digit() {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(ONES[(b - b'0') as usize]);
            }
        }
        return out;
    };

    let mut result = String::new();
    if int_number == 0 {
        result.push_str("zero");
    } else {
        const SCALES: &[(u64, &str)] = &[
            (1_000_000_000_000_000_000, "quintillion"),
            (1_000_000_000_000_000, "quadrillion"),
            (1_000_000_000_000, "trillion"),
            (1_000_000_000, "billion"),
            (1_000_000, "million"),
            (1_000, "thousand"),
        ];
        for &(scale, label) in SCALES {
            if int_number >= scale {
                convert_less_than_thousand(int_number / scale, &mut result);
                result.push(' ');
                result.push_str(label);
                int_number %= scale;
            }
        }
        if int_number > 0 {
            convert_less_than_thousand(int_number, &mut result);
        }
    }

    if let Some(dec) = decimal_part {
        result.push_str(" point");
        for b in dec.bytes() {
            if b.is_ascii_digit() {
                result.push(' ');
                result.push_str(ONES[(b - b'0') as usize]);
            }
        }
    }

    result
}

fn replace_numbers_with_words(input: &str) -> String {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0;

    while i < n {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&number_to_words(&input[start..i]));
            if i < n && !bytes[i].is_ascii_whitespace() {
                out.push(' ');
            }
        } else {
            let ch = input[i..].chars().next().expect("valid UTF-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    out
}

/// Normalizes input text for OuteTTS v0.2 (`<|text_sep|>`) or v0.3 (`<|space|>`).
///
/// Expands numbers (`1.5` -> `"one point five"`), lowercases ASCII letters, strips punctuation,
/// and joins words with the version-specific separator token. Returns `Err(Error::Invalid)` if
/// no speakable words remain.
pub fn normalize_outetts_text(text: &str, version: OuteTtsVersion) -> Result<String> {
    let expanded = replace_numbers_with_words(text);
    let mut cleaned = String::with_capacity(expanded.len());
    for ch in expanded.chars() {
        let lower = ch.to_ascii_lowercase();
        if matches!(lower, '-' | '_' | '/' | ',' | '.' | '\\') {
            cleaned.push(' ');
        } else if lower.is_ascii_lowercase() || lower.is_whitespace() {
            cleaned.push(lower);
        }
    }

    let words: Vec<&str> = cleaned.split_whitespace().collect();
    if words.is_empty() {
        return Err(Error::Invalid(
            "TTS input text contains no speakable words after normalization".into(),
        ));
    }

    Ok(words.join(version.separator()))
}

/// Splits multi-sentence TTS input at sentence boundaries (`.`, `!`, `?`, `;`, `\n`) without
/// breaking decimal numbers like `1.5`.
pub fn split_tts_sentences(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut sentences = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < n {
        let b = bytes[i];
        let is_decimal_dot = b == b'.'
            && i > 0
            && i + 1 < n
            && bytes[i - 1].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit();

        if matches!(b, b'.' | b'!' | b'?' | b';' | b'\n') && !is_decimal_dot {
            let segment = text[start..=i].trim();
            if segment.chars().any(|c| c.is_ascii_alphanumeric()) {
                sentences.push(segment.to_owned());
            }
            start = i + 1;
        }
        i += 1;
    }

    if start < n {
        let tail = text[start..].trim();
        if tail.chars().any(|c| c.is_ascii_alphanumeric()) {
            sentences.push(tail.to_owned());
        }
    }

    sentences
}

/// Vocabulary and prompt/code processor for OuteTTS v0.2 / v0.3 models paired with `WavTokenizer`.
#[derive(Clone, Debug)]
pub struct OuteTtsVocabulary {
    version: OuteTtsVersion,
    special_map: HashMap<String, i32>,
    contiguous_code_base: Option<i32>,
    token_to_code: HashMap<i32, u32>,
    im_start_id: i32,
    im_end_id: i32,
    text_start_id: i32,
    text_end_id: i32,
    audio_start_id: i32,
    audio_end_id: i32,
    newline_id: i32,
    control_tokens: HashSet<i32>,
    stop_tokens: HashSet<i32>,
}

fn dac_incompatibility_error() -> Error {
    Error::Invalid(
        "OuteTTS v1.0 models use 2-codebook DAC tokens (<|c1_*|>/<|c2_*|>) which are incompatible \
         with 1-codebook WavTokenizer (<|0|>..<|4095|>); use an OuteTTS v0.2 or v0.3 model with \
         WavTokenizer"
            .into(),
    )
}

fn meta_str<'a>(meta: &'a HashMap<String, Value>, key: &str) -> Option<&'a str> {
    match meta.get(key) {
        Some(Value::Text(s)) => Some(s.as_str()),
        _ => None,
    }
}

impl OuteTtsVocabulary {
    /// Detects whether a GGUF file at `path` is an OuteTTS model by inspecting only its header
    /// metadata (without loading tensor payloads).
    ///
    /// Returns:
    /// - `Ok(Some(OuteTtsVersion::V0_3 | V0_2))` for WavTokenizer-compatible OuteTTS models
    /// - `Err(Error::Invalid)` if the file is an OuteTTS v1.0 DAC model (`<|c1_*|>`)
    /// - `Ok(None)` if the GGUF is not an OuteTTS model (e.g., legacy Kokoro `TtsWeights`)
    pub fn detect_gguf_path(path: &Path) -> Result<Option<OuteTtsVersion>> {
        let meta = Gguf::read_metadata_excluding(path, &["tokenizer.ggml.merges"])?;
        Self::detect_from_metadata(&meta)
    }

    pub(crate) fn detect_from_metadata(
        meta: &HashMap<String, Value>,
    ) -> Result<Option<OuteTtsVersion>> {
        let chat_template = meta_str(meta, "tokenizer.chat_template").unwrap_or("");
        let lower_tmpl = chat_template.to_ascii_lowercase();
        if lower_tmpl.contains("outetts-1.") || lower_tmpl == "outetts-1" {
            return Err(dac_incompatibility_error());
        }
        if lower_tmpl.contains("outetts-0.3") {
            return Ok(Some(OuteTtsVersion::V0_3));
        }
        if lower_tmpl.contains("outetts-0.2") {
            return Ok(Some(OuteTtsVersion::V0_2));
        }

        let tokens = match meta.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(t)) => Some(t.as_slice()),
            _ => None,
        };

        let mut has_audio_start = false;
        let mut has_dac = false;
        let mut has_space = false;
        let mut has_code_start = false;
        if let Some(tokens) = tokens {
            for tok in tokens {
                match tok.as_str() {
                    "<|audio_start|>" => has_audio_start = true,
                    "<|c1_0|>" | "<|c2_0|>" => has_dac = true,
                    "<|space|>" => has_space = true,
                    "<|code_start|>" => has_code_start = true,
                    _ => {}
                }
            }
        }

        if has_dac {
            return Err(dac_incompatibility_error());
        }
        if has_audio_start {
            let version = if has_space && !has_code_start {
                OuteTtsVersion::V0_3
            } else {
                OuteTtsVersion::V0_2
            };
            return Ok(Some(version));
        }

        Ok(None)
    }

    /// Loads an [`OuteTtsVocabulary`] from a GGUF file path using header metadata only.
    pub fn from_gguf_path(path: &Path) -> Result<Self> {
        let meta = Gguf::read_metadata_excluding(path, &["tokenizer.ggml.merges"])?;
        Self::from_metadata(&meta)
    }

    /// Loads an [`OuteTtsVocabulary`] from an already-opened [`Gguf`].
    #[allow(dead_code)]
    pub(crate) fn from_gguf(gguf: &Gguf) -> Result<Self> {
        Self::from_metadata(&gguf.metadata)
    }

    /// Loads an [`OuteTtsVocabulary`] from GGUF metadata key-value pairs.
    pub(crate) fn from_metadata(meta: &HashMap<String, Value>) -> Result<Self> {
        let chat_template = meta_str(meta, "tokenizer.chat_template").unwrap_or("");
        let lower_tmpl = chat_template.to_ascii_lowercase();
        if lower_tmpl.contains("outetts-1.") || lower_tmpl == "outetts-1" {
            return Err(dac_incompatibility_error());
        }

        let tokens = match meta.get("tokenizer.ggml.tokens") {
            Some(Value::Strings(t)) => t,
            _ => {
                return Err(Error::Invalid(
                    "OuteTTS GGUF is missing 'tokenizer.ggml.tokens' metadata".into(),
                ));
            }
        };

        let mut special_map = HashMap::new();
        let mut newline_exact: Option<i32> = None;
        let mut newline_gpt2: Option<i32> = None;

        for (idx, tok) in tokens.iter().enumerate() {
            let id = idx as i32;
            if tok.starts_with("<|") && tok.ends_with("|>") {
                special_map.insert(tok.clone(), id);
            } else if tok == "\n" && newline_exact.is_none() {
                newline_exact = Some(id);
            } else if tok == "Ċ" && newline_gpt2.is_none() {
                newline_gpt2 = Some(id);
            }
        }

        if special_map.contains_key("<|c1_0|>") || special_map.contains_key("<|c2_0|>") {
            return Err(dac_incompatibility_error());
        }

        let require_special = |name: &str| -> Result<i32> {
            special_map.get(name).copied().ok_or_else(|| {
                Error::Invalid(format!(
                    "OuteTTS GGUF is missing required special token '{name}'"
                ))
            })
        };

        let im_start_id = require_special("<|im_start|>")?;
        let im_end_id = require_special("<|im_end|>")?;
        let text_start_id = require_special("<|text_start|>")?;
        let text_end_id = require_special("<|text_end|>")?;
        let audio_start_id = require_special("<|audio_start|>")?;
        let audio_end_id = require_special("<|audio_end|>")?;

        let mut token_to_code = HashMap::with_capacity(WAVTOKENIZER_CODEBOOK_SIZE);
        let mut first_code_id: Option<i32> = None;
        let mut is_contiguous = true;
        let mut tag_buf = String::with_capacity(12);
        for code in 0..WAVTOKENIZER_CODEBOOK_SIZE {
            tag_buf.clear();
            let _ = write!(&mut tag_buf, "<|{code}|>");
            let id = special_map.get(&tag_buf).copied().ok_or_else(|| {
                Error::Invalid(format!(
                    "OuteTTS GGUF is missing WavTokenizer codebook token '{tag_buf}' (expected <|0|>..<|4095|>)"
                ))
            })?;
            match first_code_id {
                None => first_code_id = Some(id),
                Some(base) => {
                    if id != base + code as i32 {
                        is_contiguous = false;
                    }
                }
            }
            token_to_code.insert(id, code as u32);
        }

        let version = if lower_tmpl.contains("outetts-0.3") {
            OuteTtsVersion::V0_3
        } else if lower_tmpl.contains("outetts-0.2") {
            OuteTtsVersion::V0_2
        } else if special_map.contains_key("<|space|>") && !special_map.contains_key("<|code_start|>")
        {
            OuteTtsVersion::V0_3
        } else {
            OuteTtsVersion::V0_2
        };

        let _ = require_special(version.separator())?;
        if version == OuteTtsVersion::V0_2 {
            let _ = require_special("<|code_start|>")?;
            let _ = require_special("<|code_end|>")?;
        }

        let newline_id = newline_exact.or(newline_gpt2).unwrap_or(198);

        let mut control_tokens = HashSet::new();
        for &id in special_map.values() {
            if !token_to_code.contains_key(&id) {
                control_tokens.insert(id);
            }
        }
        if let Some(Value::Integers(types)) = meta.get("tokenizer.ggml.token_type") {
            for (idx, &ty) in types.iter().enumerate() {
                if ty == 3 {
                    let id = idx as i32;
                    if !token_to_code.contains_key(&id) {
                        control_tokens.insert(id);
                    }
                }
            }
        }

        let mut stop_tokens = HashSet::new();
        stop_tokens.insert(audio_end_id);
        stop_tokens.insert(im_end_id);
        if let Some(Value::Integer(eos)) = meta.get("tokenizer.ggml.eos_token_id") {
            stop_tokens.insert(*eos as i32);
        }

        Ok(Self {
            version,
            special_map,
            contiguous_code_base: if is_contiguous { first_code_id } else { None },
            token_to_code,
            im_start_id,
            im_end_id,
            text_start_id,
            text_end_id,
            audio_start_id,
            audio_end_id,
            newline_id,
            control_tokens,
            stop_tokens,
        })
    }

    /// Returns the detected OuteTTS prompt version (`V0_2` or `V0_3`).
    pub fn version(&self) -> OuteTtsVersion {
        self.version
    }

    /// Returns the `<|text_start|>` token ID.
    pub fn text_start_id(&self) -> i32 {
        self.text_start_id
    }

    /// Returns the `<|text_end|>` token ID.
    pub fn text_end_id(&self) -> i32 {
        self.text_end_id
    }

    /// Returns the `<|audio_start|>` token ID.
    pub fn audio_start_id(&self) -> i32 {
        self.audio_start_id
    }

    /// Returns the `<|audio_end|>` token ID.
    pub fn audio_end_id(&self) -> i32 {
        self.audio_end_id
    }

    /// Returns the `<|im_start|>` token ID.
    pub fn im_start_id(&self) -> i32 {
        self.im_start_id
    }

    /// Returns the `<|im_end|>` token ID.
    pub fn im_end_id(&self) -> i32 {
        self.im_end_id
    }

    /// Returns the newline (`\n`) token ID that precedes each word line in OuteTTS output.
    pub fn newline_token_id(&self) -> i32 {
        self.newline_id
    }

    /// Returns `true` if `token_id` terminates OuteTTS audio generation (`<|audio_end|>`, `<|im_end|>`, or EOS).
    pub fn is_stop_token(&self, token_id: i32) -> bool {
        self.stop_tokens.contains(&token_id)
    }

    /// Returns `true` if `token_id` is a non-audio control/special token (skipped by guide-token injection).
    pub fn is_control_token(&self, token_id: i32) -> bool {
        self.control_tokens.contains(&token_id)
    }

    /// Extracts the `WavTokenizer` codebook index `0..4096` if `token_id` is an audio token `<|0|>..<|4095|>`.
    pub fn audio_code_from_token(&self, token_id: i32) -> Option<u32> {
        if let Some(base) = self.contiguous_code_base {
            let offset = token_id - base;
            if (0..WAVTOKENIZER_CODEBOOK_SIZE as i32).contains(&offset) {
                return Some(offset as u32);
            }
            return None;
        }
        self.token_to_code.get(&token_id).copied()
    }

    /// Encodes a prompt string in `O(len)` time by resolving `<|...|>` tags via `self.special_map`
    /// and encoding ordinary text spans via `Tokenizer::encode_fragment` (never appending EOS).
    fn encode_tagged(&self, tokenizer: &Tokenizer, text: &str, out: &mut Vec<i32>) -> Result<()> {
        let mut cursor = 0usize;
        while cursor < text.len() {
            if let Some(rel_start) = text[cursor..].find("<|") {
                let start = cursor + rel_start;
                if start > cursor {
                    tokenizer.encode_fragment(&text[cursor..start], out)?;
                }
                if let Some(rel_end) = text[start + 2..].find("|>") {
                    let end = start + 2 + rel_end + 2;
                    let tag = &text[start..end];
                    if let Some(&id) = self.special_map.get(tag) {
                        out.push(id);
                        cursor = end;
                        continue;
                    }
                }
                // Not a known special tag: encode `<|` literally and advance.
                tokenizer.encode_fragment("<|", out)?;
                cursor = start + 2;
            } else {
                tokenizer.encode_fragment(&text[cursor..], out)?;
                break;
            }
        }
        Ok(())
    }

    fn format_duration_tag(&self, base_duration: f32, speed: f32) -> String {
        let clamped_speed = if speed.is_finite() {
            speed.clamp(0.5, 2.0)
        } else {
            1.0
        };
        let scaled = (base_duration / clamped_speed).clamp(0.0, 9.99);
        let candidate = format!("<|t_{scaled:.2}|>");
        if self.special_map.contains_key(&candidate) {
            return candidate;
        }
        format!("<|t_{:.2}|>", base_duration.clamp(0.0, 9.99))
    }

    /// Builds the full OuteTTS prompt token sequence and per-word `guide_tokens`.
    ///
    /// - Uses `speaker_json` (OuteTTS JSON format `{"words": [{"word", "duration", "codes"}]}`)
    ///   when provided, otherwise uses the embedded `en_male_1` default speaker profile.
    /// - Scales speaker reference word durations by `1.0 / speed.clamp(0.5, 2.0)` to control speaking rate.
    /// - Never appends `<|im_end|>` or EOS to the returned prompt tokens.
    pub fn encode_prompt(
        &self,
        tokenizer: &Tokenizer,
        raw_text: &str,
        speaker_json: Option<&str>,
        speed: f32,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let prompt_clean = normalize_outetts_text(raw_text, self.version)?;

        let custom_speaker: Option<SpeakerProfileJson> = match speaker_json {
            Some(json) if !json.trim().is_empty() => {
                let parsed: SpeakerProfileJson = serde_json::from_str(json).map_err(|e| {
                    Error::Invalid(format!("invalid OuteTTS speaker JSON profile: {e}"))
                })?;
                if parsed.words.is_empty() {
                    return Err(Error::Invalid(
                        "OuteTTS speaker JSON profile has no words".into(),
                    ));
                }
                Some(parsed)
            }
            _ => None,
        };

        let sep = self.version.separator();
        let code_start = self.version.code_start();
        let code_end = self.version.code_end();

        let mut audio_text = String::from("<|text_start|>");
        let mut audio_data = String::from("<|audio_start|>\n");

        if let Some(ref speaker) = custom_speaker {
            for (idx, w) in speaker.words.iter().enumerate() {
                audio_text.push_str(&w.word);
                audio_text.push_str(sep);

                audio_data.push_str(&w.word);
                audio_data.push_str(&self.format_duration_tag(w.duration, speed));
                audio_data.push_str(code_start);
                for &code in &w.codes {
                    let _ = write!(&mut audio_data, "<|{code}|>");
                }
                audio_data.push_str(code_end);
                if idx + 1 < speaker.words.len() {
                    audio_data.push('\n');
                }
            }
        } else {
            for (idx, w) in DEFAULT_SPEAKER_EN_MALE_1.iter().enumerate() {
                audio_text.push_str(w.word);
                audio_text.push_str(sep);

                audio_data.push_str(w.word);
                audio_data.push_str(&self.format_duration_tag(w.duration, speed));
                audio_data.push_str(code_start);
                for &code in w.codes {
                    let _ = write!(&mut audio_data, "<|{code}|>");
                }
                audio_data.push_str(code_end);
                if idx + 1 < DEFAULT_SPEAKER_EN_MALE_1.len() {
                    audio_data.push('\n');
                }
            }
        }

        let mut prompt_tokens = Vec::with_capacity(1024);
        self.encode_tagged(tokenizer, "<|im_start|>\n", &mut prompt_tokens)?;
        self.encode_tagged(tokenizer, &audio_text, &mut prompt_tokens)?;
        self.encode_tagged(tokenizer, &prompt_clean, &mut prompt_tokens)?;
        self.encode_tagged(tokenizer, "<|text_end|>\n", &mut prompt_tokens)?;
        self.encode_tagged(tokenizer, &audio_data, &mut prompt_tokens)?;

        // Prepare guide tokens: newline first, followed by the first token of each normalized word.
        let mut guide_tokens = Vec::new();
        let mut tmp = Vec::new();
        tokenizer.encode_fragment("\n", &mut tmp)?;
        let nl_tok = tmp.first().copied().unwrap_or(self.newline_id);
        guide_tokens.push(nl_tok);

        for word in prompt_clean.split(sep) {
            if word.is_empty() {
                continue;
            }
            tmp.clear();
            tokenizer.encode_fragment(word, &mut tmp)?;
            if let Some(&first_tok) = tmp.first() {
                guide_tokens.push(first_tok);
            }
        }

        Ok((prompt_tokens, guide_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::Path;

    use crate::gguf::{Gguf, Value};
    use crate::tokenizer::Tokenizer;

    #[test]
    fn test_normalize_outetts_text_numbers_punctuation_and_empty() {
        let v03 = normalize_outetts_text("Click 2 buttons in 1.5s!", OuteTtsVersion::V0_3)
            .expect("v0.3 normalize");
        assert_eq!(
            v03,
            "click<|space|>two<|space|>buttons<|space|>in<|space|>one<|space|>point<|space|>five<|space|>s"
        );

        let v02 = normalize_outetts_text("Click 2 buttons in 1.5s!", OuteTtsVersion::V0_2)
            .expect("v0.2 normalize");
        assert_eq!(
            v02,
            "click<|text_sep|>two<|text_sep|>buttons<|text_sep|>in<|text_sep|>one<|text_sep|>point<|text_sep|>five<|text_sep|>s"
        );

        assert!(normalize_outetts_text("", OuteTtsVersion::V0_3).is_err());
        assert!(normalize_outetts_text("   !!!   ", OuteTtsVersion::V0_3).is_err());
    }

    #[test]
    fn test_outetts_v1_dac_rejected_for_wavtokenizer() {
        // Synthetic metadata test with outetts-1.0 chat template + DAC tokens.
        let mut meta = HashMap::new();
        meta.insert("general.architecture".into(), Value::Text("llama".into()));
        meta.insert(
            "tokenizer.chat_template".into(),
            Value::Text("outetts-1.0".into()),
        );
        meta.insert(
            "tokenizer.ggml.tokens".into(),
            Value::Strings(vec![
                "<|im_start|>".into(),
                "<|im_end|>".into(),
                "<|text_start|>".into(),
                "<|text_end|>".into(),
                "<|audio_start|>".into(),
                "<|audio_end|>".into(),
                "<|c1_0|>".into(),
                "<|c2_0|>".into(),
            ]),
        );
        let err = OuteTtsVocabulary::from_metadata(&meta)
            .expect_err("outetts-1.0 DAC must be rejected for WavTokenizer");
        let msg = err.to_string();
        assert!(
            msg.contains("DAC") && msg.contains("WavTokenizer"),
            "unexpected error message: {msg}"
        );

        let v1_path = Path::new("/tmp/opencode/Llama-OuteTTS-1.0-1B-Q4_K_M.gguf");
        if v1_path.is_file() {
            let gguf = Gguf::open(v1_path, false).expect("open v1.0 gguf");
            let err = OuteTtsVocabulary::from_gguf(&gguf)
                .expect_err("real OuteTTS-1.0 must be rejected for WavTokenizer");
            let msg = err.to_string();
            assert!(
                msg.contains("DAC") && msg.contains("WavTokenizer"),
                "unexpected real v1.0 error: {msg}"
            );
        }
    }

    #[test]
    fn test_outetts_v03_prompt_and_code_extraction() {
        let v03_path = Path::new("/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf");
        if v03_path.is_file() {
            assert_eq!(
                OuteTtsVocabulary::detect_gguf_path(v03_path).expect("detect v0.3"),
                Some(OuteTtsVersion::V0_3)
            );
            let vocab = OuteTtsVocabulary::from_gguf_path(v03_path).expect("load v0.3 vocab");
            let tokenizer = Tokenizer::open(v03_path).expect("open v0.3 tokenizer");
            let (prompt, guide) = vocab
                .encode_prompt(&tokenizer, "Hello world 2!", None, 1.0)
                .expect("encode prompt");
            assert_eq!(prompt.first().copied(), Some(151644)); // <|im_start|>
            assert_ne!(prompt.last().copied(), Some(151645)); // must NOT end with <|im_end|>
            assert!(prompt.contains(&vocab.text_start_id()));
            assert!(prompt.contains(&vocab.text_end_id()));
            assert!(prompt.contains(&151667)); // <|audio_start|>
            assert!(!guide.is_empty());
            assert_eq!(guide[0], vocab.newline_token_id());

            assert_eq!(vocab.audio_code_from_token(151672), Some(0));
            assert_eq!(vocab.audio_code_from_token(155767), Some(4095));
            assert_eq!(vocab.audio_code_from_token(155772), None);
            assert!(vocab.is_stop_token(151668)); // <|audio_end|>
            assert!(vocab.is_stop_token(151645)); // <|im_end|>
            assert!(!vocab.is_stop_token(151672));
        } else {
            // Synthetic fallback when cached GGUF is absent.
            let mut tokens = vec![
                "<|im_start|>".to_string(),
                "<|im_end|>".to_string(),
                "<|text_start|>".to_string(),
                "<|text_end|>".to_string(),
                "<|audio_start|>".to_string(),
                "<|audio_end|>".to_string(),
                "<|space|>".to_string(),
                "\n".to_string(),
            ];
            for code in 0..4096 {
                tokens.push(format!("<|{code}|>"));
            }
            let mut meta = HashMap::new();
            meta.insert("general.architecture".into(), Value::Text("qwen2".into()));
            meta.insert(
                "tokenizer.chat_template".into(),
                Value::Text("outetts-0.3".into()),
            );
            meta.insert("tokenizer.ggml.tokens".into(), Value::Strings(tokens));
            let vocab = OuteTtsVocabulary::from_metadata(&meta).expect("synthetic v0.3 vocab");
            assert_eq!(vocab.audio_code_from_token(8), Some(0));
            assert_eq!(vocab.audio_code_from_token(8 + 4095), Some(4095));
            assert_eq!(vocab.audio_code_from_token(0), None);
            assert!(vocab.is_stop_token(5)); // <|audio_end|>
            assert!(vocab.is_stop_token(1)); // <|im_end|>
        }
    }

    #[test]
    fn test_split_tts_sentences_preserves_decimals() {
        let s = split_tts_sentences("Click 2 buttons in 1.5s! Then wait. Done?");
        assert_eq!(
            s,
            vec!["Click 2 buttons in 1.5s!", "Then wait.", "Done?"]
        );
    }

    #[test]
    fn test_normalize_outetts_text_large_numbers_no_panic() {
        let q1 = normalize_outetts_text("1000000000000000", OuteTtsVersion::V0_3)
            .expect("1e15 must not panic");
        assert_eq!(q1, "one<|space|>quadrillion");

        let q2 = normalize_outetts_text("2000000000000000", OuteTtsVersion::V0_3)
            .expect("2e15 must not panic");
        assert_eq!(q2, "two<|space|>quadrillion");

        let max_u64 = normalize_outetts_text("18446744073709551615", OuteTtsVersion::V0_3)
            .expect("u64::MAX must not panic");
        assert!(max_u64.starts_with("eighteen<|space|>quintillion<|space|>"));
        assert!(max_u64.ends_with("fifteen"));

        let huge_25 = normalize_outetts_text("1234567890123456789012345", OuteTtsVersion::V0_3)
            .expect("25-digit number must not panic");
        assert!(huge_25.starts_with("one<|space|>two<|space|>three<|space|>"));
    }

    #[test]
    fn test_detect_plain_qwen2_llama_returns_none() {
        for arch in ["qwen2", "llama"] {
            let mut meta = HashMap::new();
            meta.insert("general.architecture".into(), Value::Text(arch.into()));
            meta.insert(
                "tokenizer.ggml.tokens".into(),
                Value::Strings(vec!["hello".into(), "world".into(), "<|im_start|>".into()]),
            );
            assert_eq!(
                OuteTtsVocabulary::detect_from_metadata(&meta).expect("detect plain llm"),
                None,
                "plain {arch} without <|audio_start|> must not be detected as OuteTTS"
            );
        }
    }

    #[test]
    fn test_invalid_speaker_json_returns_error() {
        let v03_path = Path::new("/tmp/opencode/OuteTTS-0.3-500M-Q4_K_M.gguf");
        if v03_path.is_file() {
            let vocab = OuteTtsVocabulary::from_gguf_path(v03_path).expect("load v0.3 vocab");
            let tokenizer = Tokenizer::open(v03_path).expect("open v0.3 tokenizer");
            let err = vocab
                .encode_prompt(&tokenizer, "Hello world.", Some("{not valid json"), 1.0)
                .expect_err("malformed speaker json must fail");
            assert!(
                matches!(err, Error::Invalid(_)),
                "expected Error::Invalid, got {err:?}"
            );
        }
    }
}
