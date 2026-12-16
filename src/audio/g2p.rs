//! 100% local Kokoro Grapheme-to-Phoneme (G2P) phonemizer with zero external `espeak-ng` dependency.
//!
//! Pipeline:
//! 1. Text normalization: expands numbers (integers, decimals, negatives), currency/percentage
//!    symbols, and common English & Portuguese abbreviations; normalizes punctuation.
//! 2. Word phonemization: checks a curated high-frequency/irregular lexicon first, then falls back
//!    to deterministic English or Brazilian Portuguese grapheme-to-phoneme (G2P) rules.
//! 3. Kokoro IPA tokenization: maps every IPA phoneme and prosodic punctuation symbol into the
//!    official Kokoro-82M IPA vocabulary token IDs (`phonemize_to_ids(&str) -> Vec<u32>`).

use std::collections::HashMap;

/// Supported local G2P languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G2pLanguage {
    English,
    Portuguese,
}

/// 100% local, deterministic Kokoro G2P phonemizer (no `espeak-ng` or external libraries).
#[derive(Clone, Debug)]
pub struct LocalG2p {
    language: G2pLanguage,
    lexicon: HashMap<&'static str, &'static str>,
}

impl Default for LocalG2p {
    fn default() -> Self {
        Self::english()
    }
}

impl LocalG2p {
    /// Creates a [`LocalG2p`] instance for the given language.
    pub fn new(language: G2pLanguage) -> Self {
        let lexicon = match language {
            G2pLanguage::English => build_english_lexicon(),
            G2pLanguage::Portuguese => build_portuguese_lexicon(),
        };
        Self { language, lexicon }
    }

    /// Creates an English (`en-us`) local G2P phonemizer.
    pub fn english() -> Self {
        Self::new(G2pLanguage::English)
    }

    /// Creates a Brazilian Portuguese (`pt-br`) local G2P phonemizer.
    pub fn portuguese() -> Self {
        Self::new(G2pLanguage::Portuguese)
    }

    pub fn language(&self) -> G2pLanguage {
        self.language
    }

    /// Normalizes numbers, symbols, abbreviations, and punctuation into speakable text.
    pub fn normalize_text(&self, text: &str) -> String {
        normalize_text_for_lang(text, self.language)
    }

    /// Converts raw input text into a Kokoro-compatible IPA phoneme string.
    pub fn phonemize(&self, text: &str) -> String {
        let normalized = self.normalize_text(text);
        if normalized.is_empty() {
            return String::new();
        }

        let mut out = String::with_capacity(normalized.len() * 2);
        let mut word = String::new();

        let flush_word = |w: &mut String, out: &mut String| {
            if w.is_empty() {
                return;
            }
            if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('(') && !out.ends_with('"')
            {
                out.push(' ');
            }
            let ipa = self.phonemize_word(w);
            out.push_str(&ipa);
            w.clear();
        };

        for ch in normalized.chars() {
            if is_word_char(ch) {
                for lc in ch.to_lowercase() {
                    word.push(lc);
                }
            } else if ch == '\'' && !word.is_empty() {
                word.push(ch);
            } else if ch.is_whitespace() {
                flush_word(&mut word, &mut out);
            } else if is_kept_punctuation(ch) {
                flush_word(&mut word, &mut out);
                if matches!(ch, '(' | '“') && !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push(ch);
            } else {
                flush_word(&mut word, &mut out);
            }
        }
        flush_word(&mut word, &mut out);

        out.trim().to_string()
    }

    /// Converts raw input text directly into Kokoro-82M IPA token IDs.
    pub fn phonemize_to_ids(&self, text: &str) -> Vec<u32> {
        let ipa = self.phonemize(text);
        Self::ipa_to_ids(&ipa)
    }

    /// Wraps [`Self::phonemize_to_ids`] with Kokoro BOS/EOS pad tokens (`0`).
    pub fn phonemize_to_kokoro_sequence(&self, text: &str) -> Vec<u32> {
        let ids = self.phonemize_to_ids(text);
        if ids.is_empty() {
            return Vec::new();
        }
        let mut seq = Vec::with_capacity(ids.len() + 2);
        seq.push(0);
        seq.extend_from_slice(&ids);
        seq.push(0);
        seq
    }

    /// Maps an IPA phoneme string into Kokoro-82M vocabulary token IDs.
    pub fn ipa_to_ids(ipa: &str) -> Vec<u32> {
        let chars: Vec<char> = ipa.chars().collect();
        let mut ids = Vec::with_capacity(chars.len());
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            if ch == '\u{0303}' {
                // Combining tilde (Portuguese nasal vowel): emit velar nasal coda `ŋ` (112)
                // unless the next symbol is already a nasal consonant.
                let next_is_nasal = chars
                    .get(i + 1)
                    .is_some_and(|&c| matches!(c, 'm' | 'n' | 'ɲ' | 'ŋ'));
                if !next_is_nasal {
                    ids.push(112);
                }
                i += 1;
                continue;
            }
            // Precomposed Portuguese nasal vowels -> Kokoro base vowel + nasal coda `ŋ` (112).
            if let Some(base_id) = match ch {
                'ã' => Some(70u32), // ɐ
                'ẽ' => Some(47u32), // e
                'ĩ' => Some(51u32), // i
                'õ' => Some(57u32), // o
                'ũ' => Some(63u32), // u
                _ => None,
            } {
                ids.push(base_id);
                let next_is_nasal = chars
                    .get(i + 1)
                    .is_some_and(|&c| matches!(c, 'm' | 'n' | 'ɲ' | 'ŋ'));
                if !next_is_nasal {
                    ids.push(112);
                }
                i += 1;
                continue;
            }
            // Affricate ligature folding for Kokoro's single-token `ʧ` / `ʤ`.
            if ch == 't' && chars.get(i + 1) == Some(&'ʃ') {
                ids.push(133);
                i += 2;
                continue;
            }
            if ch == 'd' && chars.get(i + 1) == Some(&'ʒ') {
                ids.push(82);
                i += 2;
                continue;
            }
            if let Some(id) = ipa_vocab_id(ch) {
                ids.push(id);
            }
            i += 1;
        }
        ids
    }

    fn phonemize_word(&self, raw: &str) -> String {
        let trimmed = raw.trim_matches('\'');
        if trimmed.is_empty() {
            return String::new();
        }
        if let Some(&ipa) = self.lexicon.get(trimmed) {
            return ipa.to_string();
        }
        match self.language {
            G2pLanguage::English => english_g2p_word(trimmed, &self.lexicon),
            G2pLanguage::Portuguese => portuguese_g2p_word(trimmed),
        }
    }
}

/// Official Kokoro-82M IPA character -> token ID table (matches `hexgrad/Kokoro-82M` `config.json`).
pub fn ipa_vocab_id(ch: char) -> Option<u32> {
    let id = match ch {
        ';' => 1,
        ':' => 2,
        ',' => 3,
        '.' => 4,
        '!' => 5,
        '?' => 6,
        '—' => 9,
        '…' => 10,
        '"' => 11,
        '(' => 12,
        ')' => 13,
        '“' => 14,
        '”' => 15,
        ' ' => 16,
        'a' => 43,
        'b' => 44,
        'c' => 45,
        'd' => 46,
        'e' => 47,
        'f' => 48,
        'g' => 49,
        'h' => 50,
        'i' => 51,
        'j' => 52,
        'k' => 53,
        'l' => 54,
        'm' => 55,
        'n' => 56,
        'o' => 57,
        'p' => 58,
        'q' => 59,
        'r' => 60,
        's' => 61,
        't' => 62,
        'u' => 63,
        'v' => 64,
        'w' => 65,
        'x' => 66,
        'y' => 67,
        'z' => 68,
        'ɑ' => 69,
        'ɐ' => 70,
        'ɒ' => 71,
        'æ' => 72,
        'β' => 75,
        'ɔ' => 76,
        'ɕ' => 77,
        'ç' => 78,
        'ɖ' => 80,
        'ð' => 81,
        'ʤ' => 82,
        'ə' => 83,
        'ɚ' => 85,
        'ɛ' => 86,
        'ɜ' => 87,
        'ɟ' => 90,
        'ɡ' => 92,
        'ɥ' => 99,
        'ɨ' => 101,
        'ɪ' => 102,
        'ʝ' => 103,
        'ɯ' => 110,
        'ɰ' => 111,
        'ŋ' => 112,
        'ɳ' => 113,
        'ɲ' => 114,
        'ɴ' => 115,
        'ø' => 116,
        'ɵ' => 118,
        'ɸ' => 119,
        'θ' => 120,
        'œ' => 121,
        'ɹ' => 123,
        'ɾ' => 125,
        'ɻ' => 126,
        'ʁ' => 128,
        'ɽ' => 129,
        'ʂ' => 130,
        'ʃ' => 131,
        'ʈ' => 132,
        'ʧ' => 133,
        'ʊ' => 135,
        'ʋ' => 136,
        'ʌ' => 138,
        'ɣ' => 139,
        'ɤ' => 140,
        'χ' => 142,
        'ʎ' => 143,
        'ʒ' => 147,
        'ʔ' => 148,
        'ˈ' => 156,
        'ˌ' => 157,
        'ː' => 158,
        'ʰ' => 162,
        'ʲ' => 164,
        '↓' => 169,
        '→' => 171,
        '↗' => 172,
        '↘' => 173,
        'ᵻ' => 177,
        _ => return None,
    };
    Some(id)
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphabetic()
}

fn is_kept_punctuation(ch: char) -> bool {
    matches!(
        ch,
        ';' | ':' | ',' | '.' | '!' | '?' | '—' | '…' | '"' | '(' | ')' | '“' | '”'
    )
}

// ---------------------------------------------------------------------------
// Text Normalization (Numbers, Abbreviations, Punctuation)
// ---------------------------------------------------------------------------

fn normalize_text_for_lang(text: &str, lang: G2pLanguage) -> String {
    // 1. Canonicalize Unicode punctuation and collapse ellipsis.
    let pre = text
        .replace("...", "…")
        .replace(['’', '‘'], "'")
        .replace(['–'], "—");

    let mut out = String::with_capacity(pre.len() + 32);
    let chars: Vec<char> = pre.chars().collect();
    let n = chars.len();
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];

        // Currency prefix: R$ (Portuguese) or $ (English/generic).
        if ch == 'R' && chars.get(i + 1) == Some(&'$') {
            i += 2;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            if i < n && chars[i].is_ascii_digit() {
                let (num_words, next_i) = consume_number(&chars, i, lang);
                push_spaced(&mut out, &num_words);
                push_spaced(
                    &mut out,
                    match lang {
                        G2pLanguage::Portuguese => "reais",
                        G2pLanguage::English => "reais",
                    },
                );
                i = next_i;
            } else {
                push_spaced(&mut out, "reais");
            }
            continue;
        }
        if ch == '$' {
            i += 1;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            if i < n && chars[i].is_ascii_digit() {
                let (num_words, next_i) = consume_number(&chars, i, lang);
                push_spaced(&mut out, &num_words);
                push_spaced(
                    &mut out,
                    match lang {
                        G2pLanguage::English => "dollars",
                        G2pLanguage::Portuguese => "dólares",
                    },
                );
                i = next_i;
            } else {
                push_spaced(
                    &mut out,
                    match lang {
                        G2pLanguage::English => "dollars",
                        G2pLanguage::Portuguese => "dólares",
                    },
                );
            }
            continue;
        }

        // Negative number `-123` (when `-` is not between two letters).
        if ch == '-'
            && chars.get(i + 1).is_some_and(|c| c.is_ascii_digit())
            && (i == 0 || !chars[i - 1].is_alphanumeric())
        {
            push_spaced(
                &mut out,
                match lang {
                    G2pLanguage::English => "minus",
                    G2pLanguage::Portuguese => "menos",
                },
            );
            let (num_words, next_i) = consume_number(&chars, i + 1, lang);
            push_spaced(&mut out, &num_words);
            i = next_i;
            continue;
        }

        // Unsigned number (integer or decimal).
        if ch.is_ascii_digit() {
            let (num_words, next_i) = consume_number(&chars, i, lang);
            push_spaced(&mut out, &num_words);
            i = next_i;
            continue;
        }

        // Common symbols.
        match ch {
            '%' => {
                push_spaced(
                    &mut out,
                    match lang {
                        G2pLanguage::English => "percent",
                        G2pLanguage::Portuguese => "por cento",
                    },
                );
                i += 1;
                continue;
            }
            '&' => {
                push_spaced(
                    &mut out,
                    match lang {
                        G2pLanguage::English => "and",
                        G2pLanguage::Portuguese => "e",
                    },
                );
                i += 1;
                continue;
            }
            '+' => {
                push_spaced(
                    &mut out,
                    match lang {
                        G2pLanguage::English => "plus",
                        G2pLanguage::Portuguese => "mais",
                    },
                );
                i += 1;
                continue;
            }
            '-' => {
                // Hyphenated word -> space separator.
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
                i += 1;
                continue;
            }
            _ => {}
        }

        // Alphabetic token (check for abbreviations ending with '.').
        if ch.is_alphabetic() {
            let start = i;
            while i < n && (chars[i].is_alphabetic() || chars[i] == '\'') {
                i += 1;
            }
            let token: String = chars[start..i].iter().collect();
            let has_dot = i < n && chars[i] == '.';
            if has_dot
                && let Some(expanded) = expand_abbreviation(&token, lang)
            {
                push_spaced(&mut out, expanded);
                i += 1; // consume '.'
                continue;
            }
            push_spaced(&mut out, &token);
            continue;
        }

        if is_kept_punctuation(ch) {
            out.push(ch);
            i += 1;
            continue;
        }

        if ch.is_whitespace() {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            i += 1;
            continue;
        }

        i += 1;
    }

    collapse_spaces(&out)
}

fn push_spaced(out: &mut String, s: &str) {
    if s.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('(') && !out.ends_with('"') {
        out.push(' ');
    }
    out.push_str(s);
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

fn expand_abbreviation(token: &str, lang: G2pLanguage) -> Option<&'static str> {
    let lower = token.to_lowercase();
    match lang {
        G2pLanguage::English => match lower.as_str() {
            "mr" => Some("mister"),
            "mrs" => Some("missus"),
            "ms" => Some("miz"),
            "dr" => Some("doctor"),
            "st" => Some("saint"),
            "prof" => Some("professor"),
            "etc" => Some("etcetera"),
            "vs" => Some("versus"),
            _ => None,
        },
        G2pLanguage::Portuguese => match lower.as_str() {
            "sr" => Some("senhor"),
            "sra" => Some("senhora"),
            "dr" => Some("doutor"),
            "dra" => Some("doutora"),
            "prof" => Some("professor"),
            "etc" => Some("etcetera"),
            "obs" => Some("observação"),
            _ => None,
        },
    }
}

fn consume_number(chars: &[char], start: usize, lang: G2pLanguage) -> (String, usize) {
    let n = chars.len();
    let mut i = start;
    while i < n && chars[i].is_ascii_digit() {
        i += 1;
    }
    let int_str: String = chars[start..i].iter().collect();

    // Check for decimal separator (`.` or `,`) followed by digits.
    let mut frac_str = None;
    if i + 1 < n
        && (chars[i] == '.' || chars[i] == ',')
        && chars[i + 1].is_ascii_digit()
    {
        let sep = chars[i];
        let frac_start = i + 1;
        let mut j = frac_start;
        while j < n && chars[j].is_ascii_digit() {
            j += 1;
        }
        // Treat `,` followed by exactly 3 digits in English as thousands separator if integer is 1..3 digits.
        let is_thousands = lang == G2pLanguage::English
            && sep == ','
            && (j - frac_start) == 3
            && int_str.len() <= 3;
        if is_thousands {
            let mut combined = int_str.clone();
            combined.extend(chars[frac_start..j].iter());
            let spoken = number_str_to_words(&combined, lang);
            return (spoken, j);
        }
        frac_str = Some(chars[frac_start..j].iter().collect::<String>());
        i = j;
    }

    let mut spoken = number_str_to_words(&int_str, lang);
    if let Some(frac) = frac_str {
        spoken.push(' ');
        spoken.push_str(match lang {
            G2pLanguage::English => "point",
            G2pLanguage::Portuguese => "vírgula",
        });
        for d in frac.chars() {
            let digit_word = match (lang, d) {
                (G2pLanguage::English, '0') => "zero",
                (G2pLanguage::English, '1') => "one",
                (G2pLanguage::English, '2') => "two",
                (G2pLanguage::English, '3') => "three",
                (G2pLanguage::English, '4') => "four",
                (G2pLanguage::English, '5') => "five",
                (G2pLanguage::English, '6') => "six",
                (G2pLanguage::English, '7') => "seven",
                (G2pLanguage::English, '8') => "eight",
                (G2pLanguage::English, '9') => "nine",
                (G2pLanguage::Portuguese, '0') => "zero",
                (G2pLanguage::Portuguese, '1') => "um",
                (G2pLanguage::Portuguese, '2') => "dois",
                (G2pLanguage::Portuguese, '3') => "três",
                (G2pLanguage::Portuguese, '4') => "quatro",
                (G2pLanguage::Portuguese, '5') => "cinco",
                (G2pLanguage::Portuguese, '6') => "seis",
                (G2pLanguage::Portuguese, '7') => "sete",
                (G2pLanguage::Portuguese, '8') => "oito",
                (G2pLanguage::Portuguese, '9') => "nove",
                _ => continue,
            };
            spoken.push(' ');
            spoken.push_str(digit_word);
        }
    }

    (spoken, i)
}

fn number_str_to_words(digits: &str, lang: G2pLanguage) -> String {
    if let Ok(val) = digits.parse::<u64>()
        && val <= 999_999_999_999
    {
        return match lang {
            G2pLanguage::English => number_to_english(val),
            G2pLanguage::Portuguese => number_to_portuguese(val),
        };
    }
    // Very long digit strings: spell digit by digit.
    digits
        .chars()
        .map(|d| match lang {
            G2pLanguage::English => number_to_english(u64::from(d as u8 - b'0')),
            G2pLanguage::Portuguese => number_to_portuguese(u64::from(d as u8 - b'0')),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn number_to_english(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = TENS[(n / 10) as usize];
        let r = n % 10;
        return if r == 0 {
            t.to_string()
        } else {
            format!("{t} {}", ONES[r as usize])
        };
    }
    if n < 1_000 {
        let h = ONES[(n / 100) as usize];
        let r = n % 100;
        return if r == 0 {
            format!("{h} hundred")
        } else {
            format!("{h} hundred {}", number_to_english(r))
        };
    }
    for (scale, name) in [
        (1_000_000_000u64, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
    ] {
        if n >= scale {
            let hi = number_to_english(n / scale);
            let lo = n % scale;
            return if lo == 0 {
                format!("{hi} {name}")
            } else {
                format!("{hi} {name} {}", number_to_english(lo))
            };
        }
    }
    n.to_string()
}

fn number_to_portuguese(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez",
        "onze", "doze", "treze", "quatorze", "quinze", "dezesseis", "dezessete", "dezoito",
        "dezenove",
    ];
    const TENS: [&str; 10] = [
        "", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta",
        "noventa",
    ];
    const HUNDREDS: [&str; 10] = [
        "",
        "cento",
        "duzentos",
        "trezentos",
        "quatrocentos",
        "quinhentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    ];

    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = TENS[(n / 10) as usize];
        let r = n % 10;
        return if r == 0 {
            t.to_string()
        } else {
            format!("{t} e {}", ONES[r as usize])
        };
    }
    if n == 100 {
        return "cem".to_string();
    }
    if n < 1_000 {
        let h = HUNDREDS[(n / 100) as usize];
        let r = n % 100;
        return if r == 0 {
            h.to_string()
        } else {
            format!("{h} e {}", number_to_portuguese(r))
        };
    }
    if n < 1_000_000 {
        let hi_val = n / 1_000;
        let lo = n % 1_000;
        let hi = if hi_val == 1 {
            "mil".to_string()
        } else {
            format!("{} mil", number_to_portuguese(hi_val))
        };
        return if lo == 0 {
            hi
        } else if lo < 100 || lo.is_multiple_of(100) {
            format!("{hi} e {}", number_to_portuguese(lo))
        } else {
            format!("{hi} {}", number_to_portuguese(lo))
        };
    }
    for (scale, singular, plural) in [
        (1_000_000_000u64, "bilhão", "bilhões"),
        (1_000_000, "milhão", "milhões"),
    ] {
        if n >= scale {
            let hi_val = n / scale;
            let lo = n % scale;
            let label = if hi_val == 1 { singular } else { plural };
            let hi = format!("{} {label}", number_to_portuguese(hi_val));
            return if lo == 0 {
                hi
            } else {
                format!("{hi} e {}", number_to_portuguese(lo))
            };
        }
    }
    n.to_string()
}

// ---------------------------------------------------------------------------
// English Lexicon + Grapheme-to-Phoneme Rules
// ---------------------------------------------------------------------------

fn build_english_lexicon() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        // Core function words & irregulars
        ("the", "ðə"),
        ("of", "ʌv"),
        ("to", "tuː"),
        ("and", "ænd"),
        ("a", "ə"),
        ("an", "æn"),
        ("in", "ɪn"),
        ("is", "ɪz"),
        ("it", "ɪt"),
        ("its", "ɪts"),
        ("it's", "ɪts"),
        ("you", "juː"),
        ("your", "jɔɹ"),
        ("you're", "jʊɹ"),
        ("that", "ðæt"),
        ("that's", "ðæts"),
        ("this", "ðɪs"),
        ("these", "ðiːz"),
        ("those", "ðoʊz"),
        ("he", "hiː"),
        ("him", "hɪm"),
        ("his", "hɪz"),
        ("she", "ʃiː"),
        ("her", "hɚ"),
        ("we", "wiː"),
        ("we're", "wɪɹ"),
        ("they", "ðeɪ"),
        ("they're", "ðɛɹ"),
        ("them", "ðɛm"),
        ("their", "ðɛɹ"),
        ("there", "ðɛɹ"),
        ("was", "wʌz"),
        ("were", "wɚ"),
        ("be", "biː"),
        ("been", "bɪn"),
        ("are", "ɑɹ"),
        ("for", "fɔɹ"),
        ("on", "ɑn"),
        ("with", "wɪð"),
        ("as", "æz"),
        ("i", "aɪ"),
        ("i'm", "aɪm"),
        ("my", "maɪ"),
        ("at", "æt"),
        ("have", "hæv"),
        ("has", "hæz"),
        ("had", "hæd"),
        ("from", "fɹʌm"),
        ("or", "ɔɹ"),
        ("by", "baɪ"),
        ("not", "nɑt"),
        ("but", "bʌt"),
        ("what", "wʌt"),
        ("what's", "wʌts"),
        ("who", "huː"),
        ("where", "wɛɹ"),
        ("when", "wɛn"),
        ("why", "waɪ"),
        ("how", "haʊ"),
        ("which", "wɪʧ"),
        ("all", "ɔːl"),
        ("can", "kæn"),
        ("can't", "kænt"),
        ("could", "kʊd"),
        ("would", "wʊd"),
        ("should", "ʃʊd"),
        ("will", "wɪl"),
        ("won't", "woʊnt"),
        ("do", "duː"),
        ("does", "dʌz"),
        ("did", "dɪd"),
        ("don't", "doʊnt"),
        ("doesn't", "ˈdʌzənt"),
        ("didn't", "ˈdɪdənt"),
        ("said", "sɛd"),
        ("say", "seɪ"),
        ("says", "sɛz"),
        ("use", "juːz"),
        ("each", "iːʧ"),
        ("if", "ɪf"),
        ("up", "ʌp"),
        ("out", "aʊt"),
        ("about", "əˈbaʊt"),
        ("other", "ˈʌðɚ"),
        ("many", "ˈmɛni"),
        ("any", "ˈɛni"),
        ("some", "sʌm"),
        ("then", "ðɛn"),
        ("than", "ðæn"),
        ("so", "soʊ"),
        ("no", "noʊ"),
        ("yes", "jɛs"),
        ("make", "meɪk"),
        ("made", "meɪd"),
        ("like", "laɪk"),
        ("into", "ˈɪntuː"),
        ("time", "taɪm"),
        ("look", "lʊk"),
        ("more", "mɔɹ"),
        ("write", "ɹaɪt"),
        ("go", "ɡoʊ"),
        ("see", "siː"),
        ("way", "weɪ"),
        ("people", "ˈpiːpəl"),
        ("water", "ˈwɔtɚ"),
        ("first", "fɜɹst"),
        ("new", "nuː"),
        ("now", "naʊ"),
        ("find", "faɪnd"),
        ("long", "lɔŋ"),
        ("down", "daʊn"),
        ("day", "deɪ"),
        ("get", "ɡɛt"),
        ("come", "kʌm"),
        ("may", "meɪ"),
        ("part", "pɑɹt"),
        ("good", "ɡʊd"),
        ("great", "ɡɹeɪt"),
        ("here", "hɪɹ"),
        ("very", "ˈvɛɹi"),
        ("every", "ˈɛvɹi"),
        ("only", "ˈoʊnli"),
        ("work", "wɜɹk"),
        ("word", "wɜɹd"),
        ("world", "wɜɹld"),
        ("hello", "həˈloʊ"),
        ("hi", "haɪ"),
        ("please", "pliːz"),
        ("thank", "θæŋk"),
        ("thanks", "θæŋks"),
        ("through", "θɹuː"),
        ("though", "ðoʊ"),
        ("thought", "θɔːt"),
        ("enough", "ɪˈnʌf"),
        ("laugh", "læf"),
        ("know", "noʊ"),
        ("knight", "naɪt"),
        ("night", "naɪt"),
        ("light", "laɪt"),
        ("right", "ɹaɪt"),
        ("high", "haɪ"),
        ("eye", "aɪ"),
        ("buy", "baɪ"),
        ("woman", "ˈwʊmən"),
        ("women", "ˈwɪmɪn"),
        ("love", "lʌv"),
        ("move", "muːv"),
        ("give", "ɡɪv"),
        ("live", "lɪv"),
        ("done", "dʌn"),
        ("gone", "ɡɔːn"),
        ("none", "nʌn"),
        ("because", "bɪˈkɔːz"),
        ("before", "bɪˈfɔɹ"),
        ("after", "ˈæftɚ"),
        ("again", "əˈɡɛn"),
        ("always", "ˈɔːlweɪz"),
        ("voice", "vɔɪs"),
        ("audio", "ˈɔːdioʊ"),
        ("speech", "spiːʧ"),
        ("local", "ˈloʊkəl"),
        ("model", "ˈmɑdəl"),
        ("english", "ˈɪŋɡlɪʃ"),
        ("kokoro", "koʊˈkoʊɹoʊ"),
        ("palito", "pəˈliːtoʊ"),
        ("mister", "ˈmɪstɚ"),
        ("missus", "ˈmɪsɪz"),
        ("doctor", "ˈdɑktɚ"),
        ("saint", "seɪnt"),
        // Numbers & normalization vocabulary
        ("zero", "ˈzɪɹoʊ"),
        ("one", "wʌn"),
        ("two", "tuː"),
        ("three", "θɹiː"),
        ("four", "fɔɹ"),
        ("five", "faɪv"),
        ("six", "sɪks"),
        ("seven", "ˈsɛvən"),
        ("eight", "eɪt"),
        ("nine", "naɪn"),
        ("ten", "tɛn"),
        ("eleven", "ɪˈlɛvən"),
        ("twelve", "twɛlv"),
        ("thirteen", "θɜɹˈtiːn"),
        ("fourteen", "fɔɹˈtiːn"),
        ("fifteen", "fɪfˈtiːn"),
        ("sixteen", "sɪksˈtiːn"),
        ("seventeen", "ˌsɛvənˈtiːn"),
        ("eighteen", "eɪˈtiːn"),
        ("nineteen", "naɪnˈtiːn"),
        ("twenty", "ˈtwɛnti"),
        ("thirty", "ˈθɜɹti"),
        ("forty", "ˈfɔɹti"),
        ("fifty", "ˈfɪfti"),
        ("sixty", "ˈsɪksti"),
        ("seventy", "ˈsɛvənti"),
        ("eighty", "ˈeɪti"),
        ("ninety", "ˈnaɪnti"),
        ("hundred", "ˈhʌndɹəd"),
        ("thousand", "ˈθaʊzənd"),
        ("million", "ˈmɪljən"),
        ("billion", "ˈbɪljən"),
        ("point", "pɔɪnt"),
        ("minus", "ˈmaɪnəs"),
        ("plus", "plʌs"),
        ("percent", "pɚˈsɛnt"),
        ("dollars", "ˈdɑlɚz"),
        ("dollar", "ˈdɑlɚ"),
    ])
}

fn english_g2p_word(word: &str, lexicon: &HashMap<&'static str, &'static str>) -> String {
    // Handle simple English inflectional suffixes when the stem is in the lexicon.
    if let Some(stem) = word.strip_suffix("'s")
        && let Some(&base) = lexicon.get(stem)
    {
        return format!("{base}z");
    }
    if word.len() > 3
        && let Some(stem) = word.strip_suffix('s')
        && let Some(&base) = lexicon.get(stem)
    {
        let suffix = if base.ends_with(['p', 't', 'k', 'f', 'θ']) {
            "s"
        } else if base.ends_with(['s', 'z', 'ʃ', 'ʒ', 'ʧ', 'ʤ']) {
            "ɪz"
        } else {
            "z"
        };
        return format!("{base}{suffix}");
    }

    let chars: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if chars.is_empty() {
        return String::new();
    }

    let n = chars.len();
    let has_silent_final_e = n >= 3
        && chars[n - 1] == 'e'
        && !is_ascii_vowel(chars[n - 2])
        && chars[..n - 2].iter().any(|&c| is_ascii_vowel(c));
    let effective_len = if has_silent_final_e { n - 1 } else { n };

    let mut out = String::with_capacity(n * 2);
    let mut i = 0usize;

    while i < effective_len {
        let rest = &chars[i..effective_len];

        // 4-letter suffixes & clusters
        if rest.starts_with(&['t', 'i', 'o', 'n']) {
            out.push_str("ʃən");
            i += 4;
            continue;
        }
        if rest.starts_with(&['s', 'i', 'o', 'n']) {
            out.push_str("ʒən");
            i += 4;
            continue;
        }
        if rest.starts_with(&['o', 'u', 'g', 'h']) {
            out.push_str("oʊ");
            i += 4;
            continue;
        }
        if rest.starts_with(&['e', 'i', 'g', 'h']) {
            out.push_str("eɪ");
            i += 4;
            continue;
        }

        // 3-letter clusters
        if rest.starts_with(&['i', 'g', 'h']) {
            out.push_str("aɪ");
            i += 3;
            continue;
        }
        if rest.starts_with(&['t', 'c', 'h']) {
            out.push('ʧ');
            i += 3;
            continue;
        }
        if rest.starts_with(&['d', 'g', 'e']) {
            out.push('ʤ');
            i += 3;
            continue;
        }
        if rest.starts_with(&['s', 'c', 'h']) {
            out.push_str("sk");
            i += 3;
            continue;
        }

        // 2-letter clusters
        if rest.len() >= 2 {
            let pair = (rest[0], rest[1]);
            let matched = match pair {
                ('c', 'h') => Some("ʧ"),
                ('s', 'h') => Some("ʃ"),
                ('t', 'h') => Some("θ"),
                ('p', 'h') => Some("f"),
                ('w', 'h') => Some("w"),
                ('n', 'g') => Some("ŋ"),
                ('c', 'k') => Some("k"),
                ('q', 'u') => Some("kw"),
                ('k', 'n') if i == 0 => Some("n"),
                ('w', 'r') if i == 0 => Some("ɹ"),
                ('g', 'n') if i == 0 => Some("n"),
                ('e', 'e') | ('e', 'a') => Some("iː"),
                ('o', 'o') => Some("uː"),
                ('o', 'u') | ('o', 'w') => Some("aʊ"),
                ('o', 'i') | ('o', 'y') => Some("ɔɪ"),
                ('a', 'i') | ('a', 'y') => Some("eɪ"),
                ('a', 'u') | ('a', 'w') => Some("ɔː"),
                ('e', 'i') | ('e', 'y') => Some("eɪ"),
                ('i', 'e') => Some("iː"),
                ('e', 'r') | ('i', 'r') | ('u', 'r') => Some("ɚ"),
                ('a', 'r') => Some("ɑɹ"),
                ('o', 'r') => Some("ɔɹ"),
                _ => None,
            };
            if let Some(ipa) = matched {
                out.push_str(ipa);
                i += 2;
                continue;
            }
        }

        let ch = chars[i];
        let next = chars.get(i + 1).copied();

        // Deduplicate double consonants (e.g., `tt` -> `t`).
        if !is_ascii_vowel(ch) && next == Some(ch) && i + 1 < effective_len {
            i += 1;
            continue;
        }

        // Long vowel before consonant + silent final 'e' (CVCe pattern).
        let is_long_cvce = has_silent_final_e && i + 2 == effective_len && is_ascii_vowel(ch);

        let mapped: &str = match ch {
            'a' => {
                if is_long_cvce {
                    "eɪ"
                } else {
                    "æ"
                }
            }
            'e' => {
                if is_long_cvce {
                    "iː"
                } else {
                    "ɛ"
                }
            }
            'i' => {
                if is_long_cvce {
                    "aɪ"
                } else {
                    "ɪ"
                }
            }
            'o' => {
                if is_long_cvce {
                    "oʊ"
                } else {
                    "ɑ"
                }
            }
            'u' => {
                if is_long_cvce {
                    "juː"
                } else {
                    "ʌ"
                }
            }
            'y' => {
                if i == 0 {
                    "j"
                } else if i + 1 == effective_len {
                    "i"
                } else {
                    "ɪ"
                }
            }
            'b' => "b",
            'c' => {
                if matches!(next, Some('e' | 'i' | 'y')) {
                    "s"
                } else {
                    "k"
                }
            }
            'd' => "d",
            'f' => "f",
            'g' => {
                if matches!(next, Some('e' | 'i' | 'y')) {
                    "ʤ"
                } else {
                    "ɡ"
                }
            }
            'h' => "h",
            'j' => "ʤ",
            'k' => "k",
            'l' => "l",
            'm' => "m",
            'n' => "n",
            'p' => "p",
            'q' => "k",
            'r' => "ɹ",
            's' => "s",
            't' => "t",
            'v' => "v",
            'w' => "w",
            'x' => "ks",
            'z' => "z",
            _ => "",
        };
        out.push_str(mapped);
        i += 1;
    }

    // Add primary stress mark on multi-character content words if none present.
    if chars.len() >= 4 && !out.contains('ˈ') {
        format!("ˈ{out}")
    } else {
        out
    }
}

fn is_ascii_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u')
}

// ---------------------------------------------------------------------------
// Portuguese (PT-BR) Lexicon + Grapheme-to-Phoneme Rules
// ---------------------------------------------------------------------------

fn build_portuguese_lexicon() -> HashMap<&'static str, &'static str> {
    HashMap::from([
        // Core function words & contractions
        ("o", "u"),
        ("a", "a"),
        ("os", "us"),
        ("as", "as"),
        ("e", "i"),
        ("é", "ˈɛ"),
        ("um", "ũ"),
        ("uma", "ˈumɐ"),
        ("uns", "ũs"),
        ("umas", "ˈumɐs"),
        ("de", "ʤi"),
        ("do", "du"),
        ("da", "da"),
        ("dos", "dus"),
        ("das", "das"),
        ("em", "ẽj"),
        ("no", "nu"),
        ("na", "na"),
        ("nos", "nus"),
        ("nas", "nas"),
        ("por", "puʁ"),
        ("pelo", "ˈpelu"),
        ("pela", "ˈpelɐ"),
        ("para", "ˈpaɾɐ"),
        ("com", "kõ"),
        ("sem", "sẽj"),
        ("que", "ki"),
        ("quem", "kẽj"),
        ("qual", "kwaw"),
        ("quando", "ˈkwɐ̃du"),
        ("como", "ˈkomu"),
        ("onde", "ˈõʤi"),
        ("porque", "puʁˈke"),
        ("não", "nɐ̃w"),
        ("sim", "sĩ"),
        ("são", "sɐ̃w"),
        ("era", "ˈɛɾɐ"),
        ("foi", "foj"),
        ("ser", "seʁ"),
        ("estar", "isˈtaʁ"),
        ("está", "isˈta"),
        ("estão", "isˈtɐ̃w"),
        ("ter", "teʁ"),
        ("tem", "tẽj"),
        ("têm", "tẽj"),
        ("fazer", "faˈzeʁ"),
        ("faz", "fas"),
        ("ir", "iʁ"),
        ("vai", "vaj"),
        ("vão", "vɐ̃w"),
        ("muito", "ˈmũjtu"),
        ("mais", "majs"),
        ("menos", "ˈmenus"),
        ("também", "tɐ̃ˈbẽj"),
        ("já", "ʒa"),
        ("ainda", "aˈĩdɐ"),
        ("agora", "aˈɡɔɾɐ"),
        ("aqui", "aˈki"),
        ("ali", "aˈli"),
        ("lá", "la"),
        ("bem", "bẽj"),
        ("bom", "bõ"),
        ("boa", "ˈboɐ"),
        ("olá", "oˈla"),
        ("oi", "oj"),
        ("tudo", "ˈtudu"),
        ("mundo", "ˈmũdu"),
        ("obrigado", "obɾiˈɡadu"),
        ("obrigada", "obɾiˈɡadɐ"),
        ("favor", "faˈvoʁ"),
        ("você", "voˈse"),
        ("vocês", "voˈses"),
        ("eu", "ew"),
        ("ele", "ˈeli"),
        ("ela", "ˈɛlɐ"),
        ("nós", "nɔs"),
        ("eles", "ˈelis"),
        ("elas", "ˈɛlɐs"),
        ("meu", "mew"),
        ("minha", "ˈmiɲɐ"),
        ("seu", "sew"),
        ("sua", "ˈsuɐ"),
        ("nosso", "ˈnɔsu"),
        ("nossa", "ˈnɔsɐ"),
        ("isso", "ˈisu"),
        ("isto", "ˈistu"),
        ("português", "poʁtuˈɡes"),
        ("brasil", "bɾaˈziw"),
        ("voz", "vɔs"),
        ("áudio", "ˈawʤiu"),
        ("senhor", "seˈɲoʁ"),
        ("senhora", "seˈɲɔɾɐ"),
        ("doutor", "dowˈtoʁ"),
        ("doutora", "dowˈtoɾɐ"),
        // Numbers & normalization vocabulary
        ("zero", "ˈzɛɾu"),
        ("dois", "dojs"),
        ("três", "tɾes"),
        ("quatro", "ˈkwatɾu"),
        ("cinco", "ˈsĩku"),
        ("seis", "sejs"),
        ("sete", "ˈsɛʧi"),
        ("oito", "ˈojtu"),
        ("nove", "ˈnɔvi"),
        ("dez", "dɛs"),
        ("onze", "ˈõzi"),
        ("doze", "ˈdozi"),
        ("treze", "ˈtɾezi"),
        ("quatorze", "kaˈtoʁzi"),
        ("quinze", "ˈkĩzi"),
        ("dezesseis", "ʤizeˈsejs"),
        ("dezessete", "ʤizeˈsɛʧi"),
        ("dezoito", "ʤiˈzojtu"),
        ("dezenove", "ʤizeˈnɔvi"),
        ("vinte", "ˈvĩʧi"),
        ("trinta", "ˈtɾĩtɐ"),
        ("quarenta", "kwaˈɾẽtɐ"),
        ("cinquenta", "sĩˈkwẽtɐ"),
        ("sessenta", "seˈsẽtɐ"),
        ("setenta", "seˈtẽtɐ"),
        ("oitenta", "ojˈtẽtɐ"),
        ("noventa", "noˈvẽtɐ"),
        ("cem", "sẽj"),
        ("cento", "ˈsẽtu"),
        ("duzentos", "duˈzẽtus"),
        ("trezentos", "tɾeˈzẽtus"),
        ("quatrocentos", "kwatɾoˈsẽtus"),
        ("quinhentos", "kiˈɲẽtus"),
        ("seiscentos", "sejˈsẽtus"),
        ("setecentos", "sɛʧiˈsẽtus"),
        ("oitocentos", "ojtoˈsẽtus"),
        ("novecentos", "nɔviˈsẽtus"),
        ("mil", "miw"),
        ("milhão", "miˈʎɐ̃w"),
        ("milhões", "miˈʎõjs"),
        ("bilhão", "biˈʎɐ̃w"),
        ("bilhões", "biˈʎõjs"),
        ("vírgula", "ˈviʁɡulɐ"),
        ("reais", "ʁeˈajs"),
        ("dólares", "ˈdɔlaɾis"),
    ])
}

fn is_pt_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'á'
            | 'à'
            | 'â'
            | 'ã'
            | 'é'
            | 'ê'
            | 'í'
            | 'ó'
            | 'ô'
            | 'õ'
            | 'ú'
    )
}

fn portuguese_g2p_word(word: &str) -> String {
    let chars: Vec<char> = word.chars().filter(|c| c.is_alphabetic()).collect();
    if chars.is_empty() {
        return String::new();
    }
    let n = chars.len();
    let mut out = String::with_capacity(n * 2);
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        // Nasal diphthongs: ão, ãe, õe
        if ch == 'ã' && next == Some('o') {
            out.push_str("ɐ̃w");
            i += 2;
            continue;
        }
        if ch == 'ã' && next == Some('e') {
            out.push_str("ɐ̃j");
            i += 2;
            continue;
        }
        if ch == 'õ' && next == Some('e') {
            out.push_str("õj");
            i += 2;
            continue;
        }

        // Digraphs: lh, nh, ch, rr, ss, qu, gu, sc/sç/xc before e/i
        if let Some(nx) = next {
            match (ch, nx) {
                ('l', 'h') => {
                    out.push('ʎ');
                    i += 2;
                    continue;
                }
                ('n', 'h') => {
                    out.push('ɲ');
                    i += 2;
                    continue;
                }
                ('c', 'h') => {
                    out.push('ʃ');
                    i += 2;
                    continue;
                }
                ('r', 'r') => {
                    out.push('ʁ');
                    i += 2;
                    continue;
                }
                ('s', 's') => {
                    out.push('s');
                    i += 2;
                    continue;
                }
                ('q', 'u') => {
                    if matches!(next2, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                        out.push('k');
                    } else {
                        out.push_str("kw");
                    }
                    i += 2;
                    continue;
                }
                ('g', 'u') => {
                    if matches!(next2, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                        out.push('ɡ');
                    } else {
                        out.push_str("ɡw");
                    }
                    i += 2;
                    continue;
                }
                ('s', 'c') | ('s', 'ç') | ('x', 'c')
                    if matches!(next2, Some('e' | 'i' | 'é' | 'ê' | 'í')) =>
                {
                    out.push('s');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        // Vowel + nasal coda (m/n at word end or before consonant)
        if matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u')
            && matches!(next, Some('m' | 'n'))
            && !next2.is_some_and(is_pt_vowel)
            && next2 != Some('h')
        {
            match ch {
                'a' => out.push_str("ɐ̃"),
                'e' => out.push('ẽ'),
                'i' => out.push('ĩ'),
                'o' => out.push('õ'),
                'u' => out.push('ũ'),
                _ => {}
            }
            if i + 2 == n && ch == 'e' && next == Some('m') {
                out.push('j');
            }
            i += 2;
            continue;
        }

        // PT-BR palatalization of t/d before i or unstressed final e
        if ch == 't'
            && (matches!(next, Some('i' | 'í'))
                || (next == Some('e') && i + 2 == n))
        {
            out.push('ʧ');
            i += 1;
            continue;
        }
        if ch == 'd'
            && (matches!(next, Some('i' | 'í'))
                || (next == Some('e') && i + 2 == n))
        {
            out.push('ʤ');
            i += 1;
            continue;
        }

        let mapped: &str = match ch {
            'á' => "ˈa",
            'à' => "a",
            'â' => "ˈɐ",
            'ã' => "ɐ̃",
            'é' => "ˈɛ",
            'ê' => "ˈe",
            'í' => "ˈi",
            'ó' => "ˈɔ",
            'ô' => "ˈo",
            'õ' => "õ",
            'ú' => "ˈu",
            'a' => {
                if i + 1 == n && n > 1 {
                    "ɐ"
                } else {
                    "a"
                }
            }
            'e' => {
                if i + 1 == n && n > 1 {
                    "i"
                } else {
                    "e"
                }
            }
            'i' => "i",
            'o' => {
                if i + 1 == n && n > 1 {
                    "u"
                } else {
                    "o"
                }
            }
            'u' => "u",
            'b' => "b",
            'c' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                    "s"
                } else {
                    "k"
                }
            }
            'ç' => "s",
            'd' => "d",
            'f' => "f",
            'g' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                    "ʒ"
                } else {
                    "ɡ"
                }
            }
            'h' => "",
            'j' => "ʒ",
            'k' => "k",
            'l' => {
                // Brazilian Portuguese syllable-coda L-vocalization (`brasil` -> `bɾaˈziw`).
                if next.is_none() || !next.is_some_and(is_pt_vowel) {
                    "w"
                } else {
                    "l"
                }
            }
            'm' => "m",
            'n' => "n",
            'p' => "p",
            'q' => "k",
            'r' => {
                if i == 0 || i + 1 == n || matches!(prev, Some('l' | 'n' | 's')) {
                    "ʁ"
                } else {
                    "ɾ"
                }
            }
            's' => {
                if prev.is_some_and(is_pt_vowel) && next.is_some_and(is_pt_vowel) {
                    "z"
                } else {
                    "s"
                }
            }
            't' => "t",
            'v' => "v",
            'w' => "w",
            'x' => {
                if i == 0 {
                    "ʃ"
                } else if prev == Some('e') && next.is_some_and(is_pt_vowel) {
                    "z"
                } else {
                    "ʃ"
                }
            }
            'y' => "i",
            'z' => {
                if i + 1 == n {
                    "s"
                } else {
                    "z"
                }
            }
            _ => "",
        };
        out.push_str(mapped);
        i += 1;
    }

    if n >= 3 && !out.contains('ˈ') {
        format!("ˈ{out}")
    } else {
        out
    }
}
