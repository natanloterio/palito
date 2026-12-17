use palito::audio::{
    G2pLanguage, LocalG2p, TOKEN_EOT, TOKEN_NOTIMESTAMPS, TOKEN_SOT, TOKEN_TRANSCRIBE,
    WhisperTokenizer, ipa_vocab_id,
};

/// Helper: encodes raw UTF-8 bytes into GPT-2 / Whisper byte-level BPE piece string.
fn encode_gpt2_bpe_piece(text: &str) -> String {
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
        table[byte] = char::from_u32(code).unwrap();
    }
    text.as_bytes().iter().map(|&b| table[b as usize]).collect()
}

fn sample_whisper_vocab() -> Vec<String> {
    vec![
        encode_gpt2_bpe_piece("Hello"),   // 0
        encode_gpt2_bpe_piece(","),       // 1
        encode_gpt2_bpe_piece(" world"),  // 2 (starts with 'Ġ')
        encode_gpt2_bpe_piece("!"),       // 3
        // Multi-byte UTF-8 Portuguese word split across two BPE tokens: " Olá" + " ação"
        encode_gpt2_bpe_piece(" Ol"),     // 4
        // Split UTF-8 'á' (0xC3, 0xA1) across two tokens to verify cross-token UTF-8 reassembly:
        encode_gpt2_bpe_piece_bytes(&[0xC3]),       // 5
        encode_gpt2_bpe_piece_bytes(&[0xA1]),       // 6
        encode_gpt2_bpe_piece(" ação"),             // 7
        "<0x21>".to_string(),                       // 8 (GGUF hex byte fallback '!')
        TOKEN_EOT.to_string(),                      // 9
        TOKEN_SOT.to_string(),                      // 10
        "<|en|>".to_string(),                       // 11
        "<|pt|>".to_string(),                       // 12
        TOKEN_TRANSCRIBE.to_string(),               // 13
        TOKEN_NOTIMESTAMPS.to_string(),             // 14
        "<|0.00|>".to_string(),                     // 15
        "<|0.02|>".to_string(),                     // 16
        "<|1.50|>".to_string(),                     // 17
        "<|30.00|>".to_string(),                    // 18
    ]
}

fn encode_gpt2_bpe_piece_bytes(bytes: &[u8]) -> String {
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
        table[byte] = char::from_u32(code).unwrap();
    }
    bytes.iter().map(|&b| table[b as usize]).collect()
}

// ---------------------------------------------------------------------------
// WhisperTokenizer tests
// ---------------------------------------------------------------------------

#[test]
fn whisper_rejects_empty_vocab() {
    assert!(WhisperTokenizer::from_vocab(Vec::new()).is_err());
}

#[test]
fn whisper_special_token_stripping_and_eot_truncation() {
    let tok = WhisperTokenizer::from_vocab(sample_whisper_vocab()).unwrap();
    assert_eq!(tok.eot_id(), Some(9));
    assert_eq!(tok.sot_id(), Some(10));
    assert_eq!(tok.transcribe_id(), Some(13));
    assert_eq!(tok.notimestamps_id(), Some(14));
    assert_eq!(tok.timestamp_begin(), Some(15));

    let prompt = tok.initial_prompt_tokens(Some("en"), true, true);
    assert_eq!(prompt, vec![10, 11, 13, 14]);

    // Tokens after <|endoftext|> (9) must be ignored, and all special/timestamp tokens stripped.
    let seq = vec![10, 11, 13, 14, 15, 0, 1, 2, 3, 17, 9, 0, 2];
    assert_eq!(tok.filter_tokens(&seq), vec![0, 1, 2, 3]);
    assert_eq!(tok.decode(&seq), "Hello, world!");
    assert_eq!(
        tok.decode_i32(&seq.iter().map(|&x| x as i32).collect::<Vec<_>>()),
        "Hello, world!"
    );
}

#[test]
fn whisper_timestamp_detection_and_logit_suppression() {
    let tok = WhisperTokenizer::from_vocab(sample_whisper_vocab()).unwrap();
    for id in 0..=14 {
        assert!(!tok.is_timestamp_token(id), "id {id} should not be a timestamp");
    }
    for id in 15..=18 {
        assert!(tok.is_timestamp_token(id), "id {id} should be a timestamp");
        assert!(tok.is_special_token(id), "timestamp id {id} is also special");
    }

    let mut logits = vec![1.5f32; tok.vocab_size()];
    tok.suppress_timestamp_logits(&mut logits);
    for (id, &val) in logits.iter().enumerate() {
        if (15..=18).contains(&id) {
            assert_eq!(val, f32::NEG_INFINITY);
        } else {
            assert_eq!(val, 1.5);
        }
    }
}

#[test]
fn whisper_byte_level_bpe_decodes_multibyte_utf8_and_hex_fallback() {
    let tok = WhisperTokenizer::from_vocab(sample_whisper_vocab()).unwrap();
    // <|startoftranscript|>, <|pt|>, <|transcribe|>, <|0.00|>, " Ol", 0xC3, 0xA1, " ação", <0x21>, <|1.50|>, <|endoftext|>
    let seq = vec![10, 12, 13, 15, 4, 5, 6, 7, 8, 17, 9];
    assert_eq!(tok.decode(&seq), "Olá ação!");
}

// ---------------------------------------------------------------------------
// LocalG2p tests (English & Portuguese)
// ---------------------------------------------------------------------------

#[test]
fn g2p_english_normalization_and_phonemize_to_ids() {
    let g2p = LocalG2p::english();
    assert_eq!(g2p.language(), G2pLanguage::English);

    let normalized = g2p.normalize_text("Dr. Smith has 42 apples, $3.14, and 50% off!");
    assert_eq!(
        normalized,
        "doctor Smith has forty two apples, three point one four dollars, and fifty percent off!"
    );

    let ipa = g2p.phonemize("Hello, world! 2026.");
    assert!(!ipa.is_empty());
    assert!(ipa.contains(','));
    assert!(ipa.contains('!'));
    assert!(ipa.contains('.'));

    let ids1 = g2p.phonemize_to_ids("Hello, world! 2026.");
    let ids2 = g2p.phonemize_to_ids("Hello, world! 2026.");
    assert!(!ids1.is_empty());
    assert_eq!(ids1, ids2, "G2P must be deterministic");
    // Punctuation token IDs must be preserved in Kokoro vocab.
    assert!(ids1.contains(&ipa_vocab_id(',').unwrap()));
    assert!(ids1.contains(&ipa_vocab_id('!').unwrap()));
    assert!(ids1.contains(&ipa_vocab_id('.').unwrap()));
    assert!(ids1.iter().all(|&id| id > 0 && id <= 177));

    // Kokoro sequence wraps with BOS/EOS pad tokens (0).
    let seq = g2p.phonemize_to_kokoro_sequence("Hello world");
    assert_eq!(seq.first(), Some(&0));
    assert_eq!(seq.last(), Some(&0));
    assert_eq!(&seq[1..seq.len() - 1], g2p.phonemize_to_ids("Hello world").as_slice());
}

#[test]
fn g2p_english_rule_fallback_handles_oov_words() {
    let g2p = LocalG2p::english();
    // Out-of-lexicon words exercising digraphs/suffixes (`tion`, `ch`, `sh`, `igh`, CVCe).
    let ipa = g2p.phonemize("phonemization brightshine");
    assert!(ipa.contains('ʃ'), "expected 'ʃ' in {ipa}");
    assert!(ipa.contains("aɪ"), "expected 'aɪ' in {ipa}");
    let ids = g2p.phonemize_to_ids("phonemization brightshine");
    assert!(!ids.is_empty());
}

#[test]
fn g2p_portuguese_normalization_and_phonemize_to_ids() {
    let g2p = LocalG2p::portuguese();
    assert_eq!(g2p.language(), G2pLanguage::Portuguese);

    let normalized = g2p.normalize_text("Dr. João pagou R$ 42,50 com 10% de desconto!");
    assert_eq!(
        normalized,
        "doutor João pagou quarenta e dois vírgula cinco zero reais com dez por cento de desconto!"
    );

    let ipa = g2p.phonemize("Olá, Brasil! Tudo bem? 123.");
    assert!(!ipa.is_empty());
    assert!(ipa.contains("bɾaˈziw"), "expected PT-BR 'brasil' IPA in {ipa}");
    assert!(ipa.contains('?'));

    // Out-of-lexicon PT-BR rules: `lh` -> `ʎ`, `nh` -> `ɲ`, `ão` -> `ɐ̃w`, `ch` -> `ʃ`.
    let oov_ipa = g2p.phonemize("trabalho caminho coração chuva");
    assert!(oov_ipa.contains('ʎ'), "expected 'ʎ' in {oov_ipa}");
    assert!(oov_ipa.contains('ɲ'), "expected 'ɲ' in {oov_ipa}");
    assert!(oov_ipa.contains('ʃ'), "expected 'ʃ' in {oov_ipa}");
    assert!(oov_ipa.contains("ɐ̃w"), "expected 'ɐ̃w' in {oov_ipa}");

    let ids1 = g2p.phonemize_to_ids("Olá, Brasil! 123 corações.");
    let ids2 = g2p.phonemize_to_ids("Olá, Brasil! 123 corações.");
    assert!(!ids1.is_empty());
    assert_eq!(ids1, ids2, "Portuguese G2P must be deterministic");
    assert!(ids1.iter().all(|&id| id > 0 && id <= 177));
    // Nasal vowels ("corações" -> õ) must emit base vowel + nasal coda `ŋ` (112).
    assert!(ids1.contains(&ipa_vocab_id('o').unwrap()));
    assert!(ids1.contains(&ipa_vocab_id('ŋ').unwrap()));
}

#[test]
fn g2p_handles_empty_and_whitespace_input() {
    for g2p in [LocalG2p::english(), LocalG2p::portuguese()] {
        assert_eq!(g2p.phonemize(""), "");
        assert_eq!(g2p.phonemize("   \t\n "), "");
        assert!(g2p.phonemize_to_ids("   ").is_empty());
        assert!(g2p.phonemize_to_kokoro_sequence("   ").is_empty());
    }
}
