use super::*;
use crate::tools::{ToolDef, ToolMode, call_grammar::call_grammar};
use serde_json::json;

/// Bytes 0..=255, a few multi-byte pieces, one control and two EOG tokens.
const PIECES: &[&[u8]] = &[
    b"{\"", b"\": ", b", \"", b"true", b"null", b"\"}", b"name", b"  ",
];
const CONTROL: usize = 256 + PIECES.len();
const EOG: [usize; 2] = [CONTROL + 1, CONTROL + 2];
const VOCAB: usize = CONTROL + 3;

fn bytes(id: usize) -> Option<&'static [u8]> {
    const SINGLE: [u8; 256] = {
        let mut all = [0u8; 256];
        let mut i = 0;
        while i < 256 {
            all[i] = i as u8;
            i += 1;
        }
        all
    };
    match id {
        0..256 => Some(&SINGLE[id..id + 1]),
        _ if id < CONTROL => Some(PIECES[id - 256]),
        _ => None,
    }
}

fn decoder() -> JsonDecoder {
    JsonDecoder::new(VOCAB, bytes, |id| EOG.contains(&(id as usize))).unwrap()
}

/// Whether the grammar accepts `text` byte by byte and is complete after it.
fn accepts(grammar: &str, text: &str) -> bool {
    let mut constraint = decoder().lark_constraint(grammar).unwrap();
    feed(&mut constraint, text) && constraint.is_complete()
}

fn feed(constraint: &mut Constraint, text: &str) -> bool {
    let logits = vec![0.0; VOCAB];
    for byte in text.bytes() {
        constraint.mask_logits(&logits).unwrap();
        if !constraint.allowed(i32::from(byte)) {
            return false;
        }
        constraint.accept(i32::from(byte)).unwrap();
    }
    true
}

fn weather() -> ToolDef {
    ToolDef {
        name: "weather".into(),
        parameters: json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
        }),
    }
}

#[test]
fn call_grammar_fixes_key_order_names_and_schema() {
    let grammar = call_grammar(&[weather()], &ToolMode::Auto);
    assert!(accepts(&grammar, "\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Rio\"}}\n"));
    assert!(accepts(&grammar, "{\"name\": \"weather\", \"arguments\": {\"city\": \"Rio\"}}"));
    assert!(!accepts(&grammar, "{\"arguments\": {\"city\": \"Rio\"}, \"name\": \"weather\"}"));
    assert!(!accepts(&grammar, "{\"name\": \"other\", \"arguments\": {\"city\": \"Rio\"}}"));
    assert!(!accepts(&grammar, "{\"name\": \"weather\", \"arguments\": {\"city\": 1}}"));
    assert!(!accepts(&grammar, "{\"name\": \"weather\", \"arguments\": {\"city\": \"Rio\"}"));
}

#[test]
fn call_grammar_escapes_any_tool_name() {
    let name = "a\"b\\ç";
    let defs = [ToolDef { name: name.into(), parameters: json!({"type": "object"}) }];
    let text = format!("{{\"name\": {}, \"arguments\": {{}}}}", serde_json::to_string(name).unwrap());
    assert!(accepts(&call_grammar(&defs, &ToolMode::Auto), &text));
}

#[test]
fn call_grammar_keeps_schema_text_with_braces_and_quotes() {
    let defs = [ToolDef {
        name: "t".into(),
        parameters: json!({
            "type": "object",
            "description": "use } and \" and %json",
            "properties": {"a": {"enum": ["}", "\""]}},
            "required": ["a"]
        }),
    }];
    let grammar = call_grammar(&defs, &ToolMode::Auto);
    assert!(accepts(&grammar, "{\"name\": \"t\", \"arguments\": {\"a\": \"}\"}}"));
}

#[test]
fn named_mode_allows_only_that_tool() {
    let object = json!({"type": "object"});
    let defs = [
        ToolDef { name: "a".into(), parameters: object.clone() },
        ToolDef { name: "b".into(), parameters: object },
    ];
    let grammar = call_grammar(&defs, &ToolMode::Named("b".into()));
    assert!(accepts(&grammar, "{\"name\": \"b\", \"arguments\": {}}"));
    assert!(!accepts(&grammar, "{\"name\": \"a\", \"arguments\": {}}"));
    let any = call_grammar(&defs, &ToolMode::Required);
    assert!(accepts(&any, "{\"name\": \"a\", \"arguments\": {}}"));
    assert!(accepts(&any, "{\"name\": \"b\", \"arguments\": {}}"));
}

#[test]
fn fresh_constraint_is_independent_of_the_original() {
    let grammar = call_grammar(&[weather()], &ToolMode::Auto);
    let original = decoder().lark_constraint(&grammar).unwrap();
    let mut used = original.fresh();
    assert!(feed(&mut used, "{\"name\": \"weather\", "));
    let mut other = original.fresh();
    assert!(feed(&mut other, "{\"name\": \"weather\", \"arguments\": {\"city\": \"Rio\"}}"));
    assert!(other.is_complete() && !used.is_complete());
}

/// SplitMix64, for reproducible random logits.
struct Noise(u64);

impl Noise {
    fn logits(&mut self) -> Vec<f32> {
        (0..VOCAB)
            .map(|_| {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 * 8.0
            })
            .collect()
    }
}

/// Decodes with random logits until an EOG token; returns the text.
fn decode(schema: &JsonSchema, seed: u64, sampled: bool) -> String {
    let mut constraint = decoder().constraint(schema).unwrap();
    let mut sampler = crate::sampling::Sampler::new(crate::sampling::Sampling {
        temperature: if sampled { 1.0 } else { 0.0 },
        seed: Some(seed),
        ..crate::sampling::Sampling::GREEDY
    })
    .unwrap();
    let mut noise = Noise(seed);
    let mut text = Vec::new();
    for _ in 0..2000 {
        let mut logits = noise.logits();
        // Favour closing strings and containers so values stay short.
        for byte in [b'"', b'}', b']'] {
            logits[byte as usize] += 3.0;
        }
        let token = constraint.sample(&logits, |l| sampler.sample(l)).unwrap() as usize;
        if EOG.contains(&token) {
            assert!(constraint.is_complete());
            return String::from_utf8(text).unwrap();
        }
        assert_ne!(token, CONTROL, "control tokens are never allowed");
        text.extend_from_slice(bytes(token).unwrap());
    }
    panic!("no end of generation: {}", String::from_utf8_lossy(&text));
}

fn schemas() -> Vec<Value> {
    vec![
        json!({"type": "object"}),
        json!({
            "type": "object",
            "properties": {"name": {"type": "string", "maxLength": 12}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": false
        }),
        json!({
            "type": "array",
            "items": {"type": "number", "minimum": -1000, "maximum": 1000},
            "maxItems": 5
        }),
        json!({"enum": ["red", "green", 3, null]}),
        json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string", "maxLength": 6}, "maxItems": 3},
                "note": {"type": ["string", "null"], "maxLength": 8}
            },
            "required": ["ok", "tags", "note"],
            "additionalProperties": false
        }),
    ]
}

#[test]
fn greedy_and_sampled_output_always_validates() {
    for schema in schemas() {
        let validator = jsonschema::validator_for(&schema).unwrap();
        let constrained = JsonSchema::new(schema.clone()).unwrap();
        for seed in 0..12 {
            for sampled in [false, true] {
                let text = decode(&constrained, seed, sampled);
                let value: Value = match serde_json::from_str(&text) {
                    Ok(value) => value,
                    // Valid JSON, but an unbounded `number` can take an
                    // exponent beyond f64 (documented; bound it to avoid).
                    Err(e) if e.to_string().contains("number out of range") => continue,
                    Err(e) => panic!("{text:?} does not parse: {e}"),
                };
                assert!(validator.is_valid(&value), "{text} violates {schema}");
            }
        }
    }
}

#[test]
fn eog_is_allowed_only_once_the_value_is_complete() {
    let schema = JsonSchema::new(json!({"type": "boolean"})).unwrap();
    let mut constraint = decoder().constraint(&schema).unwrap();
    // The model prefers an EOG token, then "{", then "true".
    let mut logits = vec![0.0f32; VOCAB];
    logits[EOG[1]] = 9.0;
    logits[b'{' as usize] = 8.0;
    logits[256 + 3] = 7.0;
    let greedy = |l: &[f32]| crate::sampling::Sampler::new(Default::default())?.sample(l);
    assert_eq!(constraint.sample(&logits, greedy).unwrap(), 256 + 3);
    assert!(constraint.is_complete());
    // Both EOG tokens are allowed now; the model's favourite wins.
    assert_eq!(constraint.sample(&logits, greedy).unwrap(), EOG[1] as i32);
}

#[test]
fn a_draw_outside_the_mask_falls_back_to_the_best_allowed_token() {
    let schema = JsonSchema::new(json!({"type": "null"})).unwrap();
    let mut constraint = decoder().constraint(&schema).unwrap();
    let mut logits = vec![0.0f32; VOCAB];
    logits[b'n' as usize] = 1.0;
    logits[256 + 4] = 2.0;
    let token = constraint.sample(&logits, |_| Ok(CONTROL as i32)).unwrap();
    assert_eq!(token, 256 + 4);
}

#[test]
fn rejects_unsupported_and_malformed_schemas() {
    for (schema, needle) in [
        (json!(true), "must be an object"),
        (json!([1]), "must be an object"),
        (
            json!({"type": "object", "x-guidance": {"lenient": true}}),
            "x-guidance",
        ),
        (json!({"type": "strange"}), "unsupported JSON schema"),
        (
            json!({"type": "object", "dependentSchemas": {"a": {}}}),
            "unsupported JSON schema",
        ),
        (json!({"type": "array", "uniqueItems": true}), "uniqueItems"),
        (json!({"not": {"type": "string"}}), "Unimplemented keys"),
        (
            json!({"type": "string", "format": "weird"}),
            "Unknown format",
        ),
    ] {
        let error = JsonSchema::new(schema.clone()).unwrap_err().to_string();
        assert!(error.contains(needle), "{schema}: {error}");
    }
    assert!(
        JsonSchema::parse("{not json")
            .unwrap_err()
            .to_string()
            .contains("not valid JSON")
    );
    // Annotations are fine.
    JsonSchema::new(json!({"title": "T", "description": "d", "type": "integer", "default": 1}))
        .unwrap();
    assert_eq!(
        JsonSchema::any_object().schema(),
        &json!({"type": "object"})
    );
}

#[test]
fn needs_an_end_of_generation_token() {
    let error = JsonDecoder::new(VOCAB, bytes, |_| false).err().unwrap();
    assert!(error.to_string().contains("end-of-generation"));
}

#[test]
fn whitespace_runs_are_bounded() {
    let schema =
        JsonSchema::new(json!({"type": "array", "items": {"type": "boolean"}, "maxItems": 2}))
            .unwrap();
    let mut constraint = decoder().constraint(&schema).unwrap();
    let greedy = |l: &[f32]| crate::sampling::Sampler::new(Default::default())?.sample(l);
    let mut noise = Noise(1);
    let mut text = Vec::new();
    for _ in 0..1000 {
        let mut logits = noise.logits();
        // A model that would rather print blank space than anything else.
        for token in [b' ' as usize, b'\n' as usize, 256 + 7] {
            logits[token] += 20.0;
        }
        let token = constraint.sample(&logits, greedy).unwrap() as usize;
        if EOG.contains(&token) {
            let text = String::from_utf8(text).unwrap();
            let longest = text.split(|c: char| !c.is_whitespace()).map(str::len).max();
            assert!(longest <= Some(MAX_WHITESPACE), "{text:?}");
            serde_json::from_str::<Value>(&text).unwrap();
            return;
        }
        text.extend_from_slice(bytes(token).unwrap());
    }
    panic!(
        "whitespace never ended: {:?}",
        String::from_utf8_lossy(&text)
    );
}

#[test]
fn canonical_tokenizer_fast_forwards_multi_token_schema_and_tool_spans() {
    use crate::gguf::{Gguf, Value as GgufVal};
    use crate::tools::call_grammar::{CallGrammarShape, call_grammar_for};
    use std::collections::HashMap;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("models/SmolLM2-135M-Instruct-Q4_K_M.gguf");
    let tokenizer = if path.exists() {
        Arc::new(Tokenizer::open(&path).unwrap())
    } else {
        // Self-contained fallback BPE vocabulary with multi-byte JSON tokens.
        let mut alphabet = [0u32; 256];
        let mut extra = 256u32;
        for (b, slot) in alphabet.iter_mut().enumerate() {
            *slot = if matches!(b as u8, 33..=126 | 161..=172 | 174..=255) {
                b as u32
            } else {
                let c = extra;
                extra += 1;
                c
            };
        }
        let enc = |s: &[u8]| -> String {
            s.iter()
                .map(|&b| char::from_u32(alphabet[b as usize]).unwrap())
                .collect()
        };
        let mut toks: Vec<String> = (0..=255u8).map(|b| enc(&[b])).collect();
        let mut types = vec![1u64; 256];
        toks.push("<|endoftext|>".into());
        types.push(3);
        let raw_merges: &[(&[u8], &[u8])] = &[
            (b"s", b"e"),
            (b"se", b"r"),
            (b"ser", b"v"),
            (b"serv", b"ice"),
            (b"i", b"c"),
            (b"ic", b"e"),
            (b"n", b"a"),
            (b"na", b"m"),
            (b"nam", b"e"),
            (b"\"", b":"),
            (b"\":", b" "),
            (b"t", b"r"),
            (b"tr", b"u"),
            (b"tru", b"e"),
        ];
        // Keep only valid incremental merges.
        let mut valid_merges = Vec::new();
        for &(l, r) in raw_merges {
            let ls = enc(l);
            let rs = enc(r);
            if toks.contains(&ls) && toks.contains(&rs) {
                let merged = format!("{ls}{rs}");
                if !toks.contains(&merged) {
                    toks.push(merged);
                    types.push(1);
                    valid_merges.push(format!("{ls} {rs}"));
                }
            }
        }
        let meta = HashMap::from([
            ("tokenizer.ggml.model".into(), GgufVal::Text("gpt2".into())),
            ("tokenizer.ggml.pre".into(), GgufVal::Text("gpt-2".into())),
            ("tokenizer.ggml.tokens".into(), GgufVal::Strings(toks)),
            ("tokenizer.ggml.token_type".into(), GgufVal::Integers(types)),
            ("tokenizer.ggml.merges".into(), GgufVal::Strings(valid_merges)),
            ("tokenizer.ggml.add_eos_token".into(), GgufVal::Bool(false)),
            ("tokenizer.ggml.eos_token_id".into(), GgufVal::Integer(256)),
        ]);
        let _ = Gguf::read_metadata;
        Arc::new(Tokenizer::from_metadata(&meta).unwrap())
    };

    let vocab = tokenizer.vocab_tokens();
    let eog_id = (0..vocab)
        .find(|&id| tokenizer.token_bytes(id).is_none())
        .expect("control/EOG token") as i32;
    let dec = JsonDecoder::with_tokenizer(vocab, tokenizer.clone(), |id| id == eog_id).unwrap();

    let schema = JsonSchema::new(json!({
        "type": "object",
        "properties": {
            "service_architecture_name": {"const": "palito-jump-forward"},
            "healthy_status": {"const": true}
        },
        "required": ["service_architecture_name", "healthy_status"],
        "additionalProperties": false
    }))
    .unwrap();
    let validator = jsonschema::validator_for(schema.schema()).unwrap();
    let mut constraint = dec.constraint(&schema).unwrap();
    let mut generated = Vec::new();
    let mut forced = 0usize;
    let mut sampled_draws = 0usize;
    let mut noise = Noise(99);
    for _ in 0..256 {
        if let Some(tok) = constraint.forced_next().unwrap() {
            forced += 1;
            generated.push(tok);
            continue;
        }
        let mut logits = vec![0.0f32; vocab];
        // Prefer compact JSON punctuation and EOG over optional whitespace runs.
        logits[eog_id as usize] = 10.0;
        for id in 0..vocab {
            if let Some(b) = tokenizer.token_bytes(id)
                && matches!(b, b"{" | b"{\"" | b"\"" | b":" | b": " | b"," | b", " | b"}")
            {
                logits[id] = 5.0;
            }
        }
        let _ = &mut noise;
        sampled_draws += 1;
        let tok = constraint
            .sample(&logits, |l| crate::sampling::Sampler::new(Default::default())?.sample(l))
            .unwrap();
        if tok == eog_id {
            break;
        }
        generated.push(tok);
    }
    let text = tokenizer.detokenize(&generated).unwrap();
    let parsed: Value = serde_json::from_str(&text).unwrap();
    assert!(validator.is_valid(&parsed), "{text}");
    assert!(
        forced >= 4 && forced > sampled_draws,
        "expected jump-forward splicing to dominate deterministic schema (forced={forced}, draws={sampled_draws}, text={text:?})"
    );

    // Tool-call grammar in Named mode splices the tool header deterministically.
    let defs = [ToolDef {
        name: "get_architecture_metrics".into(),
        parameters: json!({
            "type": "object",
            "properties": {"component_name": {"const": "scheduler"}},
            "required": ["component_name"],
            "additionalProperties": false
        }),
    }];
    let lark = call_grammar_for(
        &defs,
        &ToolMode::Named("get_architecture_metrics".into()),
        CallGrammarShape::Single { parameters_key: false },
    );
    let mut call_c = dec.lark_constraint(&lark).unwrap();
    let mut call_toks = Vec::new();
    let mut call_forced = 0usize;
    for _ in 0..256 {
        if let Some((tok, closed)) = call_c.forced_call_next(None).unwrap() {
            call_forced += 1;
            call_toks.push(tok);
            if closed {
                break;
            }
            continue;
        }
        let mut logits = vec![0.0f32; vocab];
        logits[eog_id as usize] = 10.0;
        for id in 0..vocab {
            if let Some(b) = tokenizer.token_bytes(id)
                && matches!(b, b"{" | b"{\"" | b"\"" | b":" | b": " | b"," | b"}")
            {
                logits[id] = 5.0;
            }
        }
        let mut sampler = crate::sampling::Sampler::new(Default::default()).unwrap();
        let (tok, closed) = call_c
            .sample_call(&logits, None, &mut |l| sampler.sample(l))
            .unwrap();
        if closed || tok == eog_id {
            break;
        }
        call_toks.push(tok);
    }
    let call_text = tokenizer.detokenize(&call_toks).unwrap();
    let call_val: Value = serde_json::from_str(call_text.trim()).unwrap();
    assert_eq!(call_val["name"], "get_architecture_metrics");
    assert_eq!(call_val["arguments"]["component_name"], "scheduler");
    assert!(call_forced >= 5, "expected forced tool-call tokens, got {call_forced}");
}

#[test]
fn constraint_exposes_packed_mask_words_and_accepts_device_token() {
    let schema = JsonSchema::new(json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": false
    }))
    .unwrap();
    let dec = decoder();
    let mut device_c = dec.constraint(&schema).unwrap();
    let mut host_c = dec.constraint(&schema).unwrap();

    let bit = |words: &[u32], id: usize| -> bool { (words[id / 32] >> (id % 32)) & 1 == 1 };

    let words = device_c.next_mask_words(VOCAB).unwrap().expect("mask words");
    assert_eq!(words.len(), VOCAB.div_ceil(32));
    assert!(bit(words, b'{' as usize), "'{{' must be allowed at start of object");
    assert!(!bit(words, b']' as usize), "']' must be disallowed at start of object");
    assert!(!bit(words, CONTROL), "control token must be disallowed");
    assert!(!bit(words, EOG[0]), "EOG must be disallowed before object is complete");

    let logits = vec![0.0f32; VOCAB];
    let brace = b'{' as i32;
    let trait_ref: &mut dyn LogitConstraint = &mut device_c;
    trait_ref.accept_token(brace).unwrap();
    let picked = host_c.sample(&logits, |_| Ok(brace)).unwrap();
    assert_eq!(picked, brace);

    let device_next = device_c
        .next_mask_words(VOCAB)
        .unwrap()
        .expect("mask words after '{'")
        .to_vec();
    let host_next = host_c
        .next_mask_words(VOCAB)
        .unwrap()
        .expect("host mask words after '{'")
        .to_vec();
    assert_eq!(device_next, host_next);

    // Advance both through the rest of `{"a":1}` and verify identical state and EOG allowance.
    for byte in b"\"a\":1}" {
        let tok = i32::from(*byte);
        let d_words = device_c.next_mask_words(VOCAB).unwrap().unwrap().to_vec();
        let h_words = host_c.next_mask_words(VOCAB).unwrap().unwrap().to_vec();
        assert_eq!(d_words, h_words);
        assert!(bit(&d_words, *byte as usize));
        device_c.accept_token(tok).unwrap();
        assert_eq!(host_c.sample(&logits, |_| Ok(tok)).unwrap(), tok);
    }

    assert!(device_c.is_complete());
    assert!(host_c.is_complete());
    let final_words = device_c.next_mask_words(VOCAB).unwrap().unwrap();
    assert!(bit(final_words, EOG[0]));
    assert!(bit(final_words, EOG[1]));
    device_c.accept_token(EOG[0] as i32).unwrap();
}
