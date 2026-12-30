//! Measures Qwen4 MoE decode and prefill with the SSD expert tier (plan Task 5).
//!
//! Usage:
//!   moe-ssd-bench MODEL VRAM_GIB RAM (full|<fraction of expert bytes>|<GiB>G) \
//!       [PROMPT_TOKENS=2000] [DECODE_TOKENS=256] [MATMUL=int8-fast] [DRAFT=none|mtp]
//!
//! Prints one JSON line: prefill and decode speed, RAM hit rate and MB read per
//! decode token, and the GPU wait on the tier server split into SSD reads and the
//! rest (handshake and RAM-hit bookkeeping).
#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("moe-ssd-bench requires the cuda feature");
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use clap::ValueEnum;
    use palito::{
        Config, GenerationMode,
        cuda::{CudaMatmul, CudaOptions, DraftMode, DraftOptions},
        expert_ram::{RamTierStats, TierTiming},
    };
    use serde_json::json;
    use std::{path::Path, time::Instant};

    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("usage: moe-ssd-bench MODEL VRAM_GIB RAM [PROMPT_TOKENS] [DECODE_TOKENS] [MATMUL] [DRAFT]".into());
    }
    let model = Path::new(&args[0]);
    let vram_gib: f64 = args[1].parse()?;
    let expert_bytes = qwen4_expert_bytes(model)?;
    let ram_limit: Option<u64> = match args[2].as_str() {
        "full" => None,
        s if s.ends_with('G') => Some((s.trim_end_matches('G').parse::<f64>()? * (1u64 << 30) as f64) as u64),
        s => Some((s.parse::<f64>()? * expert_bytes as f64) as u64),
    };
    let prompt_tokens: usize = args.get(3).map_or(Ok(2000), |s| s.parse())?;
    let decode_tokens: usize = args.get(4).map_or(Ok(256), |s| s.parse())?;
    let matmul = match args.get(5) {
        Some(s) => CudaMatmul::from_str(s, true).map_err(|e| format!("matmul: {e}"))?,
        None => CudaMatmul::Int8Fast,
    };
    let draft = match args.get(6).map(String::as_str) {
        None | Some("none") => DraftMode::None,
        Some("mtp") => DraftMode::Mtp,
        Some(other) => return Err(format!("unknown draft mode {other}").into()),
    };
    if prompt_tokens == 0 || decode_tokens == 0 {
        return Err("token counts must be positive".into());
    }

    let config = Config {
        context_tokens: (prompt_tokens + decode_tokens + 64).next_power_of_two() as u32,
        batch_tokens: 512,
        prefill_chunk: 512,
        threads: 4,
    };
    let options = CudaOptions {
        memory_limit_bytes: (vram_gib * (1u64 << 30) as f64) as u64,
        kernel_cache_dir: palito::engine::default_kernel_cache(),
        matmul,
        draft: DraftOptions { mode: draft, tokens: None, adaptive: false },
        ram_limit_bytes: ram_limit,
        ..CudaOptions::default()
    };

    let t_open = Instant::now();
    let mut be = palito::cuda::open_backend(model, &config, options)?;
    let open_s = t_open.elapsed().as_secs_f64();

    let seed = "The history of computing spans mechanical calculators, vacuum tubes, transistors, \
integrated circuits and accelerators. Each step changed how memory, storage and buses were \
balanced against arithmetic. Explain, with concrete numbers where possible, ";
    let mut prompt = Vec::new();
    while prompt.len() < prompt_tokens {
        prompt.extend(be.tokenize(seed)?);
    }
    prompt.truncate(prompt_tokens);

    let snap = |be: &dyn palito::backend::Backend| {
        (
            be.expert_tier_stats().unwrap_or_default(),
            be.expert_tier_timing().unwrap_or_default(),
        )
    };

    be.reset()?;
    let (s0, t0) = snap(be.as_ref());
    let t_prefill = Instant::now();
    let batch_tokens = config.batch_tokens as usize;
    let last_start = (prompt.len() - 1) / batch_tokens * batch_tokens;
    for start in (0..last_start).step_by(batch_tokens) {
        be.evaluate(&prompt[start..start + batch_tokens], start as u32)?;
    }
    be.evaluate_for_sampling(&prompt[last_start..], last_start as u32)?;
    let first = be.sample_greedy()?;
    let prefill_s = t_prefill.elapsed().as_secs_f64();
    let (s1, t1) = snap(be.as_ref());

    let t_decode = Instant::now();
    let mut pos = prompt.len() as u32;
    let mut generated = vec![first];
    be.evaluate_for_sampling(&[first], pos)?;
    pos += 1;
    while generated.len() < decode_tokens {
        let batch = be.sample_tokens(decode_tokens - generated.len(), GenerationMode::FixedLength)?;
        if batch.is_empty() {
            return Err("backend returned no tokens".into());
        }
        let last = *batch.last().unwrap();
        pos += batch.len().saturating_sub(1) as u32;
        generated.extend_from_slice(&batch);
        if generated.len() < decode_tokens {
            be.evaluate_for_sampling(&[last], pos)?;
            pos += 1;
        }
    }
    let decode_s = t_decode.elapsed().as_secs_f64();
    let (s2, t2) = snap(be.as_ref());

    let phase = |a: RamTierStats, b: RamTierStats, ta: TierTiming, tb: TierTiming, secs: f64, toks: usize| {
        let hits = b.hits - a.hits;
        let misses = b.misses - a.misses;
        let bytes = b.bytes_read - a.bytes_read;
        let serve = (tb.serve_ns - ta.serve_ns) as f64 / 1e9;
        let load = (tb.load_ns - ta.load_ns) as f64 / 1e9;
        json!({
            "seconds": secs,
            "tok_per_s": toks as f64 / secs,
            "ram_hit_pct": 100.0 * hits as f64 / (hits + misses).max(1) as f64,
            "mb_read_per_tok": bytes as f64 / 1e6 / toks as f64,
            "ssd_gb_per_s": if load > 0.0 { bytes as f64 / 1e9 / load } else { 0.0 },
            "rings": tb.rings - ta.rings,
            "tier_wait_pct": 100.0 * serve / secs,
            "ssd_read_pct": 100.0 * load / secs,
            "handshake_pct": 100.0 * (serve - load) / secs,
            "ms_per_tok": 1e3 * secs / toks as f64,
            "tier_wait_ms_per_tok": 1e3 * serve / toks as f64,
            "ssd_read_ms_per_tok": 1e3 * load / toks as f64,
        })
    };

    let out = json!({
        "model": model.file_name().map(|s| s.to_string_lossy().into_owned()),
        "vram_gib": vram_gib,
        "ram": args[2],
        "ram_limit_bytes": ram_limit,
        "expert_bytes": expert_bytes,
        "matmul": format!("{matmul:?}"),
        "draft": format!("{draft:?}"),
        "open_s": open_s,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": generated.len(),
        "prefill": phase(s0, s1, t0, t1, prefill_s, prompt_tokens),
        "decode": phase(s1, s2, t1, t2, decode_s, generated.len()),
        "tokens_head": &generated[..generated.len().min(16)],
        "tokens_hash": fnv1a(&generated),
    });
    println!("{out}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn fnv1a(tokens: &[i32]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// Bytes of the routed expert tensors (`ffn_*_exps`) across all GGUF shards.
#[cfg(feature = "cuda")]
fn qwen4_expert_bytes(model: &std::path::Path) -> Result<u64, Box<dyn std::error::Error>> {
    const KNOWN: &[(&str, u64)] = &[("UD-IQ1_S", 7_851_737_088), ("Q8_0", 35_081_158_656)];
    let name = model.to_string_lossy();
    KNOWN
        .iter()
        .find(|(tag, _)| name.contains(tag))
        .map(|&(_, b)| b)
        .ok_or_else(|| format!("unknown expert size for {name}; add it to KNOWN").into())
}
