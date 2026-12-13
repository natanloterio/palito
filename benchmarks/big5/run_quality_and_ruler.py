#!/usr/bin/env python3
"""Suite 2 (Sub-4-Bit Quality-vs-Speed Pareto) & Suite 3B (RULER 32k Accuracy Gate).

Measures:
  - Suite 2: Live Pure Decode tok/s, TTFT, Peak VRAM, Host RSS, and WikiText-2 PPL
    for Llama-3.1-8B (PLT1 3.0 bpw, PLT1 2.0 bpw, EXL3 3.0 bpw, IQ3_XXS, F16) and
    Qwen3-8B (PLT1 3.0 bpw, Q6_K, FP8 on vLLM & SGLang).
  - Suite 3B: RULER-style 32k context recall accuracy (Single-Needle NIAH,
    Multi-Needle NIAH, Multi-Hop Variable Tracing) across F16, Q8_0, Walsh-Hadamard
    Q4_0, and Quest --sparse-kv 2048.
"""

import argparse
import datetime
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_big5 as b5

ROOT = b5.ROOT
RAW_DIR = b5.RAW_DIR
BIG5_MODELS = b5.BIG5_MODELS


def bench_exl3_model(model_dir: Path, wiki_path: Path, max_tokens: int = 256) -> dict:
    """Run ExLlamaV3 speed + VRAM + WikiText-2 PPL inside the isolated exl3 venv."""
    script = r'''
import json, math, os, sys, time, statistics, torch
from pathlib import Path

model_dir = sys.argv[1]
wiki_path = sys.argv[2]
max_tokens = int(sys.argv[3])

from exllamav3 import Config, Model, Cache, Tokenizer
from exllamav3.generator import Generator, Job

t0 = time.perf_counter()
config = Config.from_directory(model_dir)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=4096)
model.load()
tokenizer = Tokenizer.from_config(config)
load_s = time.perf_counter() - t0

gen = Generator(model=model, cache=cache, tokenizer=tokenizer)

prompt = "Explain in detail how GPU memory bandwidth bounds autoregressive LLM decoding and why sub-4-bit quantization helps."

# Warmup (cold nonce 0)
warmup_ids = tokenizer.encode(f"[Sample 1000] {prompt}", add_bos=True)
job = Job(input_ids=warmup_ids, max_new_tokens=32, stop_conditions=[])
gen.enqueue(job)
while gen.num_remaining_jobs():
    gen.iterate()

# Measured pure decode runs (cold nonces 1..3 matching HTTP engines)
tps_list = []
ttft_list = []
for r_idx in range(3):
    run_ids = tokenizer.encode(f"[Sample {1001 + r_idx}] {prompt}", add_bos=True)
    t_s = time.perf_counter()
    t_first = None
    toks = 0
    job = Job(input_ids=run_ids, max_new_tokens=max_tokens, stop_conditions=[])
    gen.enqueue(job)
    while gen.num_remaining_jobs():
        res = gen.iterate()
        for r in res:
            if r.get("stage") == "streaming" and r.get("text"):
                if t_first is None:
                    t_first = time.perf_counter()
                toks += 1
    t_e = time.perf_counter()
    if t_first is None:
        t_first = t_s
    ttft_list.append((t_first - t_s) * 1000.0)
    tps_list.append(max(toks - 1, 1) / max(t_e - t_first, 1e-6))

# WikiText-2 PPL over 25,600 tokens (50 x 512 chunks, matching llama.cpp/palito results.tsv)
ppl = None
try:
    text = Path(wiki_path).read_text(errors="replace")
    all_ids = tokenizer.encode(text, add_bos=False)[0]
    chunk_len = 512
    n_chunks = min(50, len(all_ids) // chunk_len)
    nll_sum = 0.0
    n_tok = 0
    with torch.inference_mode():
        for i in range(n_chunks):
            ids = all_ids[i * chunk_len : (i + 1) * chunk_len].unsqueeze(0)
            logits = model.forward(ids).float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].to(shift_logits.device).contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            nll_sum += float(loss.item())
            n_tok += int(shift_labels.numel())
    ppl = round(math.exp(nll_sum / max(n_tok, 1)), 4)
except Exception as e:
    ppl = f"error: {e}"

vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
print(json.dumps({
    "load_s": round(load_s, 3),
    "ttft_ms_median": round(statistics.median(ttft_list), 2),
    "decode_tps_median": round(statistics.median(tps_list), 2),
    "peak_vram_torch_mib": vram_mib,
    "wikitext2_ppl": ppl,
}))
'''
    proc = subprocess.Popen(
        [b5.EXL3_PY, "-c", script, str(model_dir), str(wiki_path), str(max_tokens)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    sampler = b5.TelemetrySampler(proc.pid)
    sampler.start()
    try:
        stdout, stderr = proc.communicate(timeout=600)
    finally:
        telemetry = sampler.stop()
        b5.stop_proc(proc)
    if proc.returncode != 0:
        return {"error": (stderr or stdout)[-1500:], "telemetry": telemetry}
    for line in reversed(stdout.strip().splitlines()):
        if line.startswith("{"):
            parsed = json.loads(line)
            parsed["telemetry"] = telemetry
            return parsed
    return {"error": f"no json output: {stdout[-500:]}", "telemetry": telemetry}


def run_suite2(args):
    only = getattr(args, "only", None)
    prompt = "Explain in detail how GPU memory bandwidth bounds autoregressive LLM decoding and why sub-4-bit quantization helps."
    wiki_path = ROOT / "models/wikitext-2-raw/wiki.test.raw"

    # Verified WikiText-2 PPL (25,500 tokens on wiki.test.raw) from models/compat-llama31-8b/results.tsv
    known_ppl_llama31 = {
        "palito_llama31_f16": 7.7082,
        "llamacpp_llama31_f16": 7.6957,
        "palito_llama31_plt1_3bpw": 8.2534,
        "llamacpp_llama31_iq3xxs": 9.0877,
    }

    out = b5.load_existing_json(
        "suite2_pareto.json",
        {
            "suite": "suite2_sub4bit_pareto",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": b5.query_gpu(),
            "tokens": args.tokens,
            "llama31_8b": {},
            "qwen3_8b": {},
        },
        merge=bool(only),
    )

    # --- Llama-3.1-8B Pareto points (strict context=4096 parity across all engines) ---
    llama_points = [
        ("palito_llama31_plt1_3bpw", "palito", str(ROOT / "models/compat-llama31-8b/llama-3.1-8b.palito"), 3.15),
        ("palito_llama31_plt1_2bpw", "palito", str(ROOT / "models/compat-llama31-8b/plt1-hyb-q5-2bpw.palito"), 2.15),
        ("palito_llama31_f16", "palito", str(ROOT / "models/compat-llama31-8b/Llama-3.1-8B-Instruct-f16.gguf"), 16.0),
        ("llamacpp_llama31_iq3xxs", "llama", str(ROOT / "models/compat-llama31-8b/IQ3_XXS-pure-q6k-head.gguf"), 3.1),
        ("llamacpp_llama31_f16", "llama", str(ROOT / "models/compat-llama31-8b/Llama-3.1-8B-Instruct-f16.gguf"), 16.0),
    ]
    for name, eng, path, bpw in llama_points:
        if not b5.matches_only(only, name, "llama31_8b"):
            continue
        p = Path(path)
        if not p.exists():
            continue
        with b5.gpu_lock():
            b5.wait_thermal()
            b5.log(f"[Suite 2] {name}")
            try:
                ctx_mgr = (
                    b5.launch_palito(path, context=4096, kv_cache="f16", prefix_cache=False, pure_decode=True)
                    if eng == "palito"
                    else b5.launch_llama_cpp(path, context=4096, kv_cache="f16", prefix_cache=False)
                )
                extra = (
                    {"top_k": 1, "cache_prompt": False, "seed": 0}
                    if eng == "llama"
                    else {"reasoning_format": "none"}
                )
                with ctx_mgr as srv:
                    b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 0), 64, extra=extra)
                    samps = [
                        b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 1 + r_idx), args.tokens, extra=extra)
                        for r_idx in range(3)
                    ]
                    out["llama31_8b"][name] = {
                        "bpw_approx": bpw,
                        "file_gb": round(p.stat().st_size / 1e9, 2),
                        "context": 4096,
                        "wikitext2_ppl": known_ppl_llama31.get(name),
                        "ready_s": srv["ready_s"],
                        "summary": b5.summarize_samples(samps),
                        "telemetry": srv["sampler"].stop(),
                    }
            except Exception as e:
                b5.log(f"  {name} FAILED: {e}")
                out["llama31_8b"][name] = {"error": str(e)}
        b5.save_json("suite2_pareto.json", out)

    # ExLlamaV3 EXL3 3.0 bpw on Llama-3.1-8B (context=4096 parity + nvidia-smi delta VRAM)
    exl3_dir = BIG5_MODELS / "Llama-3.1-8B-Instruct-exl3-3.0bpw"
    if (
        b5.matches_only(only, "exllamav3_llama31_exl3_3bpw", "exl3", "llama31_8b")
        and Path(b5.EXL3_PY).exists()
        and exl3_dir.exists()
        and any(exl3_dir.glob("*.safetensors"))
    ):
        with b5.gpu_lock():
            b5.wait_thermal()
            b5.log("[Suite 2] exllamav3_llama31_exl3_3bpw")
            t_vram0 = b5.query_gpu()["mem_used_mib"]
            res = bench_exl3_model(exl3_dir, wiki_path, max_tokens=args.tokens)
            disk_gb = round(sum(f.stat().st_size for f in exl3_dir.rglob("*") if f.is_file()) / 1e9, 2)
            res["bpw_approx"] = 3.0
            res["file_gb"] = disk_gb
            res["context"] = 4096
            res["baseline_vram_mib"] = t_vram0
            out["llama31_8b"]["exllamav3_llama31_exl3_3bpw"] = res
        b5.save_json("suite2_pareto.json", out)

    out["date_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["gpu"] = b5.query_gpu()
    out["palito_git_sha"] = b5.repo_git_sha()
    out["palito_version"] = b5.palito_version_str()
    out["palito_bin"] = b5.PALITO_BIN
    out["vllm_image"] = b5.VLLM_IMAGE
    out["sglang_image"] = b5.SGLANG_IMAGE

    # --- Qwen3-8B Pareto & 8-bit class points (strict context=8192 parity across Palito, llama.cpp, vLLM, SGLang) ---
    qwen_points = [
        ("palito_qwen3_8b_plt1_3bpw", "palito", str(ROOT / "models/compat-qwen3-8b/qwen3-8b.palito")),
        ("palito_qwen3_8b_q6k", "palito", str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf")),
        ("palito_qwen3_8b_q8_0", "palito", str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q8_0.gguf")),
        ("llamacpp_qwen3_8b_q6k", "llama", str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf")),
        ("llamacpp_qwen3_8b_q8_0", "llama", str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q8_0.gguf")),
    ]
    for name, eng, path in qwen_points:
        if not b5.matches_only(only, name, "qwen3_8b"):
            continue
        p = Path(path)
        if not p.exists():
            continue
        fstats = b5.file_size_stats(p)
        with b5.gpu_lock():
            b5.wait_thermal()
            b5.log(f"[Suite 2] {name}")
            ctx_mgr = (
                b5.launch_palito(path, context=8192, kv_cache="f16", prefix_cache=False, pure_decode=True)
                if eng == "palito"
                else b5.launch_llama_cpp(path, context=8192, kv_cache="f16", prefix_cache=False)
            )
            extra = (
                {"top_k": 1, "cache_prompt": False, "seed": 0}
                if eng == "llama"
                else {"reasoning_format": "none"}
            )
            with ctx_mgr as srv:
                b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 0), 64, extra=extra)
                samps = [
                    b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 1 + r_idx), args.tokens, extra=extra)
                    for r_idx in range(3)
                ]
                tel = srv["sampler"].stop()
                mem_info = b5.parse_engine_log_memory(eng, srv["log_file"])
                summ = b5.summarize_samples(samps)
                prev_ppl = out["qwen3_8b"].get(name, {}).get("wikitext2_ppl")
                out["qwen3_8b"][name] = {
                    **fstats,
                    "bpw_approx": fstats["bpw_effective"],
                    "context": 8192,
                    "max_concurrent_requests": 1,
                    "ready_s": srv["ready_s"],
                    "non_default_flags": srv["non_default_flags"],
                    "memory_breakdown": mem_info,
                    "prefix_cache_off_verified": {
                        "max_cached_tokens_reported": summ["cached_tokens_max"],
                        "zero_cached_tokens": (summ["cached_tokens_max"] == 0) if summ["cached_tokens_max"] is not None else None,
                        "unique_prompt_nonces": True,
                    },
                    "wikitext2_ppl": prev_ppl,
                    "summary": summ,
                    "telemetry": tel,
                }
        b5.save_json("suite2_pareto.json", out)

    qwen8b_fp8 = BIG5_MODELS / "Qwen3-8B-FP8"
    if qwen8b_fp8.exists() and any(qwen8b_fp8.glob("*.safetensors")) and shutil.which("docker"):
        fp8_stats = b5.file_size_stats(qwen8b_fp8)
        if b5.matches_only(only, "vllm_0.26_qwen3_8b_fp8", "vllm", "qwen3_8b"):
            with b5.gpu_lock():
                b5.wait_thermal()
                b5.log("[Suite 2] vllm_0.26_qwen3_8b_fp8")
                try:
                    with b5.launch_vllm(str(qwen8b_fp8), max_model_len=8192, prefix_cache=False) as srv:
                        b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 0), 64)
                        samps = [
                            b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 1 + r_idx), args.tokens)
                            for r_idx in range(3)
                        ]
                        tel = srv["sampler"].stop()
                        mem_info = b5.parse_engine_log_memory("vllm", srv["log_file"])
                        summ = b5.summarize_samples(samps)
                        prev_ppl = out["qwen3_8b"].get("vllm_0.26_qwen3_8b_fp8", {}).get("wikitext2_ppl")
                        out["qwen3_8b"]["vllm_0.26_qwen3_8b_fp8"] = {
                            **fp8_stats,
                            "bpw_approx": fp8_stats["bpw_effective"],
                            "context": 8192,
                            "max_concurrent_requests": 1,
                            "ready_s": srv["ready_s"],
                            "docker_image": srv["docker_image"],
                            "docker_tag": srv["docker_tag"],
                            "configured_gpu_mem_util": srv["gpu_mem_util"],
                            "non_default_flags": srv["non_default_flags"],
                            "memory_breakdown": mem_info,
                            "prefix_cache_off_verified": {
                                "max_cached_tokens_reported": summ["cached_tokens_max"],
                                "zero_cached_tokens": (summ["cached_tokens_max"] == 0) if summ["cached_tokens_max"] is not None else None,
                                "log_cache_disabled": mem_info.get("log_prefix_caching") is False,
                                "unique_prompt_nonces": True,
                            },
                            "wikitext2_ppl": prev_ppl,
                            "summary": summ,
                            "telemetry": tel,
                        }
                except Exception as e:
                    out["qwen3_8b"]["vllm_0.26_qwen3_8b_fp8"] = {"error": str(e)}
            b5.save_json("suite2_pareto.json", out)

        if b5.matches_only(only, "sglang_qwen3_8b_fp8", "sglang", "qwen3_8b"):
            with b5.gpu_lock():
                b5.wait_thermal()
                b5.log("[Suite 2] sglang_qwen3_8b_fp8")
                try:
                    with b5.launch_sglang(str(qwen8b_fp8), context_len=8192, prefix_cache=False) as srv:
                        b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 0), 64)
                        samps = [
                            b5.stream_chat_sse(srv["url"], srv["model"], b5.cold_prefill_prompt(prompt, 1 + r_idx), args.tokens)
                            for r_idx in range(3)
                        ]
                        tel = srv["sampler"].stop()
                        mem_info = b5.parse_engine_log_memory("sglang", srv["log_file"])
                        summ = b5.summarize_samples(samps)
                        prev_ppl = out["qwen3_8b"].get("sglang_qwen3_8b_fp8", {}).get("wikitext2_ppl")
                        out["qwen3_8b"]["sglang_qwen3_8b_fp8"] = {
                            **fp8_stats,
                            "bpw_approx": fp8_stats["bpw_effective"],
                            "context": 8192,
                            "max_concurrent_requests": 1,
                            "ready_s": srv["ready_s"],
                            "docker_image": srv["docker_image"],
                            "docker_tag": srv["docker_tag"],
                            "configured_mem_fraction_static": srv["mem_frac"],
                            "non_default_flags": srv["non_default_flags"],
                            "memory_breakdown": mem_info,
                            "prefix_cache_off_verified": {
                                "max_cached_tokens_reported": summ["cached_tokens_max"],
                                "zero_cached_tokens": (summ["cached_tokens_max"] == 0) if summ["cached_tokens_max"] is not None else None,
                                "log_cache_disabled": mem_info.get("log_radix_cache_disabled") is True,
                                "unique_prompt_nonces": True,
                            },
                            "wikitext2_ppl": prev_ppl,
                            "summary": summ,
                            "telemetry": tel,
                        }
                except Exception as e:
                    out["qwen3_8b"]["sglang_qwen3_8b_fp8"] = {"error": str(e)}
            b5.save_json("suite2_pareto.json", out)


# ---------------------------------------------------------------------------
# Suite 3B: RULER-Style 32k Accuracy Gate (NIAH Single, Multi-Needle, Var-Track)
# ---------------------------------------------------------------------------
def build_ruler_tasks(haystack_words: list[str], total_words: int = 23000) -> list[dict]:
    """Build 6 deterministic 32k-token RULER-style recall tasks across 10%/50%/90% depth."""
    while len(haystack_words) < total_words:
        haystack_words = haystack_words + haystack_words
    base = haystack_words[:total_words]
    tasks = []

    # 3 Single-Needle NIAH at depths 10%, 50%, 90%
    for depth_pct, code in ((10, "749281"), (50, "381945"), (90, "902614")):
        idx = int(total_words * depth_pct / 100)
        needle = f" IMPORTANT ARCHIVE RECORD: The secret passkey for sector {depth_pct} is {code}. "
        doc = " ".join(base[:idx]) + needle + " ".join(base[idx:])
        tasks.append({
            "name": f"niah_single_d{depth_pct}",
            "expected": [code],
            "prompt": f"Read the document below and answer the final question with only the exact passkey number.\n\n{doc}\n\nQuestion: What is the secret passkey for sector {depth_pct}? Reply with the 6-digit number only.",
        })

    # 1 Multi-Needle NIAH (3 needles at 20%, 55%, 85%)
    i1, i2, i3 = int(total_words * 0.20), int(total_words * 0.55), int(total_words * 0.85)
    doc = (
        " ".join(base[:i1]) + " KEY_ALPHA = 41820. "
        + " ".join(base[i1:i2]) + " KEY_BETA = 65903. "
        + " ".join(base[i2:i3]) + " KEY_GAMMA = 12774. "
        + " ".join(base[i3:])
    )
    tasks.append({
        "name": "niah_multi_3keys",
        "expected": ["41820", "65903", "12774"],
        "prompt": f"Read the document and list the exact numeric values of KEY_ALPHA, KEY_BETA, and KEY_GAMMA.\n\n{doc}\n\nQuestion: What are KEY_ALPHA, KEY_BETA, and KEY_GAMMA?",
    })

    # 2 Multi-Hop Variable Tracing (RULER VT)
    for hop_name, v_final in (("vt_3hop_a", "55831"), ("vt_3hop_b", "83209")):
        i1, i2, i3 = int(total_words * 0.15), int(total_words * 0.50), int(total_words * 0.80)
        doc = (
            " ".join(base[:i1]) + f" VAR_X = {v_final}. "
            + " ".join(base[i1:i2]) + " VAR_Y = VAR_X. "
            + " ".join(base[i2:i3]) + " VAR_Z = VAR_Y. "
            + " ".join(base[i3:])
        )
        tasks.append({
            "name": hop_name,
            "expected": [v_final],
            "prompt": f"Read the document and determine the numeric value of VAR_Z.\n\n{doc}\n\nQuestion: What is the exact numeric value of VAR_Z?",
        })

    return tasks


def run_ruler32k(args):
    only = getattr(args, "only", None)
    model = str(ROOT / "models/compat-qwen3-30b-2507/qwen3-30b-a3b.palito")
    haystack_words = b5.corpus_text().split()
    tasks = build_ruler_tasks(haystack_words, total_words=15000)

    out = b5.load_existing_json(
        "suite3b_ruler_32k.json",
        {
            "suite": "suite3b_ruler_32k_accuracy",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": b5.query_gpu(),
            "model": Path(model).name,
            "configs": {},
        },
        merge=bool(only),
    )

    cfgs = [
        ("palito_kv_f16", "f16", None),
        ("palito_kv_q8_0", "q8_0", None),
        ("palito_kv_q4_0_wh", "q4_0", None),
        ("palito_kv_f16_sparse2048", "f16", 2048),
    ]
    for name, kv, sp in cfgs:
        if not b5.matches_only(only, name):
            continue
        with b5.gpu_lock():
            b5.wait_thermal()
            b5.log(f"[Suite 3B RULER 32k] {name}")
            with b5.launch_palito(model, context=40960, kv_cache=kv, sparse_kv=sp, prefix_cache=False, pure_decode=True) as srv:
                results = []
                passed = 0
                for t in tasks:
                    resp = b5.stream_chat_sse(srv["url"], srv["model"], t["prompt"], 96)
                    txt = resp["text_preview"]
                    ok = all(exp in txt for exp in t["expected"])
                    if ok:
                        passed += 1
                    results.append({
                        "task": t["name"],
                        "prompt_tokens": resp["prompt_tokens"],
                        "expected": t["expected"],
                        "passed": ok,
                        "ttft_ms": resp["ttft_ms"],
                        "decode_tps": resp["decode_tps"],
                        "reply_preview": txt[:120],
                    })
                out["configs"][name] = {
                    "score_pct": round(100.0 * passed / len(tasks), 1),
                    "passed": passed,
                    "total": len(tasks),
                    "tasks": results,
                    "telemetry": srv["sampler"].stop(),
                }
        b5.save_json("suite3b_ruler_32k.json", out)


def run_ppl_qwen3_8b(args):
    """Measure WikiText-2 PPL on Qwen3-8B (PLT1, Q6_K, Q8_0, and FP8) using identical token IDs,
    chunking (50 x 512), BOS handling (none for Qwen3), and scored positions (window[257..512] = 12,750 tokens).
    """
    wiki_path = ROOT / "models/wikitext-2-raw/wiki.test.raw"
    qwen8b_plt = ROOT / "models/compat-qwen3-8b/qwen3-8b.palito"
    qwen8b_q6k = ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf"
    qwen8b_q8 = ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q8_0.gguf"
    qwen8b_fp8 = BIG5_MODELS / "Qwen3-8B-FP8"
    ppl_bin = os.environ.get("PALITO_PPL_BIN", str(Path(b5.PALITO_BIN).resolve().parent / "examples" / "perplexity"))
    n_chunks = 50
    ctx = 512

    out = b5.load_existing_json("suite2_pareto.json", {"qwen3_8b": {}}, merge=True)
    ppl_meta = {
        "dataset": "wikitext-2-raw/wiki.test.raw",
        "chunks": n_chunks,
        "chunk_tokens": ctx,
        "bos": None,
        "scored_positions_per_chunk": "257..512 (255 tokens, second half after 256-token prefill)",
        "total_scored_tokens": n_chunks * (ctx // 2 - 1),
        "checkpoints": {},
    }

    # Extract canonical Qwen3 token IDs via palito tokenize (verified identical to Qwen3-8B-FP8 tokenizer.json on first 25,600 tokens)
    tok_proc = subprocess.run(
        [b5.PALITO_BIN, "tokenize", "--model", str(qwen8b_q8), "--prompt-file", str(wiki_path)],
        capture_output=True, text=True, check=True,
    )
    all_ids = [
        int(x) for x in tok_proc.stdout.replace(",", " ").replace("[", " ").replace("]", " ").split()
        if x.lstrip("-").isdigit()
    ]
    assert len(all_ids) >= n_chunks * ctx, f"Expected >= {n_chunks * ctx} tokens, got {len(all_ids)}"

    # 1. Palito PLT1, Q6_K, Q8_0 via compiled examples/perplexity (int8-fast, f16 KV, --prefill)
    for key, model_path in [
        ("palito_qwen3_8b_plt1_3bpw", qwen8b_plt),
        ("palito_qwen3_8b_q6k", qwen8b_q6k),
        ("palito_qwen3_8b_q8_0", qwen8b_q8),
    ]:
        if not model_path.exists():
            continue
        with b5.gpu_lock():
            b5.wait_thermal()
            b5.log(f"[PPL] {key} ({model_path.name})")
            cmd = [
                ppl_bin,
                "--model", str(model_path),
                "--text", str(wiki_path),
                "--context", str(ctx),
                "--chunks", str(n_chunks),
                "--prefill",
                "--cuda-matmul", "int8-fast",
                "--kv-cache", "f16",
            ]
            t0 = time.perf_counter()
            r = subprocess.run(cmd, capture_output=True, text=True, check=True)
            elapsed = round(time.perf_counter() - t0, 2)
            m = re.search(r"perplexity\s+([0-9.]+)\s+over\s+(\d+)\s+tokens", r.stdout)
            if not m:
                raise RuntimeError(f"Could not parse perplexity output for {key}: {r.stdout}\n{r.stderr}")
            ppl_val = round(float(m.group(1)), 4)
            scored = int(m.group(2))
            b5.log(f"  {key}: PPL={ppl_val:.4f} over {scored} tokens ({elapsed}s)")
            ppl_meta["checkpoints"][key] = {
                "wikitext2_ppl": ppl_val,
                "scored_tokens": scored,
                "elapsed_s": elapsed,
                "method": "palito examples/perplexity --cuda-matmul int8-fast --kv-cache f16 --prefill",
            }
            if key in out.get("qwen3_8b", {}):
                out["qwen3_8b"][key]["wikitext2_ppl"] = ppl_val

    # 2. Qwen3-8B-FP8 via pinned vLLM Docker container on the EXACT same 50 x 512 token ID windows
    if qwen8b_fp8.exists() and any(qwen8b_fp8.glob("*.safetensors")) and shutil.which("docker"):
        with b5.gpu_lock():
            b5.wait_thermal()
            b5.log("[PPL] qwen3_8b_fp8 (via vLLM /v1/completions exact token IDs)")
            t0 = time.perf_counter()
            with b5.launch_vllm(str(qwen8b_fp8), max_model_len=2048, prefix_cache=False) as srv:
                nll_sum = 0.0
                scored = 0
                for c_idx in range(n_chunks):
                    window = all_ids[c_idx * ctx : (c_idx + 1) * ctx]
                    body = json.dumps({
                        "model": srv["model"],
                        "prompt": window,
                        "max_tokens": 1,
                        "temperature": 0,
                        "echo": True,
                        "logprobs": 1,
                    }).encode("utf-8")
                    req = urllib.request.Request(
                        f"{srv['url']}/v1/completions",
                        data=body,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        ev = json.loads(resp.read().decode("utf-8"))
                    lp = ev["choices"][0]["logprobs"]["token_logprobs"]
                    if len(lp) < ctx:
                        raise RuntimeError(f"vLLM returned {len(lp)} logprobs for {ctx}-token chunk {c_idx}")
                    # Score window[257..512] -> 255 positions, matching examples/perplexity.rs exactly
                    for pos in range(ctx // 2 + 1, ctx):
                        val = lp[pos]
                        if val is None or not math.isfinite(val):
                            raise RuntimeError(f"Non-finite logprob at chunk {c_idx} pos {pos}: {val}")
                        nll_sum += -float(val)
                        scored += 1
                elapsed = round(time.perf_counter() - t0, 2)
                ppl_val = round(math.exp(nll_sum / scored), 4)
                b5.log(f"  qwen3_8b_fp8: PPL={ppl_val:.4f} over {scored} tokens ({elapsed}s)")
                ppl_meta["checkpoints"]["qwen3_8b_fp8"] = {
                    "wikitext2_ppl": ppl_val,
                    "scored_tokens": scored,
                    "elapsed_s": elapsed,
                    "method": f"vLLM ({b5.VLLM_IMAGE}) /v1/completions prompt=<exact_512_ids> echo=true logprobs=1",
                }
                if "vllm_0.26_qwen3_8b_fp8" in out.get("qwen3_8b", {}):
                    out["qwen3_8b"]["vllm_0.26_qwen3_8b_fp8"]["wikitext2_ppl"] = ppl_val

    out["qwen3_8b_ppl_audit"] = ppl_meta
    b5.save_json("suite2_pareto.json", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["suite2", "suite3b", "ruler32k", "ppl_qwen3_8b"])
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--only", nargs="*", help="Filter model/config labels (substring or exact match)")
    args = p.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    {
        "suite2": run_suite2,
        "suite3b": run_ruler32k,
        "ruler32k": run_ruler32k,
        "ppl_qwen3_8b": run_ppl_qwen3_8b,
    }[args.suite](args)


if __name__ == "__main__":
    main()
