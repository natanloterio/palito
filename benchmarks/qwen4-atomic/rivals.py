#!/usr/bin/env python3
"""Palito, Atomic Engine, tandem.cpp and llama.cpp on one Qwen4-35B-A3B file under a VRAM cap.

Every cell starts a fresh server with one slot and an 8,192-token context, each engine drafting
with the MTP block inside the file. Each round sends five prompts, one at a time: the four C1
prompts and a document of about 4,200 tokens, 512 tokens each. A tag at the start of every
prompt keeps prefix caches from answering a later round.

The cap is what nvidia-smi may report for the server process. Palito takes a limit; tandem.cpp
and llama.cpp size themselves by free VRAM minus a margin; Atomic uses all the free VRAM. A
ballast process holds the rest of the card. `peak_vram_mib` in the output says what each used.

DESKTOP_MIB of VRAM stays free for the desktop. Atomic cannot be told to leave it, so a second
ballast holds it until Atomic has loaded, and then lets go.

Usage: rivals.py --out rivals.jsonl [--models ad-iq3_s] [--caps 8 12 16] [--engines ...] [--rounds 2]
Paths come from PALITO_BIN, ATOMIC_DIR, TANDEM_DIR and LLAMA_DIR.
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path

from ballast_ctl import Ballast, device_total_mib
from client import build_payload, stream_chat, wait_ready
from vram import PeakSampler, device_used_mib
from workloads import C1_PROMPTS

HERE = Path(__file__).resolve().parent
PORT, TOKENS, CONTEXT = 8394, 512, 8192
DESKTOP_MIB = 1024
# Palito's limit counts its buffers, not the CUDA context (`cap_margin_mib` in engines.json).
PALITO_MARGIN_MIB = 640
# What tandem.cpp and llama.cpp leave free under the cap; 512 is tandem.cpp's default.
CACHE_MARGIN_MIB = 512
ENGINES = ("palito", "atomic", "tandem.cpp", "llama.cpp")
LONG = ("document", "Summarize this document, then list its five most important facts:\n\n"
        + (HERE.parents[1] / "docs/technical-reference.md").read_text()[:12000])
PROMPTS = (*C1_PROMPTS, LONG)


def command(engine: str, key: str, model: str, cap_gib: int) -> list[str]:
    llama = ["-m", model, "-c", str(CONTEXT), "-np", "1", "--port", str(PORT), "--cache-ram", "0"]
    margin = str(CACHE_MARGIN_MIB + DESKTOP_MIB)
    if engine == "palito":
        return [os.environ["PALITO_BIN"], "serve", "--model", model, "--backend", "cuda",
                "--gpu-memory-limit", f"{cap_gib * 1024 - PALITO_MARGIN_MIB}MiB",
                "--context", str(CONTEXT), "--parallel", "1", "--port", str(PORT),
                "--temperature", "0", "--draft", "mtp"]
    if engine == "atomic":
        return [sys.executable, str(HERE / "atomic_serve.py"), "--model", model, "--pack", key,
                "--port", str(PORT), "--context", str(CONTEXT)]
    if engine == "tandem.cpp":
        return [os.environ["TANDEM_DIR"] + "/build/bin/tandem-server", *llama,
                "-cmoe", "--moe-cache-mib", "auto", "--moe-cache-margin-mib", margin]
    return [os.environ["LLAMA_DIR"] + "/build/bin/llama-server", *llama,
            "--moe-cache-fit", "--fit-target", margin, "--spec-type", "draft-mtp"]


def run_cell(engine: str, key: str, model: str, cap_gib: int, rounds: int, log_dir: Path) -> dict:
    cmd = command(engine, key, model, cap_gib)
    free = device_total_mib() - device_used_mib()
    log = open(log_dir / f"{key}-{cap_gib}g-{engine}.log", "w")
    # The rest of the card, then the desktop's share.
    with Ballast(max(0, free - cap_gib * 1024 - DESKTOP_MIB)):
        reserve = Ballast(DESKTOP_MIB if engine == "atomic" else 0)
        reserve.__enter__()
        started = time.time()
        proc = subprocess.Popen(
            ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=50G", "-p", "MemorySwapMax=0", *cmd],
            stdout=log, stderr=subprocess.STDOUT)
        rows = []
        try:
            with PeakSampler(proc.pid) as vram:
                wait_ready(f"http://127.0.0.1:{PORT}", 300, proc)
                load_s = time.time() - started
                # One short answer first: engines that allocate or compile late do it here.
                stream_chat(f"http://127.0.0.1:{PORT}", build_payload(
                    [{"role": "user", "content": "Say hello."}], max_tokens=32, thinking=True))
                reserve.__exit__()
                for r in range(1, rounds + 1):
                    for name, text in PROMPTS:
                        c = stream_chat(f"http://127.0.0.1:{PORT}", build_payload(
                            [{"role": "user", "content": f"[{r}] {text}"}],
                            max_tokens=TOKENS, thinking=True, ignore_eos=True))
                        text_out = c.reasoning + c.content
                        rows.append({"round": r, "prompt": name, "ttft_s": c.ttft_s,
                                     "decode_tok_s": c.decode_tok_s, "tokens": c.completion_tokens,
                                     "prompt_tokens": c.prompt_tokens, "text_head": text_out[:160],
                                     "sha": hashlib.sha256(text_out.encode()).hexdigest()[:12]})
        finally:
            reserve.__exit__()
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log.close()
    return {"engine": engine, "model": key, "cap_gib": cap_gib, "cmd": cmd, "load_s": load_s,
            "peak_vram_mib": vram.peak_mib, "others_mib": vram.others_seen, "rows": rows}


def summary(cell: dict) -> str:
    def pick(field, doc):
        return [r[field] for r in cell["rows"] if (r["prompt"] == "document") == doc]
    return (f"{cell['model']:9} {cell['cap_gib']:2}G {cell['engine']:10} "
            f"decode {statistics.mean(pick('decode_tok_s', False)):6.1f} doc {statistics.mean(pick('decode_tok_s', True)):6.1f} "
            f"| ttft {statistics.median(pick('ttft_s', False)):5.2f} doc {statistics.median(pick('ttft_s', True)):5.2f} s "
            f"| peak {cell['peak_vram_mib']} MiB{'' if cell['peak_vram_mib'] <= cell['cap_gib'] * 1024 else ' OVER'} "
            f"| load {cell['load_s']:.0f} s | tokens {sorted({r['tokens'] for r in cell['rows']})}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    models = json.loads((HERE / "engines.json").read_text())["models"]
    # Only these two have a tokenizer pack for Atomic; the Q8_0 file runs on the other three.
    default = list(models)
    if os.environ.get("QWEN4_Q8_0"):
        models["q8_0"] = os.environ["QWEN4_Q8_0"]
    ap.add_argument("--models", nargs="+", choices=models, default=default)
    ap.add_argument("--caps", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--engines", nargs="+", choices=ENGINES, default=list(ENGINES))
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    log_dir = Path(os.environ.get("LOG_DIR", "/tmp"))
    turn = 0
    for key in a.models:
        for cap in a.caps:
            # Rotate the order so no engine always runs first.
            order = a.engines[turn % len(a.engines):] + a.engines[:turn % len(a.engines)]
            turn += 1
            for engine in order:
                try:
                    cell = run_cell(engine, key, os.path.expanduser(models[key]), cap, a.rounds, log_dir)
                except Exception as e:  # keep the other cells; the failure is recorded
                    cell = {"engine": engine, "model": key, "cap_gib": cap, "error": repr(e)[:500]}
                with a.out.open("a") as f:
                    f.write(json.dumps(cell) + "\n")
                print(summary(cell) if "rows" in cell else f"FAILED {cell}", flush=True)


if __name__ == "__main__":
    main()
