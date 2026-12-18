#!/usr/bin/env python3
"""Run the Qwen4-35B-A3B "Atomic" protocol for any subset of the matrix.

    {models} x {VRAM caps} x {engines}

For every cell: start the server (calibrating --n-cpu-moe first for llama.cpp),
run C1 (4 prompts, thinking on, 512 tokens), and, at the caps chosen for them,
the C1/C2/C4/C8 sweep and the accuracy suite (GSM8K 250 + 30 tool calls).
Each cell writes one JSON file under results/qwen4-atomic/raw/.

Examples:
    python3 run_matrix.py --engines llamacpp llamacpp-mtp
    python3 run_matrix.py --engines palito palito-mtp --models ud-iq1_s --caps 8
    python3 run_matrix.py --engines llamacpp --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from accuracy import run_gsm8k, run_tool_calls  # noqa: E402
from ballast_ctl import Ballast  # noqa: E402
from servers import (Server, base_url, calibrate_n_cpu_moe, engine_env, load_config,  # noqa: E402
                     render_cmd)
from vram import PeakSampler, other_compute_apps, wait_settled  # noqa: E402
from workloads import run_c1, run_concurrency_sweep, warmup  # noqa: E402

REPO = HERE.parent.parent
DEFAULT_OUT = REPO / "results" / "qwen4-atomic"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=HERE / "engines.json")
    p.add_argument("--engines", nargs="+", default=["llamacpp", "llamacpp-mtp"])
    p.add_argument("--models", nargs="+", default=None, help="default: all in the config")
    p.add_argument("--caps", nargs="+", type=int, default=None, help="GiB; default: config caps_gib")
    p.add_argument("--concurrency-caps", nargs="+", type=int, default=[16],
                   help="caps at which the C1..C8 sweep runs (default: 16)")
    p.add_argument("--accuracy-caps", nargs="+", type=int, default=[16],
                   help="caps at which GSM8K + tool calls run (default: 16; the weights "
                        "are the same at every cap, so once per model/engine is enough)")
    p.add_argument("--c1-repeats", type=int, default=3, help="runs per C1 prompt (median kept)")
    p.add_argument("--conc-repeats", type=int, default=3, help="runs per concurrency level (median kept)")
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--skip", nargs="*", default=[], choices=["c1", "concurrency", "accuracy"])
    p.add_argument("--gsm8k-limit", type=int, default=None, help="first N of the 250 (smoke tests)")
    p.add_argument("--accuracy-thinking", action="store_true",
                   help="thinking on for GSM8K / tool calls (default off, see README)")
    p.add_argument("--gsm8k-max-tokens", type=int, default=1024)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--recalibrate", action="store_true", help="ignore cached --n-cpu-moe values")
    p.add_argument("--dry-run", action="store_true", help="print the server commands and exit")
    return p.parse_args(argv)


def git_rev(path: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def gpu_info() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def engine_version(cfg: dict, engine: str) -> str | None:
    if engine.startswith("llamacpp"):
        return git_rev(cfg["paths"]["llama_dir"])
    if engine.startswith("atomic"):
        return "atomic-v0.1.66-r5 " + (git_rev(cfg["paths"]["atomic_dir"] + "/src") or "")
    try:
        return subprocess.run([cfg["paths"]["palito_bin"], "--version"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


class CalibrationCache:
    def __init__(self, path: Path, enabled: bool):
        self.path, self.enabled = path, enabled
        self.data = json.loads(path.read_text()) if path.exists() else {}

    @staticmethod
    def key(cfg, engine, model, cap):
        s = cfg["server"]
        return f"{engine}|{model}|{cap}g|ctx{s['ctx']}|np{s['parallel']}"

    def get(self, key):
        return self.data.get(key) if self.enabled else None

    def put(self, key, value):
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True))


def run_cell(cfg, args, engine, model, cap, calib: CalibrationCache) -> dict:
    spec = cfg["engines"][engine]
    gpu = cfg["server"].get("gpu", 0)
    logs = args.out / "logs"
    cell = {
        "engine": engine, "engine_label": spec.get("label", engine),
        "engine_version": engine_version(cfg, engine),
        "model": model, "model_path": cfg["models"][model], "cap_gib": cap,
        "server": cfg["server"], "gpu": gpu_info(), "host": platform.node(),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    n_cpu_moe = None
    if spec["cap_mode"] == "n_cpu_moe":
        key = calib.key(cfg, engine, model, cap)
        result = calib.get(key)
        if result is None:
            print(f"  calibrating --n-cpu-moe for {cap} GiB", flush=True)
            result = calibrate_n_cpu_moe(cfg, engine, model, cap, logs)
            calib.put(key, result)
        cell["calibration"] = result
        if not result.get("feasible"):
            cell["status"] = "does_not_fit"
            return cell
        n_cpu_moe = result["n_cpu_moe"]
    cmd = render_cmd(cfg, engine, model, cap, n_cpu_moe)
    cell["cmd"] = cmd
    cell["n_cpu_moe"] = n_cpu_moe

    log = logs / f"{engine}-{model}-{cap}g.log"
    with Ballast.for_cap(spec, cap, gpu) as ballast:
        cell["ballast_mib"] = ballast.mib
        return _run_server_cell(cfg, args, engine, model, cap, cell, cmd, log, gpu)


def _run_server_cell(cfg, args, engine, model, cap, cell, cmd, log, gpu) -> dict:
    t0 = time.time()
    with Server(cmd, base_url(cfg), log, engine_env(cfg, engine)) as srv:
        cell["load_s"] = time.time() - t0
        warmup(srv.base_url)
        cell["vram_idle_mib"] = wait_settled(srv.pid, gpu)
        cell["other_gpu_apps_start"] = other_compute_apps(srv.pid, gpu)
        cell["loadavg_start"] = os.getloadavg()
        with PeakSampler(srv.pid, gpu) as peak:
            if "c1" not in args.skip:
                cell["c1"] = run_c1(srv.base_url, thinking=True, repeats=args.c1_repeats)
            if "concurrency" not in args.skip and cap in args.concurrency_caps:
                cell["concurrency"] = run_concurrency_sweep(srv.base_url, args.levels, repeats=args.conc_repeats)
            if "accuracy" not in args.skip and cap in args.accuracy_caps:
                workers = int(cfg["server"]["parallel"])
                cell["gsm8k"] = run_gsm8k(srv.base_url, thinking=args.accuracy_thinking,
                                          max_tokens=args.gsm8k_max_tokens, workers=workers,
                                          limit=args.gsm8k_limit)
                cell["tool_calls"] = run_tool_calls(srv.base_url, thinking=args.accuracy_thinking,
                                                    max_tokens=1024 if args.accuracy_thinking else 256,
                                                    workers=workers)
        cell["vram_peak_mib"] = max(peak.peak_mib, cell["vram_idle_mib"])
        cell["other_gpu_apps_end"] = other_compute_apps(srv.pid, gpu)
        cell["other_gpu_apps_during"] = list(peak.others_seen.values())
        cell["loadavg_end"] = os.getloadavg()
    cell["within_cap"] = cell["vram_peak_mib"] <= cap * 1024
    cell["status"] = "ok"
    cell["finished_at"] = datetime.now(timezone.utc).isoformat()
    return cell


PHASES = ("c1", "concurrency", "gsm8k", "tool_calls")


def merge_previous(path: Path, cell: dict) -> dict:
    """Keep phases from an earlier run of the same cell that this run skipped,
    so a cell can be re-measured one phase at a time (--skip ...)."""
    if cell.get("status") != "ok" or not path.exists():
        return cell
    old = json.loads(path.read_text())
    kept = [k for k in PHASES if k not in cell and k in old]
    if not kept:
        return cell
    merged = {**cell, **{k: old[k] for k in kept}}
    merged["phases_from_previous_run"] = {"phases": kept, "started_at": old.get("started_at")}
    return merged


def model_ready(path: str) -> str | None:
    """None if every shard of a split GGUF exists and is not still growing; else why not."""
    first = Path(path)
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    shards = [first] if not m else [
        first.with_name(first.name.replace(f"-{m.group(1)}-of-", f"-{i:05d}-of-"))
        for i in range(1, int(m.group(2)) + 1)]
    missing = [s.name for s in shards if not s.exists()]
    if missing:
        return f"missing {', '.join(missing)}"
    before = [s.stat().st_size for s in shards]
    time.sleep(3)
    if before != [s.stat().st_size for s in shards]:
        return "still downloading"
    return None


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    models = args.models or list(cfg["models"])
    caps = args.caps or cfg["caps_gib"]
    for engine in args.engines:
        if engine not in cfg["engines"]:
            sys.exit(f"unknown engine {engine!r}; known: {', '.join(cfg['engines'])}")

    if args.dry_run:
        for engine in args.engines:
            for model in models:
                for cap in caps:
                    print(f"[{engine} {model} {cap}G]", " ".join(render_cmd(cfg, engine, model, cap, None)))
        return 0

    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    calib = CalibrationCache(args.out / "calibration.json", enabled=not args.recalibrate)
    failures = 0
    for model in models:
        why = model_ready(cfg["models"][model])
        if why:
            print(f"skip {model}: {why} ({cfg['models'][model]})", flush=True)
            continue
        for engine in args.engines:
            for cap in caps:
                print(f"== {engine} | {model} | {cap} GiB", flush=True)
                try:
                    cell = run_cell(cfg, args, engine, model, cap, calib)
                except Exception as exc:
                    failures += 1
                    cell = {"engine": engine, "model": model, "cap_gib": cap,
                            "status": "error", "error": str(exc)}
                    print(f"  ERROR: {exc}", flush=True)
                out = raw / f"{engine}__{model}__{cap}g.json"
                cell = merge_previous(out, cell)
                out.write_text(json.dumps(cell, indent=2))
                print(f"  -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out} "
                      f"[{cell['status']}] vram_peak={cell.get('vram_peak_mib')} MiB", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
