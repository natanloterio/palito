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
import math
import os
import platform
import re
import statistics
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
                     palito_extra_args, render_cmd)
from vram import PeakSampler, other_compute_apps, wait_settled  # noqa: E402
from workloads import repeat_means, run_c1, run_concurrency_sweep, summarize_samples, warmup  # noqa: E402

REPO = HERE.parent.parent
DEFAULT_OUT = REPO / "results" / "qwen4-atomic"

# Two-sided 95% Student's t critical values (t_{0.975, df}) for df = 1..30; 1.96 above 30.
T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def student_t_crit(df: int) -> float | None:
    """Two-sided 95% Student's t critical value for `df` degrees of freedom."""
    if df <= 0:
        return None
    if df <= 30:
        return T_CRIT_95[df]
    return 1.96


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
    p.add_argument("--warmup", action="store_true",
                   help="run one unrecorded warmup pass per prompt before C1 repeats")
    p.add_argument("--conc-repeats", type=int, default=3, help="runs per concurrency level (median kept)")
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--skip", nargs="*", default=[], choices=["c1", "concurrency", "accuracy"])
    p.add_argument("--gsm8k-limit", type=int, default=None, help="first N of the 250 (smoke tests)")
    p.add_argument("--accuracy-thinking", action="store_true",
                   help="thinking on for GSM8K / tool calls (default off, see README)")
    p.add_argument("--gsm8k-max-tokens", type=int, default=1024)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--recalibrate", action="store_true", help="ignore cached --n-cpu-moe values")
    p.add_argument("--fixed-width", type=int, default=None, choices=range(1, 8),
                   metavar="N",
                   help="pass --draft-adaptive off --draft-tokens N to palito engines (1..=7)")
    p.add_argument("--palito-extra-args", type=str, default=None,
                   help="extra CLI flags for palito engines (use = and quotes, e.g. "
                        "'--palito-extra-args=\"--draft-adaptive off --draft-tokens 3\"')")
    p.add_argument("--ab", nargs=2, metavar=("BIN_A", "BIN_B"), default=None,
                   help="interleave two palito binaries per cell in ABBA order and print delta %% + noise")
    p.add_argument("--ab-rounds", type=int, default=1,
                   help="number of ABBA rounds per cell in --ab mode (default: 1 = A1,B1,B2,A2)")
    p.add_argument("--dry-run", action="store_true", help="print the server commands and exit")
    return p.parse_args(argv)


def git_rev(path: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def git_describe(path: str) -> str | None:
    """`git describe --tags`, except that when several tags point at HEAD (release
    tags often share a commit) the highest version wins rather than an arbitrary one."""
    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        at_head = run("tag", "--points-at", "HEAD", "--sort=-version:refname").splitlines()
        return at_head[0] if at_head else (run("describe", "--tags") or None)
    except (subprocess.SubprocessError, OSError):
        return None


def atomic_dir(cfg: dict) -> str:
    """The Atomic install atomic_serve.py runs: ATOMIC_DIR, else paths.atomic_dir."""
    return os.environ.get("ATOMIC_DIR") or cfg["paths"]["atomic_dir"]


def atomic_version(cfg: dict) -> str | None:
    src = os.path.join(atomic_dir(cfg), "src")
    rev = git_rev(src)
    tag = git_describe(src)
    if tag and rev:
        return f"{tag} {rev}"
    return tag or rev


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
        return atomic_version(cfg)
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


def cfg_with_palito_bin(cfg: dict, bin_path: str) -> dict:
    """Return a shallow copy of `cfg` pointing `paths.palito_bin` at `bin_path`."""
    out = dict(cfg)
    paths = dict(cfg.get("paths", {}))
    paths["palito_bin"] = bin_path
    out["paths"] = paths
    return out


def ab_schedule(bin_a: str, bin_b: str, rounds: int = 1) -> list[tuple[str, str, str]]:
    """Return interleaved ABBA run list: [(side, tag, binary), ...]."""
    if rounds < 1:
        raise ValueError(f"ab_rounds must be >= 1, got {rounds}")
    sched: list[tuple[str, str, str]] = []
    idx_a = 1
    idx_b = 1
    for _ in range(rounds):
        sched.append(("A", f"A{idx_a}", bin_a)); idx_a += 1
        sched.append(("B", f"B{idx_b}", bin_b)); idx_b += 1
        sched.append(("B", f"B{idx_b}", bin_b)); idx_b += 1
        sched.append(("A", f"A{idx_a}", bin_a)); idx_a += 1
    return sched


def fmt_loadavg_tuple(la) -> str:
    if not la:
        return "–"
    return "/".join(f"{float(x):.2f}" for x in la)


def _cell_c1_stats(cell: dict) -> dict | None:
    c1 = cell.get("c1") or {}
    if c1.get("decode_tok_s_stats"):
        return c1["decode_tok_s_stats"]
    return summarize_samples(repeat_means(c1.get("per_prompt") or []))


def format_cell_summary(cell: dict) -> str:
    """Human-readable per-cell summary with repeat stats and loadavg."""
    parts = [
        f"  summary: {cell.get('engine')} | {cell.get('model')} | {cell.get('cap_gib')} GiB",
        f"status={cell.get('status')}",
        f"vram_peak={cell.get('vram_peak_mib')} MiB",
        f"loadavg={fmt_loadavg_tuple(cell.get('loadavg_start'))} -> "
        f"{fmt_loadavg_tuple(cell.get('loadavg_end'))}",
    ]
    lines = ["  ".join(parts)]
    c1 = cell.get("c1")
    if c1:
        st = _cell_c1_stats(cell)
        mom = c1.get("decode_tok_s_mean")
        if st:
            lines.append(
                f"    C1: mean_of_med={mom:.1f}  "
                f"median={st['median']:.1f} min={st['min']:.1f} "
                f"max={st['max']:.1f} stdev={st['stdev']:.1f} (n={st['n']})"
                if mom is not None else
                f"    C1: median={st['median']:.1f} min={st['min']:.1f} "
                f"max={st['max']:.1f} stdev={st['stdev']:.1f} (n={st['n']})"
            )
    for entry in cell.get("concurrency") or []:
        lv = entry.get("concurrency")
        st = entry.get("aggregate_tok_s_stats") or summarize_samples(entry.get("aggregate_tok_s_runs") or [])
        if st:
            lines.append(
                f"    C{lv}: median={st['median']:.1f} min={st['min']:.1f} "
                f"max={st['max']:.1f} stdev={st['stdev']:.1f} (n={st['n']})"
            )
    return "\n".join(lines)


def extract_cell_metrics(cell: dict) -> dict[str, float]:
    """Extract comparable scalar metrics from one finished cell JSON."""
    metrics: dict[str, float] = {}
    c1 = cell.get("c1") or {}
    if c1.get("decode_tok_s_mean") is not None:
        metrics["c1"] = float(c1["decode_tok_s_mean"])
    for p in c1.get("per_prompt") or []:
        if p.get("prompt") and p.get("decode_tok_s") is not None:
            metrics[f"c1:{p['prompt']}"] = float(p["decode_tok_s"])
    for entry in cell.get("concurrency") or []:
        lv = entry.get("concurrency")
        if lv is not None and entry.get("aggregate_tok_s") is not None:
            metrics[f"C{lv}"] = float(entry["aggregate_tok_s"])
    return metrics


def compute_ab_stats(a_vals: list[float], b_vals: list[float]) -> dict | None:
    """Compare B against A: means, medians, spread, delta %, and pooled SE% noise estimate."""
    xs = [float(v) for v in a_vals if v is not None]
    ys = [float(v) for v in b_vals if v is not None]
    if not xs or not ys:
        return None
    n_a, n_b = len(xs), len(ys)
    a_mean = statistics.fmean(xs)
    b_mean = statistics.fmean(ys)
    a_sd = statistics.stdev(xs) if n_a >= 2 else 0.0
    b_sd = statistics.stdev(ys) if n_b >= 2 else 0.0
    delta_abs = b_mean - a_mean
    delta_pct = (delta_abs / a_mean * 100.0) if a_mean != 0 else None
    df = n_a + n_b - 2
    t_crit = student_t_crit(df)
    if df > 0:
        pooled_var = ((n_a - 1) * a_sd * a_sd + (n_b - 1) * b_sd * b_sd) / df
        se_diff = math.sqrt(pooled_var * (1.0 / n_a + 1.0 / n_b))
    else:
        se_diff = None
    noise_pct = (se_diff / a_mean * 100.0) if (se_diff is not None and a_mean != 0) else None
    half_range = max((max(xs) - min(xs)) / 2.0, (max(ys) - min(ys)) / 2.0)
    half_range_pct = (half_range / a_mean * 100.0) if a_mean != 0 else None
    if delta_pct is None or noise_pct is None or t_crit is None:
        snr = None
        within_noise = None
    elif noise_pct == 0.0:
        if delta_pct == 0.0:
            snr = 0.0
            within_noise = True
        else:
            snr = None
            within_noise = False
    else:
        snr = abs(delta_pct) / noise_pct
        within_noise = snr < t_crit
    return {
        "a_runs": xs,
        "b_runs": ys,
        "a_mean": a_mean,
        "b_mean": b_mean,
        "a_median": statistics.median(xs),
        "b_median": statistics.median(ys),
        "a_stdev": a_sd,
        "b_stdev": b_sd,
        "delta_abs": delta_abs,
        "delta_pct": delta_pct,
        "df": df,
        "t_crit": t_crit,
        "se_diff": se_diff,
        "noise_pct": noise_pct,
        "half_range_pct": half_range_pct,
        "snr": snr,
        "within_noise": within_noise,
    }


def summarize_ab_cell(engine: str, model: str, cap: int,
                      a_cells: list[dict], b_cells: list[dict]) -> dict:
    a_metrics = [extract_cell_metrics(c) for c in a_cells if c.get("status") == "ok"]
    b_metrics = [extract_cell_metrics(c) for c in b_cells if c.get("status") == "ok"]
    keys = []
    for m in a_metrics + b_metrics:
        for k in m:
            if k not in keys:
                keys.append(k)
    metric_stats = {}
    for k in keys:
        st = compute_ab_stats([m[k] for m in a_metrics if k in m],
                              [m[k] for m in b_metrics if k in m])
        if st is not None:
            metric_stats[k] = st
    loads = []
    for c in a_cells + b_cells:
        if c.get("loadavg_start"):
            loads.append(float(c["loadavg_start"][0]))
        if c.get("loadavg_end"):
            loads.append(float(c["loadavg_end"][0]))
    return {
        "engine": engine,
        "model": model,
        "cap_gib": cap,
        "n_a": len(a_metrics),
        "n_b": len(b_metrics),
        "loadavg_1m_min": min(loads) if loads else None,
        "loadavg_1m_max": max(loads) if loads else None,
        "metrics": metric_stats,
    }


def format_ab_summary(ab_report: dict) -> str:
    rounds = ab_report.get("rounds", 1)
    lines = [
        f"A/B summary (order=ABBA x{rounds}):",
        f"  A = {ab_report['bin_a']}",
        f"  B = {ab_report['bin_b']}",
    ]
    if ab_report.get("palito_extra_args"):
        lines.append(f"  palito_extra_args = {' '.join(ab_report['palito_extra_args'])}")
    if ab_report.get("warmup"):
        lines.append("  warmup = per-prompt (unrecorded)")
    if rounds == 1:
        lines.append("  note: ABBA x1 has df=2 (t_crit=4.303 at 95%); use --ab-rounds 2 for df=6 (t_crit=2.447)")
    lines.append("  | cell | metric | A mean (runs) | B mean (runs) | delta | noise (±SE%) | half-rng | verdict |")
    lines.append("  |---|---|---|---|---|---|---|---|")
    for cell in ab_report.get("cells", []):
        cname = f"{cell['engine']} {cell['model']} {cell['cap_gib']}G"
        metrics = cell.get("metrics") or {}
        if not metrics:
            n_a = cell.get("n_a", 0)
            n_b = cell.get("n_b", 0)
            lines.append(
                f"  | {cname} | – | – | – | – | – | – | (no comparable runs: n_a={n_a}, n_b={n_b}) |"
            )
        for metric, st in metrics.items():
            a_str = f"{st['a_mean']:.1f} ({', '.join(f'{x:.1f}' for x in st['a_runs'])})"
            b_str = f"{st['b_mean']:.1f} ({', '.join(f'{x:.1f}' for x in st['b_runs'])})"
            d_str = f"{st['delta_abs']:+.1f} ({st['delta_pct']:+.2f}%)" if st["delta_pct"] is not None else "–"
            n_str = f"±{st['noise_pct']:.2f}%" if st["noise_pct"] is not None else "–"
            hr_str = f"±{st['half_range_pct']:.2f}%" if st["half_range_pct"] is not None else "–"
            df = st.get("df")
            if df is None:
                df = len(st.get("a_runs") or ()) + len(st.get("b_runs") or ()) - 2
            if st["within_noise"] is None:
                verdict = "n/a"
            elif st["within_noise"]:
                verdict = "noise"
            elif st.get("snr") is not None:
                verdict = f"signal t={st['snr']:.1f} (df={df})"
            else:
                verdict = f"signal t=inf (df={df})"
            lines.append(f"  | {cname} | {metric} | {a_str} | {b_str} | {d_str} | {n_str} | {hr_str} | {verdict} |")
        if cell.get("loadavg_1m_min") is not None:
            lines.append(f"  loadavg(1m) across {cname}: {cell['loadavg_1m_min']:.2f}..{cell['loadavg_1m_max']:.2f}")
    return "\n".join(lines)


def run_cell(cfg, args, engine, model, cap, calib: CalibrationCache,
             extra_args: list[str] | None = None, log_prefix: str = "") -> dict:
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
    if extra_args and engine.startswith("palito"):
        cell["palito_extra_args"] = list(extra_args)
    if getattr(args, "fixed_width", None) is not None and engine.startswith("palito"):
        cell["fixed_width"] = args.fixed_width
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
    cmd = render_cmd(cfg, engine, model, cap, n_cpu_moe, extra_args=extra_args)
    cell["cmd"] = cmd
    cell["n_cpu_moe"] = n_cpu_moe

    log = logs / f"{log_prefix}{engine}-{model}-{cap}g.log"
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
                cell["c1"] = run_c1(srv.base_url, thinking=True, repeats=args.c1_repeats,
                                    warmup_per_prompt=getattr(args, "warmup", False))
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
    extra_args = palito_extra_args(args.palito_extra_args, args.fixed_width)
    for engine in args.engines:
        if engine not in cfg["engines"]:
            sys.exit(f"unknown engine {engine!r}; known: {', '.join(cfg['engines'])}")
        if args.ab and not engine.startswith("palito"):
            sys.exit(f"--ab only supports palito engines, got {engine!r}")
    if args.ab_rounds < 1:
        sys.exit(f"--ab-rounds must be >= 1, got {args.ab_rounds}")

    if args.dry_run:
        if args.warmup:
            print("(# --warmup: 1 unrecorded pass per C1 prompt before repeats)")
        if args.ab:
            sched = ab_schedule(args.ab[0], args.ab[1], args.ab_rounds)
            for engine in args.engines:
                for model in models:
                    for cap in caps:
                        for side, tag, bin_path in sched:
                            c = cfg_with_palito_bin(cfg, bin_path)
                            print(f"[{tag} {engine} {model} {cap}G]",
                                  " ".join(render_cmd(c, engine, model, cap, None, extra_args=extra_args)))
        else:
            for engine in args.engines:
                for model in models:
                    for cap in caps:
                        print(f"[{engine} {model} {cap}G]",
                              " ".join(render_cmd(cfg, engine, model, cap, None, extra_args=extra_args)))
        return 0

    if args.ab:
        bin_a, bin_b = args.ab
        for label, bp in (("BIN_A", bin_a), ("BIN_B", bin_b)):
            if not Path(bp).exists():
                sys.exit(f"--ab {label} not found: {bp}")
        ab_dir = args.out / "ab"
        ab_dir.mkdir(parents=True, exist_ok=True)
        calib = CalibrationCache(args.out / "calibration.json", enabled=not args.recalibrate)
        sched = ab_schedule(bin_a, bin_b, args.ab_rounds)
        failures = 0
        ab_cells = []
        for model in models:
            why = model_ready(cfg["models"][model])
            if why:
                print(f"skip {model}: {why} ({cfg['models'][model]})", flush=True)
                continue
            for engine in args.engines:
                for cap in caps:
                    a_cells: list[dict] = []
                    b_cells: list[dict] = []
                    for side, tag, bin_path in sched:
                        print(f"== {tag} ({side}) | {engine} | {model} | {cap} GiB | {bin_path}", flush=True)
                        c = cfg_with_palito_bin(cfg, bin_path)
                        try:
                            cell = run_cell(c, args, engine, model, cap, calib,
                                            extra_args=extra_args, log_prefix=f"{tag}-")
                        except Exception as exc:
                            failures += 1
                            cell = {"engine": engine, "model": model, "cap_gib": cap,
                                    "status": "error", "error": str(exc)}
                            print(f"  ERROR: {exc}", flush=True)
                        cell["ab_side"] = side
                        cell["ab_tag"] = tag
                        cell["ab_bin"] = bin_path
                        out = ab_dir / f"{tag}__{engine}__{model}__{cap}g.json"
                        out.write_text(json.dumps(cell, indent=2))
                        print(format_cell_summary(cell), flush=True)
                        print(f"  -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}", flush=True)
                        (a_cells if side == "A" else b_cells).append(cell)
                    ab_cells.append(summarize_ab_cell(engine, model, cap, a_cells, b_cells))
        ab_report = {
            "bin_a": bin_a,
            "bin_b": bin_b,
            "order": "ABBA",
            "rounds": args.ab_rounds,
            "palito_extra_args": extra_args,
            "fixed_width": args.fixed_width,
            "warmup": args.warmup,
            "cells": ab_cells,
        }
        (args.out / "ab_summary.json").write_text(json.dumps(ab_report, indent=2))
        print("\n" + format_ab_summary(ab_report), flush=True)
        return 1 if failures else 0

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
                    cell = run_cell(cfg, args, engine, model, cap, calib, extra_args=extra_args)
                except Exception as exc:
                    failures += 1
                    cell = {"engine": engine, "model": model, "cap_gib": cap,
                            "status": "error", "error": str(exc)}
                    print(f"  ERROR: {exc}", flush=True)
                out = raw / f"{engine}__{model}__{cap}g.json"
                cell = merge_previous(out, cell)
                out.write_text(json.dumps(cell, indent=2))
                print(format_cell_summary(cell), flush=True)
                print(f"  -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
