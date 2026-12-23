#!/usr/bin/env python3
"""Render results/qwen4-atomic/raw/*.json as the chart of the original post plus a table.

One row per model: left, C1 decode tok/s as grouped bars by VRAM cap (one bar
per engine); right, aggregate tok/s over C1/C2/C4/C8 at the concurrency cap.
Also writes summary.md (the table view, with VRAM and accuracy) and
summary.json.

    python3 plot.py [--out results/qwen4-atomic]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from workloads import repeat_means, summarize_samples  # noqa: E402

DEFAULT_OUT = HERE.parent.parent / "results" / "qwen4-atomic"

# Color follows the engine, fixed order, whether or not every engine has data.
ENGINES = ("palito", "palito-mtp", "llamacpp", "llamacpp-mtp")
LABELS = {"palito": "palito", "palito-mtp": "palito +MTP",
          "llamacpp": "llama.cpp 8b8662c", "llamacpp-mtp": "llama.cpp 8b8662c +MTP"}
COLORS = {"palito": "#257de0", "palito-mtp": "#f47230",
          "llamacpp": "#00b894", "llamacpp-mtp": "#f2a600"}
MARKERS = {"palito": "o", "palito-mtp": "s", "llamacpp": "^", "llamacpp-mtp": "D"}
MODEL_TITLES = {"ud-iq1_s": "Qwen4-35B-A3B UD-IQ1_S (unsloth)",
                "ad-iq3_s": "Qwen4-35B-A3B AD-IQ3_S (AtomicChat)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_cells(raw: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(raw.glob("*.json"))]


def index(cells):
    by = {}
    for c in cells:
        by[(c["model"], c["engine"], c["cap_gib"])] = c
    return by


def c1_speed(cell):
    return (cell or {}).get("c1", {}).get("decode_tok_s_mean")


def style_axis(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_c1(ax, by, model, caps, engines):
    width = 0.8 / max(len(engines), 1)
    for i, eng in enumerate(engines):
        xs, ys = [], []
        for j, cap in enumerate(caps):
            v = c1_speed(by.get((model, eng, cap)))
            if v is not None:
                xs.append(j - 0.4 + width * (i + 0.5))
                ys.append(v)
        bars = ax.bar(xs, ys, width=width * 0.92, color=COLORS[eng], label=LABELS[eng])
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=8, color=TEXT)
    ax.set_xticks(range(len(caps)), [f"{c} GiB" for c in caps])
    ax.set_ylabel("decode tok/s (C1, mean of 4 prompts)", color=TEXT2, fontsize=9)
    ax.set_title("C1 · thinking on · 512 tokens", color=TEXT, fontsize=10, loc="left")
    style_axis(ax)


def draw_concurrency(ax, by, model, cap, engines):
    ends = []
    for eng in engines:
        sweep = (by.get((model, eng, cap)) or {}).get("concurrency") or []
        pts = [(s["concurrency"], s["aggregate_tok_s"]) for s in sweep if s.get("aggregate_tok_s")]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=COLORS[eng], linewidth=2, marker=MARKERS[eng], markersize=6,
                label=LABELS[eng])
        ends.append((xs[-1], ys[-1]))
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["C1", "C2", "C4", "C8"])
    ax.set_ylabel("aggregate tok/s", color=TEXT2, fontsize=9)
    ax.set_title(f"Concurrency · {cap} GiB", color=TEXT, fontsize=10, loc="left")
    ax.set_ylim(bottom=0)
    # End labels, pushed apart when two lines finish close together.
    gap = 0.05 * ax.get_ylim()[1]
    placed = []
    for x, y in sorted(ends, key=lambda p: p[1]):
        ty = max(y, placed[-1] + gap) if placed else y
        placed.append(ty)
        ax.annotate(f"{y:.0f}", (x, y), xytext=(x * 1.08, ty), va="center", fontsize=8,
                    color=TEXT, annotation_clip=False)
    style_axis(ax)


def render(cells, out: Path, caps, conc_cap) -> Path:
    by = index(cells)
    models = [m for m in MODEL_TITLES if any(k[0] == m for k in by)]
    engines = [e for e in ENGINES if any(k[1] == e for k in by)]
    fig, axes = plt.subplots(len(models), 2, figsize=(12, 4.2 * len(models)),
                             squeeze=False, gridspec_kw={"width_ratios": [1.4, 1]})
    for r, model in enumerate(models):
        draw_c1(axes[r][0], by, model, caps, engines)
        draw_concurrency(axes[r][1], by, model, conc_cap, engines)
        for ax in axes[r]:
            ax.set_title(f"{MODEL_TITLES[model]}\n{ax.get_title(loc='left')}", loc="left",
                         color=TEXT, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Qwen4-35B-A3B on RTX 5090 with an emulated VRAM cap", color=TEXT, fontsize=13)
    fig.legend(handles, labels, loc="upper center", ncol=len(engines), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.93 if len(models) == 1 else 0.955), h_pad=2.5)
    path = out / "qwen4-atomic.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fmt(v, spec=".1f"):
    return "–" if v is None else format(v, spec)


def _c1_stats(cell: dict) -> dict | None:
    c1 = cell.get("c1") or {}
    if c1.get("decode_tok_s_stats"):
        return c1["decode_tok_s_stats"]
    return summarize_samples(repeat_means(c1.get("per_prompt") or []))


def _conc_stats(entry: dict | None) -> dict | None:
    if not entry:
        return None
    if entry.get("aggregate_tok_s_stats"):
        return entry["aggregate_tok_s_stats"]
    return summarize_samples(entry.get("aggregate_tok_s_runs") or [])


def _fmt_loadavg(cell: dict) -> str:
    s = cell.get("loadavg_start")
    e = cell.get("loadavg_end")
    if not s and not e:
        return "–"
    fs = f"{s[0]:.2f}" if s else "–"
    fe = f"{e[0]:.2f}" if e else "–"
    return f"{fs}→{fe}"


def summary(cells, out: Path) -> Path:
    rows = []
    lines = ["| model | engine | cap | n-cpu-moe | VRAM peak MiB | C1 tok/s | C1 med±sd | "
             "C8 agg tok/s | loadavg 1m | GSM8K | tools | status |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(cells, key=lambda c: (c["model"], ENGINES.index(c["engine"])
                                          if c["engine"] in ENGINES else 9, c["cap_gib"])):
        c8_entry = next((s for s in c.get("concurrency") or []
                         if s.get("concurrency") == 8), None)
        c8 = c8_entry.get("aggregate_tok_s") if c8_entry else None
        c1_st = _c1_stats(c)
        c8_st = _conc_stats(c8_entry)
        g, t = c.get("gsm8k"), c.get("tool_calls")
        row = {"model": c["model"], "engine": c["engine"], "cap_gib": c["cap_gib"],
               "n_cpu_moe": c.get("n_cpu_moe"), "vram_peak_mib": c.get("vram_peak_mib"),
               "within_cap": c.get("within_cap"), "c1_tok_s": c1_speed(c), "c8_tok_s": c8,
               "c1_stats": c1_st, "c8_stats": c8_st,
               "loadavg_start": c.get("loadavg_start"), "loadavg_end": c.get("loadavg_end"),
               "c1_per_prompt": {p["prompt"]: p["decode_tok_s"]
                                 for p in (c.get("c1") or {}).get("per_prompt", [])},
               "gsm8k": g and g["accuracy"], "tool_calls": t and t["accuracy"],
               "status": c.get("status")}
        rows.append(row)
        c1_med_sd = (f"{c1_st['median']:.1f}±{c1_st['stdev']:.1f}"
                     if c1_st else "–")
        lines.append(" | ".join([
            f"| {c['model']}", LABELS.get(c["engine"], c["engine"]), f"{c['cap_gib']} GiB",
            str(row["n_cpu_moe"] if row["n_cpu_moe"] is not None else "–"),
            f"{row['vram_peak_mib'] or '–'}{'' if row['within_cap'] in (None, True) else ' (over cap)'}",
            fmt(row["c1_tok_s"]), c1_med_sd, fmt(c8), _fmt_loadavg(c),
            f"{g['correct']}/{g['n']}" if g else "–", f"{t['passed']}/{t['n']}" if t else "–",
            f"{row['status']} |"]))
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    path = out / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--caps", nargs="+", type=int, default=[8, 12, 16])
    p.add_argument("--concurrency-cap", type=int, default=16)
    args = p.parse_args()
    cells = load_cells(args.out / "raw")
    if not cells:
        raise SystemExit(f"no results in {args.out / 'raw'}")
    print(render(cells, args.out, args.caps, args.concurrency_cap))
    print(summary(cells, args.out))


if __name__ == "__main__":
    main()
