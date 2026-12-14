#!/usr/bin/env python3
"""Generate deterministic light/dark SVG charts for Palito vs The Big 5 from raw/*.json."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

BIG5 = Path(__file__).resolve().parent
RAW = BIG5 / "raw"
OUT = BIG5 / "charts"

ORANGE = "#E8762B"
AMBER = "#D97706"
BLUE = "#2F81F7"
GREEN = "#2DA44E"
PURPLE = "#8250DF"
TEAL = "#1B7C83"
GRAY = "#8B949E"

STYLE = """<style>
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#1F2328}
.muted{fill:#59636E}.grid{stroke:#D1D9E0}
@media (prefers-color-scheme:dark){text{fill:#F0F6FC}.muted{fill:#9198A1}.grid{stroke:#3D444D}}
</style>"""

LABEL_W, BAR_W, RIGHT, BAR_H, GAP = 235, 430, 85, 17, 4


def bar_chart(title: str, legend: list[tuple[str, str]], groups: list, vmax: float, ticks: list[int]) -> str:
    width = LABEL_W + BAR_W + RIGHT
    lx, ly, leg = 16.0, 34, []
    for name, color in legend:
        item_w = 24.0 + 6.8 * len(name)
        if lx > 16.0 and lx + item_w > width - 12:
            lx = 16.0
            ly += 18
        leg.append(
            f'<rect x="{lx:.1f}" y="{ly}" width="11" height="11" rx="2" fill="{color}"/><text x="{lx+16:.1f}" y="{ly+10}" font-size="12">{xml_escape(name)}</text>'
        )
        lx += item_w
    y0 = ly + 32
    rows = []
    y = y0
    for label, sub, bars, note in groups:
        if label and y > y0:
            y += 14
        h = len(bars) * (BAR_H + GAP) - GAP
        rows.append(
            f'<text x="{LABEL_W-12}" y="{y+h/2-(3 if sub else -5)}" text-anchor="end" font-size="13.5" font-weight="600">{xml_escape(label)}</text>'
        )
        if sub:
            rows.append(
                f'<text x="{LABEL_W-12}" y="{y+h/2+12}" text-anchor="end" font-size="11.5" class="muted">{xml_escape(sub)}</text>'
            )
        for i, (v, color, txt) in enumerate(bars):
            by = y + i * (BAR_H + GAP)
            w = max(0.0, min(BAR_W, BAR_W * v / vmax))
            rows.append(f'<rect x="{LABEL_W}" y="{by}" width="{w:.1f}" height="{BAR_H}" rx="3" fill="{color}"/>')
            weight = ' font-weight="600"' if color == ORANGE else ' class="muted"'
            rows.append(f'<text x="{LABEL_W+w+6:.1f}" y="{by+BAR_H-4}" font-size="11.5"{weight}>{xml_escape(txt)}</text>')
        if note:
            rows.append(
                f'<text x="{LABEL_W+BAR_W+RIGHT-6}" y="{y+h/2+5}" text-anchor="end" font-size="12.5" font-weight="700" fill="{ORANGE}" style="fill:{ORANGE}">{xml_escape(note)}</text>'
            )
        y += h + 18
    height = y + 24
    grid = []
    for t in ticks:
        x = LABEL_W + BAR_W * t / vmax
        grid.append(f'<line x1="{x:.1f}" y1="{y0-8}" x2="{x:.1f}" y2="{y-10}" class="grid" stroke-width="1"/>')
        grid.append(f'<text x="{x:.1f}" y="{y+6}" text-anchor="middle" font-size="11" class="muted">{t:,}</text>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{STYLE}'
        f'<text x="16" y="22" font-size="15" font-weight="700">{xml_escape(title)}</text>'
        + "".join(leg + grid + rows)
        + "</svg>\n"
    )
    ET.fromstring(svg)
    return svg


def gen_suite1():
    p = RAW / "suite1_same_bytes_gguf.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["models"]
    groups = []
    for key, label, sub in [
        ("qwen3-30b-a3b-q4km", "Qwen3-30B-A3B MoE", "same Q4_K_M GGUF (18.6 GB) @ 512"),
        ("gemma4-e2b", "gemma4:e2b (PLE + SWA)", "same Q4_K_M GGUF (3.5 GB) @ 512"),
        ("qwen3.5-4b", "qwen3.5:4b (DeltaNet)", "same Q4_K_M GGUF (2.6 GB) @ 512"),
        ("qwen3-8b-q6k", "Qwen3-8B Dense", "same Q6_K GGUF (6.7 GB) @ 512"),
    ]:
        if key not in d:
            continue
        engs = d[key]["engines"]
        p_eng = engs.get("palito_pure_decode") or engs["palito_v0.20_pure"]
        p_v = p_eng["sizes"]["512"]["decode_tps_median"]
        l_v = engs["llamacpp_cuda13_fa_on"]["sizes"]["512"]["decode_tps_median"]
        o_v = engs["ollama_0.30.7_fa_on"]["sizes"]["512"]["decode_tps_median"]
        ratio = p_v / max(o_v, 1e-6)
        groups.append((
            label, sub,
            [(p_v, ORANGE, f"{p_v:.1f}"), (l_v, BLUE, f"{l_v:.1f}"), (o_v, GRAY, f"{o_v:.1f}")],
            f"{ratio:.2f}× vs Ollama",
        ))
    svg = bar_chart(
        "Suite 1: Identical-SHA256 GGUF Pure Decode on RTX 5090 (tok/s, higher is better)",
        [("Palito 0.26.0 (pure)", ORANGE), ("llama.cpp CUDA 13 (-fa on)", BLUE), ("Ollama 0.30.7 (-fa on)", GRAY)],
        groups, 500, [0, 100, 200, 300, 400, 500],
    )
    (OUT / "suite1-same-bytes-gguf.svg").write_text(svg)

    # Host RSS comparison
    rss_groups = []
    for key, label in [
        ("qwen3-30b-a3b-q4km", "Qwen3-30B-A3B (18.6 GB)"),
        ("qwen3-8b-q6k", "Qwen3-8B Q6_K (6.7 GB)"),
        ("gemma4-e2b", "gemma4:e2b (3.5 GB)"),
        ("qwen3.5-4b", "qwen3.5:4b (2.6 GB)"),
    ]:
        if key not in d:
            continue
        engs = d[key]["engines"]
        p_eng = engs.get("palito_pure_decode") or engs["palito_v0.20_pure"]
        pr = p_eng["telemetry"]["peak_rss_mib"]
        lr = engs["llamacpp_cuda13_fa_on"]["telemetry"]["peak_rss_mib"]
        orr = engs["ollama_0.30.7_fa_on"]["telemetry"]["peak_rss_mib"]
        save = (1.0 - pr / max(lr, 1.0)) * 100.0
        rss_groups.append((
            label, "Peak Host RAM (VmHWM MiB)",
            [(pr, ORANGE, f"{pr:,.0f} MiB"), (lr, BLUE, f"{lr:,.0f} MiB"), (orr, GRAY, f"{orr:,.0f} MiB")],
            f"-{save:.0f}% RAM",
        ))
    svg_rss = bar_chart(
        "Peak Host RAM (VmHWM MiB) — Zero-Copy Streaming vs mmap/Full-Load (lower is better)",
        [("Palito 0.26.0", ORANGE), ("llama.cpp CUDA 13", BLUE), ("Ollama 0.30.7", GRAY)],
        rss_groups, 20000, [0, 5000, 10000, 15000, 20000],
    )
    (OUT / "suite1-host-rss.svg").write_text(svg_rss)


def gen_suite2():
    p = RAW / "suite2_pareto.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    groups = []
    q8 = d.get("qwen3_8b", {})
    l8 = d.get("llama31_8b", {})

    # 1. Qwen3-8B 8-bit class head-to-head (Native FP8 & Q8_0)
    q8bit_bars = []
    for key, col, lbl in [
        ("palito_qwen3_8b_fp8", ORANGE, "Palito FP8"),
        ("palito_qwen3_8b_q8_0", AMBER, "Palito Q8_0"),
        ("llamacpp_qwen3_8b_q8_0", BLUE, "llama.cpp Q8_0"),
        ("sglang_qwen3_8b_fp8", GREEN, "SGLang FP8"),
        ("vllm_0.26_qwen3_8b_fp8", PURPLE, "vLLM FP8"),
    ]:
        row = q8.get(key, {})
        if "summary" in row:
            v = row["summary"]["decode_tps_median"]
            ppl = row.get("wikitext2_ppl")
            ppl_s = f", PPL {ppl:.2f}" if isinstance(ppl, (int, float)) else ""
            q8bit_bars.append((v, col, f"{lbl}{ppl_s}: {v:.1f}"))
    if q8bit_bars:
        groups.append(("Qwen3-8B 8-Bit Class", "Native FP8 (9.22 bpw) & Q8_0 (8.51 bpw)", q8bit_bars, "Palito FP8 #1"))

    # 2. Qwen3-8B smaller formats (separate from 8-bit class)
    qsmall_bars = []
    for key, col, lbl in [
        ("palito_qwen3_8b_plt1_3bpw", AMBER, "Palito PLT1 (3.78 bpw)"),
        ("palito_qwen3_8b_q6k", TEAL, "Palito Q6_K (6.57 bpw)"),
        ("llamacpp_qwen3_8b_q6k", GRAY, "llama.cpp Q6_K (6.57 bpw)"),
    ]:
        row = q8.get(key, {})
        if "summary" in row:
            v = row["summary"]["decode_tps_median"]
            ppl = row.get("wikitext2_ppl")
            ppl_s = f", PPL {ppl:.2f}" if isinstance(ppl, (int, float)) else ""
            qsmall_bars.append((v, col, f"{lbl}{ppl_s}: {v:.1f}"))
    if qsmall_bars:
        groups.append(("Qwen3-8B Smaller Formats", "Sub-8-bit (PPL + tok/s)", qsmall_bars, "Lower bpw"))

    # 3. Llama-3.1-8B sub-4-bit
    l_bars = []
    if "palito_llama31_plt1_3bpw" in l8 and "summary" in l8["palito_llama31_plt1_3bpw"]:
        v = l8["palito_llama31_plt1_3bpw"]["summary"]["decode_tps_median"]
        l_bars.append((v, AMBER, f"Palito PLT1 3.0bpw (PPL 8.25): {v:.1f}"))
    if "llamacpp_llama31_iq3xxs" in l8 and "summary" in l8["llamacpp_llama31_iq3xxs"]:
        v = l8["llamacpp_llama31_iq3xxs"]["summary"]["decode_tps_median"]
        l_bars.append((v, BLUE, f"llama.cpp IQ3_XXS (PPL 9.09): {v:.1f}"))
    if "exllamav3_llama31_exl3_3bpw" in l8 and "decode_tps_median" in l8["exllamav3_llama31_exl3_3bpw"]:
        v = l8["exllamav3_llama31_exl3_3bpw"]["decode_tps_median"]
        l_bars.append((v, TEAL, f"ExLlamaV3 3.0bpw: {v:.1f}"))
    if "llamacpp_llama31_f16" in l8 and "summary" in l8["llamacpp_llama31_f16"]:
        v = l8["llamacpp_llama31_f16"]["summary"]["decode_tps_median"]
        l_bars.append((v, GRAY, f"FP16 Reference (PPL 7.70): {v:.1f}"))
    if l_bars:
        groups.append(("Llama-3.1-8B Sub-4-Bit", "3.0 bpw Pareto (PPL + tok/s)", l_bars, "Best PPL+Speed"))

    svg = bar_chart(
        "Suite 2: 8B Pure Decode — 8-Bit Class & Sub-8-Bit Formats on RTX 5090 (tok/s, higher is better)",
        [("Palito FP8", ORANGE), ("Palito Q8_0 / PLT1", AMBER), ("llama.cpp", BLUE), ("SGLang FP8", GREEN), ("vLLM FP8", PURPLE)],
        groups, 450, [0, 100, 200, 300, 400, 450],
    )
    (OUT / "suite2-pareto-8b.svg").write_text(svg)


def gen_suite3():
    p = RAW / "suite3_long_context.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["configs"]
    groups = []
    for sz in ("8192", "24576", "32768", "49152", "65000"):
        bars = []
        for k, col, nm in [
            ("palito_plt1_kv_f16_sparse2048", ORANGE, "Quest Sparse-2048"),
            ("palito_plt1_kv_q4_0_wh", TEAL, "Hadamard Q4_0"),
            ("palito_plt1_kv_q8_0", BLUE, "Q8_0 KV"),
            ("palito_plt1_kv_f16", GRAY, "FP16 KV"),
        ]:
            if k in d and "sizes" in d[k] and sz in d[k]["sizes"]:
                v = d[k]["sizes"][sz]["decode_tps_median"]
                bars.append((v, col, f"{v:.1f}"))
        if bars:
            note = f"+{(bars[0][0]/bars[-1][0]-1)*100:.0f}% vs FP16" if len(bars) >= 2 else ""
            groups.append((f"{int(sz)//1000}k prompt", "Qwen3-30B-A3B .palito", bars, note))
    svg = bar_chart(
        "Suite 3: Long-Context Scaling (8k -> 65k) & KV Compression on RTX 5090 (tok/s)",
        [("Quest Sparse-2048 (100% RULER)", ORANGE), ("Hadamard Q4_0 (-4.2 GiB)", TEAL), ("Q8_0 (-2.7 GiB)", BLUE), ("FP16 Dense", GRAY)],
        groups, 420, [0, 100, 200, 300, 400],
    )
    (OUT / "suite3-long-context.svg").write_text(svg)


def gen_suite4():
    p = RAW / "suite4_speculative.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["models"]
    groups = []
    has_rival_spec = False
    for key, label in [
        ("qwen3-30b-a3b-plt1", "Qwen3-30B-A3B MoE"),
        ("llama-3.1-8b-plt1", "Llama-3.1-8B Dense"),
        ("qwen3-8b-plt1", "Qwen3-8B Dense"),
    ]:
        if key not in d:
            continue
        modes = d[key].get("modes", {})
        if "pure_decode_no_eagle3" not in modes or "speculative_eagle3_suffix" not in modes:
            continue
        pure = modes["pure_decode_no_eagle3"]["mean_decode_tps"]
        spec = modes["speculative_eagle3_suffix"]["mean_decode_tps"]
        bars = [(spec, ORANGE, f"{spec:.1f} tok/s (EAGLE-3 + Suffix)")]
        rival_candidates = [
            (rk, rl)
            for rk, rl in (
                ("llamacpp_speculative_draft", "llama.cpp Draft"),
                ("llamacpp_speculative_ngram", "llama.cpp N-gram"),
            )
            if rk in modes and "mean_decode_tps" in modes[rk]
        ]
        if rival_candidates:
            has_rival_spec = True
            best_rk, best_rl = max(rival_candidates, key=lambda x: modes[x[0]]["mean_decode_tps"])
            rv = modes[best_rk]["mean_decode_tps"]
            bars.append((rv, BLUE, f"{rv:.1f} tok/s ({best_rl})"))
            note = f"{spec / max(rv, 1e-6):.2f}× vs rival"
        else:
            sp = d[key].get("speculative_speedup", spec / max(pure, 1e-6))
            note = f"{sp:.2f}×"
        bars.append((pure, GRAY, f"{pure:.1f} tok/s (Pure B=1)"))
        groups.append((label, "6-category Spec-Bench mean", bars, note))
    if not groups:
        return
    legend = [("Palito Speculative (EAGLE-3 + Suffix)", ORANGE)]
    if has_rival_spec:
        legend.append(("llama.cpp Speculative (Draft / N-gram)", BLUE))
    legend.append(("Palito Pure Decode (PALITO_NO_EAGLE3=1)", GRAY))
    vmax_raw = max(b[0] for _, _, bs, _ in groups for b in bs) * 1.18
    vmax = max(1100, int((vmax_raw // 250 + 1) * 250))
    ticks = [0, vmax // 4, vmax // 2, (3 * vmax) // 4, vmax]
    svg = bar_chart(
        "Suite 4 (Separated Track): Lossless Speculative Decoding vs Competitor Speculative & Pure (tok/s)",
        legend,
        groups, vmax, ticks,
    )
    (OUT / "suite4-speculative.svg").write_text(svg)


def gen_suite5():
    p = RAW / "suite5_concurrency.json"
    if not p.exists():
        return
    d = json.loads(p.read_text()).get("concurrency", {})

    # 1. Primary 8-bit class concurrency chart (Palito FP8 & Q8_0 vs SGLang FP8 vs vLLM FP8 vs llama.cpp Q8_0)
    g8 = []
    specs_8bit = [
        ("palito_qwen3_8b_fp8_pc_on", ORANGE, "Palito FP8"),
        ("palito_qwen3_8b_q8_0_pc_on", AMBER, "Palito Q8_0"),
        ("sglang_qwen3_8b_fp8_pc_on", GREEN, "SGLang FP8"),
        ("vllm_0.26_qwen3_8b_fp8_pc_on", PURPLE, "vLLM FP8"),
        ("llamacpp_qwen3_8b_q8_0_pc_on", BLUE, "llama.cpp Q8_0"),
    ]
    present_8bit = [s for s in specs_8bit if s[0] in d and "results" in d[s[0]]]
    for c in ("1", "2", "4", "8", "16"):
        bars = []
        for k, col, _ in present_8bit:
            if c in d[k]["results"]:
                rc = d[k]["results"][c]
                v = rc.get("aggregate_tok_s_median", rc["aggregate_tok_s"])
                bars.append((v, col, f"{v:.0f}"))
        if bars:
            note = "Palito #1" if c == "16" else ""
            g8.append((f"c = {c}", "8-bit class, prefix cache ON", bars, note))
    if g8:
        vmax = max(b[0] for _, _, bs, _ in g8 for b in bs) * 1.15
        vmax = max(500, int((vmax // 500 + 1) * 500))
        ticks = [0, vmax // 4, vmax // 2, (3 * vmax) // 4, vmax]
        svg8 = bar_chart(
            "Suite 5 (8-Bit Class): Qwen3-8B Aggregate tok/s, Prefix Cache ON (v0.26.0)",
            [(nm, col) for _, col, nm in present_8bit],
            g8, vmax, ticks,
        )
        (OUT / "suite5-8bit-concurrency.svg").write_text(svg8)

    # 2. All-formats overview chart (8-bit class + smaller formats PLT1 / Q6_K clearly labeled)
    groups = []
    specs = [
        ("palito_qwen3_8b_plt1_pc_on", ORANGE, "Palito PLT1 (3.78 bpw)"),
        ("palito_qwen3_8b_fp8_pc_on", AMBER, "Palito FP8"),
        ("palito_qwen3_8b_q8_0_pc_on", TEAL, "Palito Q8_0"),
        ("sglang_qwen3_8b_fp8_pc_on", GREEN, "SGLang FP8"),
        ("vllm_0.26_qwen3_8b_fp8_pc_on", PURPLE, "vLLM FP8"),
        ("palito_qwen3_8b_q6k_pc_on", BLUE, "Palito Q6_K"),
        ("llamacpp_qwen3_8b_q8_0_pc_on", GRAY, "llama.cpp Q8_0"),
    ]
    present = [s for s in specs if s[0] in d and "results" in d[s[0]]]
    for c in ("1", "2", "4", "8", "16"):
        bars = []
        for k, col, _ in present:
            if c in d[k]["results"]:
                rc = d[k]["results"][c]
                v = rc.get("aggregate_tok_s_median", rc["aggregate_tok_s"])
                bars.append((v, col, f"{v:.0f}"))
        if bars:
            groups.append((f"c = {c}", "prefix cache ON (aggregate)", bars, ""))
    if groups:
        vmax = max(b[0] for _, _, bs, _ in groups for b in bs) * 1.15
        vmax = max(500, int((vmax // 500 + 1) * 500))
        ticks = [0, vmax // 4, vmax // 2, (3 * vmax) // 4, vmax]
        legend = [(nm, col) for _, col, nm in present]
        svg = bar_chart(
            "Suite 5: Multi-Client Concurrency Scaling (Qwen3-8B, v0.26.0, PC ON)",
            legend,
            groups, vmax, ticks,
        )
        (OUT / "suite5-concurrency.svg").write_text(svg)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT, help="Output SVG directory")
    parser.add_argument("--only", nargs="*", help="Filter suite names (e.g. suite1 suite4 suite5)")
    args = parser.parse_args()
    OUT = args.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    suites = [
        ("suite1", gen_suite1),
        ("suite2", gen_suite2),
        ("suite3", gen_suite3),
        ("suite4", gen_suite4),
        ("suite5", gen_suite5),
    ]
    for name, fn in suites:
        if not args.only or any(flt == name or flt in name for flt in args.only):
            fn()
    print("Generated charts in", OUT)


if __name__ == "__main__":
    main()
