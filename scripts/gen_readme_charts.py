"""Generate the README performance charts (docs/charts/*.svg).

The numbers mirror docs/performance.md; edit them here and rerun:
    python3 scripts/gen_readme_charts.py
"""
import sys
from pathlib import Path

ORANGE, GRAY = "#E8762B", "#9AA0A6"
STYLE = """<style>
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#1F2328}
.muted{fill:#59636E}.grid{stroke:#D1D9E0}
@media (prefers-color-scheme:dark){text{fill:#F0F6FC}.muted{fill:#9198A1}.grid{stroke:#3D444D}}
</style>"""

LABEL_W, BAR_W, RIGHT, BAR_H, GAP = 230, 420, 70, 18, 4


def chart(title, legend, groups, vmax, ticks):
    """groups: [(label, sublabel, [(value, color, text)], note)]"""
    rows = []
    y = 64
    for label, sub, bars, note in groups:
        if label and y > 64:
            y += 14
        h = len(bars) * (BAR_H + GAP) - GAP
        rows.append(f'<text x="{LABEL_W-12}" y="{y+h/2-(3 if sub else -5)}" text-anchor="end" font-size="14" font-weight="600">{label}</text>')
        if sub:
            rows.append(f'<text x="{LABEL_W-12}" y="{y+h/2+13}" text-anchor="end" font-size="12" class="muted">{sub}</text>')
        for i, (v, color, txt) in enumerate(bars):
            by = y + i * (BAR_H + GAP)
            w = BAR_W * v / vmax
            rows.append(f'<rect x="{LABEL_W}" y="{by}" width="{w:.1f}" height="{BAR_H}" rx="3" fill="{color}"/>')
            weight = ' font-weight="600"' if i == 0 else ' class="muted"'
            rows.append(f'<text x="{LABEL_W+w+6:.1f}" y="{by+BAR_H-4}" font-size="12"{weight}>{txt}</text>')
        if note:
            rows.append(f'<text x="{LABEL_W+BAR_W+RIGHT-4}" y="{y+h/2+5}" text-anchor="end" font-size="13" font-weight="700" fill="{ORANGE}" style="fill:{ORANGE}">{note}</text>')
        y += h + 20
    height = y + 22
    grid = []
    for t in ticks:
        x = LABEL_W + BAR_W * t / vmax
        grid.append(f'<line x1="{x:.1f}" y1="56" x2="{x:.1f}" y2="{y-12}" class="grid" stroke-width="1"/>')
        grid.append(f'<text x="{x:.1f}" y="{y+4}" text-anchor="middle" font-size="11" class="muted">{t:,}</text>')
    lx, leg = LABEL_W, []
    for name, color in legend:
        leg.append(f'<rect x="{lx}" y="34" width="12" height="12" rx="2" fill="{color}"/><text x="{lx+18}" y="45" font-size="13">{name}</text>')
        lx += 30 + 7.5 * len(name)
    width = LABEL_W + BAR_W + RIGHT
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">{STYLE}'
            f'<text x="16" y="22" font-size="15" font-weight="700">{title}</text>'
            + "".join(leg + grid + rows) + "</svg>\n")


decode = chart(
    "Pure decode speed on RTX 5090 (tokens/s, higher is better, no speculation)",
    [("Palito 0.18", ORANGE), ("llama.cpp CUDA", GRAY)],
    [("Qwen3-30B-A3B MoE", ".palito 11.1 GiB vs Q4_K_M 18.6 GiB", [(434, ORANGE, "434"), (340, GRAY, "340")], "+28%"),
     ("Qwen3.5-0.8B Hybrid", "same Q4_K_M GGUF (WY Gated-DeltaNet)", [(971, ORANGE, "971"), (684, GRAY, "684")], "+42%"),
     ("Llama 3.1 8B", ".palito 3.5 GiB vs IQ3_XXS", [(369, ORANGE, "369"), (341, GRAY, "341")], "+8%"),
     ("Llama 3.2 1B", "3.0 bpw 0.9 GiB vs IQ3_XXS", [(1361, ORANGE, "1,361"), (1053, GRAY, "1,053")], "+29%")],
    1400, [0, 350, 700, 1050, 1400])

longctx = chart(
    "Long-context Llama 3.1 8B pure decode at 24k–48k tokens (tokens/s, higher is better)",
    [("Palito Q4_0 / Quest Sparse KV", ORANGE), ("Dense FP16 / llama.cpp", GRAY)],
    [("24k context (SSE)", "Palito Q4_0 + Quest 2048 vs llama.cpp -fa on", [(279.1, ORANGE, "279.1"), (197.0, GRAY, "197.0")], "+42%"),
     ("32k context", "Palito Quest 2048 vs Dense FP16 KV", [(280.1, ORANGE, "280.1"), (186.0, GRAY, "186.0")], "+51%"),
     ("48k context (dense)", "Hadamard Q4_0 KV (-4.3 GiB) vs FP16 KV", [(205.2, ORANGE, "205.2"), (143.1, GRAY, "143.1")], "+43%"),
     ("48k context (sparse)", "Quest 2048 + Q8_0 KV vs Dense FP16 KV", [(244.1, ORANGE, "244.1"), (152.5, GRAY, "152.5")], "+60%")],
    320, [0, 80, 160, 240, 320])

ttft_rows = []
for model, sub, pairs in [
    ("Qwen3-30B-A3B MoE", ".palito 11.1 GiB vs llama.cpp Q4_K_M",
     [("1k", 41.2, 70.6), ("4k", 167.4, 289.0), ("10k", 531.0, 820.6)]),
    ("Qwen3-30B-A3B GGUF", "same Q4_K_M 18.6 GiB file",
     [("1k", 71.8, 70.6), ("4k", 228.0, 289.0), ("10k", 677.6, 820.6)]),
    ("Llama 3.1 8B", ".palito 3.5 GiB vs llama.cpp IQ3_XXS",
     [("1k", 51.7, 70.1), ("4k", 209.0, 263.3), ("10k", 583.5, 730.8)]),
]:
    for i, (prompt, p_ms, l_ms) in enumerate(pairs):
        ratio = l_ms / p_ms
        note = f"{ratio:.2f}×"
        ttft_rows.append((
            model if i == 0 else "",
            f"{prompt} prompt" + (f" · {sub}" if i == 0 else ""),
            [(p_ms, ORANGE, f"{p_ms:.0f} ms"), (l_ms, GRAY, f"{l_ms:.0f} ms")],
            note,
        ))
ttft = chart(
    "Time to first token on RTX 5090 — palito serve vs llama-server -fa on (ms, lower is better)",
    [("Palito 0.18 (IMMA128 + HMMA.F16 FA)", ORANGE), ("llama.cpp CUDA (-fa on)", GRAY)],
    ttft_rows, 900, [0, 225, 450, 675, 900])

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs" / "charts"
out.mkdir(parents=True, exist_ok=True)
(out / "decode-vs-llama-cpp.svg").write_text(decode)
(out / "long-context-decode.svg").write_text(longctx)
(out / "prefill-ttft-vs-llama-cpp.svg").write_text(ttft)
