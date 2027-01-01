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
    [("Palito 0.20.0", ORANGE), ("llama.cpp CUDA (-fa on)", GRAY)],
    [("Qwen3-30B-A3B MoE", ".palito 11.1 GiB vs Q4_K_M 18.6 GiB", [(434.2, ORANGE, "434"), (361.5, GRAY, "362")], "+20%"),
     ("OLMoE-1B-7B MoE", "same Q4_K_M GGUF (4.2 GiB)", [(1016.7, ORANGE, "1,017"), (963.5, GRAY, "964")], "+6%"),
     ("Qwen3.5-0.8B Hybrid", "same Q4_K_M GGUF (WY Gated-DeltaNet)", [(1045.0, ORANGE, "1,045"), (695.1, GRAY, "695")], "+50%"),
     ("Qwen 3 8B", ".palito 3.7 GiB vs Q6_K 6.3 GiB (1k SSE)", [(319.4, ORANGE, "319"), (200.3, GRAY, "200")], "+59%"),
     ("Llama 3.1 8B", ".palito 3.5 GiB vs IQ3_XXS", [(369.5, ORANGE, "369"), (346.9, GRAY, "347")], "+7%")],
    1150, [0, 250, 500, 750, 1000, 1150])

longctx = chart(
    "Long-context pure decode at 24k–46k tokens vs llama.cpp (tokens/s, higher is better)",
    [("Palito 0.20.0 (Q4_0 / Quest Sparse KV)", ORANGE), ("llama.cpp CUDA (-fa on)", GRAY)],
    [("Llama 3.1 8B @ 24k", "Palito Q4_0 + Quest 2048 vs llama.cpp FP16", [(277.7, ORANGE, "277.7"), (195.2, GRAY, "195.2")], "+42%"),
     ("Llama 3.1 8B @ 46k (dense)", "Hadamard Q4_0 KV (-2.9 GiB) vs llama.cpp FP16", [(202.9, ORANGE, "202.9"), (141.4, GRAY, "141.4")], "+43%"),
     ("Llama 3.1 8B @ 46k (sparse)", "Quest 2048 + Q8_0 KV vs llama.cpp FP16", [(237.1, ORANGE, "237.1"), (141.4, GRAY, "141.4")], "+68%"),
     ("Qwen3-30B-A3B @ 40k", ".palito (auto KV) vs llama.cpp fa-on-q8kv", [(189.9, ORANGE, "189.9"), (127.8, GRAY, "127.8")], "+49%")],
    320, [0, 80, 160, 240, 320])

ttft_rows = []
for model, sub, pairs in [
    ("Qwen3-30B-A3B MoE", ".palito 11.1 GiB vs llama.cpp Q4_K_M",
     [("1k", 42.6, 72.0), ("4k", 167.9, 293.6), ("10k", 543.4, 838.0)]),
    ("Qwen3-30B-A3B GGUF", "same Q4_K_M 18.6 GiB file",
     [("1k", 73.6, 72.0), ("4k", 231.9, 293.6), ("10k", 691.6, 838.0)]),
    ("Llama 3.1 8B", ".palito 3.5 GiB vs llama.cpp IQ3_XXS",
     [("1k", 53.9, 70.8), ("4k", 207.4, 265.5), ("10k", 587.9, 737.6)]),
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
    [("Palito 0.20.0 (IMMA128 + HMMA.F16 FA)", ORANGE), ("llama.cpp CUDA (-fa on)", GRAY)],
    ttft_rows, 900, [0, 225, 450, 675, 900])

ollama_recent = chart(
    "Ollama recent local models on RTX 5090 — pure decode tok/s (22/22 families supported)",
    [("Palito 0.20.0", ORANGE), ("llama-server -fa on", GRAY)],
    [("ollama:qwen3.5:0.8b", "qwen35 WY Gated-DeltaNet", [(796.5, ORANGE, "796.5"), (675.3, GRAY, "675.3")], "+18%"),
     ("ollama:bonsai-2:2b", "Q2_0 + fused Hadamard dp4a", [(679.4, ORANGE, "679.4"), (645.5, GRAY, "645.5")], "+5%"),
     ("ollama:lfm3:1.7b", "lfm3 ShortConv + CudaGraph", [(641.6, ORANGE, "641.6"), (534.2, GRAY, "534.2")], "+20%"),
     ("ollama:gemma4:e2b", "Lazy pread PLE + CudaGraph (2.1 GiB)", [(464.2, ORANGE, "464.2"), (389.8, GRAY, "389.8")], "+19%"),
     ("ollama:granite4.2:3b", "granite custom attention.scale", [(420.1, ORANGE, "420.1"), (396.0, GRAY, "396.0")], "+6%"),
     ("ollama:qwen3.5:4b", "qwen35 2:1 GQA-DeltaNet", [(336.7, ORANGE, "336.7"), (326.3, GRAY, "326.3")], "+3%"),
     ("ollama:molmo3:4b", "Ollama v2 NVFP4 safetensors -> GGUF", [(255.9, ORANGE, "255.9"), (0.0, GRAY, "No GGUF")], "Only Palito"),
     ("ollama:qwen4 (36 GB)", "qwen4exp lazy PLE (20.7 GiB VRAM)", [(51.3, ORANGE, "51.3"), (0.0, GRAY, "OOM (>32 GiB)")], "Fits 32 GiB"),
     ("ollama:inkling-2-mini", "inkling2_loop 3-pass looped MoE", [(47.6, ORANGE, "47.6"), (0.0, GRAY, "Unsupported")], "Only Palito")],
    850, [0, 200, 400, 600, 800])

qwen4 = chart(
    "Qwen4-35B-A3B under a VRAM cap on RTX 5090 (tokens/s, higher is better, MTP drafting)",
    [("Palito 0.32.0", ORANGE), ("tandem.cpp 0.8.0", GRAY)],
    [(model, f"{cap} GiB VRAM", [(p, ORANGE, f"{p}"), (t, GRAY, f"{t}")], f"+{gap}%")
     for model, cap, p, t, gap in [
         ("UD-IQ1_S", 8, 433, 300, 44), ("UD-IQ1_S", 12, 454, 379, 20), ("UD-IQ1_S", 16, 452, 343, 32),
         ("AD-IQ3_S", 8, 234, 157, 49), ("AD-IQ3_S", 12, 345, 289, 20), ("AD-IQ3_S", 16, 386, 348, 11),
         ("Q8_0", 16, 188, 166, 13)]],
    500, [0, 100, 200, 300, 400, 500])

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs" / "charts"
out.mkdir(parents=True, exist_ok=True)
(out / "decode-vs-llama-cpp.svg").write_text(decode)
(out / "long-context-decode.svg").write_text(longctx)
(out / "prefill-ttft-vs-llama-cpp.svg").write_text(ttft)
(out / "ollama-recent-vs-llama-cpp.svg").write_text(ollama_recent)
(out / "qwen4-vram-cap.svg").write_text(qwen4)
