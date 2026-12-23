"""Speed workloads: C1 (4 prompts, thinking on) and the C1..C8 concurrency sweep."""

from __future__ import annotations

import statistics
import threading
import time

from client import build_payload, stream_chat

GEN_TOKENS = 512

# Four prompts of different kinds, so the MTP acceptance rate is not measured
# on a single easy distribution (code and lists draft well, prose less so).
C1_PROMPTS = (
    ("code", "Write a Python function that parses an ISO-8601 duration string such as "
             "'P3DT4H12M5S' into a datetime.timedelta, with input validation and a few "
             "doctest examples. Explain the edge cases you handle."),
    ("math", "A tank holds 1200 litres. Pipe A fills it in 6 hours, pipe B in 8 hours and a "
             "drain empties it in 12 hours. All three start together with the tank one "
             "quarter full. How long until the tank is full? Show your reasoning."),
    ("prose", "Write a short story (about 400 words) about a lighthouse keeper on a remote "
              "island who receives a letter that was posted fifty years ago."),
    ("explain", "Explain to a second-year computer science student how a mixture-of-experts "
                "transformer routes tokens to experts, why it lowers compute per token, and "
                "what makes it hard to serve on a GPU with little memory."),
)


def _one(base_url: str, prompt: str, thinking: bool, max_tokens: int = GEN_TOKENS):
    payload = build_payload([{"role": "user", "content": prompt}],
                            max_tokens=max_tokens, thinking=thinking, ignore_eos=True)
    return stream_chat(base_url, payload)


def warmup(base_url: str) -> None:
    _one(base_url, "Say hello in five words.", thinking=False, max_tokens=16)


def summarize_samples(values) -> dict | None:
    """Compute median, mean, min, max, sample stdev, and count over numeric values."""
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return None
    return {
        "n": len(xs),
        "median": statistics.median(xs),
        "mean": statistics.fmean(xs),
        "min": min(xs),
        "max": max(xs),
        "stdev": statistics.stdev(xs) if len(xs) >= 2 else 0.0,
    }


def repeat_means(per_prompt: list[dict]) -> list[float]:
    """Mean decode tok/s across prompts for each repeat index."""
    if not per_prompt:
        return []
    n_repeats = max((len(p.get("decode_tok_s_runs") or []) for p in per_prompt), default=0)
    out = []
    for i in range(n_repeats):
        vals = []
        for p in per_prompt:
            runs = p.get("decode_tok_s_runs") or []
            if i < len(runs) and runs[i] is not None:
                vals.append(float(runs[i]))
        if vals:
            out.append(statistics.fmean(vals))
    return out


def _fmt_stats(stats: dict | None) -> str:
    if not stats:
        return "–"
    return (f"med={stats['median']:.1f} min={stats['min']:.1f} "
            f"max={stats['max']:.1f} sd={stats['stdev']:.1f} (n={stats['n']})")


def run_c1(base_url: str, thinking: bool = True, repeats: int = 3,
           warmup_per_prompt: bool = False) -> dict:
    """Each prompt alone, one after another, `repeats` times; the median run per
    prompt is reported (one sample can be off by 20% when the GPU clocks shift).

    When `warmup_per_prompt` is True, one unrecorded pass runs immediately before
    each prompt's recorded repeats to warm the cache for that prompt.
    """
    per_prompt = []
    for name, prompt in C1_PROMPTS:
        if warmup_per_prompt:
            print(f"    C1 {name:8s} warmup (unrecorded)", flush=True)
            _one(base_url, prompt, thinking)
        runs = [_one(base_url, prompt, thinking).to_json() for _ in range(repeats)]
        speeds = sorted(r["decode_tok_s"] or 0 for r in runs)
        median = speeds[len(speeds) // 2]
        best = next(r for r in runs if (r["decode_tok_s"] or 0) == median)
        run_speeds = [r["decode_tok_s"] for r in runs]
        row_stats = summarize_samples(run_speeds)
        row = {"prompt": name, **best,
               "decode_tok_s_runs": run_speeds,
               "decode_tok_s_stats": row_stats,
               "runs": runs}
        per_prompt.append(row)
        print(f"    C1 {name:8s} {row['completion_tokens']:4d} tok  "
              f"{row['decode_tok_s'] or 0:7.1f} tok/s  [{_fmt_stats(row_stats)}] "
              f"(runs: {', '.join(f'{x or 0:.0f}' for x in run_speeds)})", flush=True)
    speeds = [r["decode_tok_s"] for r in per_prompt if r["decode_tok_s"]]
    rep_means = repeat_means(per_prompt)
    rep_stats = summarize_samples(rep_means)
    mean_of_med = statistics.fmean(speeds) if speeds else None
    print(f"    C1 summary: mean_of_med={mean_of_med or 0:.1f} tok/s  "
          f"repeats[{_fmt_stats(rep_stats)}]", flush=True)
    return {
        "thinking": thinking,
        "gen_tokens": GEN_TOKENS,
        "repeats": repeats,
        "warmup_per_prompt": warmup_per_prompt,
        "per_prompt": per_prompt,
        "decode_tok_s_mean": mean_of_med,
        "decode_tok_s_repeat_means": rep_means,
        "decode_tok_s_stats": rep_stats,
    }


def run_concurrent(base_url: str, concurrency: int, thinking: bool = True) -> dict:
    """`concurrency` requests released together; aggregate = all tokens / wall time."""
    results: list = [None] * concurrency
    errors: list = []
    barrier = threading.Barrier(concurrency)

    def worker(i: int) -> None:
        name, prompt = C1_PROMPTS[i % len(C1_PROMPTS)]
        try:
            barrier.wait()
            results[i] = (name, _one(base_url, prompt, thinking))
        except Exception as exc:  # recorded, reported, and the run is marked failed
            errors.append(f"request {i}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done = [r for r in results if r is not None]
    if errors or not done:
        return {"concurrency": concurrency, "errors": errors}

    comps = [c for _, c in done]
    t0 = min(c.t_start for c in comps)
    t_end = max(c.t_last_token or c.t_start for c in comps)
    total = sum(c.completion_tokens for c in comps)
    per_req = [c.decode_tok_s for c in comps if c.decode_tok_s]
    out = {
        "concurrency": concurrency,
        "total_completion_tokens": total,
        "wall_s": t_end - t0,
        "aggregate_tok_s": total / (t_end - t0) if t_end > t0 else None,
        "per_request_decode_tok_s_mean": statistics.fmean(per_req) if per_req else None,
        "requests": [{"prompt": n, **c.to_json()} for n, c in done],
    }
    print(f"    C{concurrency}: {total} tok in {out['wall_s']:.1f}s -> "
          f"{out['aggregate_tok_s'] or 0:.1f} tok/s aggregate", flush=True)
    return out


def run_concurrency_sweep(base_url: str, levels=(1, 2, 4, 8), thinking: bool = True,
                          repeats: int = 3) -> list:
    """Each level `repeats` times; the run with the median aggregate tok/s is kept."""
    sweep = []
    for level in levels:
        runs = []
        for _ in range(repeats):
            runs.append(run_concurrent(base_url, level, thinking))
            time.sleep(1)
        ok = sorted((r for r in runs if r.get("aggregate_tok_s")),
                    key=lambda r: r["aggregate_tok_s"])
        if not ok:
            sweep.append(runs[-1])
            continue
        chosen = dict(ok[len(ok) // 2])
        agg_runs = [r.get("aggregate_tok_s") for r in runs]
        chosen["aggregate_tok_s_runs"] = agg_runs
        chosen["aggregate_tok_s_stats"] = summarize_samples(agg_runs)
        print(f"    C{level} stats: {_fmt_stats(chosen['aggregate_tok_s_stats'])}", flush=True)
        sweep.append(chosen)
    return sweep
