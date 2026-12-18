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


def run_c1(base_url: str, thinking: bool = True, repeats: int = 3) -> dict:
    """Each prompt alone, one after another, `repeats` times; the median run per
    prompt is reported (one sample can be off by 20% when the GPU clocks shift)."""
    per_prompt = []
    for name, prompt in C1_PROMPTS:
        runs = [_one(base_url, prompt, thinking).to_json() for _ in range(repeats)]
        speeds = sorted(r["decode_tok_s"] or 0 for r in runs)
        median = speeds[len(speeds) // 2]
        best = next(r for r in runs if (r["decode_tok_s"] or 0) == median)
        row = {"prompt": name, **best,
               "decode_tok_s_runs": [r["decode_tok_s"] for r in runs], "runs": runs}
        per_prompt.append(row)
        print(f"    C1 {name:8s} {row['completion_tokens']:4d} tok  "
              f"{row['decode_tok_s'] or 0:7.1f} tok/s (runs: "
              f"{', '.join(f'{x or 0:.0f}' for x in row['decode_tok_s_runs'])})", flush=True)
    speeds = [r["decode_tok_s"] for r in per_prompt if r["decode_tok_s"]]
    return {
        "thinking": thinking,
        "gen_tokens": GEN_TOKENS,
        "repeats": repeats,
        "per_prompt": per_prompt,
        "decode_tok_s_mean": statistics.fmean(speeds) if speeds else None,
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
        chosen["aggregate_tok_s_runs"] = [r.get("aggregate_tok_s") for r in runs]
        sweep.append(chosen)
    return sweep
