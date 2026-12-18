"""Accuracy workloads: GSM8K (fixed 250-question subset) and 30 tool calls.

Both run greedy (temperature 0) and fan requests out over `workers` threads so
the server's parallel slots are used; results do not depend on the order.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from client import build_payload, stream_chat
from tool_cases import CASES, TOOLS

GSM8K_PATH = Path(__file__).parent / "data" / "gsm8k_test_250.jsonl"
GSM8K_SUFFIX = ("\n\nSolve the problem step by step. On the last line write only the final "
                "answer as: #### <number>")
_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def extract_final_number(text: str) -> str | None:
    """Number after the last '####'; failing that, the last number in the text."""
    text = text.replace("**", "")
    marked = re.findall(r"####\s*\$?\s*(" + _NUM + ")", text)
    if marked:
        hit = marked[-1]
    else:
        boxed = re.findall(r"\\boxed\{\s*\$?(" + _NUM + r")", text)
        hit = boxed[-1] if boxed else (re.findall(_NUM, text) or [None])[-1]
    if hit is None:
        return None
    return hit.replace(",", "").rstrip(".")


def numbers_equal(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def load_gsm8k(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in GSM8K_PATH.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def run_gsm8k(base_url: str, *, thinking: bool, max_tokens: int, workers: int,
              limit: int | None = None) -> dict:
    rows = load_gsm8k(limit)

    def one(row):
        payload = build_payload([{"role": "user", "content": row["question"] + GSM8K_SUFFIX}],
                                max_tokens=max_tokens, thinking=thinking)
        try:
            comp = stream_chat(base_url, payload)
            pred = extract_final_number(comp.content or comp.reasoning)
            return {"id": row["id"], "expected": row["answer"], "predicted": pred,
                    "correct": numbers_equal(pred, row["answer"]),
                    "completion_tokens": comp.completion_tokens,
                    "finish_reason": comp.finish_reason}
        except Exception as exc:
            return {"id": row["id"], "expected": row["answer"], "predicted": None,
                    "correct": False, "error": str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(one, rows))
    correct = sum(1 for r in items if r["correct"])
    print(f"    GSM8K {correct}/{len(items)} = {100 * correct / len(items):.1f}%", flush=True)
    return {"n": len(items), "correct": correct, "accuracy": correct / len(items),
            "thinking": thinking, "max_tokens": max_tokens, "items": items}


def _arg_matches(expected, got) -> bool:
    if expected is None:
        return got not in (None, "")
    if isinstance(expected, (int, float)):
        try:
            return abs(float(got) - float(expected)) < 1e-6
        except (TypeError, ValueError):
            return False
    return str(got).strip().casefold() == str(expected).strip().casefold()


def grade_tool_call(tool_calls, expected_name: str, expected_args: dict) -> tuple[bool, str]:
    """A pass needs exactly one call, the right name, JSON arguments, matching values."""
    if not tool_calls:
        return False, "no tool call"
    call = tool_calls[0]
    if call["name"] != expected_name:
        return False, f"wrong function {call['name']!r}"
    try:
        args = json.loads(call["arguments"] or "{}")
    except json.JSONDecodeError:
        return False, "arguments are not valid JSON"
    if not isinstance(args, dict):
        return False, "arguments are not an object"
    for key, want in expected_args.items():
        if key not in args:
            return False, f"missing argument {key!r}"
        if not _arg_matches(want, args[key]):
            return False, f"{key}={args[key]!r}, expected {want!r}"
    return True, "ok"


def run_tool_calls(base_url: str, *, thinking: bool, max_tokens: int, workers: int) -> dict:
    def one(case):
        prompt, name, args = case
        payload = build_payload([{"role": "user", "content": prompt}], max_tokens=max_tokens,
                                thinking=thinking, tools=TOOLS)
        try:
            comp = stream_chat(base_url, payload)
            ok, why = grade_tool_call(comp.tool_calls, name, args)
            return {"prompt": prompt, "expected": name, "passed": ok, "reason": why,
                    "tool_calls": list(comp.tool_calls), "content": comp.content[:300]}
        except Exception as exc:
            return {"prompt": prompt, "expected": name, "passed": False, "reason": str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(one, CASES))
    passed = sum(1 for r in items if r["passed"])
    print(f"    tool calls {passed}/{len(items)}", flush=True)
    return {"n": len(items), "passed": passed, "accuracy": passed / len(items),
            "thinking": thinking, "items": items}
