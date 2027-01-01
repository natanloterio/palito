"""Streaming OpenAI-compatible client with per-token timing.

Works against any server that speaks `/v1/chat/completions` with SSE
(llama-server, palito serve). Decode speed is measured on the client so that
engines with speculative decoding (MTP) are timed the same way as plain ones:
tokens that arrive in bursts still count once each.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import requests

DEFAULT_TIMEOUT_S = 1800


@dataclass(frozen=True)
class Completion:
    """One finished request, with the timing numbers the benchmark reports."""

    content: str
    reasoning: str
    tool_calls: tuple
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int
    t_start: float
    t_first_token: float | None
    t_last_token: float | None
    server_timings: dict = field(default_factory=dict)

    @property
    def ttft_s(self) -> float | None:
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_start

    @property
    def decode_tok_s(self) -> float | None:
        """Tokens after the first one, divided by the time after the first one."""
        if self.t_first_token is None or self.t_last_token is None:
            return None
        span = self.t_last_token - self.t_first_token
        if span <= 0 or self.completion_tokens < 2:
            return None
        return (self.completion_tokens - 1) / span

    def to_json(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "ttft_s": self.ttft_s,
            "decode_tok_s": self.decode_tok_s,
            "wall_s": (self.t_last_token or self.t_start) - self.t_start,
            "t_start": self.t_start,
            "t_first_token": self.t_first_token,
            "t_last_token": self.t_last_token,
            "server_timings": self.server_timings,
        }


def build_payload(messages, *, max_tokens, thinking, model="default",
                  tools=None, ignore_eos=False, stream=True) -> dict:
    """Request body. Thinking is toggled through the chat template kwargs that
    Qwen templates read (`enable_thinking`), which both engines forward."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "seed": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if ignore_eos:
        # llama-server extension; ignored by servers that do not know it.
        payload["ignore_eos"] = True
    return payload


def _merge_tool_delta(calls: dict, delta_calls) -> None:
    for item in delta_calls or []:
        idx = item.get("index", 0)
        slot = calls.setdefault(idx, {"name": "", "arguments": ""})
        fn = item.get("function") or {}
        if fn.get("name"):
            slot["name"] += fn["name"]
        if fn.get("arguments"):
            slot["arguments"] += fn["arguments"]


def stream_chat(base_url: str, payload: dict, *, api_key: str | None = None,
                timeout: float = DEFAULT_TIMEOUT_S) -> Completion:
    """Send one streaming chat request and time every delta that carries text."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/") + "/v1/chat/completions"

    content, reasoning = [], []
    calls: dict = {}
    finish_reason = None
    usage: dict = {}
    timings: dict = {}
    token_events = 0
    t_first = t_last = None

    t_start = time.perf_counter()
    with requests.post(url, json=payload, headers=headers, stream=True,
                       timeout=timeout) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
        # Split bytes, not text: without a charset in the headers, requests decodes as latin-1,
        # where a byte of a character such as U+2705 counts as a line break.
        for line in resp.iter_lines():
            raw = line.decode("utf-8")
            if not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                got = False
                for key, sink in (("content", content),
                                  ("reasoning_content", reasoning),
                                  ("reasoning", reasoning)):
                    if delta.get(key):
                        sink.append(delta[key])
                        got = True
                if delta.get("tool_calls"):
                    _merge_tool_delta(calls, delta["tool_calls"])
                    got = True
                if got:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    token_events += 1
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

    completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or token_events
    return Completion(
        content="".join(content),
        reasoning="".join(reasoning),
        tool_calls=tuple(calls[i] for i in sorted(calls)),
        finish_reason=finish_reason,
        prompt_tokens=usage.get("prompt_tokens") or timings.get("prompt_n"),
        completion_tokens=int(completion_tokens),
        t_start=t_start,
        t_first_token=t_first,
        t_last_token=t_last,
        server_timings=timings,
    )


def wait_ready(base_url: str, timeout_s: float = 900, proc=None) -> None:
    """Poll /health (llama-server) or /v1/models (palito) until the server answers."""
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        for path in ("/health", "/v1/models"):
            try:
                r = requests.get(base_url.rstrip("/") + path, timeout=5)
                if r.status_code == 200:
                    return
                last_err = f"{path}: HTTP {r.status_code}"
            except requests.RequestException as exc:
                last_err = str(exc)
        time.sleep(2)
    raise TimeoutError(f"server at {base_url} not ready after {timeout_s}s ({last_err})")
