#!/usr/bin/env python3
"""Palito vs The Big 5 — Reproducible OpenAI HTTP SSE Benchmark Orchestrator.

Implements Suites 1, 3, 4, 5, and 6 of `benchmarks/big5-benchmark-plan.md` under
strict fairness and Anti-Illusion rules:
  - Exclusive GPU lock via `flock /tmp/palito-gpu.lock`
  - Thermal equalization (waits until GPU core temp < 50 C)
  - Identical client-side SSE TTFT / Decode tok/s / UTF-8 bytes/s accounting
  - Strict separation of Pure Decode (`PALITO_NO_EAGLE3=1`) vs Speculative Decode
  - Peak GPU VRAM (`nvidia-smi`), SM clock, power, temp, and Host RSS (`VmHWM`)
  - Raw JSON output saved atomically to `benchmarks/big5/raw/`
"""

import argparse
import concurrent.futures
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def _resolve_assets_root() -> Path:
    env_root = os.environ.get("PALITO_ASSETS_ROOT")
    if env_root:
        return Path(env_root)
    local_root = Path(__file__).resolve().parent.parent.parent
    if (local_root / "models").exists():
        return local_root
    try:
        common = subprocess.check_output(
            ["git", "-C", str(local_root), "rev-parse", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = (local_root / common_path).resolve()
        parent = common_path.parent
        if (parent / "models").exists():
            return parent
    except Exception:
        pass
    return local_root


ROOT = _resolve_assets_root()
WORKTREE_ROOT = Path(__file__).resolve().parent.parent.parent
BIG5_DIR = Path(__file__).resolve().parent
RAW_DIR = Path(os.environ.get("BIG5_RAW_DIR", BIG5_DIR / "raw"))
VENV_DIR = ROOT / "target" / "big5-venvs"
BIG5_MODELS = ROOT / "target" / "big5-models"
LOCK_PATH = "/tmp/palito-gpu.lock"

PALITO_BIN = os.environ.get("PALITO_BIN", os.path.expanduser("~/.local/bin/palito"))
LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN", str(ROOT / "target/benchmark-llama-cuda13/bin/llama-server"))
LLAMA_CUDA_LIB = str(ROOT / ".venv-cuda-bench/lib/python3.11/site-packages/nvidia/cu13/lib")
OLLAMA_BIN = "/usr/local/bin/ollama"
VLLM_BIN = "/home/loterio/anaconda3/bin/vllm"
SGLANG_PY = str(VENV_DIR / "sglang/bin/python")
# BIG5_NATIVE=1 runs vLLM and SGLang from the Python installs above instead of the Docker images.
NATIVE_SERVERS = os.environ.get("BIG5_NATIVE") == "1"
EXL3_PY = str(VENV_DIR / "exl3/bin/python")

# Pinned Docker images by digest (verified via `docker images --digests`)
VLLM_TAG = "vllm/vllm-openai:gemma"
VLLM_DIGEST = "sha256:9c719fc0c869092c7d0533f8357d6985a38d5ff03b20ffb6a4620c2b4806dd4b"
VLLM_IMAGE = f"vllm/vllm-openai@{VLLM_DIGEST}"
SGLANG_TAG = "lmsysorg/sglang:latest"
SGLANG_DIGEST = "sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"
SGLANG_IMAGE = f"lmsysorg/sglang@{SGLANG_DIGEST}"

QWEN3_8B_PARAMS = 8_190_735_360


def repo_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(WORKTREE_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def palito_version_str() -> str:
    try:
        return subprocess.check_output([PALITO_BIN, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except Exception:
        return "unknown"


def file_size_stats(path: Path, params: int = QWEN3_8B_PARAMS) -> dict:
    if path.is_dir():
        weight_bytes = sum(f.stat().st_size for f in path.rglob("*.safetensors"))
        total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    else:
        weight_bytes = path.stat().st_size
        total_bytes = weight_bytes
    return {
        "file_bytes": weight_bytes,
        "dir_bytes": total_bytes,
        "file_gb": round(weight_bytes / 1e9, 2),
        "file_gib": round(weight_bytes / (1024 ** 3), 2),
        "bpw_effective": round((weight_bytes * 8.0) / params, 2),
    }


def parse_engine_log_memory(engine: str, log_path: Path) -> dict:
    """Parse weight memory, KV cache pool, concurrency capacity, and prefix-cache status from server logs."""
    info: dict = {"log_file": str(log_path.name)}
    if not log_path.exists():
        return info
    text = log_path.read_text(errors="replace")
    if engine == "vllm":
        m_w = re.search(r"Model loading took\s+([0-9.]+)\s*GiB", text)
        if m_w:
            info["weight_memory_gib"] = round(float(m_w.group(1)), 2)
        m_kv = re.search(r"Available KV cache memory:\s+([0-9.]+)\s*GiB", text)
        if m_kv:
            info["kv_cache_pool_gib"] = round(float(m_kv.group(1)), 2)
        m_tok = re.search(r"GPU KV cache size:\s+([0-9,]+)\s*tokens", text)
        if m_tok:
            info["kv_cache_tokens"] = int(m_tok.group(1).replace(",", ""))
        m_conc = re.search(r"Maximum concurrency for\s+([0-9,]+)\s*tokens per request:\s+([0-9.]+)x", text)
        if m_conc:
            info["max_concurrency_at_ctx"] = round(float(m_conc.group(2)), 2)
        m_pc = re.search(r"enable_prefix_caching=(True|False)", text)
        if m_pc:
            info["log_prefix_caching"] = m_pc.group(1) == "True"
        if "Prefix caching is disabled" in text or "--no-enable-prefix-caching" in text:
            info["log_prefix_caching"] = False
        m_ver = re.search(r"(?:vLLM API server version|Initializing a V1 LLM engine \(v)\s*([^\s\)]+)", text)
        if m_ver:
            info["server_version"] = m_ver.group(1)
    elif engine == "sglang":
        m_w = re.search(r"Load weight end\..*?mem usage=([0-9.]+)\s*GB", text)
        if not m_w:
            m_w = re.search(r"Model weight.*?([0-9.]+)\s*Gi?B", text)
        if m_w:
            info["weight_memory_gib"] = round(float(m_w.group(1)), 2)
        m_kv = re.search(
            r"KV Cache is allocated\.\s*(?:dtype:\s*[^,]+,\s*)?#tokens:\s*([0-9,]+),\s*K size:\s*([0-9.]+)\s*GB,\s*V size:\s*([0-9.]+)\s*GB",
            text,
        )
        if m_kv:
            info["kv_cache_tokens"] = int(m_kv.group(1).replace(",", ""))
            info["kv_cache_pool_gib"] = round(float(m_kv.group(2)) + float(m_kv.group(3)), 2)
        else:
            m_kv2 = re.search(r"max_total_num_tokens=([0-9,]+)", text)
            if m_kv2:
                info["kv_cache_tokens"] = int(m_kv2.group(1).replace(",", ""))
        m_mr = re.search(r"max_running_requests=(\d+)", text)
        if m_mr:
            info["max_running_requests"] = int(m_mr.group(1))
        m_rc = re.search(r"'?disable_radix_cache'?\s*[:=]\s*(True|False)", text)
        if m_rc:
            info["log_radix_cache_disabled"] = m_rc.group(1) == "True"
        m_ver = re.search(r"sglang.*?version[:=]\s*([^\s,]+)", text, re.IGNORECASE)
        if m_ver:
            info["server_version"] = m_ver.group(1)
    elif engine == "llama":
        m_w = re.search(r"CUDA0 model buffer size\s*=\s*([0-9.]+)\s*MiB", text)
        if m_w:
            info["weight_memory_gib"] = round(float(m_w.group(1)) / 1024.0, 2)
        m_kv = re.search(r"CUDA0 KV buffer size\s*=\s*([0-9.]+)\s*MiB", text)
        if m_kv:
            info["kv_cache_pool_gib"] = round(float(m_kv.group(1)) / 1024.0, 2)
        m_cb = re.search(r"CUDA0 compute buffer size\s*=\s*([0-9.]+)\s*MiB", text)
        if m_cb:
            info["compute_buffer_mib"] = round(float(m_cb.group(1)), 1)
    elif engine == "palito":
        first = text.splitlines()[0] if text.splitlines() else ""
        if first:
            info["startup_line"] = first
    return info

CORPUS_PATHS = (
    "docs/technical-reference.md",
    "docs/architecture.md",
    "benchmarks/cuda-runtime-m8-plan.md",
    "benchmarks/cuda-optimization.md",
)
INSTRUCTION = "Read the following technical document and then explain in detail what it describes. Document: "

SPEC_BENCH_PROMPTS = [
    ("mt_bench", "Compare Rust's ownership model with C++ RAII and garbage collection in Java. Give three concrete systems-programming scenarios where each shines."),
    ("translation", "Translate the following technical paragraph into clear, idiomatic Portuguese, preserving all technical terms: Modern GPU inference engines overlap host-side token scheduling with CUDA Graph replay to eliminate kernel launch latency during autoregressive decoding."),
    ("summarization", "Summarize the core architectural trade-offs between dense Transformer models and sparse Mixture-of-Experts (MoE) models for single-GPU local inference in five concise bullet points."),
    ("qa", "Explain step-by-step how Walsh-Hadamard rotation reduces quantization error in 4-bit KV caches and why it improves long-context needle-in-a-haystack recall."),
    ("math", "Solve carefully step by step: A 32 GiB GPU has 1,792 GB/s memory bandwidth. If a 30B-A3B MoE model activates 3.3B parameters at 3.15 bits per weight plus 64 MB of KV cache per decode step, compute the memory-bandwidth roofline in tokens per second at 80% utilization."),
    ("coding_refactor", "Write a clean, idiomatic Rust function `fn merge_intervals(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)>` that merges overlapping or adjacent closed intervals in O(n log n) time, followed by 3 unit tests covering empty input, adjacent intervals, and nested intervals."),
]

JSON_SCHEMA_SPEC = {
    "name": "incident_report",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "severity": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
            "root_cause": {"type": "string"},
            "affected_regions": {"type": "array", "items": {"type": "string"}},
            "mitigation_steps": {"type": "array", "items": {"type": "string"}},
            "estimated_recovery_minutes": {"type": "integer"},
        },
        "required": [
            "service",
            "severity",
            "root_cause",
            "affected_regions",
            "mitigation_steps",
            "estimated_recovery_minutes",
        ],
        "additionalProperties": False,
    },
}


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def sha256_file(path: Path, head_mb: int = 0) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if head_mb > 0:
            h.update(f.read(head_mb * 1024 * 1024))
            return f"sha256-head{head_mb}m:{h.hexdigest()[:16]}"
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def gpu_lock():
    # If a parent `flock /tmp/palito-gpu.lock ...` already holds the lock on an
    # inherited fd, avoid re-opening LOCK_PATH (which would deadlock on flock(2)).
    inherited = False
    try:
        for entry in os.listdir("/proc/self/fd"):
            try:
                fd = int(entry)
                if os.readlink(f"/proc/self/fd/{entry}") == LOCK_PATH:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    inherited = True
                    break
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    if inherited:
        yield
        return
    with open(LOCK_PATH, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def query_gpu() -> dict:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,temperature.gpu,power.draw,clocks.current.sm",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    return {
        "name": parts[0],
        "driver": parts[1],
        "mem_total_mib": int(float(parts[2])),
        "mem_used_mib": int(float(parts[3])),
        "mem_free_mib": int(float(parts[4])),
        "temp_c": int(float(parts[5])),
        "power_w": float(parts[6]) if parts[6] not in ("N/A", "[N/A]") else None,
        "sm_clock_mhz": int(float(parts[7])) if parts[7] not in ("N/A", "[N/A]") else None,
    }


def wait_thermal(max_temp_c: int = 50, timeout_s: int = 90) -> dict:
    deadline = time.monotonic() + timeout_s
    g = query_gpu()
    while g["temp_c"] >= max_temp_c and time.monotonic() < deadline:
        log(f"thermal wait: GPU {g['temp_c']} C >= {max_temp_c} C ...")
        time.sleep(3)
        g = query_gpu()
    return g


def read_vmhwm_mib(pid: int) -> float | None:
    """Sum VmHWM (peak RSS) across pid and any direct children."""
    pids = [pid]
    try:
        children = subprocess.run(
            ["pgrep", "-P", str(pid)], capture_output=True, text=True
        ).stdout.split()
        pids.extend(int(c) for c in children if c.isdigit())
    except Exception:
        pass
    total_kb = 0
    found = False
    for p in pids:
        try:
            txt = Path(f"/proc/{p}/status").read_text()
            m = re.search(r"^VmHWM:\s+(\d+)\s+kB", txt, re.M)
            if not m:
                m = re.search(r"^VmRSS:\s+(\d+)\s+kB", txt, re.M)
            if m:
                total_kb += int(m.group(1))
                found = True
        except OSError:
            pass
    return round(total_kb / 1024.0, 1) if found else None


class TelemetrySampler:
    """Background sampler tracking peak GPU VRAM, temp, power, SM clock, and Host RSS."""

    def __init__(self, pid: int, interval: float = 0.4):
        self.pid = pid
        self.interval = interval
        self.stop_evt = threading.Event()
        self.peak_vram_mib = 0
        self.peak_temp_c = 0
        self.peak_power_w = 0.0
        self.sm_clocks = []
        self.peak_rss_mib = 0.0
        self.baseline_vram_mib = query_gpu()["mem_used_mib"]
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop_evt.is_set():
            try:
                g = query_gpu()
                self.peak_vram_mib = max(self.peak_vram_mib, g["mem_used_mib"])
                self.peak_temp_c = max(self.peak_temp_c, g["temp_c"])
                if g["power_w"] is not None:
                    self.peak_power_w = max(self.peak_power_w, g["power_w"])
                if g["sm_clock_mhz"] is not None:
                    self.sm_clocks.append(g["sm_clock_mhz"])
                rss = read_vmhwm_mib(self.pid)
                if rss is not None:
                    self.peak_rss_mib = max(self.peak_rss_mib, rss)
            except Exception:
                pass
            self.stop_evt.wait(self.interval)

    def stop(self) -> dict:
        self.stop_evt.set()
        self.thread.join(timeout=2)
        return {
            "baseline_vram_mib": self.baseline_vram_mib,
            "peak_vram_mib": self.peak_vram_mib,
            "delta_vram_mib": max(0, self.peak_vram_mib - self.baseline_vram_mib),
            "peak_rss_mib": round(self.peak_rss_mib, 1),
            "peak_temp_c": self.peak_temp_c,
            "peak_power_w": round(self.peak_power_w, 1),
            "median_sm_clock_mhz": int(statistics.median(self.sm_clocks)) if self.sm_clocks else None,
        }


def find_free_port(start: int = 18100) -> int:
    for port in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free TCP port found")


def wait_http_ready(urls: list[str], proc: subprocess.Popen, timeout: float = 300.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        for u in urls:
            try:
                with urllib.request.urlopen(u, timeout=3) as r:
                    if r.status == 200:
                        return time.perf_counter() - t0
            except Exception:
                pass
        time.sleep(0.25)
    raise TimeoutError(f"Server did not become ready within {timeout}s")


def stop_proc(proc: subprocess.Popen):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=25)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        except Exception:
            pass
    time.sleep(1.5)


def percentile(sorted_vals: list[float], p: float) -> float | None:
    """Linear-interpolation percentile (p in [0, 100]) on an already-sorted sequence."""
    if not sorted_vals:
        return None
    if p < 0.0 or p > 100.0:
        raise ValueError(f"percentile p must be in [0, 100], got {p}")
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def summarize_latency_metrics(samples: list[dict]) -> dict:
    """Aggregate TTFT and inter-token latency (ITL) p50/p95 across SSE request samples."""
    ttfts = sorted(float(s["ttft_ms"]) for s in samples if s.get("ttft_ms") is not None)
    itl_p50s = sorted(float(s["itl_ms_p50"]) for s in samples if s.get("itl_ms_p50") is not None)
    itl_p95s = sorted(float(s["itl_ms_p95"]) for s in samples if s.get("itl_ms_p95") is not None)
    ttft_p50 = percentile(ttfts, 50.0)
    ttft_p95 = percentile(ttfts, 95.0)
    itl_p50 = percentile(itl_p50s, 50.0)
    itl_p95 = percentile(itl_p95s, 95.0)
    return {
        "ttft_ms_median": round(ttft_p50, 2) if ttft_p50 is not None else None,
        "ttft_ms_p50": round(ttft_p50, 2) if ttft_p50 is not None else None,
        "ttft_ms_p95": round(ttft_p95, 2) if ttft_p95 is not None else None,
        "itl_ms_p50": round(itl_p50, 2) if itl_p50 is not None else None,
        "itl_ms_p95": round(itl_p95, 2) if itl_p95 is not None else None,
    }


def parse_concurrencies(spec: str | None, default: list[int] | None = None) -> list[int]:
    """Parse a comma-separated concurrency list (e.g. '1,4,8,16,32,64') into sorted unique ints."""
    if spec is None:
        return list(default) if default is not None else [1, 2, 4, 8, 16]
    vals = []
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            v = int(tok)
        except ValueError as e:
            raise ValueError(f"Invalid concurrency value {tok!r} in {spec!r}") from e
        if v < 1:
            raise ValueError(f"Concurrency must be >= 1, got {v}")
        vals.append(v)
    if not vals:
        raise ValueError(f"Empty concurrency list: {spec!r}")
    return sorted(set(vals))


def size_palito_suite5_server(
    concurrencies: list[int],
    per_req_context: int = 4096,
    max_slots: int = 64,
) -> tuple[int, int, int]:
    """Return (parallel, total_context, per_req_context) for Palito Suite 5 runs."""
    if not concurrencies:
        raise ValueError("concurrencies must be non-empty")
    max_c = max(concurrencies)
    parallel = min(max(16, max_c), max_slots)
    total_context = per_req_context * parallel
    return parallel, total_context, per_req_context


def build_multi_tenant_prefixes(
    corpus: str,
    num_tenants: int = 4,
    words_per_tenant: int = 1000,
) -> list[str]:
    """Build distinct long system prefixes for multi-tenant LPM + RadixPrefixTable testing."""
    if num_tenants < 1:
        raise ValueError("num_tenants must be >= 1")
    if words_per_tenant < 1:
        raise ValueError("words_per_tenant must be >= 1")
    words = corpus.split()
    if not words:
        raise ValueError("corpus must be non-empty")
    need = num_tenants * words_per_tenant
    while len(words) < need:
        words = words + words
    prefixes = []
    for t in range(num_tenants):
        start = t * words_per_tenant
        chunk = " ".join(words[start : start + words_per_tenant])
        prefixes.append(f"[Tenant {t + 1} System Prompt — Domain {chr(65 + (t % 26))}] {chunk}")
    return prefixes


def build_sweep_prompts(
    concurrency: int,
    repeat_idx: int,
    shared_prefix: str,
    prefix_cache: bool,
    tenant_prefixes: list[str] | None = None,
) -> list[str]:
    """Build per-client prompts for a concurrency sweep repeat (single- or multi-tenant)."""
    if tenant_prefixes:
        n_tenants = len(tenant_prefixes)
        if prefix_cache:
            return [
                f"{tenant_prefixes[i % n_tenants]} [Pass {repeat_idx+1} Tenant {(i % n_tenants)+1}] "
                f"Question {i+1}: explain component #{i+1} and list 3 key invariants."
                for i in range(concurrency)
            ]
        return [
            f"[Cold c{concurrency}-r{repeat_idx+1}-t{(i % n_tenants)+1}-q{i+1}] "
            f"{tenant_prefixes[i % n_tenants]} Question {i+1}: explain component #{i+1} and list 3 key invariants."
            for i in range(concurrency)
        ]
    if prefix_cache:
        # Shared prefix is identical across requests and repeats; suffix varies per request & repeat
        # so repeats 2..N test shared-prefix reuse rather than 100% full-prompt cache hits.
        return [
            f"{shared_prefix} [Pass {repeat_idx+1}] Question {i+1}: explain component #{i+1} and list 3 key invariants."
            for i in range(concurrency)
        ]
    # Prefix cache OFF: unique nonce at the start of every prompt guarantees zero reuse even if an engine caches silently.
    return [
        f"[Cold c{concurrency}-r{repeat_idx+1}-q{i+1}] {shared_prefix} Question {i+1}: explain component #{i+1} and list 3 key invariants."
        for i in range(concurrency)
    ]


def stream_chat_sse(base_url: str, model: str, prompt: str, max_tokens: int, extra: dict | None = None, timeout: int = 600, return_text: bool = False) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    t_prev = None
    t_end = None
    prompt_tokens = None
    completion_tokens = None
    cached_tokens = None
    finish_reason = None
    chunks = 0
    utf8_bytes = 0
    content_parts = []
    itl_ms_samples = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            now = time.perf_counter()
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                t_end = now
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and ev.get("error"):
                raise RuntimeError(f"SSE error from {base_url}: {ev['error']}")
            usage = ev.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                    cached_tokens = int(ptd["cached_tokens"])
                elif usage.get("cached_tokens") is not None:
                    cached_tokens = int(usage["cached_tokens"])
            timings = ev.get("timings")
            if isinstance(timings, dict) and timings.get("cache_n") is not None:
                cached_tokens = int(timings["cache_n"])
            choices = ev.get("choices") or []
            if choices:
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    finish_reason = fr
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt:
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itl_ms_samples.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks += 1
                    utf8_bytes += len(txt.encode("utf-8"))
                    content_parts.append(txt)
    if t_end is None:
        t_end = time.perf_counter()
    if t_first is None:
        raise RuntimeError(f"Empty SSE response from {base_url}")
    gen = completion_tokens if completion_tokens is not None else chunks
    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(t_end - t_first, 1e-6)
    wall_s = max(t_end - t_start, 1e-6)
    decode_tps = max(gen - 1, 1) / decode_s
    itl_sorted = sorted(itl_ms_samples)
    itl_p50 = percentile(itl_sorted, 50.0)
    itl_p95 = percentile(itl_sorted, 95.0)
    full_text = "".join(content_parts)
    result = {
        "prompt_tokens": prompt_tokens,
        "generated": gen,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "chunks": chunks,
        "utf8_bytes": utf8_bytes,
        "ttft_ms": round(ttft_ms, 2),
        "itl_ms_p50": round(itl_p50, 2) if itl_p50 is not None else None,
        "itl_ms_p95": round(itl_p95, 2) if itl_p95 is not None else None,
        "decode_tps": round(decode_tps, 2),
        "wall_tps": round(gen / wall_s, 2),
        "bytes_per_s": round(utf8_bytes / decode_s, 1),
        "wall_ms": round(wall_s * 1000.0, 2),
        "text_preview": full_text[:160],
    }
    if return_text:
        result["text"] = full_text
    return result


def corpus_text() -> str:
    parts = []
    for rel in CORPUS_PATHS:
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(errors="replace"))
    text = " ".join("\n".join(parts).split())
    # Repeat corpus if needed for 64k+ prompts
    while len(text) < 400_000:
        text = text + " " + text
    return text


def cold_prefill_prompt(base_prompt: str, run_index: int) -> str:
    """Prepend a fixed-length per-sample nonce so engines that cannot disable
    internal slot prefix caching (e.g. Ollama /v1/chat/completions) evaluate a
    genuine cold prefill on every warmup and measured sample, while keeping
    every engine's prompt sequence 100% identical byte-for-byte.
    """
    return f"[Sample {1000 + run_index}] {base_prompt}"


def matches_only(only: list[str] | None, *candidates: str) -> bool:
    if not only:
        return True
    return any(flt == c or flt in c for flt in only for c in candidates if c)


def load_existing_json(name: str, default: dict, merge: bool) -> dict:
    if merge:
        p = RAW_DIR / name
        if p.exists():
            try:
                loaded = json.loads(p.read_text())
                if isinstance(loaded, dict):
                    for k, v in default.items():
                        loaded.setdefault(k, v)
                    if "date_utc" in default:
                        loaded["date_utc"] = default["date_utc"]
                    return loaded
            except Exception:
                pass
    return default


def build_prompts(model_path: str, sizes: list[int], reserve_cold_prefix: bool = False) -> dict[int, str]:
    """Use palito tokenize/detokenize for exact token-count prompts."""
    text = corpus_text()
    header_probe = cold_prefill_prompt(INSTRUCTION, 0) if reserve_cold_prefix else INSTRUCTION
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write(header_probe)
        f.flush()
        inst_ids = json.loads(
            subprocess.run(
                [PALITO_BIN, "tokenize", "--model", model_path, "--prompt-file", f.name],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )["prompt_token_ids"]
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write(text[:380_000])
        f.flush()
        body_ids = json.loads(
            subprocess.run(
                [PALITO_BIN, "tokenize", "--model", model_path, "--prompt-file", f.name],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )["prompt_token_ids"]
    prompts = {}
    for target in sizes:
        need = max(16, target - len(inst_ids))
        ids = body_ids[:need]
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(ids, f)
            f.flush()
            decoded = json.loads(
                subprocess.run(
                    [PALITO_BIN, "detokenize", "--model", model_path, "--input-tokens-file", f.name],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            )["text"]
        prompts[target] = " ".join((INSTRUCTION + decoded).split())
    return prompts


@contextlib.contextmanager
def launch_palito(model: str, context: int, kv_cache: str = "f16", parallel: int = 1,
                  prefix_cache: bool = False, pure_decode: bool = True,
                  sparse_kv: int | None = None, backend: str = "cuda", threads: int = 4,
                  paged_kv: bool = False, kv_pool_fraction: float | None = None):
    port = find_free_port(18110)
    cmd = [
        PALITO_BIN, "serve",
        "--model", model,
        "--backend", backend,
        "--context", str(context),
        "--parallel", str(parallel),
        "--port", str(port),
        "--threads", str(threads),
    ]
    if backend == "cuda":
        cmd += ["--kv-cache", kv_cache]
        if paged_kv:
            cmd.append("--paged-kv")
        if kv_pool_fraction is not None:
            cmd += ["--kv-pool-fraction", str(kv_pool_fraction)]
    if sparse_kv is not None:
        cmd += ["--sparse-kv", str(sparse_kv)]
    if not prefix_cache:
        cmd.append("--no-prefix-cache")
    env = dict(os.environ)
    if backend == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if pure_decode:
        env["PALITO_NO_EAGLE3"] = "1"
    else:
        env.pop("PALITO_NO_EAGLE3", None)
    log_file = RAW_DIR / f"_palito_{port}.log"
    t_spawn = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    sampler = TelemetrySampler(proc.pid)
    sampler.start()
    try:
        ready_s = wait_http_ready([f"http://127.0.0.1:{port}/health", f"http://127.0.0.1:{port}/v1/models"], proc, timeout=180)
        flags = cmd[2:]
        if pure_decode:
            flags = ["PALITO_NO_EAGLE3=1"] + flags
        yield {
            "url": f"http://127.0.0.1:{port}",
            "model": Path(model).stem,
            "ready_s": round(ready_s, 3),
            "t_spawn": t_spawn,
            "sampler": sampler,
            "proc": proc,
            "log_file": log_file,
            "non_default_flags": flags,
        }
    finally:
        stop_proc(proc)
        sampler.stop()


@contextlib.contextmanager
def launch_llama_cpp(model: str, context: int, kv_cache: str = "f16", parallel: int = 1,
                     prefix_cache: bool = False, extra_args: list[str] | None = None):
    port = find_free_port(18130)
    cmd = [
        LLAMA_SERVER_BIN,
        "-m", model,
        "-c", str(context * parallel),
        "-ngl", "99",
        "-fa", "on",
        "-np", str(parallel),
        "--port", str(port),
        "--jinja",
        "--reasoning-format", "none",
    ]
    if kv_cache in ("q8_0", "q4_0"):
        cmd += ["-ctk", kv_cache, "-ctv", kv_cache]
    if not prefix_cache:
        cmd += ["--cache-ram", "0"]
    if extra_args:
        cmd += list(extra_args)
    env = dict(os.environ)
    bdir = str(Path(LLAMA_SERVER_BIN).resolve().parent)
    env["LD_LIBRARY_PATH"] = ":".join(p for p in (bdir, LLAMA_CUDA_LIB, env.get("LD_LIBRARY_PATH")) if p)
    log_file = RAW_DIR / f"_llama_{port}.log"
    t_spawn = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    sampler = TelemetrySampler(proc.pid)
    sampler.start()
    try:
        ready_s = wait_http_ready([f"http://127.0.0.1:{port}/health"], proc, timeout=240)
        yield {
            "url": f"http://127.0.0.1:{port}",
            "model": Path(model).stem,
            "ready_s": round(ready_s, 3),
            "t_spawn": t_spawn,
            "sampler": sampler,
            "proc": proc,
            "log_file": log_file,
            "non_default_flags": cmd[1:],
        }
    finally:
        stop_proc(proc)
        sampler.stop()


@contextlib.contextmanager
def launch_ollama(gguf_path: str, tag: str, context: int, kv_cache: str = "f16", parallel: int = 1):
    port = find_free_port(18150)
    env = dict(os.environ)
    env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    env["OLLAMA_FLASH_ATTENTION"] = "1"
    env["OLLAMA_KV_CACHE_TYPE"] = kv_cache
    env["OLLAMA_NUM_PARALLEL"] = str(parallel)
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "10m"
    log_file = RAW_DIR / f"_ollama_{port}.log"
    t_spawn = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.Popen([OLLAMA_BIN, "serve"], env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    sampler = TelemetrySampler(proc.pid)
    sampler.start()
    try:
        ready_s = wait_http_ready([f"http://127.0.0.1:{port}/api/tags"], proc, timeout=60)
        # Import exact GGUF file via Modelfile so SHA256 bytes are 100% identical
        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False) as mf:
            mf.write(f"FROM {gguf_path}\nPARAMETER num_ctx {context}\n")
            mf_path = mf.name
        try:
            subprocess.run([OLLAMA_BIN, "create", tag, "-f", mf_path], env=env, check=True, capture_output=True, text=True, timeout=300)
        finally:
            os.unlink(mf_path)
        yield {"url": f"http://127.0.0.1:{port}", "model": tag, "ready_s": round(ready_s, 3), "t_spawn": t_spawn, "sampler": sampler, "proc": proc, "env": env}
    finally:
        try:
            subprocess.run([OLLAMA_BIN, "stop", tag], env=env, capture_output=True, timeout=15)
        except Exception:
            pass
        stop_proc(proc)
        sampler.stop()


@contextlib.contextmanager
def launch_vllm(model_path: str, max_model_len: int = 8192, prefix_cache: bool = False,
                gpu_mem_util: float = 0.72, extra_flags: list[str] | None = None):
    port = find_free_port(18170)
    cname = f"big5-vllm-{port}"
    server_flags = [
        "--model", "/model",
        "--served-model-name", Path(model_path).name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--enable-prefix-caching" if prefix_cache else "--no-enable-prefix-caching",
    ]
    if extra_flags:
        server_flags.extend(extra_flags)
    cmd = [
        "docker", "run", "--rm", "--name", cname,
        "--gpus", "all", "--ipc=host", "--network", "host",
        "-v", f"{model_path}:/model:ro",
        VLLM_IMAGE,
        *server_flags,
    ]
    if NATIVE_SERVERS:
        server_flags[1] = model_path
        cmd = [VLLM_BIN, "serve", *server_flags]
    log_file = RAW_DIR / f"_vllm_{port}.log"
    t_spawn = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    sampler = TelemetrySampler(proc.pid)
    sampler.start()
    try:
        ready_s = wait_http_ready([f"http://127.0.0.1:{port}/health"], proc, timeout=360)
        yield {
            "url": f"http://127.0.0.1:{port}",
            "model": Path(model_path).name,
            "ready_s": round(ready_s, 3),
            "t_spawn": t_spawn,
            "sampler": sampler,
            "proc": proc,
            "log_file": log_file,
            "docker_image": None if NATIVE_SERVERS else VLLM_IMAGE,
            "docker_tag": None if NATIVE_SERVERS else VLLM_TAG,
            "gpu_mem_util": gpu_mem_util,
            "non_default_flags": server_flags,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        stop_proc(proc)
        sampler.stop()


@contextlib.contextmanager
def launch_sglang(model_path: str, context_len: int = 8192, prefix_cache: bool = False, mem_frac: float = 0.72):
    port = find_free_port(18190)
    cname = f"big5-sglang-{port}"
    server_flags = [
        "--model-path", "/model",
        "--served-model-name", Path(model_path).name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--context-length", str(context_len),
        "--mem-fraction-static", str(mem_frac),
    ]
    if not prefix_cache:
        server_flags.append("--disable-radix-cache")
    cmd = [
        "docker", "run", "--rm", "--name", cname,
        "--gpus", "all", "--ipc=host", "--network", "host",
        "-v", f"{model_path}:/model:ro",
        SGLANG_IMAGE,
        "python3", "-m", "sglang.launch_server",
        *server_flags,
    ]
    if NATIVE_SERVERS:
        server_flags[1] = model_path
        cmd = [SGLANG_PY, "-m", "sglang.launch_server", *server_flags]
    log_file = RAW_DIR / f"_sglang_{port}.log"
    t_spawn = time.perf_counter()
    with open(log_file, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    sampler = TelemetrySampler(proc.pid)
    sampler.start()
    try:
        ready_s = wait_http_ready([f"http://127.0.0.1:{port}/health", f"http://127.0.0.1:{port}/v1/models"], proc, timeout=360)
        yield {
            "url": f"http://127.0.0.1:{port}",
            "model": Path(model_path).name,
            "ready_s": round(ready_s, 3),
            "t_spawn": t_spawn,
            "sampler": sampler,
            "proc": proc,
            "log_file": log_file,
            "docker_image": None if NATIVE_SERVERS else SGLANG_IMAGE,
            "docker_tag": None if NATIVE_SERVERS else SGLANG_TAG,
            "mem_frac": mem_frac,
            "non_default_flags": server_flags,
        }
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        stop_proc(proc)
        sampler.stop()


def summarize_samples(samples: list[dict]) -> dict:
    ttfts = [s["ttft_ms"] for s in samples]
    decs = [s["decode_tps"] for s in samples]
    walls = [s["wall_tps"] for s in samples]
    cached = [s["cached_tokens"] for s in samples if s.get("cached_tokens") is not None]
    return {
        "n": len(samples),
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "ttft_ms_min": round(min(ttfts), 2),
        "ttft_ms_max": round(max(ttfts), 2),
        "ttft_ms_spread": round(max(ttfts) - min(ttfts), 2),
        "decode_tps_median": round(statistics.median(decs), 2),
        "decode_tps_min": round(min(decs), 2),
        "decode_tps_max": round(max(decs), 2),
        "decode_tps_spread": round(max(decs) - min(decs), 2),
        "wall_tps_median": round(statistics.median(walls), 2),
        "wall_tps_min": round(min(walls), 2),
        "wall_tps_max": round(max(walls), 2),
        "bytes_per_s_median": round(statistics.median(s["bytes_per_s"] for s in samples), 1),
        "generated_median": int(statistics.median(s["generated"] for s in samples)),
        "cached_tokens_max": max(cached) if cached else None,
        "finish_reasons": sorted({s.get("finish_reason") for s in samples if s.get("finish_reason") is not None}),
        "samples": samples,
    }


def save_json(name: str, data: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / name
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out)
    log(f"saved {out}")
    return out


# ---------------------------------------------------------------------------
# Suite 1: Same-Bytes GGUF Shootout (Palito vs Ollama vs llama.cpp)
# ---------------------------------------------------------------------------
def run_suite1(args):
    models = [
        ("qwen3-30b-a3b-q4km", str(ROOT / "models/benchmark-qwen3/gguf/Qwen3-30B-A3B-Q4_K_M.gguf"), 36000, [512, 4096, 16384, 32768]),
        ("qwen3-8b-q6k", str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf"), 36000, [512, 4096, 16384, 32768]),
        ("gemma4-e2b", str(ROOT / "models/ollama-recent/ollama--gemma4--e2b.gguf"), 36000, [512, 4096, 16384]),
        ("qwen3.5-4b", str(ROOT / "models/ollama-recent/ollama--qwen3.5--4b.gguf"), 36000, [512, 4096, 16384]),
    ]
    if args.only:
        models = [m for m in models if matches_only(args.only, m[0])]

    out = load_existing_json(
        "suite1_same_bytes_gguf.json",
        {
            "suite": "suite1_same_bytes_gguf",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": query_gpu(),
            "tokens": args.tokens,
            "runs": args.runs,
            "warmups": args.warmups,
            "cold_prefill_policy": "symmetric_per_sample_prefix_nonce",
            "models": {},
        },
        merge=bool(args.only),
    )

    for label, path, ctx, sizes in models:
        p = Path(path)
        if not p.exists():
            log(f"SKIP {label}: missing {path}")
            continue
        log(f"=== Suite 1: {label} ({p.name}, {p.stat().st_size / 1e9:.2f} GB) ===")
        prompts = build_prompts(path, sizes, reserve_cold_prefix=True)
        entry = {
            "path": path,
            "file_bytes": p.stat().st_size,
            "sha256_head64m": sha256_file(p, head_mb=64),
            "context": ctx,
            "sizes": sizes,
            "engines": {},
        }

        # 1. Palito (pure decode, PALITO_NO_EAGLE3=1, --no-prefix-cache + symmetric cold nonce)
        with gpu_lock():
            wait_thermal()
            log(f"[Suite 1] Palito pure decode: {label}")
            with launch_palito(path, context=ctx, kv_cache="f16", prefix_cache=False, pure_decode=True) as srv:
                p_extra = {"reasoning_format": "none"}
                cold_first = stream_chat_sse(srv["url"], srv["model"], "Hello", 8, extra=p_extra)
                cold_start_to_first_tok_s = round(time.perf_counter() - srv["t_spawn"], 3)
                eng = {"ready_s": srv["ready_s"], "cold_start_to_first_tok_s": cold_start_to_first_tok_s, "sizes": {}}
                for sz in sizes:
                    log(f"  Palito {label} @ {sz} tok (cold prefill)")
                    for w_idx in range(args.warmups):
                        stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], w_idx), args.tokens, extra=p_extra)
                    samps = [
                        stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], args.warmups + r_idx), args.tokens, extra=p_extra)
                        for r_idx in range(args.runs)
                    ]
                    eng["sizes"][str(sz)] = summarize_samples(samps)
                eng["telemetry"] = srv["sampler"].stop()
                entry["engines"]["palito_pure_decode"] = eng

        # 2. llama.cpp CUDA 13 (fa-on, cache_prompt=False + symmetric cold nonce)
        with gpu_lock():
            wait_thermal()
            log(f"[Suite 1] llama.cpp CUDA 13: {label}")
            try:
                with launch_llama_cpp(path, context=ctx, kv_cache="f16", prefix_cache=False) as srv:
                    _ = stream_chat_sse(srv["url"], srv["model"], "Hello", 8, extra={"top_k": 1, "cache_prompt": False, "seed": 0})
                    cold_start_to_first_tok_s = round(time.perf_counter() - srv["t_spawn"], 3)
                    eng = {"ready_s": srv["ready_s"], "cold_start_to_first_tok_s": cold_start_to_first_tok_s, "sizes": {}}
                    extra = {"top_k": 1, "cache_prompt": False, "seed": 0}
                    for sz in sizes:
                        log(f"  llama.cpp {label} @ {sz} tok (cold prefill)")
                        for w_idx in range(args.warmups):
                            stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], w_idx), args.tokens, extra=extra)
                        samps = [
                            stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], args.warmups + r_idx), args.tokens, extra=extra)
                            for r_idx in range(args.runs)
                        ]
                        eng["sizes"][str(sz)] = summarize_samples(samps)
                    eng["telemetry"] = srv["sampler"].stop()
                    entry["engines"]["llamacpp_cuda13_fa_on"] = eng
            except Exception as e:
                log(f"  llama.cpp FAILED on {label}: {e}")
                entry["engines"]["llamacpp_cuda13_fa_on"] = {"error": str(e)}

        # 3. Ollama 0.30.7 (same exact GGUF imported via Modelfile + symmetric cold nonce defeating internal KV cache)
        with gpu_lock():
            wait_thermal()
            log(f"[Suite 1] Ollama 0.30.7: {label}")
            tag = f"big5-{label}"
            try:
                with launch_ollama(path, tag=tag, context=ctx, kv_cache="f16") as srv:
                    # Measure cold-start to first token after model is created
                    t_req = time.perf_counter()
                    _ = stream_chat_sse(srv["url"], srv["model"], "Hello", 8)
                    cold_load_first_tok_s = round(time.perf_counter() - t_req, 3)
                    eng = {"ready_s": srv["ready_s"], "cold_load_first_tok_s": cold_load_first_tok_s, "sizes": {}}
                    for sz in sizes:
                        log(f"  Ollama {label} @ {sz} tok (cold prefill)")
                        for w_idx in range(args.warmups):
                            stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], w_idx), args.tokens)
                        samps = [
                            stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], args.warmups + r_idx), args.tokens)
                            for r_idx in range(args.runs)
                        ]
                        eng["sizes"][str(sz)] = summarize_samples(samps)
                    eng["telemetry"] = srv["sampler"].stop()
                    entry["engines"]["ollama_0.30.7_fa_on"] = eng
            except Exception as e:
                log(f"  Ollama FAILED on {label}: {e}")
                entry["engines"]["ollama_0.30.7_fa_on"] = {"error": str(e)}

        out["models"][label] = entry
        save_json("suite1_same_bytes_gguf.json", out)


# ---------------------------------------------------------------------------
# Suite 3: Long-Context Scaling (8k -> 64k) across KV Cache Precisions
# ---------------------------------------------------------------------------
def run_suite3(args):
    # Use qwen3-30b-a3b.palito (11.1 GiB, fits 64k KV easily on 32 GiB RTX 5090!)
    # and Qwen3-30B-A3B-Q4_K_M.gguf on llama.cpp for head-to-head long-context comparison
    palito_model = str(ROOT / "models/compat-qwen3-30b-2507/qwen3-30b-a3b.palito")
    gguf_model = str(ROOT / "models/benchmark-qwen3/gguf/Qwen3-30B-A3B-Q4_K_M.gguf")
    sizes = [8192, 24576, 32768, 49152, 65000]
    ctx = 65535
    prompts = build_prompts(gguf_model, sizes, reserve_cold_prefix=True)

    out = load_existing_json(
        "suite3_long_context.json",
        {
            "suite": "suite3_long_context_scaling",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": query_gpu(),
            "context": ctx,
            "sizes": sizes,
            "tokens": args.tokens,
            "runs": args.runs,
            "configs": {},
        },
        merge=bool(args.only),
    )

    palito_cfgs = [
        ("palito_plt1_kv_f16", palito_model, "f16", None),
        ("palito_plt1_kv_q8_0", palito_model, "q8_0", None),
        ("palito_plt1_kv_q4_0_wh", palito_model, "q4_0", None),
        ("palito_plt1_kv_f16_sparse2048", palito_model, "f16", 2048),
    ]
    for name, mpath, kv, sp in palito_cfgs:
        if not matches_only(args.only, name):
            continue
        with gpu_lock():
            wait_thermal()
            log(f"[Suite 3] {name}")
            try:
                with launch_palito(mpath, context=ctx, kv_cache=kv, sparse_kv=sp, prefix_cache=False, pure_decode=True) as srv:
                    rec = {"ready_s": srv["ready_s"], "sizes": {}}
                    for sz in sizes:
                        log(f"  {name} @ {sz}")
                        stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], 0), args.tokens)
                        samps = [
                            stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], 1 + r_idx), args.tokens)
                            for r_idx in range(args.runs)
                        ]
                        rec["sizes"][str(sz)] = summarize_samples(samps)
                    rec["telemetry"] = srv["sampler"].stop()
                    out["configs"][name] = rec
            except Exception as e:
                log(f"  {name} FAILED: {e}")
                out["configs"][name] = {"error": str(e)}
        save_json("suite3_long_context.json", out)

    for kv in ("f16", "q8_0", "q4_0"):
        name = f"llamacpp_q4km_kv_{kv}"
        if not matches_only(args.only, name):
            continue
        with gpu_lock():
            wait_thermal()
            log(f"[Suite 3] {name}")
            try:
                with launch_llama_cpp(gguf_model, context=ctx, kv_cache=kv, prefix_cache=False) as srv:
                    rec = {"ready_s": srv["ready_s"], "sizes": {}}
                    extra = {"top_k": 1, "cache_prompt": False, "seed": 0}
                    for sz in sizes:
                        log(f"  {name} @ {sz}")
                        stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], 0), args.tokens, extra=extra)
                        samps = [
                            stream_chat_sse(srv["url"], srv["model"], cold_prefill_prompt(prompts[sz], 1 + r_idx), args.tokens, extra=extra)
                            for r_idx in range(args.runs)
                        ]
                        rec["sizes"][str(sz)] = summarize_samples(samps)
                    rec["telemetry"] = srv["sampler"].stop()
                    out["configs"][name] = rec
            except Exception as e:
                log(f"  {name} FAILED: {e}")
                out["configs"][name] = {"error": str(e)}
        save_json("suite3_long_context.json", out)


# ---------------------------------------------------------------------------
# Suite 4: Speculative Decoding (Strictly Separated Track — Spec-Bench 6 cats)
# ---------------------------------------------------------------------------
def _eval_spec_bench_categories(url: str, model: str, max_tokens: int, extra: dict | None = None) -> dict:
    stream_chat_sse(url, model, "Hello world", 32, extra=extra)
    cats = {}
    for cat, prompt in SPEC_BENCH_PROMPTS:
        samps = [
            stream_chat_sse(url, model, cold_prefill_prompt(prompt, r_idx), max_tokens, extra=extra)
            for r_idx in range(2)
        ]
        cats[cat] = summarize_samples(samps)
    all_tps = [cats[c]["decode_tps_median"] for c in cats]
    return {
        "mean_decode_tps": round(statistics.mean(all_tps), 2),
        "median_decode_tps": round(statistics.median(all_tps), 2),
        "categories": cats,
    }


def run_suite4(args):
    # Models with embedded EAGLE-3 heads in .palito + direct GGUF competitor speculative rows (Rule 4)
    models = [
        (
            "llama-3.1-8b-plt1",
            str(ROOT / "models/compat-llama31-8b/llama-3.1-8b.palito"),
            str(ROOT / "models/compat-llama31-8b/IQ3_XXS-pure-q6k-head.gguf"),
            str(ROOT / "models/compat-llama32/Llama-3.2-1B-Instruct-Q8_0.gguf"),
        ),
        (
            "qwen3-8b-plt1",
            str(ROOT / "models/compat-qwen3-8b/qwen3-8b.palito"),
            str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf"),
            str(ROOT / "models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf"),
        ),
        (
            "qwen3-30b-a3b-plt1",
            str(ROOT / "models/compat-qwen3-30b-2507/qwen3-30b-a3b.palito"),
            str(ROOT / "models/benchmark-qwen3/gguf/Qwen3-30B-A3B-Q4_K_M.gguf"),
            str(ROOT / "models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf"),
        ),
    ]
    out = load_existing_json(
        "suite4_speculative.json",
        {
            "suite": "suite4_speculative_decoding_separated",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": query_gpu(),
            "tokens": args.tokens,
            "categories": [c for c, _ in SPEC_BENCH_PROMPTS],
            "models": {},
        },
        merge=bool(args.only),
    )
    for label, mpath, gguf_path, draft_path in models:
        if not matches_only(args.only, label):
            continue
        if not Path(mpath).exists():
            continue
        entry = out["models"].get(label, {"path": mpath, "competitor_gguf": gguf_path, "modes": {}})
        entry["path"] = mpath
        entry["competitor_gguf"] = gguf_path

        for mode_name, pure in (("pure_decode_no_eagle3", True), ("speculative_eagle3_suffix", False)):
            with gpu_lock():
                wait_thermal()
                log(f"[Suite 4] {label} — {mode_name}")
                with launch_palito(mpath, context=8192, kv_cache="f16", prefix_cache=False, pure_decode=pure) as srv:
                    res = _eval_spec_bench_categories(srv["url"], srv["model"], args.tokens)
                    res["telemetry"] = srv["sampler"].stop()
                    entry["modes"][mode_name] = res

        # Rule 4: Direct llama.cpp pure & speculative competitor rows on corresponding GGUF
        if Path(gguf_path).exists():
            llama_extra = {"top_k": 1, "cache_prompt": False, "seed": 0}
            llama_modes = [
                ("llamacpp_pure_decode", []),
                (
                    "llamacpp_speculative_ngram",
                    ["--spec-type", "ngram-simple", "--spec-draft-n-max", "16", "--spec-draft-n-min", "5"],
                ),
            ]
            if Path(draft_path).exists():
                llama_modes.append((
                    "llamacpp_speculative_draft",
                    ["-md", draft_path, "-ngld", "99", "--spec-draft-n-max", "16", "--spec-draft-n-min", "5"],
                ))
            for mode_name, spec_flags in llama_modes:
                with gpu_lock():
                    wait_thermal()
                    log(f"[Suite 4] {label} — {mode_name}")
                    try:
                        with launch_llama_cpp(
                            gguf_path,
                            context=8192,
                            kv_cache="f16",
                            prefix_cache=False,
                            extra_args=spec_flags,
                        ) as srv:
                            res = _eval_spec_bench_categories(
                                srv["url"], srv["model"], args.tokens, extra=llama_extra
                            )
                            res["telemetry"] = srv["sampler"].stop()
                            if mode_name == "llamacpp_speculative_draft":
                                res["draft_model"] = draft_path
                            entry["modes"][mode_name] = res
                    except Exception as e:
                        log(f"  [Suite 4] {label} {mode_name} FAILED: {e}")
                        entry["modes"][mode_name] = {"error": str(e)}

        pure_mean = entry["modes"].get("pure_decode_no_eagle3", {}).get("mean_decode_tps", 0.0)
        spec_mean = entry["modes"].get("speculative_eagle3_suffix", {}).get("mean_decode_tps", 0.0)
        if pure_mean > 0 and spec_mean > 0:
            entry["speculative_speedup"] = round(spec_mean / pure_mean, 3)
        rival_specs = [
            entry["modes"].get(k, {}).get("mean_decode_tps", 0.0)
            for k in ("llamacpp_speculative_draft", "llamacpp_speculative_ngram")
        ]
        best_rival_spec = max(rival_specs, default=0.0)
        if best_rival_spec > 0 and spec_mean > 0:
            entry["vs_llamacpp_spec_speedup"] = round(spec_mean / best_rival_spec, 3)
        out["models"][label] = entry
        save_json("suite4_speculative.json", out)


# ---------------------------------------------------------------------------
# Suite 5: Multi-Client Concurrency (c=1..64), Prefix Cache, JSON Schema & Embeddings
# ---------------------------------------------------------------------------
def run_concurrency_sweep(url: str, model: str, concurrencies: list[int], max_tokens: int,
                          shared_prefix: str, extra: dict | None = None,
                          repeats: int = 3, prefix_cache: bool = True,
                          tenant_prefixes: list[str] | None = None) -> dict:
    res = {}
    for c in concurrencies:
        # Warmup (seeds shared prefix or all multi-tenant prefixes when prefix_cache=True)
        if tenant_prefixes:
            if prefix_cache:
                for t_pref in tenant_prefixes:
                    stream_chat_sse(url, model, f"{t_pref} Question 0: summarize in 3 sentences.", 32, extra=extra)
            else:
                stream_chat_sse(
                    url, model,
                    f"[Warmup c{c}] {tenant_prefixes[0]} Question 0: summarize in 3 sentences.",
                    32, extra=extra,
                )
        else:
            warmup_prompt = (
                shared_prefix + " Question 0: summarize in 3 sentences."
                if prefix_cache
                else f"[Warmup c{c}] " + shared_prefix + " Question 0: summarize in 3 sentences."
            )
            stream_chat_sse(url, model, warmup_prompt, 32, extra=extra)
        rep_rows = []
        all_cached = []
        all_cached_ratios = []
        all_finish = set()
        for rep in range(repeats):
            prompts = build_sweep_prompts(
                concurrency=c,
                repeat_idx=rep,
                shared_prefix=shared_prefix,
                prefix_cache=prefix_cache,
                tenant_prefixes=tenant_prefixes,
            )
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [ex.submit(stream_chat_sse, url, model, pr, max_tokens, extra=extra) for pr in prompts]
                samps = [f.result() for f in futs]
            wall_s = time.perf_counter() - t0
            total_gen = sum(s["generated"] for s in samps)
            lat = summarize_latency_metrics(samps)
            cached = [s["cached_tokens"] for s in samps if s.get("cached_tokens") is not None]
            cached_ratios = [
                s["cached_tokens"] / s["prompt_tokens"]
                for s in samps
                if s.get("cached_tokens") is not None and s.get("prompt_tokens")
            ]
            all_cached.extend(cached)
            all_cached_ratios.extend(cached_ratios)
            for s in samps:
                if s.get("finish_reason") is not None:
                    all_finish.add(s["finish_reason"])
            rep_hit_rate = round(sum(1 for v in cached if v > 0) / len(cached), 4) if cached else None
            rep_ratio_med = round(statistics.median(cached_ratios), 4) if cached_ratios else None
            rep_rows.append({
                "repeat": rep + 1,
                "aggregate_tok_s": round(total_gen / max(wall_s, 1e-6), 2),
                "per_req_decode_tps_median": round(statistics.median(s["decode_tps"] for s in samps), 2),
                "ttft_ms_median": lat["ttft_ms_median"],
                "ttft_ms_p50": lat["ttft_ms_p50"],
                "ttft_ms_p95": lat["ttft_ms_p95"],
                "itl_ms_p50": lat["itl_ms_p50"],
                "itl_ms_p95": lat["itl_ms_p95"],
                "wall_s": round(wall_s, 3),
                "total_generated": total_gen,
                "cached_tokens_max": max(cached) if cached else None,
                "cached_tokens_mean": round(statistics.mean(cached), 1) if cached else None,
                "prefix_cache_hit_rate": rep_hit_rate,
                "cached_token_ratio_median": rep_ratio_med,
            })
        aggs = [r["aggregate_tok_s"] for r in rep_rows]
        med_ttfts = [r["ttft_ms_median"] for r in rep_rows if r["ttft_ms_median"] is not None]
        p95_ttfts = [r["ttft_ms_p95"] for r in rep_rows if r["ttft_ms_p95"] is not None]
        p50_itls = [r["itl_ms_p50"] for r in rep_rows if r["itl_ms_p50"] is not None]
        p95_itls = [r["itl_ms_p95"] for r in rep_rows if r["itl_ms_p95"] is not None]
        per_reqs = [r["per_req_decode_tps_median"] for r in rep_rows]
        walls = [r["wall_s"] for r in rep_rows]
        ttft_p50_med = round(statistics.median(med_ttfts), 2) if med_ttfts else None
        res[str(c)] = {
            "concurrency": c,
            "n_repeats": len(rep_rows),
            "aggregate_tok_s": round(statistics.median(aggs), 2),
            "aggregate_tok_s_median": round(statistics.median(aggs), 2),
            "aggregate_tok_s_min": round(min(aggs), 2),
            "aggregate_tok_s_max": round(max(aggs), 2),
            "aggregate_tok_s_spread": round(max(aggs) - min(aggs), 2),
            "per_req_decode_tps_median": round(statistics.median(per_reqs), 2),
            "ttft_ms_median": ttft_p50_med,
            "ttft_ms_p50": ttft_p50_med,
            "ttft_ms_min": round(min(med_ttfts), 2) if med_ttfts else None,
            "ttft_ms_max": round(max(med_ttfts), 2) if med_ttfts else None,
            "ttft_ms_spread": round(max(med_ttfts) - min(med_ttfts), 2) if med_ttfts else None,
            "ttft_ms_p95": round(statistics.median(p95_ttfts), 2) if p95_ttfts else None,
            "itl_ms_p50": round(statistics.median(p50_itls), 2) if p50_itls else None,
            "itl_ms_p95": round(statistics.median(p95_itls), 2) if p95_itls else None,
            "wall_s": round(statistics.median(walls), 3),
            "total_generated": int(statistics.median(r["total_generated"] for r in rep_rows)),
            "cached_tokens_max": max(all_cached) if all_cached else None,
            "cached_tokens_mean": round(statistics.mean(all_cached), 1) if all_cached else None,
            "prefix_cache_hit_rate": round(sum(1 for v in all_cached if v > 0) / len(all_cached), 4) if all_cached else None,
            "cached_token_ratio_median": round(statistics.median(all_cached_ratios), 4) if all_cached_ratios else None,
            "finish_reasons": sorted(all_finish),
            "repeats": rep_rows,
        }
    return res


def validate_json_schema(text: str, schema: dict) -> tuple[bool, str | None]:
    """Strict, dependency-free validator for JSON_SCHEMA_SPEC-style object schemas."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return False, f"json_decode_error: {e}"
    if not isinstance(obj, dict):
        return False, f"expected object, got {type(obj).__name__}"
    props = schema.get("properties", {})
    required = schema.get("required", [])
    for key in required:
        if key not in obj:
            return False, f"missing required key: {key}"
    if schema.get("additionalProperties") is False:
        extra_keys = set(obj.keys()) - set(props.keys())
        if extra_keys:
            return False, f"unexpected keys: {sorted(extra_keys)}"
    for key, spec in props.items():
        if key not in obj:
            continue
        val = obj[key]
        t = spec.get("type")
        if t == "string":
            if not isinstance(val, str):
                return False, f"{key}: expected string, got {type(val).__name__}"
            if "enum" in spec and val not in spec["enum"]:
                return False, f"{key}: {val!r} not in enum {spec['enum']}"
        elif t == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                return False, f"{key}: expected integer, got {type(val).__name__}"
        elif t == "array":
            if not isinstance(val, list):
                return False, f"{key}: expected array, got {type(val).__name__}"
            item_t = (spec.get("items") or {}).get("type")
            if item_t == "string":
                for idx, item in enumerate(val):
                    if not isinstance(item, str):
                        return False, f"{key}[{idx}]: expected string, got {type(item).__name__}"
    return True, None


def run_concurrent_json_schema_sweep(
    url: str,
    model: str,
    concurrencies: list[int],
    max_tokens: int = 256,
    extra: dict | None = None,
    repeats: int = 3,
) -> dict:
    body_extra = dict(extra or {})
    body_extra["response_format"] = {"type": "json_schema", "json_schema": JSON_SCHEMA_SPEC}
    schema = JSON_SCHEMA_SPEC["schema"]
    res = {}
    for c in concurrencies:
        # Warmup 1 request
        warmup_prompt = (
            f"Generate a concise P1 production incident report JSON for warmup c={c}: "
            "a CUDA KV-cache OOM outage in us-east-1 and eu-west-1."
        )
        stream_chat_sse(url, model, warmup_prompt, max_tokens, extra=body_extra)
        rep_rows = []
        valid_total = 0
        requests_total = 0
        sample_errors = []
        all_finish = set()
        for rep in range(repeats):
            prompts = [
                f"Generate a concise P1 production incident report JSON for incident #{rep * c + i + 1}: "
                f"a CUDA KV-cache OOM outage affecting service-{i + 1} in us-east-1 and eu-west-1."
                for i in range(c)
            ]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [
                    ex.submit(
                        stream_chat_sse,
                        url,
                        model,
                        pr,
                        max_tokens,
                        extra=body_extra,
                        timeout=600,
                        return_text=True,
                    )
                    for pr in prompts
                ]
                samps = [f.result() for f in futs]
            wall_s = time.perf_counter() - t0
            total_gen = sum(s["generated"] for s in samps)
            lat = summarize_latency_metrics(samps)
            rep_valid = 0
            for idx, s in enumerate(samps):
                if s.get("finish_reason") is not None:
                    all_finish.add(s["finish_reason"])
                ok, err = validate_json_schema(s.get("text", ""), schema)
                if ok:
                    rep_valid += 1
                elif len(sample_errors) < 5:
                    sample_errors.append({
                        "repeat": rep + 1,
                        "req": idx + 1,
                        "finish_reason": s.get("finish_reason"),
                        "error": err,
                        "text_preview": s.get("text_preview", ""),
                    })
            valid_total += rep_valid
            requests_total += len(samps)
            rep_rows.append({
                "repeat": rep + 1,
                "aggregate_tok_s": round(total_gen / max(wall_s, 1e-6), 2),
                "per_req_decode_tps_median": round(statistics.median(s["decode_tps"] for s in samps), 2),
                "ttft_ms_median": lat["ttft_ms_median"],
                "ttft_ms_p50": lat["ttft_ms_p50"],
                "ttft_ms_p95": lat["ttft_ms_p95"],
                "itl_ms_p50": lat["itl_ms_p50"],
                "itl_ms_p95": lat["itl_ms_p95"],
                "wall_s": round(wall_s, 3),
                "total_generated": total_gen,
                "valid_json": rep_valid,
                "total_requests": len(samps),
            })
        aggs = [r["aggregate_tok_s"] for r in rep_rows]
        med_ttfts = [r["ttft_ms_median"] for r in rep_rows if r["ttft_ms_median"] is not None]
        p95_ttfts = [r["ttft_ms_p95"] for r in rep_rows if r["ttft_ms_p95"] is not None]
        p50_itls = [r["itl_ms_p50"] for r in rep_rows if r["itl_ms_p50"] is not None]
        p95_itls = [r["itl_ms_p95"] for r in rep_rows if r["itl_ms_p95"] is not None]
        per_reqs = [r["per_req_decode_tps_median"] for r in rep_rows]
        walls = [r["wall_s"] for r in rep_rows]
        ttft_p50_med = round(statistics.median(med_ttfts), 2) if med_ttfts else None
        res[str(c)] = {
            "concurrency": c,
            "n_repeats": len(rep_rows),
            "aggregate_tok_s": round(statistics.median(aggs), 2),
            "aggregate_tok_s_min": round(min(aggs), 2),
            "aggregate_tok_s_max": round(max(aggs), 2),
            "per_req_decode_tps_median": round(statistics.median(per_reqs), 2),
            "ttft_ms_median": ttft_p50_med,
            "ttft_ms_p50": ttft_p50_med,
            "ttft_ms_p95": round(statistics.median(p95_ttfts), 2) if p95_ttfts else None,
            "itl_ms_p50": round(statistics.median(p50_itls), 2) if p50_itls else None,
            "itl_ms_p95": round(statistics.median(p95_itls), 2) if p95_itls else None,
            "wall_s": round(statistics.median(walls), 3),
            "total_generated": int(statistics.median(r["total_generated"] for r in rep_rows)),
            "valid_json": valid_total,
            "total_requests": requests_total,
            "all_valid": valid_total == requests_total,
            "finish_reasons": sorted(all_finish),
            "errors": sample_errors,
            "repeats": rep_rows,
        }
    return res


def run_json_schema_bench(url: str, model: str, extra: dict | None = None) -> dict:
    prompt = "Generate a detailed P1 production incident report JSON for a CUDA KV-cache OOM outage in us-east-1 and eu-west-1."
    body_extra = dict(extra or {})
    body_extra["response_format"] = {"type": "json_schema", "json_schema": JSON_SCHEMA_SPEC}
    # Warmup
    stream_chat_sse(url, model, prompt, 192, extra=body_extra)
    samps = []
    for _ in range(3):
        s = stream_chat_sse(url, model, prompt, 192, extra=body_extra)
        samps.append(s)
    decs = [s["decode_tps"] for s in samps]
    ttfts = [s["ttft_ms"] for s in samps]
    walls = [s["wall_ms"] for s in samps]
    lat = summarize_latency_metrics(samps)
    return {
        "n": len(samps),
        "decode_tps_median": round(statistics.median(decs), 2),
        "decode_tps_min": round(min(decs), 2),
        "decode_tps_max": round(max(decs), 2),
        "decode_tps_spread": round(max(decs) - min(decs), 2),
        "ttft_ms_median": round(statistics.median(ttfts), 2),
        "ttft_ms_p50": lat["ttft_ms_p50"],
        "ttft_ms_p95": lat["ttft_ms_p95"],
        "ttft_ms_min": round(min(ttfts), 2),
        "ttft_ms_max": round(max(ttfts), 2),
        "itl_ms_p50": lat["itl_ms_p50"],
        "itl_ms_p95": lat["itl_ms_p95"],
        "wall_ms_median": round(statistics.median(walls), 2),
        "wall_ms_min": round(min(walls), 2),
        "wall_ms_max": round(max(walls), 2),
        "samples": samps,
    }


def run_embeddings_bench(url: str, model: str, batch_sizes: list[int] = (1, 8, 32)) -> dict:
    base_text = "Palito is a single-binary Rust and CUDA LLM inference engine supporting .palito PLT1/PLT2 and GGUF models."
    res = {}
    for b in batch_sizes:
        inp = [f"[{i}] {base_text}" for i in range(b)]
        body = json.dumps({"model": model, "input": inp}).encode("utf-8")
        # Warmup
        req = urllib.request.Request(f"{url}/v1/embeddings", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            _ = json.loads(r.read())
        lat_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            req = urllib.request.Request(f"{url}/v1/embeddings", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                _ = json.loads(r.read())
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(lat_ms)
        res[str(b)] = {
            "batch": b,
            "latency_ms_median": round(med, 2),
            "docs_per_s": round(b / (med / 1000.0), 1),
        }
    return res


def _verify_pc_off(rec: dict, mem_info: dict) -> dict:
    cached_vals = [
        v["cached_tokens_max"]
        for v in rec.values()
        if isinstance(v, dict) and v.get("cached_tokens_max") is not None
    ]
    max_cached = max(cached_vals) if cached_vals else None
    verified_zero = (max_cached == 0) if max_cached is not None else None
    if mem_info.get("log_prefix_caching") is False or mem_info.get("log_radix_cache_disabled") is True:
        log_disabled = True
    else:
        log_disabled = None
    return {
        "max_cached_tokens_reported": max_cached,
        "zero_cached_tokens": verified_zero,
        "log_cache_disabled": log_disabled,
        "unique_prompt_nonces": True,
    }


def _scaling_ratio(rec: dict, hi: int, lo: int) -> float | None:
    hi_k, lo_k = str(hi), str(lo)
    if hi_k not in rec or lo_k not in rec:
        return None
    return round(rec[hi_k]["aggregate_tok_s"] / max(rec[lo_k]["aggregate_tok_s"], 1e-6), 2)


def run_suite5(args):
    qwen8b_plt = str(ROOT / "models/compat-qwen3-8b/qwen3-8b.palito")
    qwen8b_q6k = str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf")
    qwen8b_q8 = str(ROOT / "models/compat-qwen3-8b/Qwen3-8B-Q8_0.gguf")
    qwen8b_fp8 = str(BIG5_MODELS / "Qwen3-8B-FP8")
    embed_gemma = str(ROOT / "models/ollama-recent/ollama--embeddinggemma-2--270m.gguf")
    corpus = corpus_text()
    shared_prefix = " ".join(corpus.split()[:1000])  # ~1.3k tokens shared agent system prompt
    concs_spec = getattr(args, "suite5_concurrencies", None)
    concs = parse_concurrencies(concs_spec, default=[1, 2, 4, 8, 16])
    req_ctx = getattr(args, "suite5_per_req_context", None)
    if req_ctx is None:
        req_ctx = 2048 if max(concs) > 32 else 4096
    palito_parallel, palito_context, per_req_ctx = size_palito_suite5_server(concs, per_req_context=req_ctx)
    max_conc = max(16, max(concs))
    paged_kv = bool(getattr(args, "suite5_paged_kv", False))
    kv_pool_fraction = getattr(args, "suite5_kv_pool_fraction", None)
    if kv_pool_fraction is not None and not (0.1 <= kv_pool_fraction <= 0.9):
        raise ValueError(f"--suite5-kv-pool-fraction must be in [0.1, 0.9], got {kv_pool_fraction}")
    multi_tenant = bool(getattr(args, "suite5_multi_tenant", False))
    tenant_prefixes = (
        build_multi_tenant_prefixes(corpus, num_tenants=4, words_per_tenant=1000)
        if multi_tenant
        else None
    )
    top_k = getattr(args, "suite5_top_k", 40)
    repeats = max(getattr(args, "runs", 3), 3)

    out = load_existing_json(
        "suite5_concurrency.json",
        {
            "suite": "suite5_concurrency_prefix_json_embeddings",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": query_gpu(),
            "concurrencies": concs,
            "tokens": 128,
            "repeats": repeats,
            "concurrency": {},
            "json_schema": {},
            "embeddings": {},
        },
        merge=bool(args.only),
    )
    out["date_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["gpu"] = query_gpu()
    out["concurrencies"] = concs
    out["repeats"] = repeats
    out["paged_kv"] = bool(paged_kv or kv_pool_fraction is not None)
    out["kv_pool_fraction"] = kv_pool_fraction
    out["multi_tenant"] = multi_tenant
    out["num_tenants"] = len(tenant_prefixes) if tenant_prefixes else 1
    out["palito_git_sha"] = repo_git_sha()
    out["palito_version"] = palito_version_str()
    out["palito_bin"] = PALITO_BIN
    out["vllm_image"] = VLLM_IMAGE
    out["sglang_image"] = SGLANG_IMAGE

    # 1. Palito Qwen3-8B tracks (PLT1 3.0 bpw, Q6_K, Q8_0, Native FP8): auto-sized -np & --context (4096/slot)
    palito_tracks = [
        ("palito_qwen3_8b_plt1", qwen8b_plt),
        ("palito_qwen3_8b_q6k", qwen8b_q6k),
        ("palito_qwen3_8b_q8_0", qwen8b_q8),
        ("palito_qwen3_8b_fp8", qwen8b_fp8),
    ]
    for track_prefix, model_path in palito_tracks:
        if not Path(model_path).exists():
            continue
        fstats = file_size_stats(Path(model_path))
        for pc in (False, True):
            key = f"{track_prefix}_pc_{'on' if pc else 'off'}"
            if not matches_only(args.only, key, track_prefix, "qwen3_8b"):
                continue
            with gpu_lock():
                wait_thermal()
                log(
                    f"[Suite 5] {key} (repeats={repeats}, concs={concs}, "
                    f"parallel={palito_parallel}, context={palito_context}, "
                    f"paged_kv={bool(paged_kv or kv_pool_fraction is not None)}, "
                    f"multi_tenant={multi_tenant})"
                )
                try:
                    with launch_palito(
                        model_path,
                        context=palito_context,
                        kv_cache="f16",
                        parallel=palito_parallel,
                        prefix_cache=pc,
                        pure_decode=True,
                        paged_kv=paged_kv,
                        kv_pool_fraction=kv_pool_fraction,
                    ) as srv:
                        extra = {"reasoning_format": "none"}
                        rec = run_concurrency_sweep(
                            srv["url"], srv["model"], concs, 128, shared_prefix,
                            extra=extra, repeats=repeats, prefix_cache=pc,
                            tenant_prefixes=tenant_prefixes,
                        )
                        if not pc:
                            try:
                                out["json_schema"][track_prefix] = run_json_schema_bench(srv["url"], srv["model"], extra=extra)
                            except Exception as e:
                                out["json_schema"][track_prefix] = {"error": str(e)}
                        if getattr(args, "sampling_sweep", False):
                            sweep_concs = concs if concs_spec else [1, 4, 8, 16]
                            sampled_params = {"temperature": 0.7, "top_p": 0.9, "seed": 42}
                            if top_k is not None and top_k > 0:
                                sampled_params["top_k"] = top_k
                            sampled_extra = {**extra, **sampled_params}
                            tk_label = f", top_k={sampled_params['top_k']}" if "top_k" in sampled_params else ""
                            log(f"[Suite 5] {key} --sampling-sweep non-greedy (temp=0.7, top_p=0.9{tk_label})")
                            samp_rec = run_concurrency_sweep(
                                srv["url"], srv["model"], sweep_concs, 128, shared_prefix,
                                extra=sampled_extra, repeats=repeats, prefix_cache=pc,
                                tenant_prefixes=tenant_prefixes,
                            )
                            samp_entry = {
                                "params": dict(sampled_params),
                                "scaling_max_vs_min": _scaling_ratio(samp_rec, max(sweep_concs), min(sweep_concs)),
                                "results": samp_rec,
                            }
                            samp_c16 = _scaling_ratio(samp_rec, 16, 1)
                            if samp_c16 is not None:
                                samp_entry["scaling_c16_vs_c1"] = samp_c16
                            out.setdefault("sampling_sweep", {})[key] = samp_entry
                            log(f"[Suite 5] {key} --sampling-sweep concurrent JSON schema (greedy)")
                            json_greedy_rec = run_concurrent_json_schema_sweep(
                                srv["url"], srv["model"], sweep_concs, max_tokens=256,
                                extra=extra, repeats=repeats,
                            )
                            jg_entry = {
                                "params": {"temperature": 0, "strict": True},
                                "scaling_max_vs_min": _scaling_ratio(json_greedy_rec, max(sweep_concs), min(sweep_concs)),
                                "results": json_greedy_rec,
                            }
                            jg_c16 = _scaling_ratio(json_greedy_rec, 16, 1)
                            if jg_c16 is not None:
                                jg_entry["scaling_c16_vs_c1"] = jg_c16
                            out.setdefault("concurrent_json_schema_greedy", {})[key] = jg_entry
                            log(f"[Suite 5] {key} --sampling-sweep concurrent JSON schema (sampled{tk_label})")
                            json_samp_rec = run_concurrent_json_schema_sweep(
                                srv["url"], srv["model"], sweep_concs, max_tokens=256,
                                extra=sampled_extra, repeats=repeats,
                            )
                            js_entry = {
                                "params": {**sampled_params, "strict": True},
                                "scaling_max_vs_min": _scaling_ratio(json_samp_rec, max(sweep_concs), min(sweep_concs)),
                                "results": json_samp_rec,
                            }
                            js_c16 = _scaling_ratio(json_samp_rec, 16, 1)
                            if js_c16 is not None:
                                js_entry["scaling_c16_vs_c1"] = js_c16
                            out.setdefault("concurrent_json_schema_sampled", {})[key] = js_entry
                        tel = srv["sampler"].stop()
                        mem_info = parse_engine_log_memory("palito", srv["log_file"])
                        entry = {
                            "results": rec,
                            "ready_s": srv["ready_s"],
                            "per_request_context": per_req_ctx,
                            "max_concurrent_requests": palito_parallel,
                            "paged_kv": bool(paged_kv or kv_pool_fraction is not None),
                            "kv_pool_fraction": kv_pool_fraction,
                            "multi_tenant": multi_tenant,
                            "non_default_flags": srv["non_default_flags"],
                            "memory_breakdown": mem_info,
                            "telemetry": tel,
                            **fstats,
                        }
                        if not pc:
                            entry["prefix_cache_off_verified"] = _verify_pc_off(rec, mem_info)
                        out["concurrency"][key] = entry
                except Exception as e:
                    log(f"  {key} FAILED: {e}")
                    out["concurrency"][key] = {"error": str(e)}
            save_json("suite5_concurrency.json", out)

    # 2. llama.cpp Qwen3-8B tracks (Q6_K, Q8_0): -c (4096 * max_conc) -np max_conc -> 4096/slot
    llama_tracks = [
        ("llamacpp_qwen3_8b_q6k", qwen8b_q6k),
        ("llamacpp_qwen3_8b_q8_0", qwen8b_q8),
    ]
    for track_prefix, model_path in llama_tracks:
        if not Path(model_path).exists():
            continue
        fstats = file_size_stats(Path(model_path))
        for pc in (False, True):
            key = f"{track_prefix}_pc_{'on' if pc else 'off'}"
            if not matches_only(args.only, key, track_prefix, "qwen3_8b"):
                continue
            with gpu_lock():
                wait_thermal()
                log(f"[Suite 5] {key} (repeats={repeats}, concs={concs}, multi_tenant={multi_tenant})")
                try:
                    with launch_llama_cpp(model_path, context=per_req_ctx, kv_cache="f16", parallel=max_conc, prefix_cache=pc) as srv:
                        extra = {"top_k": 1, "cache_prompt": pc, "seed": 0}
                        rec = run_concurrency_sweep(
                            srv["url"], srv["model"], concs, 128, shared_prefix,
                            extra=extra, repeats=repeats, prefix_cache=pc,
                            tenant_prefixes=tenant_prefixes,
                        )
                        if not pc:
                            try:
                                out["json_schema"][track_prefix] = run_json_schema_bench(srv["url"], srv["model"], extra=extra)
                            except Exception as e:
                                out["json_schema"][track_prefix] = {"error": str(e)}
                        tel = srv["sampler"].stop()
                        mem_info = parse_engine_log_memory("llama", srv["log_file"])
                        entry = {
                            "results": rec,
                            "ready_s": srv["ready_s"],
                            "per_request_context": per_req_ctx,
                            "max_concurrent_requests": max_conc,
                            "multi_tenant": multi_tenant,
                            "non_default_flags": srv["non_default_flags"],
                            "memory_breakdown": mem_info,
                            "telemetry": tel,
                            **fstats,
                        }
                        if not pc:
                            entry["prefix_cache_off_verified"] = _verify_pc_off(rec, mem_info)
                        out["concurrency"][key] = entry
                except Exception as e:
                    log(f"  {key} FAILED: {e}")
                    out["concurrency"][key] = {"error": str(e)}
            save_json("suite5_concurrency.json", out)

    # 3. vLLM Qwen3-8B-FP8 (pinned Docker digest, prefix cache OFF & ON)
    if Path(qwen8b_fp8).exists() and any(Path(qwen8b_fp8).glob("*.safetensors")) and (NATIVE_SERVERS or shutil.which("docker")):
        fstats = file_size_stats(Path(qwen8b_fp8))
        for pc in (False, True):
            key = f"vllm_0.26_qwen3_8b_fp8_pc_{'on' if pc else 'off'}"
            if not matches_only(args.only, key, "vllm", "qwen3_8b"):
                continue
            with gpu_lock():
                wait_thermal()
                log(f"[Suite 5] {key} (repeats={repeats}, concs={concs}, multi_tenant={multi_tenant})")
                try:
                    with launch_vllm(qwen8b_fp8, max_model_len=8192, prefix_cache=pc) as srv:
                        rec = run_concurrency_sweep(
                            srv["url"], srv["model"], concs, 128, shared_prefix,
                            repeats=repeats, prefix_cache=pc,
                            tenant_prefixes=tenant_prefixes,
                        )
                        if not pc:
                            try:
                                out["json_schema"]["vllm_0.26_qwen3_8b_fp8"] = run_json_schema_bench(srv["url"], srv["model"])
                            except Exception as e:
                                out["json_schema"]["vllm_0.26_qwen3_8b_fp8"] = {"error": str(e)}
                        tel = srv["sampler"].stop()
                        mem_info = parse_engine_log_memory("vllm", srv["log_file"])
                        entry = {
                            "results": rec,
                            "ready_s": srv["ready_s"],
                            "per_request_context": 8192,
                            "max_concurrent_requests": max_conc,
                            "multi_tenant": multi_tenant,
                            "docker_image": srv["docker_image"],
                            "docker_tag": srv["docker_tag"],
                            "configured_gpu_mem_util": srv["gpu_mem_util"],
                            "non_default_flags": srv["non_default_flags"],
                            "memory_breakdown": mem_info,
                            "telemetry": tel,
                            **fstats,
                        }
                        if not pc:
                            entry["prefix_cache_off_verified"] = _verify_pc_off(rec, mem_info)
                        out["concurrency"][key] = entry
                except Exception as e:
                    log(f"  {key} FAILED: {e}")
                    out["concurrency"][key] = {"error": str(e)}
            save_json("suite5_concurrency.json", out)

    # 4. SGLang Qwen3-8B-FP8 (pinned Docker digest, prefix cache OFF & ON)
    if Path(qwen8b_fp8).exists() and any(Path(qwen8b_fp8).glob("*.safetensors")) and (NATIVE_SERVERS or shutil.which("docker")):
        fstats = file_size_stats(Path(qwen8b_fp8))
        for pc in (False, True):
            key = f"sglang_qwen3_8b_fp8_pc_{'on' if pc else 'off'}"
            if not matches_only(args.only, key, "sglang", "qwen3_8b"):
                continue
            with gpu_lock():
                wait_thermal()
                log(f"[Suite 5] {key} (repeats={repeats}, concs={concs}, multi_tenant={multi_tenant})")
                try:
                    with launch_sglang(qwen8b_fp8, context_len=8192, prefix_cache=pc) as srv:
                        rec = run_concurrency_sweep(
                            srv["url"], srv["model"], concs, 128, shared_prefix,
                            repeats=repeats, prefix_cache=pc,
                            tenant_prefixes=tenant_prefixes,
                        )
                        if not pc:
                            try:
                                out["json_schema"]["sglang_qwen3_8b_fp8"] = run_json_schema_bench(srv["url"], srv["model"])
                            except Exception as e:
                                out["json_schema"]["sglang_qwen3_8b_fp8"] = {"error": str(e)}
                        tel = srv["sampler"].stop()
                        mem_info = parse_engine_log_memory("sglang", srv["log_file"])
                        entry = {
                            "results": rec,
                            "ready_s": srv["ready_s"],
                            "per_request_context": 8192,
                            "max_concurrent_requests": max_conc,
                            "multi_tenant": multi_tenant,
                            "docker_image": srv["docker_image"],
                            "docker_tag": srv["docker_tag"],
                            "configured_mem_fraction_static": srv["mem_frac"],
                            "non_default_flags": srv["non_default_flags"],
                            "memory_breakdown": mem_info,
                            "telemetry": tel,
                            **fstats,
                        }
                        if not pc:
                            entry["prefix_cache_off_verified"] = _verify_pc_off(rec, mem_info)
                        out["concurrency"][key] = entry
                except Exception as e:
                    log(f"  {key} FAILED: {e}")
                    out["concurrency"][key] = {"error": str(e)}
            save_json("suite5_concurrency.json", out)

    # 5. Embeddings: embeddinggemma-2:270m (Palito vs llama.cpp)
    if Path(embed_gemma).exists():
        if matches_only(args.only, "embeddings", "palito_embeddinggemma_270m"):
            with gpu_lock():
                wait_thermal()
                log("[Suite 5] Embeddings: Palito embeddinggemma-2:270m")
                with launch_palito(embed_gemma, context=2048, kv_cache="f16", pure_decode=True) as srv:
                    out["embeddings"]["palito_embeddinggemma_270m"] = {
                        "batches": run_embeddings_bench(srv["url"], srv["model"], [1, 8, 32]),
                        "ready_s": srv["ready_s"],
                        "telemetry": srv["sampler"].stop(),
                    }
            save_json("suite5_concurrency.json", out)
        if matches_only(args.only, "embeddings", "llamacpp_embeddinggemma_270m"):
            with gpu_lock():
                wait_thermal()
                log("[Suite 5] Embeddings: llama.cpp embeddinggemma-2:270m")
                try:
                    port = find_free_port(18135)
                    cmd = [LLAMA_SERVER_BIN, "-m", embed_gemma, "--embedding", "-ngl", "99", "--port", str(port)]
                    env = dict(os.environ)
                    bdir = str(Path(LLAMA_SERVER_BIN).resolve().parent)
                    env["LD_LIBRARY_PATH"] = ":".join(p for p in (bdir, LLAMA_CUDA_LIB, env.get("LD_LIBRARY_PATH")) if p)
                    with open(RAW_DIR / f"_llama_emb_{port}.log", "w") as lf:
                        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                    sampler = TelemetrySampler(proc.pid)
                    sampler.start()
                    try:
                        ready_s = wait_http_ready([f"http://127.0.0.1:{port}/health"], proc, timeout=120)
                        out["embeddings"]["llamacpp_embeddinggemma_270m"] = {
                            "batches": run_embeddings_bench(f"http://127.0.0.1:{port}", Path(embed_gemma).stem, [1, 8, 32]),
                            "ready_s": round(ready_s, 3),
                            "telemetry": sampler.stop(),
                        }
                    finally:
                        stop_proc(proc)
                        sampler.stop()
                except Exception as e:
                    out["embeddings"]["llamacpp_embeddinggemma_270m"] = {"error": str(e)}
            save_json("suite5_concurrency.json", out)


# ---------------------------------------------------------------------------
# Suite 6: Cold-Start, Disk Footprint, Peak Host RSS, CPU AVX-VNNI Slice
# ---------------------------------------------------------------------------
def run_suite6(args):
    out = load_existing_json(
        "suite6_footprint_cpu.json",
        {
            "suite": "suite6_footprint_coldstart_cpu",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu": query_gpu(),
            "disk_footprint_mb": {},
            "cpu_avx_vnni": {},
        },
        merge=bool(args.only),
    )

    def size_mb(path_str: str) -> float | None:
        p = Path(path_str)
        if not p.exists():
            return None
        if p.is_file():
            return round(p.stat().st_size / (1024 * 1024), 1)
        out_du = subprocess.run(["du", "-sm", str(p)], capture_output=True, text=True).stdout.split()
        return float(out_du[0]) if out_du else None

    if matches_only(args.only, "disk", "disk_footprint"):
        out["disk_footprint_mb"] = {
            "palito_binary": size_mb(PALITO_BIN),
            "llamacpp_cuda13_dir": size_mb(str(Path(LLAMA_SERVER_BIN).parent)),
            "ollama_binary": size_mb(OLLAMA_BIN),
            "vllm_docker_image_mb": 20100.0,
            "exl3_venv_mb": size_mb(str(VENV_DIR / "exl3")),
            "sglang_venv_mb": size_mb(str(VENV_DIR / "sglang")),
        }

    # CPU-only AVX-VNNI slice (24T) on Phi-3-mini-128k Q4_K_M & OLMoE-1B-7B Q4_K_M
    cpu_models = [
        ("phi3-mini-q4km", str(ROOT / "models/Phi-3-mini-128k-instruct.Q4_K_M.gguf")),
        ("olmoe-1b-7b-q4km", str(ROOT / "models/compat-olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf")),
    ]
    for label, mpath in cpu_models:
        if not Path(mpath).exists():
            continue
        p_key = f"palito_cpu24t_{label}"
        l_key = f"llamacpp_cpu24t_{label}"
        if matches_only(args.only, label, p_key):
            log(f"[Suite 6] CPU 24T Palito: {label}")
            with launch_palito(mpath, context=2048, backend="cpu", threads=24, prefix_cache=False, pure_decode=True) as srv:
                stream_chat_sse(srv["url"], srv["model"], "Explain Rust borrowing briefly.", 32)
                samps = [
                    stream_chat_sse(srv["url"], srv["model"], "Explain how CPU caches work in modern x86 processors.", 128)
                    for _ in range(2)
                ]
                out["cpu_avx_vnni"][p_key] = {
                    "summary": summarize_samples(samps),
                    "ready_s": srv["ready_s"],
                    "telemetry": srv["sampler"].stop(),
                }
            save_json("suite6_footprint_cpu.json", out)

        if matches_only(args.only, label, l_key):
            log(f"[Suite 6] CPU 24T llama.cpp: {label}")
            port = find_free_port(18140)
            cmd = [LLAMA_SERVER_BIN, "-m", mpath, "-c", "2048", "-ngl", "0", "-t", "24", "--cache-ram", "0", "--port", str(port)]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            bdir = str(Path(LLAMA_SERVER_BIN).resolve().parent)
            env["LD_LIBRARY_PATH"] = ":".join(p for p in (bdir, LLAMA_CUDA_LIB, env.get("LD_LIBRARY_PATH")) if p)
            with open(RAW_DIR / f"_llama_cpu_{port}.log", "w") as lf:
                proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            sampler = TelemetrySampler(proc.pid)
            sampler.start()
            try:
                ready_s = wait_http_ready([f"http://127.0.0.1:{port}/health"], proc, timeout=120)
                extra = {"top_k": 1, "cache_prompt": False, "seed": 0}
                stream_chat_sse(f"http://127.0.0.1:{port}", label, "Explain Rust borrowing briefly.", 32, extra=extra)
                samps = [
                    stream_chat_sse(f"http://127.0.0.1:{port}", label, "Explain how CPU caches work in modern x86 processors.", 128, extra=extra)
                    for _ in range(2)
                ]
                out["cpu_avx_vnni"][l_key] = {
                    "summary": summarize_samples(samps),
                    "ready_s": round(ready_s, 3),
                    "telemetry": sampler.stop(),
                }
            finally:
                stop_proc(proc)
                sampler.stop()
            save_json("suite6_footprint_cpu.json", out)


def _run_suite2_proxy(args):
    import run_quality_and_ruler as rq
    rq.run_suite2(args)


def _run_ruler32k_proxy(args):
    import run_quality_and_ruler as rq
    rq.run_ruler32k(args)


def main():
    global PALITO_BIN
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["suite1", "suite2", "suite3", "suite3b", "ruler32k", "suite4", "suite5", "suite6"])
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--only", nargs="*", help="Filter model/config labels (substring or exact match)")
    p.add_argument("--palito-bin", default=None, help="Override path to palito binary (defaults to PALITO_BIN env or ~/.local/bin/palito)")
    p.add_argument(
        "--sampling-sweep",
        action="store_true",
        help="Suite 5: also run non-greedy (temp=0.7, top_p=0.9, top_k=40) and concurrent strict JSON Schema sweeps",
    )
    p.add_argument(
        "--suite5-concurrencies",
        default=None,
        help="Suite 5: comma-separated concurrency levels (e.g. 1,4,8,16,32,64); auto-sizes Palito --parallel and --context",
    )
    p.add_argument(
        "--suite5-paged-kv",
        action="store_true",
        help="Suite 5: pass --paged-kv to Palito for contiguous vs paged-KV comparison",
    )
    p.add_argument(
        "--suite5-kv-pool-fraction",
        type=float,
        default=None,
        help="Suite 5: pass --kv-pool-fraction <0.1..0.9> to Palito (implicitly enables --paged-kv)",
    )
    p.add_argument(
        "--suite5-multi-tenant",
        action="store_true",
        help="Suite 5: interleave 4 distinct long system prompts across concurrent clients (tests LPM + RadixPrefixTable)",
    )
    p.add_argument(
        "--suite5-top-k",
        type=int,
        default=40,
        help="Suite 5 --sampling-sweep: top_k alongside temp=0.7, top_p=0.9 (default: 40; <=0 omits top_k)",
    )
    p.add_argument(
        "--suite5-per-req-context",
        type=int,
        default=None,
        help="Suite 5: per-slot context tokens for Palito (default: 4096 for c<=32, 2048 for c>32 to fit 32 GiB VRAM)",
    )
    args = p.parse_args()
    if args.palito_bin:
        PALITO_BIN = args.palito_bin
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    {
        "suite1": run_suite1,
        "suite2": _run_suite2_proxy,
        "suite3": run_suite3,
        "suite3b": _run_ruler32k_proxy,
        "ruler32k": _run_ruler32k_proxy,
        "suite4": run_suite4,
        "suite5": run_suite5,
        "suite6": run_suite6,
    }[args.suite](args)


if __name__ == "__main__":
    main()
