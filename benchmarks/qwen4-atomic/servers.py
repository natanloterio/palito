"""Server lifecycle, command templates and the llama.cpp VRAM-cap calibration."""

from __future__ import annotations

import json
import math
import os
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from client import wait_ready
from vram import process_vram_mib, wait_settled
from workloads import warmup

CAP_SAFETY_MIB = 256  # headroom for transient allocations during a run


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text())
    paths = cfg.setdefault("paths", {})
    paths["llama_dir"] = os.environ.get("LLAMA_DIR", paths.get("llama_dir", ""))
    paths["palito_bin"] = os.environ.get("PALITO_BIN", paths.get("palito_bin", "palito"))
    cfg["models"] = {k: os.path.expanduser(v) for k, v in cfg["models"].items()}
    return cfg


def engine_env(cfg: dict, engine: str) -> dict:
    """Extra environment variables for an engine's server process (`env` in engines.json)."""
    return {k: str(v) for k, v in cfg["engines"][engine].get("env", {}).items()}


def palito_extra_args(raw: str | None = None, fixed_width: int | None = None) -> list[str]:
    """Build extra CLI flags appended to palito server commands.

    `fixed_width` expands to `--draft-adaptive off --draft-tokens <N>` (1..=7).
    `raw` is parsed with shell-style splitting (`shlex.split`).
    """
    extra: list[str] = []
    if fixed_width is not None:
        if not (1 <= fixed_width <= 7):
            raise ValueError(f"fixed_width must be in 1..=7, got {fixed_width}")
        extra.extend(["--draft-adaptive", "off", "--draft-tokens", str(fixed_width)])
    if raw:
        extra.extend(shlex.split(raw))
    return extra


def render_cmd(cfg: dict, engine: str, model: str, cap_gib: int, n_cpu_moe: int | None,
               extra_args: list[str] | None = None) -> list[str]:
    spec = cfg["engines"][engine]
    srv = cfg["server"]
    cap_mib = cap_gib * 1024
    values = {
        **cfg["paths"],
        "model": cfg["models"][model],
        "model_key": model,
        "host": srv["host"], "port": srv["port"],
        "ctx": srv["ctx"], "parallel": srv["parallel"],
        "n_cpu_moe": n_cpu_moe if n_cpu_moe is not None else 0,
        "cap_mib": cap_mib,
        "limit_mib": cap_mib - int(spec.get("cap_margin_mib", 0)),
    }
    cmd = [str(part).format(**values) for part in spec["cmd"]]
    if extra_args and engine.startswith("palito"):
        cmd.extend(str(a) for a in extra_args)
    return cmd


@dataclass
class Server:
    cmd: list[str]
    base_url: str
    log_path: Path
    env: dict | None = None
    proc: subprocess.Popen | None = None

    def __enter__(self) -> "Server":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w")
        log.write(" ".join(self.cmd) + "\n\n")
        log.flush()
        env = {**os.environ, **(self.env or {})}
        if self.env:
            log.write("env: " + " ".join(f"{k}={v}" for k, v in self.env.items()) + "\n\n")
            log.flush()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=env)
        try:
            wait_ready(self.base_url, proc=self.proc)
        except Exception:
            self.stop()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def pid(self) -> int:
        assert self.proc is not None
        return self.proc.pid

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        os.killpg(self.proc.pid, signal.SIGINT)
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=30)
        time.sleep(2)  # let the driver release the memory before the next start


def base_url(cfg: dict) -> str:
    return f"http://{cfg['server']['host']}:{cfg['server']['port']}"


def probe_vram(cfg: dict, engine: str, model: str, cap_gib: int, n: int, log_dir: Path) -> int | None:
    """Start the server with --n-cpu-moe n, warm it up, return settled VRAM in MiB."""
    cmd = render_cmd(cfg, engine, model, cap_gib, n)
    log = log_dir / f"calib-{engine}-{model}-{cap_gib}g-ncmoe{n}.log"
    try:
        with Server(cmd, base_url(cfg), log, engine_env(cfg, engine)) as srv:
            warmup(srv.base_url)
            mib = wait_settled(srv.pid, cfg["server"].get("gpu", 0))
    except Exception as exc:  # OOM at load is a valid "does not fit" answer
        print(f"      n_cpu_moe={n}: failed ({exc})", flush=True)
        return None
    print(f"      n_cpu_moe={n}: {mib} MiB", flush=True)
    return mib


def calibrate_n_cpu_moe(cfg: dict, engine: str, model: str, cap_gib: int, log_dir: Path) -> dict:
    """Smallest --n-cpu-moe whose measured VRAM stays under the cap.

    VRAM falls roughly linearly with each layer whose experts move to the CPU,
    so two probes give a line, a third lands next to the answer, and a short
    walk of +-1 confirms it.
    """
    layers = int(cfg["engines"][engine]["n_layers"])
    target = cap_gib * 1024 - CAP_SAFETY_MIB
    probes: dict[int, int | None] = {}

    def fits(n: int) -> bool:
        if n not in probes:
            probes[n] = probe_vram(cfg, engine, model, cap_gib, n, log_dir)
        return probes[n] is not None and probes[n] <= target

    if not fits(layers):
        return {"n_cpu_moe": None, "feasible": False, "target_mib": target,
                "probes": probes}
    mid = layers // 2
    fits(mid)
    if probes[mid] is not None and probes[mid] != probes[layers]:
        per_layer = (probes[mid] - probes[layers]) / (layers - mid)
        guess = layers - math.floor((target - probes[layers]) / per_layer)
        n = min(max(guess, 0), layers)
    else:
        n = mid
    while n < layers and not fits(n):
        n += 1
    while n > 0 and fits(n - 1):
        n -= 1
    return {"n_cpu_moe": n, "feasible": True, "target_mib": target,
            "vram_mib": probes.get(n), "probes": probes}


def current_vram(srv: Server, gpu: int = 0) -> int:
    return process_vram_mib(srv.pid, gpu)
