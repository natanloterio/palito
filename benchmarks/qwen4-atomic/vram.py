"""VRAM measurement through nvidia-smi.

The cap is checked against what the driver reports for the server process
(`--query-compute-apps`), which includes the CUDA context, cuBLAS workspaces
and compute buffers, not only the weights. That is the number a user with an
8 / 12 / 16 GiB card would run out of.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

MIB = 1024 * 1024


def _descendants(pid: int) -> set[int]:
    """pid plus all its children, read from /proc (Linux)."""
    pids = {pid}
    changed = True
    while changed:
        changed = False
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            if ppid in pids and int(entry) not in pids:
                pids.add(int(entry))
                changed = True
    return pids


def process_vram_mib(pid: int, gpu: int = 0) -> int:
    """Memory nvidia-smi attributes to pid and its children on one GPU, in MiB."""
    out = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,used_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    wanted = _descendants(pid)
    total = 0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in wanted:
            try:
                total += int(parts[1])
            except ValueError:
                pass
    return total


def device_used_mib(gpu: int = 0) -> int:
    out = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.strip().splitlines()[0])


class PeakSampler:
    """Background thread that keeps the peak per-process VRAM while a run is going."""

    def __init__(self, pid: int, gpu: int = 0, period_s: float = 0.5):
        self.pid, self.gpu, self.period_s = pid, gpu, period_s
        self.peak_mib = 0
        self.samples = 0
        self.others_seen: dict[int, dict] = {}  # other GPU processes > 1 GiB, by pid
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_mib = max(self.peak_mib, process_vram_mib(self.pid, self.gpu))
                self.samples += 1
                if self.samples % 4 == 0:
                    for app in other_compute_apps(self.pid, self.gpu):
                        prev = self.others_seen.get(app["pid"])
                        if prev is None or app["mib"] > prev["mib"]:
                            self.others_seen[app["pid"]] = app
            except (subprocess.SubprocessError, OSError):
                pass
            self._stop.wait(self.period_s)

    def __enter__(self) -> "PeakSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def wait_settled(pid: int, gpu: int = 0, settle_s: float = 3.0, timeout_s: float = 60) -> int:
    """Wait until the process VRAM stops changing; returns the settled value in MiB."""
    deadline = time.time() + timeout_s
    last = -1
    stable_since = time.time()
    while time.time() < deadline:
        cur = process_vram_mib(pid, gpu)
        if cur != last:
            last, stable_since = cur, time.time()
        elif time.time() - stable_since >= settle_s:
            return cur
        time.sleep(0.5)
    return last


def other_compute_apps(exclude_pid: int, gpu: int = 0, min_mib: int = 1024) -> list[dict]:
    """Other processes holding at least min_mib on the GPU (a sign of a busy GPU)."""
    out = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,used_memory",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    mine = _descendants(exclude_pid)
    apps = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, mib = int(parts[0]), int(parts[1])
        if pid in mine or mib < min_mib:
            continue
        try:
            name = Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            name = "?"
        apps.append({"pid": pid, "name": name, "mib": mib})
    return apps
