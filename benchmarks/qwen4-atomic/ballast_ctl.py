"""VRAM ballast for engines with cap_mode 'ballast' (see ballast.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from vram import device_used_mib

HERE = Path(__file__).resolve().parent


def device_total_mib(gpu: int = 0) -> int:
    out = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def ballast_mib(total_mib: int, used_mib: int, cap_gib: int) -> int:
    """VRAM to hold so that exactly cap_gib stays free beside what is already used."""
    return max(0, total_mib - used_mib - cap_gib * 1024)


class Ballast:
    """Context manager: holds `mib` MiB in a child process for the duration of a cell."""

    def __init__(self, mib: int, gpu: int = 0):
        self.mib, self.gpu = mib, gpu
        self.proc: subprocess.Popen | None = None

    @classmethod
    def for_cap(cls, spec: dict, cap_gib: int, gpu: int = 0) -> "Ballast":
        if spec.get("cap_mode") != "ballast":
            return cls(0, gpu)
        return cls(ballast_mib(device_total_mib(gpu), device_used_mib(gpu), cap_gib), gpu)

    def __enter__(self) -> "Ballast":
        if self.mib <= 0:
            return self
        self.proc = subprocess.Popen([sys.executable, str(HERE / "ballast.py"), str(self.mib), "--gpu", str(self.gpu)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline().strip()
        if not line.startswith("READY"):
            self.__exit__()
            raise RuntimeError(f"ballast did not start: {line!r}")
        print(f"  ballast holding {self.mib} MiB", flush=True)
        return self

    def __exit__(self, *exc) -> None:
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait(timeout=30)
        self.proc = None
