#!/usr/bin/env python3
"""Palito, llama.cpp and tandem.cpp on one MoE model that does not fit in VRAM plus RAM.

Every cell starts a fresh server with 16 GiB of VRAM (a ballast process holds the rest,
except what the desktop and the driver need), inside a cgroup limited to RAM GiB with no swap, after dropping the model file
from the page cache (posix_fadvise, no root needed). Each round sends five prompts, one at
a time, 512 tokens each. A tag at the start of every prompt keeps the prefix caches of the
engines from answering a later round.

Pinned memory may not be charged to the cgroup, so the drop of MemAvailable in
/proc/meminfo is recorded next to the cgroup peak.

Usage: compare.py --out data/compare.jsonl [--ram 16 24 32] [--engines ...] [--rounds 3]
Paths come from PALITO_BIN, LLAMA_DIR, TANDEM_DIR and MODEL.
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen4-atomic"))
from ballast_ctl import Ballast  # noqa: E402
from client import build_payload, stream_chat, wait_ready  # noqa: E402
from vram import PeakSampler  # noqa: E402
from workloads import C1_PROMPTS  # noqa: E402

GIB = 1 << 30
VRAM_GIB, PORT, TOKENS = 16, 8393, 512
# VRAM no engine may touch. With none left, the desktop cannot allocate its next frame and
# GNOME freezes until the session restarts. llama.cpp and tandem.cpp get it
# as an extra margin; Palito, which takes a limit instead, gets that much less.
DESKTOP_GIB = 1
# Palito's limit counts its buffers, not the CUDA context and kernels, which take up to 1 GiB
# more. The ballast leaves this much on top so that DESKTOP_GIB really stays free.
DRIVER_GIB = 1
LONG = ("document", "Summarize this document, then list its five most important facts:\n\n"
        + (HERE.parents[1] / "docs/technical-reference.md").read_text()[:12000])
PROMPTS = (*C1_PROMPTS, LONG)


def command(engine: str, model: str, ram: int) -> list[str]:
    llama = ["-m", model, "-c", "8192", "-np", "1", "--port", str(PORT), "--cache-ram", "0"]
    if engine == "palito":
        # 2 GiB for everything that is not experts, as tandem.cpp reserves.
        return [os.environ["PALITO_BIN"], "serve", "--model", model, "--backend", "cuda",
                "--gpu-memory-limit", f"{VRAM_GIB - DESKTOP_GIB}GiB", "--ram-limit", f"{ram - 2}GiB",
                "--context", "8192", "--parallel", "1", "--port", str(PORT)]
    if engine == "llama.cpp":
        return [os.environ["LLAMA_DIR"] + "/build/bin/llama-server", *llama, "--moe-cache-fit",
                "--fit-target", str(512 + (DESKTOP_GIB + DRIVER_GIB) * 1024), "--spec-type", "draft-mtp"]
    return [os.environ["TANDEM_DIR"] + "/build/bin/tandem-server", *llama,
            "-cmoe", "--moe-cache-mib", "auto", "--moe-cache-margin-mib", str(512 + (DESKTOP_GIB + DRIVER_GIB) * 1024)]


def mem_available() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no MemAvailable")


def drop_model_cache(model: str) -> None:
    for f in Path(model).parent.glob("*Q8_0*.gguf"):
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def read_bytes(pid: int) -> int:
    return int(next(l for l in open(f"/proc/{pid}/io") if l.startswith("read_bytes")).split()[1])


class RamSampler(threading.Thread):
    def __init__(self, base: int):
        super().__init__(daemon=True)
        self.base, self.peak, self.done = base, 0, threading.Event()

    def run(self):
        while not self.done.wait(0.25):
            self.peak = max(self.peak, self.base - mem_available())


def run_cell(engine: str, model: str, ram: int, rounds: int, log_dir: Path) -> dict:
    drop_model_cache(model)
    unit = f"moe-ssd-{os.getpid()}-{time.time_ns()}"
    base = mem_available()
    log = open(log_dir / f"{engine}-{ram}g.log", "w")
    cmd = command(engine, model, ram)
    with Ballast.for_cap({"cap_mode": "ballast"}, VRAM_GIB + DESKTOP_GIB + DRIVER_GIB):
        ram_sampler = RamSampler(base)
        ram_sampler.start()
        t0 = time.time()
        proc = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", f"--unit={unit}",
                                 "-p", f"MemoryMax={ram}G", "-p", "MemorySwapMax=0", *cmd],
                                stdout=log, stderr=subprocess.STDOUT)
        rows = []
        try:
            wait_ready(f"http://127.0.0.1:{PORT}", 300, proc)
            load_s = time.time() - t0
            cg = Path("/sys/fs/cgroup" + open(f"/proc/{proc.pid}/cgroup").read().strip().split(":")[2])
            io0 = read_bytes(proc.pid)
            with PeakSampler(proc.pid) as vram:
                for r in range(rounds):
                    for name, text in PROMPTS:
                        before = read_bytes(proc.pid)
                        payload = build_payload([{"role": "user", "content": f"[{r + 1}] {text}"}],
                                                max_tokens=TOKENS, thinking=True, ignore_eos=True)
                        c = stream_chat(f"http://127.0.0.1:{PORT}", payload)
                        rows.append({"round": r + 1, "prompt": name, "ttft_s": c.ttft_s,
                                     "decode_tok_s": c.decode_tok_s, "tokens": c.completion_tokens,
                                     "prompt_tokens": c.prompt_tokens,
                                     "gb_read": (read_bytes(proc.pid) - before) / 1e9,
                                     "sha": hashlib.sha256((c.reasoning + c.content).encode()).hexdigest()[:12]})
            out = {"engine": engine, "ram_gib": ram, "vram_gib": VRAM_GIB, "cmd": cmd, "load_s": load_s,
                   "load_gb_read": io0 / 1e9, "peak_vram_mib": vram.peak_mib,
                   "cgroup_peak_gib": int((cg / "memory.peak").read_text()) / GIB}
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            ram_sampler.done.set()
    out |= {"host_ram_drop_gib": ram_sampler.peak / GIB, "rows": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ram", type=int, nargs="+", default=[16, 24, 32])
    ap.add_argument("--engines", nargs="+", default=["palito", "llama.cpp", "tandem.cpp"])
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    log_dir = Path(os.environ.get("LOG_DIR", "/tmp"))
    for i, ram in enumerate(a.ram):
        # Rotate the order so no engine always runs first.
        for engine in a.engines[i % len(a.engines):] + a.engines[:i % len(a.engines)]:
            try:
                cell = run_cell(engine, os.environ["MODEL"], ram, a.rounds, log_dir)
            except Exception as e:  # a failed cell is a result; keep measuring the others
                print(f"{engine} {ram}G FAILED: {e}", flush=True)
                continue
            with open(a.out, "a") as f:
                f.write(json.dumps(cell) + "\n")
            rows = cell["rows"]
            by = " ".join(f"{n}={statistics.median(r['decode_tok_s'] for r in rows if r['prompt'] == n):.0f}"
                          for n, _ in PROMPTS)
            print(f"{engine:10} {ram}G decode {statistics.mean(r['decode_tok_s'] for r in rows):6.1f} [{by}] "
                  f"ttft {statistics.median(r['ttft_s'] for r in rows):.2f}s read {sum(r['gb_read'] for r in rows):.0f}GB "
                  f"load {cell['load_s']:.0f}s vram {cell['peak_vram_mib']}MiB ram drop {cell['host_ram_drop_gib']:.1f} "
                  f"cgroup {cell['cgroup_peak_gib']:.1f}GiB tokens {set(r['tokens'] for r in rows)}", flush=True)


if __name__ == "__main__":
    main()
