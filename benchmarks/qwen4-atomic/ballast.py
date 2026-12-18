#!/usr/bin/env python3
"""Hold VRAM so an engine that sizes itself by free VRAM sees only the cap.

Usage: ballast.py MIB [--gpu N]. Allocates MIB MiB with the CUDA driver API,
prints READY, and holds it until stdin closes or the process gets SIGTERM/SIGINT.
This is the "hard VRAM pin" of the original post for engines with no cap flag.
"""

from __future__ import annotations

import argparse
import ctypes
import signal
import sys

CHUNK_MIB = 256


def check(code: int, what: str) -> None:
    if code != 0:
        raise SystemExit(f"ballast: {what} failed with CUDA error {code}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mib", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    if args.mib <= 0:
        print("READY 0", flush=True)
        sys.stdin.read()
        return 0
    cuda = ctypes.CDLL("libcuda.so.1")
    check(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    check(cuda.cuDeviceGet(ctypes.byref(dev), args.gpu), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    check(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    held = []
    left = args.mib
    while left > 0:
        size = min(CHUNK_MIB, left) << 20
        ptr = ctypes.c_uint64()
        check(cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(size)), "cuMemAlloc")
        check(cuda.cuMemsetD8_v2(ptr, ctypes.c_ubyte(0), ctypes.c_size_t(size)), "cuMemset")
        held.append(ptr)
        left -= size >> 20
    check(cuda.cuCtxSynchronize(), "cuCtxSynchronize")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"READY {args.mib}", flush=True)
    try:
        sys.stdin.read()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
