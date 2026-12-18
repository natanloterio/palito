#!/usr/bin/env python3
"""Start Atomic Engine's OpenAI-compatible HTTP server on a local GGUF.

Writes the strata engine config the server expects (exe, args, tokenizer,
lib_dirs) and runs the checkout's terminal/serve/server.py with its venv, so
the harness can treat Atomic like any other `serve` command.

The Atomic install is ATOMIC_DIR (default /media/loterio/workspace/opt/atomic-engine-r5):
  bin/strata-poly        the release binary (with its CUDA libraries)
  src/                   the atomic-engine checkout at the release's source revision
  venv/                  Python with src/terminal/requirements.txt
  packs/<name>/tokenizer the tokenizer extracted from the GGUF (tools/strata_tokenizer.py)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_DIR = "/media/loterio/workspace/opt/atomic-engine-r5"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", required=True, help="name of the tokenizer pack under packs/")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--draft", choices=["auto", "off"], default="auto",
                    help="auto: the engine's default (embedded MTP on CUDA); off: --no-draft")
    ap.add_argument("--max-queue", type=int, default=64)
    args = ap.parse_args()

    root = Path(os.environ.get("ATOMIC_DIR", DEFAULT_DIR))
    exe = root / "bin" / "strata-poly"
    tokenizer = root / "packs" / args.pack / "tokenizer"
    server = root / "src" / "terminal" / "serve" / "server.py"
    python = root / "venv" / "bin" / "python"
    for path in (exe, tokenizer, server, python):
        if not path.exists():
            raise SystemExit(f"atomic_serve: missing {path}")

    engine_args = ["--model", args.model, "--max-context", str(args.context), "--ple-io", "auto"]
    if args.draft == "off":
        engine_args.append("--no-draft")
    cfg = {
        "exe": str(exe),
        "args": engine_args,
        "cwd": str(root / "bin"),
        "tokenizer": str(tokenizer),
        "model_name": Path(args.model).name.split("-0000")[0],
        "lib_dirs": [str(root / "bin")],
    }
    fd, cfg_path = tempfile.mkstemp(prefix="atomic-", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"atomic_serve: config {cfg_path}: {json.dumps(cfg)}", flush=True)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(root / "bin") + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    cmd = [str(python), str(server), "--engine", "strata", "--config", cfg_path,
           "--host", args.host, "--port", str(args.port), "--max-queue", str(args.max_queue)]
    os.execve(str(python), cmd, env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
