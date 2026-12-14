#!/usr/bin/env python3
"""Installs a Linux CUDA bundle with install.sh and uses it as the README says.

Needs an NVIDIA GPU, so it runs locally: hosted CI runners cannot do it.

  scripts/smoke_release.py --build            package this tree, test it, record the pass
  scripts/smoke_release.py --archive X.tar.gz test an existing bundle (nothing recorded)
  --model NAME (repeatable)                   test these models instead of the defaults

A recorded pass belongs to the committed tree; .githooks/pre-push requires one
before a v* tag is pushed.
"""

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATFORM = "linux-x86_64"
# One small model per dense code path users hit first: Llama-like, and Qwen3
# (the architecture of the README's `palito run qwen3-8b`).
MODELS = ["bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M", "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"]
QUESTION = "What is the capital of France?"
ANSWER = "Paris"
MAX_TOKENS = 200
REPLY_TIMEOUT = 180
START_TIMEOUT = 180
PULL_TIMEOUT = 1800


class SmokeError(Exception):
    pass


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def committed_tree():
    """Tree hash of HEAD; refuses a dirty tree, which no commit would describe."""
    if git("status", "--porcelain"):
        raise SmokeError("uncommitted or untracked files: commit first, the pass is recorded for HEAD")
    return git("rev-parse", "HEAD^{tree}")


def record_pass(tree):
    stamps = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir")) / "palito-smoke"
    stamps.mkdir(exist_ok=True)
    (stamps / tree).write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))


def build_archive():
    subprocess.run(["bash", str(ROOT / "scripts/package.sh"), PLATFORM], check=True)
    version = re.search(r'^version = "(.*)"', (ROOT / "Cargo.toml").read_text(), re.M).group(1)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    return target / "dist" / f"palito-{version}-{PLATFORM}.tar.gz"


def install(archive, base):
    """Runs install.sh against a local copy of the release; returns (command, env)."""
    match = re.fullmatch(rf"palito-(.+)-{PLATFORM}\.tar\.gz", archive.name)
    if not match:
        raise SmokeError(f"expected palito-<version>-{PLATFORM}.tar.gz, got {archive.name}")
    version = match.group(1)
    download = base / "releases" / "download" / f"v{version}"
    tags = base / "api" / "releases" / "tags"
    home = base / "home"
    for directory in (download, tags, home):
        directory.mkdir(parents=True)
    (download / archive.name).symlink_to(archive.resolve())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (tags / f"v{version}").write_text(json.dumps(
        {"assets": [{"name": archive.name, "digest": f"sha256:{digest}"}]}))

    # A new user's environment: nothing inherited that could hide a broken bundle.
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "SHELL": "/bin/bash"}
    out = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, env={
        **env, "PALITO_VERSION": version, "PALITO_RELEASES_URL": f"file://{base}/releases",
        "PALITO_API_URL": f"file://{base}/api"})
    if out.returncode or "sha256 ok" not in out.stderr:
        raise SmokeError(f"install.sh failed:\n{out.stderr.strip()}")
    command = home / ".local/bin/palito"
    models = os.environ.get("PALITO_MODELS", str(Path.home() / ".local/share/palito/models"))
    env = {**env, "PALITO_MODELS": models}
    shown = subprocess.run([command, "--version"], env=env, capture_output=True, text=True)
    if shown.returncode or f"palito {version} " not in f"{shown.stdout.strip()} " or "cuda" not in shown.stdout:
        raise SmokeError(f"wrong --version for {version} with CUDA: {shown.stdout}{shown.stderr}")
    return command, env


def check_answer(text):
    if ANSWER not in text:
        raise SmokeError(f"no {ANSWER!r} in the reply: {text.strip()[-400:]!r}")


def check_chat(command, env, model):
    out = subprocess.run([command, "chat", "--model", model], env=env, input=QUESTION + "\n",
                         capture_output=True, text=True, errors="replace", timeout=REPLY_TIMEOUT)
    if out.returncode:
        raise SmokeError(f"exit {out.returncode}: {out.stderr.strip()[-400:]}")
    check_answer(out.stdout)


def ask(port):
    body = json.dumps({"messages": [{"role": "user", "content": QUESTION}],
                       "max_tokens": MAX_TOKENS, "temperature": 0}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=REPLY_TIMEOUT) as response:
            message = json.load(response)["choices"][0]["message"]
    except urllib.error.HTTPError as error:
        raise SmokeError(f"HTTP {error.code}: {error.read().decode(errors='replace')[:400]}") from error
    check_answer((message.get("reasoning_content") or "") + (message.get("content") or ""))


def wait_ready(server, port, log):
    deadline = time.monotonic() + START_TIMEOUT
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SmokeError(f"server exited: {log.read_text(errors='replace')[-400:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except OSError:
            time.sleep(0.3)
    raise SmokeError(f"server not ready in {START_TIMEOUT} s")


def check_serve(command, env, model, slots):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = Path(env["HOME"]) / "serve.log"
    with log.open("w") as output:
        server = subprocess.Popen([command, "serve", "--model", model, "--parallel", str(slots),
                                   "--port", str(port)], env=env, stdout=output, stderr=output)
    try:
        wait_ready(server, port, log)
        # Twice in a row (slot reuse), then every slot at once.
        ask(port)
        ask(port)
        if slots > 1:
            with ThreadPoolExecutor(slots) as pool:
                list(pool.map(ask, [port] * slots))
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def smoke(archive, models):
    """Runs every check, even after a failure; returns the number that failed."""
    with tempfile.TemporaryDirectory(prefix="palito-smoke-") as directory:
        command, env = install(archive, Path(directory))
        print(f"ok    install.sh: {archive.name}", flush=True)
        failures = 0
        for model in models:
            pull = subprocess.run([command, "pull", "--quiet", model], env=env,
                                  capture_output=True, text=True, timeout=PULL_TIMEOUT)
            if pull.returncode:
                raise SmokeError(f"pull {model}: {pull.stderr.strip()}")
            checks = [("chat", lambda: check_chat(command, env, model))] + [
                (f"serve --parallel {n}", lambda n=n: check_serve(command, env, model, n)) for n in (1, 2)]
            for label, check in checks:
                try:
                    check()
                    print(f"ok    {model}: {label}", flush=True)
                except (SmokeError, OSError, subprocess.TimeoutExpired) as error:
                    failures += 1
                    print(f"FAIL  {model}: {label}\n      {error}", flush=True)
        return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--build", action="store_true")
    source.add_argument("--archive", type=Path)
    parser.add_argument("--model", action="append")
    args = parser.parse_args()
    if args.build and args.model:
        parser.error("--build records a pass, so it always tests the default models")
    try:
        tree = committed_tree() if args.build else None
        failures = smoke(build_archive() if args.build else args.archive, args.model or MODELS)
        if failures:
            raise SmokeError(f"{failures} check(s) failed")
        if args.build:
            if committed_tree() != tree:
                raise SmokeError("HEAD changed during the test; run it again")
            record_pass(tree)
    except (SmokeError, OSError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
