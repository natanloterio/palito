"""Tests for scripts/smoke_release.py and .githooks/pre-push; no GPU or network."""

import io
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import smoke_release

ROOT = Path(__file__).resolve().parent.parent
NAME = "palito-9.8.7-linux-x86_64"
FAKE = r'''#!/usr/bin/python3
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
slots = args[args.index("--parallel") + 1] if "--parallel" in args else "0"
reply = "garbage" if slots == "BAD_SLOTS" else "It is Paris."
class Handler(BaseHTTPRequestHandler):
    def send(self, body):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(body).encode())
    def do_GET(self): self.send({})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send({"choices": [{"message": {"content": reply}}]})
    def log_message(self, *a): pass
if args[0] == "--version": print("palito 9.8.7 (backends: cpu, cuda)")
elif args[0] == "chat": print(reply)
elif args[0] == "serve":
    HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
'''


class SmokeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Path(directory.name) / f"{NAME}.tar.gz"

    def bundle(self, member, bad_slots="none"):
        script = FAKE.replace("BAD_SLOTS", bad_slots).encode()
        with tarfile.open(self.archive, "w:gz") as tar:
            info = tarfile.TarInfo(member)
            info.size, info.mode = len(script), 0o755
            tar.addfile(info, io.BytesIO(script))

    def test_good_bundle_passes(self):
        self.bundle(f"{NAME}/palito")
        self.assertEqual(smoke_release.smoke(self.archive, ["m"]), 0)

    def test_garbage_only_with_two_slots_fails(self):
        self.bundle(f"{NAME}/palito", bad_slots="2")
        self.assertEqual(smoke_release.smoke(self.archive, ["m"]), 1)

    def test_archive_without_the_bundle_folder_fails(self):
        # v0.20.0 was published like this and cannot be installed.
        self.bundle("palito")
        with self.assertRaisesRegex(smoke_release.SmokeError, "unexpected archive layout"):
            smoke_release.smoke(self.archive, ["m"])


class HookTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repo = Path(directory.name) / "repo"
        remote = Path(directory.name) / "remote.git"
        # A hook that runs these tests must not leak its repository into them.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        for args in (["init", "-q", "--bare", remote], ["init", "-q", "-b", "master", self.repo]):
            subprocess.run(["git", *args], check=True, env=self.env)
        for args in (["config", "core.hooksPath", ROOT / ".githooks"], ["config", "user.name", "t"],
                     ["config", "user.email", "t@example.com"], ["config", "commit.gpgsign", "false"],
                     ["remote", "add", "origin", remote], ["commit", "-q", "--allow-empty", "-m", "x"],
                     ["tag", "-a", "v1.2.3", "-m", "x"]):
            self.assertEqual(self.git(*args).returncode, 0)

    def git(self, *args):
        return subprocess.run(["git", "-C", self.repo, *args], env=self.env, capture_output=True, text=True)

    def test_branch_is_not_checked(self):
        self.assertEqual(self.git("push", "origin", "master").returncode, 0)

    def test_tag_needs_a_recorded_pass(self):
        refused = self.git("push", "origin", "v1.2.3")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("no passing GPU smoke test", refused.stderr)
        with mock.patch.object(smoke_release, "ROOT", self.repo), mock.patch.dict(os.environ, self.env, clear=True):
            smoke_release.record_pass(smoke_release.committed_tree())
        self.assertEqual(self.git("push", "origin", "v1.2.3").returncode, 0)
        self.assertEqual(self.git("push", "origin", ":v1.2.3").returncode, 0)


if __name__ == "__main__":
    unittest.main()
