"""Synthetic clients only. Run the real profile adapter without importing CUDA."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import pathlib
import re
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

server = Path(__file__).resolve().parents[1] / "engine-mg/serve/video_server.py"
source = server.read_text()
adapter = source[source.index("# Local, opt-in system"):source.index("def prepare6():")]


@unittest.skipUnless(os.name == "posix", "Linux ownership and permissions")
class Learning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        env = patch.dict(os.environ, MG_LEARN_DIR6=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.keys = [secrets.token_hex(16) for _ in range(2)]
        digests = [hashlib.sha256(("Bearer " + key).encode()).digest() for key in self.keys]
        self.ctx = dict(globals(), API_KEY=self.keys[0], LEGACY_DIGEST=digests[0], SECOND=digests[1],
                        effort_of=lambda _: "high")
        exec(compile(adapter, str(server), "exec"), self.ctx)
        self.observe = self.ctx["observe6"]
        self.profiles = self.ctx["profiles6"]

    def sample(self, app="oc", extra=""):
        label, names = ("OpenCode", "read edit glob grep") if app == "oc" else (
            "Hermes Agent", "terminal read_file write_file list_files")
        return dict(messages=[
            dict(role="system", content=label + " Example instructions." * 80 + extra),
            dict(role="user", content="EXCLUDED_QUESTION"),
            dict(role="assistant", content="EXCLUDED_ANSWER"),
            dict(role="tool", content="EXCLUDED_RESULT")],
            tools=[dict(type="function", function=dict(name=name, parameters={"type": "object"}))
                   for name in names.split()])

    def twice(self, body, owner=1):
        self.observe(body, owner)
        self.observe(body, owner)

    def test_repetition_is_private_and_exact(self):
        self.observe(self.sample(), 1)
        self.observe(self.sample(), 2)
        self.observe(self.sample(extra="changed"), 1)
        self.assertEqual(list(self.folder.iterdir()), [])
        for owner in (1, 2):
            for app in ("oc", "he"):
                self.twice(self.sample(app), owner)
        paths = list(self.folder.iterdir())
        self.assertEqual(len(paths), 4)
        for p in paths:
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
            self.assertNotIn("EXCLUDED", p.read_text())
        self.assertEqual([p["owner"] for p in self.profiles()], [1]*5 + [2]*5)
        self.ctx["SECOND"] = os.urandom(32)
        self.assertEqual([p["owner"] for p in self.profiles()], [1]*5)

    def test_reject_misplaced_or_modified_files(self):
        self.twice(self.sample())
        f = self.folder / "owner1-oc.json"
        other = self.folder / "owner2-oc.json"
        other.write_bytes(f.read_bytes())
        other.chmod(0o600)
        f.chmod(0o644)
        self.assertEqual(self.profiles(), [])
        f.chmod(0o600)
        f.write_bytes(f.read_bytes() + b" ")
        self.assertEqual(self.profiles(), [])
        f.unlink()
        f.symlink_to(other)
        self.assertEqual(self.profiles(), [])

    def test_decline_sensitive_or_unsupported_input(self):
        for marker in self.keys + ["<tool_result>", "\nuser: private", "password=example"]:
            self.twice(self.sample(extra=" "+marker))
        unsafe = self.sample()
        unsafe["tools"][0]["function"]["description"] = self.keys[1]
        self.twice(unsafe)
        self.twice(dict(self.sample(), tool_choice="none"))
        for owner in [True, None, 0, 3]:
            self.twice(self.sample(), owner)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_context7_round_trip(self):
        line = "- Small helpers and scripts that need only basic language features."
        for owner, sep in ((1, "\n"), (2, "\r\n")):
            body = self.sample(extra=sep + "Context7" + sep + "  " + line + sep)
            original = body["messages"][0]["content"]
            self.observe(body, owner)
            path = self.folder / f"owner{owner}-oc.json"
            self.assertFalse(path.exists())
            self.observe(body, owner)
            self.assertTrue(path.is_file(), "Context7 profile was skipped")
            self.assertEqual(body["messages"][0]["content"], original)
            self.assertEqual(json.loads(path.read_bytes().split(b"\n", 1)[1])["system"], original)
            self.assertNotIn("EXCLUDED", path.read_text())
            self.assertEqual(self.ctx["_loadprofile6"](owner, "oc")["system"], original)
        self.assertEqual([p["owner"] for p in self.profiles()], [1, 1, 2, 2])

    def test_context7_exception_is_narrow(self):
        line = "- Small helpers and scripts that need only basic language features."
        extra = "\nContext7\n" + line
        self.twice(self.sample("he", extra))
        self.twice(self.sample(extra="\n" + line))
        for suffix in (" changed", "\nBasic example123", "\nAuthorization: Basic example123",
                       "\nuser: example", "\n<tool_result>", *("\n" + key for key in self.keys)):
            with self.subTest(case=len(suffix)):
                self.twice(self.sample(extra=extra + suffix))
                self.assertEqual(list(self.folder.iterdir()), [])
        for field in ("description", "parameters"):
            body = self.sample(extra=extra)
            body["tools"][0]["function"][field] = line if field == "description" else {line: {}}
            self.twice(body)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_opt_out(self):
        os.environ.pop("MG_LEARN_DIR6")
        self.twice(self.sample())
        self.assertEqual(list(self.folder.iterdir()), [])
