"""Offline tests for the public installer and local client. No model files required."""
import contextlib
import hashlib
import importlib.util
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch


def module():
    spec = importlib.util.spec_from_file_location("triad", Path(__file__).resolve().parents[1] / "tools/triad.py")
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class QuickStart(unittest.TestCase):
    def setUp(self):
        self.t = module()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = self.t.HOME = Path(temp.name)
        self.t.AUTH = self.root / "keys"
        self.t.BUNDLE = self.root / self.t.RUNTIME
        self.out = io.StringIO()
        redirect = contextlib.redirect_stdout(self.out)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        self.data = b"GGUF" + bytes(range(32))
        self.t.WEIGHTS = {"test.gguf": (len(self.data), hashlib.sha256(self.data).hexdigest())}

    def test_compiler_wait_and_timeout(self):
        with patch.object(self.t.time, "sleep") as sleep:
            with patch.object(self.t, "available_gib", side_effect=[28, 28.9, 29]):
                self.t.compiler_ready()
            self.assertEqual(sleep.call_count, 2)
            with patch.object(self.t, "available_gib", return_value=28):
                with self.assertRaisesRegex(self.t.Problem, "cached"):
                    self.t.compiler_ready()

    def test_resume_and_reuse(self):
        def finish(*args):
            self.assertIn("-C", args)
            partial = Path(args[-2])
            self.assertEqual(partial.read_bytes(), self.data[:5])
            with partial.open("ab") as f:
                f.write(self.data[5:])

        (self.root / "test.gguf.part").write_bytes(self.data[:5])
        with patch.object(self.t, "run", side_effect=finish) as curl:
            self.t.models(self.root, fetch=True)
            self.t.models(self.root, fetch=True)
            self.t.models(self.root, verify=True)
            self.assertEqual(curl.call_count, 1)
        self.assertFalse((self.root / "test.gguf.part").exists())

    def test_corrupt_download_never_published(self):
        (self.root / "test.gguf.part").write_bytes(self.data[::-1])
        with self.assertRaisesRegex(self.t.Problem, "verification failed"):
            self.t.models(self.root, fetch=True)
        self.assertFalse((self.root / "test.gguf").exists())

    def test_existing_file_untouched(self):
        path = self.root / "test.gguf"
        path.write_bytes(b"keep this file")
        with self.assertRaisesRegex(self.t.Problem, "mismatch"):
            self.t.models(self.root, fetch=True)
        self.assertEqual(path.read_bytes(), b"keep this file")

    def test_incomplete_bundle_and_tamper(self):
        folder = self.t.BUNDLE
        with self.assertRaisesRegex(self.t.Problem, "build"):
            self.t.verify_bundle()
        folder.mkdir()
        f = folder / "lib.so"
        f.write_bytes(b"original")
        (folder / "files.json").write_text(json.dumps(self.t.inventory(folder)))
        f.write_bytes(b"changed")
        with self.assertRaisesRegex(self.t.Problem, "changed"):
            self.t.prepare()

    def test_keys_are_private_distinct_and_stable(self):
        a, b = self.t.credentials(True)
        self.assertNotEqual(a, b)
        self.assertTrue((a, b) == self.t.credentials(True))
        for key in (a, b):
            self.assertTrue(key not in self.out.getvalue())
        for file in self.t.AUTH.iterdir():
            self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        (self.t.AUTH / "owner1.key").chmod(0o644)
        with self.assertRaisesRegex(self.t.Problem, "permissions"):
            self.t.credentials(True)

    def test_reject_mismatched_pair_or_partial_state(self):
        self.t.credentials(True)
        digest = self.t.AUTH / "owner2.digest"
        digest.write_text("0" * 64)
        with self.assertRaisesRegex(self.t.Problem, "identities"):
            self.t.credentials(True)
        digest.unlink()
        with self.assertRaisesRegex(self.t.Problem, "Missing"):
            self.t.credentials(True)
        self.assertFalse(digest.exists())

    def test_stopped_service(self):
        with self.t.lock("serve.lock"):
            with self.assertRaisesRegex(self.t.Problem, "Another"):
                with self.t.lock("serve.lock"):
                    self.fail("duplicate server")
        with self.assertRaisesRegex(self.t.Problem, "stopped"):
            self.t.client()

    def test_loopback_clients(self):
        keys = self.t.credentials(True)
        seen = []
        model = self.t.MODEL

        class API(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, code, body):
                self.send_response(code)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                if self.path == "/health":
                    return self.send(200, {"status": "ok"})
                auth = self.headers.get("Authorization")
                for i, key in enumerate(keys, start=1):
                    if auth == "Bearer " + key:
                        seen.append(i)
                        return self.send(200, {"data": [{"id": model}]})
                self.send(401, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if (self.path != "/v1/chat/completions" or body["model"] != model
                        or self.headers.get("Authorization") != "Bearer " + keys[1]):
                    return self.send(403, {})
                self.send(200, {"choices": [{"message": {"content": "hello"}}]})

        with HTTPServer(("127.0.0.1", 0), API) as server, self.t.lock("serve.lock") as handle:
            handle.write(str(server.server_port))
            handle.flush()
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                self.t.client()
                self.t.client("ping", owner=2)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(seen, [1, 2])
        self.assertIn("hello", self.out.getvalue())
        self.assertFalse(any(key in self.out.getvalue() for key in keys))
