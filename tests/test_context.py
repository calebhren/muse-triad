"""Run the public context selector through both launchers without loading CUDA."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ContextProfile(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("triad", ROOT / "tools/triad.py")
        self.t = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.t)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        self.t.HOME = self.t.AUTH = self.t.BUNDLE = home
        self.t.ROOT = home / "extracted"  # An extracted release has no source tree.
        app = home / "app"
        app.mkdir()
        self.app = app
        shutil.copy(ROOT / "release/candidate.sh", app)
        (app / "candidate.sh").chmod(0o700)
        for f in ["owner1.key", "owner2.digest"]:
            (home / f).write_text("fixture")
        self.worker = home / "worker"
        self.worker.write_text("""#!/bin/bash
set -eu
[[ "$MG_CHUNK" == 1024 && "$MG_SPLIT_VISION" == 1 ]]
printf '%s\\n' "$@"
""")
        self.worker.chmod(0o700)
        (app / "video_server.py").write_text("fixture")
        digest = hashlib.sha256(b"fixture").hexdigest()
        (app / "SHA256SUMS").write_text(f"{digest}  video_server.py\n")

    def launch(self, flags):
        # Run the real CLI, context dispatch and shell. Substitute only the host,
        # fixture paths, executable validation and final test process.
        class Done(Exception):
            pass

        def execute(exe, argv, env):
            self.child_env = env.copy()
            self.output = subprocess.check_output(argv, executable=exe, env=env, text=True, stderr=subprocess.PIPE)
            raise Done()

        with patch("sys.argv", ["triad", "serve"] + flags), \
             patch.dict(os.environ, {"MG_OWNER_MIB": "0", "TRIAD_PORT": "15455"}), \
             patch.object(self.t, "prepare", return_value=self.worker), \
             patch.object(self.t, "run"), patch.object(self.t, "credentials"), \
             patch.object(self.t, "models"), patch.object(self.t, "host_checks") as host, \
             patch.object(self.t.socket, "socket"), patch.object(os, "execve", execute), \
             patch.object(self.t, "say"), patch.object(os, "umask"), self.assertRaises(Done):
            self.t.main()
        argv = self.output.splitlines()
        self.assertEqual(argv[argv.index("--vis-max-tokens") + 1], "512")
        self.assertEqual(argv[argv.index("--engine") + 1], str(self.app / "flow-auto"))
        return argv[argv.index("-c") + 1], host.call_args.args[-1]

    def test_default(self):
        self.assertEqual(self.launch([]), ("917504", "896k"))

    def test_profile_consent(self):
        with patch.dict(os.environ, {"MG_LEARN_DIR6": "/ignored"}):
            self.launch([])
            self.assertNotIn("MG_LEARN_DIR6", self.child_env)
            self.launch(["--learn-profiles"])
            directory = Path(self.child_env["MG_LEARN_DIR6"])
            self.assertEqual(directory, self.t.HOME / "profiles")
            self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
            self.assertEqual(self.child_env["MG_PREP6"], "1")

    def test_million_with_extracted_bundle(self):
        self.assertEqual(self.launch(["--context", "1m"]), ("1048576", "1m"))

    def test_integrity_checked_before_exec(self):
        (self.app / "video_server.py").write_text("changed")
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch(["--context", "1m"])

    def test_million_requires_room_on_every_card(self):
        t = self.t
        t.CUDA = self.app
        (self.app / "lib64").mkdir()
        (self.app / "lib64/libcublas.so.12").touch()
        good = "Tesla P100, 16384, 16200, 150\n"
        low = "Tesla P100, 16384, 16199, 150\n"
        with patch.object(t.platform, "system", return_value="Linux"), \
             patch.object(t.platform, "machine", return_value="x86_64"), \
             patch.object(t.sys, "version_info", (3, 12, 0)), \
             patch.object(t.importlib.util, "find_spec", return_value=True), \
             patch.object(Path, "read_text", return_value="avx2 f16c bmi2 fma"), \
             patch.object(t.shutil, "which", return_value=True), \
             patch.object(t, "say"), patch.object(t.subprocess, "check_output") as inventory:
            inventory.return_value = good * 3
            t.host_checks(False, "1m")
            for index in range(3):
                inventory.return_value = good * index + low + good * (2 - index)
                with self.assertRaisesRegex(t.Problem, "16200"):
                    t.host_checks(False, "1m")
                t.host_checks(False)
