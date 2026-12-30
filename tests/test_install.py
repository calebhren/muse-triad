"""Offline checks for the pinned RC7 archive layout and local install path."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch


class ReleaseInstall(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("triad", Path(__file__).resolve().parents[1] / "tools/triad.py")
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / self.cli.ARCHIVE
        self.out = self.root / "extracted"

    def fixture(self, name="native/test", kind=tarfile.REGTYPE):
        with tarfile.open(self.archive, "w:gz") as archive:
            item = tarfile.TarInfo(self.cli.PREFIX + "/" + name)
            item.type = kind
            if kind == tarfile.REGTYPE:
                item.size = 4
            else:
                item.linkname = "/tmp"
            archive.addfile(item, io.BytesIO(b"test"))
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def test_patch_uses_a_separate_runtime_and_matching_pin(self):
        cli = self.cli
        self.assertNotIn(cli.BUNDLE, (cli.HOME / "rc6", cli.HOME / "rc6.1"))
        self.assertEqual(cli.BUNDLE.name, cli.RUNTIME)
        self.assertEqual((cli.ROOT / "tools/rc7.sha256").read_text().split()[1], cli.ARCHIVE)

    def test_valid(self):
        self.cli.unpack_release(self.archive, self.out, self.fixture())
        self.assertEqual((self.out / self.cli.PREFIX / "native/test").read_bytes(), b"test")

    def test_incorrect_digest(self):
        self.fixture()
        with self.assertRaisesRegex(self.cli.Problem, "checksum"):
            self.cli.unpack_release(self.archive, self.out, "f" * 64)
        self.assertFalse(self.out.exists())

    def test_reject_escape_or_link(self):
        with self.assertRaisesRegex(self.cli.Problem, "layout"):
            self.cli.unpack_release(self.archive, self.out, self.fixture("../outside"))
        with self.assertRaisesRegex(self.cli.Problem, "layout"):
            self.cli.unpack_release(self.archive, self.out, self.fixture(kind=tarfile.SYMTYPE))
        self.assertFalse(self.out.exists())

    def test_dependency_failure_preserves_state(self):
        cli = self.cli
        cli.HOME = self.root
        cli.ROOT = self.root / "source"
        cli.BUNDLE = self.root / cli.RUNTIME
        native = cli.ROOT / "native"
        native.mkdir(parents=True)
        (native / "files.json").write_text(json.dumps({}))
        with patch.object(cli.venv, "create"), patch.object(cli, "say"), \
                patch.object(cli, "run", side_effect=[None, OSError("offline")]):
            with self.assertRaisesRegex(OSError, "offline"):
                cli.install()
        self.assertFalse(cli.BUNDLE.exists())
        self.assertEqual(list(self.root.iterdir()), [cli.ROOT])

    def test_wheel_pins_match_source_build(self):
        tools = self.cli.ROOT / "tools"
        def lines(name):
            return [s for s in (tools / name).read_text().splitlines() if s and not s.startswith("#")]
        pins = lines("runtime.lock")
        self.assertEqual(lines("requirements.txt"), [s.split()[0] for s in pins])
        for line in pins:
            self.assertRegex(line, r"^\S+ --hash=sha256:[a-f0-9]{64}$")
