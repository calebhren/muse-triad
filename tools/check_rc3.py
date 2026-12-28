"""Check a local Duet Quick RC3 build on Linux. No GPU or network access."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

EXEC = {"candidate.sh", "owner-park.sh", "flow-auto", "burst-auto",
        "burst-eval", "burstflow", "muse_tok", "vis3"}
MODELS = ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
          "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
          "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")


def package(base):
    index = base / "SHA256SUMS"
    if index.is_symlink() or not index.is_file():
        sys.exit("Missing regular SHA256SUMS file")
    raw = index.read_bytes()
    required = EXEC | {"video_server.py", "decoder.py", "RC3.md", "LICENSE", "NOTICE.md"}
    entries = [line.split("  ", 1) for line in raw.decode().splitlines()]
    if len(entries) != len(required) or {row[-1] for row in entries} != required:
        sys.exit("Unexpected RC3 package inventory")
    for expected, name in entries:
        path = base / name
        if path.is_symlink() or not path.is_file() or (
                hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            sys.exit("Incorrect or missing RC3 file " + name)
        if name in EXEC and not os.access(path, os.X_OK):
            sys.exit("Missing execute permission on " + name)
    print("Verified RC3 package and executable permissions")


def runtime(base):
    errors = []
    env = os.environ
    for key in ("MG_RUNTIME", "MODEL_DIR", "SERVE_PYTHON", "MG_API_KEY_FILE", "MG_PRIVATE_DIGEST"):
        if not Path(env.get(key, "")).is_absolute():
            errors.append(key + " needs an absolute path")
    if errors:
        sys.exit("\n".join(errors))
    port = env.get("LOOPBACK_PORT", "")
    if not (port.isascii() and port.isdecimal() and 4 <= len(port) <= 5
            and port[0] != "0" and int(port) <= 65535):
        errors.append("LOOPBACK_PORT is invalid")
    if env.get("MG_READ_POWER"):
        errors.append("Unset MG_READ_POWER")
    if env.get("MG_OWNER_MIB", "") not in ("", "0", "800", "1024", "1280", "1536", "2048", "2560", "3072"):
        errors.append("Invalid MG_OWNER_MIB")
    for key in ("MG_API_KEY_FILE", "MG_PRIVATE_DIGEST"):
        path = Path(env[key])
        if path.is_symlink() or not path.is_file() or not os.access(path, os.R_OK):
            errors.append(key + " must point to a readable regular file")
            continue
        meta = path.stat()
        if not meta.st_size or meta.st_mode & 0o077 or meta.st_uid != os.getuid():
            errors.append(key + " should be nonempty and private to the serving account")
    for name in MODELS:
        path = Path(env["MODEL_DIR"]) / name
        if not path.is_file() or not os.access(path, os.R_OK) or not path.stat().st_size:
            errors.append("Missing or unreadable " + name)
    for folder, names in (("lib", ("libllama.so.1",)),
                          ("lib-cuda", ("libmtmd.so.1", "libllama.so.1", "libggml-base.so.1"))):
        for name in names:
            if not (Path(env["MG_RUNTIME"]) / folder / name).is_file():
                errors.append("Check MG_RUNTIME/" + folder + "/" + name)
    # Import only the locally installed dependencies, never the serving code.
    probe = ("import sys, gguf, jinja2.sandbox; sys.path.insert(0,sys.argv[1]); "
             "import av; from PIL import Image")
    try:
        subprocess.run([env["SERVE_PYTHON"], "-I", "-B", "-c", probe, str(base / "deps")],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env={"PATH": os.defpath}, timeout=25)
    except (OSError, subprocess.SubprocessError):
        errors.append("Check SERVE_PYTHON and isolated imports of gguf, Jinja2, av and Pillow")
    if errors:
        sys.exit("\n".join(errors))
    print("Local prerequisites found. No credential contents, model hashes, GPU readiness, "
          "peer access or actual serving behavior checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="locally built duet-quick-rc3 directory")
    parser.add_argument("--runtime", action="store_true", help="also check paths and Python imports as the service user")
    args = parser.parse_args()
    root = args.directory.resolve()
    package(root)
    if args.runtime:
        runtime(root)
