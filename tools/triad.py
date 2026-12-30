"""Build and serve Muse Triad locally. Requires Python 3.12 on Linux."""
import argparse
import contextlib
import fcntl
import hashlib
import http.client
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import venv

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("TRIAD_HOME", Path.home() / ".local/share/muse-triad")).expanduser().absolute()
CUDA = Path("/usr/local/cuda-12.9")
RUNTIME = "rc6.1"
BUNDLE = HOME / RUNTIME
AUTH = HOME / "keys"
MODEL = "muse-glimmer-1.5"
SOURCE = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF"
REV = "916bf4e6737f6e99751310a7d4c569f21da516aa"
# Byte lengths and LFS SHA-256 values from the pinned public model repository.
WEIGHTS = {
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf":
        (15686273440, "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),
    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf":
        (1883980192, "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"),
    "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf":
        (1664293760, "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"),
}


class Problem(Exception):
    """An actionable setup or runtime error."""


def say(text):
    print(text, flush=True)


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = path.lstat()
    if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        raise Problem(f"Use a private directory owned by this account (mode 700) for {path}.")


@contextlib.contextmanager
def lock(name):
    if HOME.resolve().is_relative_to(ROOT):
        raise Problem("Choose a TRIAD_HOME outside the checkout to keep build files and keys private.")
    private_dir(HOME)
    with (HOME / name).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Problem("Another Triad operation is active in this directory.") from None
        yield handle


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def models(folder, *, fetch=False, verify=False):
    if fetch:
        say(f"Downloading the three INT4 files from {SOURCE} (19.23 GB total).")
        folder.mkdir(parents=True, exist_ok=True)
    for name, (size, checksum) in WEIGHTS.items():
        path = folder / name
        if fetch and not path.exists():
            partial = path.with_suffix(".gguf.part")
            if path.is_symlink() or partial.is_symlink():
                raise Problem(f"Cannot download through a symlink for {name}.")
            have = partial.stat().st_size if partial.exists() else 0
            if have < size:
                if shutil.disk_usage(folder).free < size - have:
                    raise Problem(f"Insufficient disk space for {name}.")
                say(f"Downloading {name}")
                run("curl", "-q", "--proto", "=https", "-fL", "--retry", "3",
                    "--progress-bar", "-C", "-", "-o", partial, f"{SOURCE}/resolve/{REV}/{name}")
            if partial.stat().st_size != size or digest(partial) != checksum:
                raise Problem(f"Download verification failed. Move {partial} aside before retrying.")
            # Never overwrite a file that appeared while curl was running.
            os.link(partial, path)
            partial.unlink()
        elif not path.is_file():
            raise Problem(f"Missing {path}. Use ./triad download or pass the directory holding all three files.")
        elif path.stat().st_size != size or ((verify or fetch) and digest(path) != checksum):
            raise Problem(f"Size or checksum mismatch for {name}. Check the pinned model revision in SETUP.md.")
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise Problem(f"Missing GGUF header in {name}.")
        say(f"  OK  {name}")


def available_gib():
    return int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20


def compiler_ready():
    # WSL can take minutes to return memory after building the CUDA dependencies.
    for count in range(61):
        available = available_gib()
        if available >= 29:
            return
        if count == 60:
            raise Problem("The compiler needs 29 GiB available. Free memory and rerun ./triad build. "
                          "The dependency builds are cached.")
        if count % 6 == 0:
            say(f"Waiting for 29 GiB available before compiling the engine ({available:.1f} GiB now).")
        time.sleep(5)


def host_checks(build_host, context="896k"):
    problems = []
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        problems.append("Use Linux x86-64. Ubuntu 24.04 is the tested platform.")
    if sys.version_info[:2] != (3, 12) or importlib.util.find_spec("ensurepip") is None:
        problems.append("Install Python 3.12 and python3.12-venv.")
    if not (CUDA / "lib64/libcublas.so.12").is_file():
        problems.append(f"Install CUDA Toolkit 12.9 at {CUDA}.")
    tools = ["bash", "sha256sum", "curl"]
    if build_host:
        tools += ["git", "cmake", "make", "gcc-13", "g++-13", "g++", "nm", "awk", "pkill"]
        for name in ["bin/nvcc", "bin/nvdisasm", "bin/cuobjdump", "lib64/stubs/libcuda.so"]:
            if not (CUDA / name).is_file():
                problems.append(f"Missing {CUDA / name}. Install the full toolkit.")
        for folder in (HOME, ROOT):
            if not re.fullmatch(r"[/A-Za-z0-9_.+-]+", str(folder)):
                problems.append("Use simple paths without spaces for the checkout and TRIAD_HOME.")
        available = available_gib()
        if available < 29:
            problems.append(f"Build needs 29 GiB available, found {available:.1f}. See the two-machine setup.")
    else:
        tools += ["nvidia-smi"]
        flags = set(Path("/proc/cpuinfo").read_text().split())
        for flag in ("avx2", "f16c", "bmi2", "fma"):
            if flag not in flags:
                problems.append(f"Serving CPU lacks {flag}.")
    for name in tools:
        if not shutil.which(name):
            problems.append(f"Missing {name}. See the Ubuntu packages in SETUP.md.")
    if problems:
        raise Problem("\n".join(problems))
    if not build_host:
        cards = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,power.limit",
             "--format=csv,noheader,nounits"], text=True, timeout=15).splitlines()
        if len(cards) != 3:
            raise Problem(f"Found {len(cards)} GPUs. The supplied launch profile expects exactly three P100s.")
        for card in cards:
            name, total, free, power = (v.strip() for v in card.split(","))
            say(f"  {name}   {free}/{total} MiB free   power setting {power} W")
            if "P100" not in name or not total.isdigit() or int(total) < 15000:
                raise Problem("The supplied launch profile requires three 16 GiB Tesla P100s.")
            required = 16200 if context == "1m" else 13500
            if not free.isdigit() or int(free) < required:
                raise Problem(f"The {context.upper()} profile needs at least {required} MiB free on each GPU. "
                              "Check nvidia-smi.")
        say("Check cooling, power limits and PCIe peer access before serving. These settings are unchanged.")
    say("Build prerequisites found." if build_host else "Serving host inventory checked.")


def inventory(root):
    """Record relative paths only. This catches incomplete copies, not malicious bundles."""
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p != root / "files.json" and "__pycache__" not in p.parts}


def verify_bundle():
    index = BUNDLE / "files.json"
    if not index.is_file():
        raise Problem("No complete RC6.1 runtime. Run ./triad install or ./triad build first.")
    if inventory(BUNDLE) != json.loads(index.read_text()):
        raise Problem("Runtime files changed or missing. Copy a clean bundle or rebuild under a new TRIAD_HOME.")
    run(sys.executable, "-IB", ROOT / "tools/check_rc6.py", BUNDLE / "app")


PREFIX = f"muse-triad-{RUNTIME}"
ARCHIVE = f"{PREFIX}-linux-x86_64-sm60.tar.gz"
RELEASE = "https://github.com/calebhren/muse-triad/releases/download/rc6"


def unpack_release(archive, destination, expected):
    """Only unpack the pinned Linux release, never arbitrary links or special files."""
    if not re.fullmatch("[0-9a-f]{64}", expected) or digest(archive) != expected:
        raise Problem("Release checksum mismatch. No files were installed. Check the current release notes.")
    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()
        names = set()
        for item in members:
            path = Path(item.name)
            if (not item.isfile() or not path.parts or path.parts[0] != PREFIX
                    or ".." in path.parts or path in names or item.size < 0):
                raise Problem("Unexpected release archive layout.")
            names.add(path)
        package.extractall(destination, members=members, filter="data")


def install():
    if BUNDLE.exists():
        verify_bundle()
        say("Keeping the existing RC6.1 runtime. Use a new TRIAD_HOME to install another copy.")
        return
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        raise Problem("Use Python 3.12 on Ubuntu 24.04 x86-64 for the prebuilt runtime.")
    if importlib.util.find_spec("ensurepip") is None:
        raise Problem("Install python3.12-venv and retry ./triad install.")
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        work = Path(tmp)
        native = ROOT / "native"
        if not native.is_dir():
            pin = (ROOT / "tools/rc6.sha256").read_text().split()
            if len(pin) != 2 or pin[1] != ARCHIVE:
                raise Problem("Missing or invalid release pin. Use a current checkout.")
            say("Downloading the prebuilt Pascal runtime from GitHub")
            archive = work / ARCHIVE
            run("curl", "-q", "--proto", "=https", "-fL", "--retry", "3", "--progress-bar",
                "-o", archive, f"{RELEASE}/{ARCHIVE}")
            unpack_release(archive, work, pin[0])
            native = work / PREFIX / "native"
        if (not (native / "files.json").is_file()
                or any(p.is_symlink() for p in native.rglob("*"))
                or inventory(native) != json.loads((native / "files.json").read_text())):
            raise Problem("The native runtime is incomplete or damaged. Download the release again.")
        staged = work / RUNTIME
        shutil.copytree(native, staged)
        run(sys.executable, "-IB", ROOT / "tools/check_rc6.py", staged / "app")
        say("Fetching precompiled Python packages from PyPI and checking their hashes")
        venv.create(work / "fetch", with_pip=True)
        run(work / "fetch/bin/python", "-Im", "pip", "--isolated", "--disable-pip-version-check",
            "download", "--only-binary=:all:", "--no-deps", "--require-hashes",
            "--index-url", "https://pypi.org/simple", "--quiet", "--dest", staged / "wheels",
            "-r", ROOT / "tools/runtime.lock")
        (staged / "files.json").write_text(json.dumps(inventory(staged), indent=2) + "\n")
        staged.rename(BUNDLE)
    say(f"Installed RC6.1 at {BUNDLE}. Reuse this directory for offline setup on a matching server.")


def build(jobs):
    if BUNDLE.exists():
        verify_bundle()
        say(f"Reusing the verified RC6.1 build at {BUNDLE}. Use a new TRIAD_HOME to rebuild.")
        return
    if not (ROOT / "tools/build_runtime.sh").is_file():
        raise Problem("Use ./triad install here. Building from source requires the Git checkout.")
    host_checks(True)
    cache = HOME / "cache"
    ll = cache / "llama.cpp"
    env = dict(os.environ, CUDA_HOME=str(CUDA), LLAMA_CPP=str(ll), CXX="g++-13",
               PY=sys.executable, TMPDIR="/tmp", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    for name in ("PYTHONOPTIMIZE", "MG_SASSFIX_KERNELS", "PYTHONPATH", "CUDACXX"):
        env.pop(name, None)
    if "WSL_DISTRO_NAME" in env:
        # Avoid traversing Windows directories when CMake probes the Linux toolchain.
        env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep)
                                     if not re.match(r"^/mnt/[a-z]/", p))
    log = HOME / "build.log"
    say(f"Detailed progress in {log}")
    with log.open("w") as out, tempfile.TemporaryDirectory(dir=HOME) as tmp:
        staging = Path(tmp) / RUNTIME
        staging.mkdir()

        def step(label, *command):
            say(label)
            try:
                run(*command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError:
                for detail in Path(tmp).glob(".rc6-build.*/burstflow.log"):
                    with detail.open() as src:
                        shutil.copyfileobj(src, out)
                raise Problem(f"{label} failed. Check {log} and retry ./triad build.") from None

        step("[1/3] Building pinned llama.cpp for CPU and Pascal",
             "bash", ROOT / "tools/build_runtime.sh", cache, str(jobs))
        for backend, name in (("build-cpu", "lib"), ("build-cuda60", "lib-cuda")):
            dest = staging / name
            dest.mkdir()
            for path in (ll / backend / "bin").glob("lib*.so.1"):
                shutil.copy2(path, dest / path.name)
        shutil.copy2(ll / "LICENSE", staging / "LICENSE.llama.cpp")
        step("[2/3] Packaging Python dependencies", sys.executable, "-Im", "venv", cache / "builder")
        step("Preparing offline wheels", cache / "builder/bin/python", "-Im", "pip", "wheel",
             "--disable-pip-version-check", "--wheel-dir", staging / "wheels",
             ll / "gguf-py", "-r", ROOT / "tools/requirements.txt")
        compiler_ready()
        step("[3/3] Compiling and testing Muse Triad", "bash", ROOT / "tools/package_rc6.sh",
             Path(tmp) / "app")
        (Path(tmp) / "app").rename(staging / "app")
        (staging / "files.json").write_text(json.dumps(inventory(staging), indent=2) + "\n")
        staging.rename(BUNDLE)
    verify_bundle()
    say(f"RC6.1 built at {BUNDLE}. On the serving host, run ./triad download or use existing weights.")


def credentials(create=False):
    """Provision a private pair once. Never print either key or pass it on a command line."""
    if create and not AUTH.exists():
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            folder = Path(tmp) / "keys"
            private_dir(folder)
            a, b = (secrets.token_urlsafe(32) for _ in range(2))
            (folder / "owner1.key").write_text(a + "\n")
            (folder / "owner2.key").write_text(b + "\n")
            (folder / "owner2.digest").write_text(hashlib.sha256(("Bearer " + b).encode()).hexdigest() + "\n")
            for p in folder.iterdir():
                p.chmod(0o600)
            folder.rename(AUTH)
        say(f"Created two private client keys in {AUTH}. Keep them outside Git.")
    if not AUTH.exists():
        raise Problem("No local keys. Start ./triad serve first.")
    private_dir(AUTH)
    values = []
    for name in ("owner1.key", "owner2.key", "owner2.digest"):
        path = AUTH / name
        if not path.is_file():
            raise Problem(f"Missing {name}. Restore your complete key directory. No keys were replaced.")
        meta = path.lstat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
            raise Problem(f"Check the owner and permissions of {name}. Expected a private regular file.")
        try:
            value = path.read_text(encoding="ascii").strip()
        except UnicodeError:
            raise Problem(f"Invalid key file {name}.") from None
        if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", value):
            raise Problem(f"Invalid key file {name}.")
        values.append(value)
    a, b, saved = values
    if a == b or saved != hashlib.sha256(("Bearer " + b).encode()).hexdigest():
        raise Problem("The two identities do not match the saved configuration. Restore the original files.")
    return a, b


def prepare():
    verify_bundle()
    env = HOME / f"python-{RUNTIME}"
    marker = env / "installed"
    fingerprint = digest(BUNDLE / "files.json")
    python = env / "bin/python"
    if not (marker.is_file() and marker.read_text() == fingerprint and python.is_file()):
        say("Installing the bundled Python wheels into a local virtual environment")
        venv.create(env, with_pip=True)
        run(python, "-Im", "pip", "install", "--no-index", "--disable-pip-version-check",
            "--quiet", "--no-deps", *sorted((BUNDLE / "wheels").glob("*.whl")))
        run(python, "-Im", "pip", "check")
        run(python, "-IB", "-c", "import gguf, av, jinja2.sandbox; from PIL import Image")
        marker.write_text(fingerprint)
    return python


def serve(folder, port, handle, context="896k", learn_profiles=False):
    models(folder)
    host_checks(False, context)
    if context == "1m":
        say("Experimental 1M context leaves little free VRAM. Restart without --context for 896K.")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            raise Problem(f"Loopback port {port} is unavailable. Stop the other listener or use TRIAD_PORT.") from None
    python = prepare()
    credentials(create=True)
    env = dict(os.environ, MG_RUNTIME=str(BUNDLE), MG_API_KEY_FILE=str(AUTH / "owner1.key"),
               MG_PRIVATE_DIGEST=str(AUTH / "owner2.digest"), MODEL_DIR=str(folder),
               SERVE_PYTHON=str(python), LOOPBACK_PORT=str(port))
    # Retention is an explicit per-launch choice. Never inherit an arbitrary destination.
    env.pop("MG_LEARN_DIR6", None)
    if learn_profiles:
        directory = HOME / "profiles"
        private_dir(directory)
        env.update(MG_PREP6="1", MG_LEARN_DIR6=str(directory))
        env.pop("MG_BOOT_PROFILE6", None)
        say("Profile learning enabled for both keys. Local instructions and tool schemas may be saved.")
    app = BUNDLE / "app"
    run(sys.executable, "-IB", ROOT / "tools/check_rc6.py", app, "--runtime", env=env)
    handle.seek(0)
    handle.truncate()
    handle.write(str(port))
    handle.flush()
    os.set_inheritable(handle.fileno(), True)
    say(f"Starting {MODEL} at http://127.0.0.1:{port}/v1. In another terminal run ./triad check.")
    if context == "1m":
        # Keep the checksummed application intact.
        launcher = app / "candidate.sh"
        if not launcher.is_file():
            raise Problem("Missing RC6 launcher. Verify the installed runtime.")
        os.execve("/bin/bash", ["bash", str(launcher), "--context-1m", str(app)], env)
    os.execve(app / "candidate.sh", [str(app / "candidate.sh")], env)


def request(port, path, key=None, payload=None):
    # Connect directly to the local endpoint. No proxy or redirect handling.
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=300 if payload else 10)) as conn:
        conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None, headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())


def client(prompt=None, owner=1):
    active = HOME / "serve.lock"
    if not active.is_file():
        raise Problem("No local Muse Triad session. Run ./triad serve first.")
    with active.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise Problem("The local server is stopped. Run ./triad serve first.")
        address = handle.read().strip()
    if not address.isdigit():
        raise Problem("Server starting. Retry ./triad check shortly.")
    port = int(address)
    status, health = request(port, "/health")
    if status != 200 or health.get("status") != "ok":
        raise Problem("Server is not ready. Check the serving terminal and retry ./triad check.")
    if request(port, "/v1/models")[0] != 401:
        raise Problem("Expected authentication on /v1/models. No keys sent.")
    keys = credentials()
    if prompt is None:
        for key in keys:
            code, body = request(port, "/v1/models", key)
            if code != 200 or not any(item.get("id") == MODEL for item in body.get("data", [])):
                raise Problem("Check the model name and both local keys.")
        say(f"Ready · {MODEL} · http://127.0.0.1:{port}/v1 · both keys accepted · anonymous access denied")
        return
    status, body = request(port, "/v1/chat/completions", keys[owner - 1],
                           {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                            "stream": False, "max_tokens": 1024})
    if status != 200:
        raise Problem(f"Chat request failed (HTTP {status}). Check the serving terminal.")
    answer = body["choices"][0]["message"].get("content")
    if not answer:
        raise Problem("No visible text within the 1,024-token example limit. Try a shorter question.")
    say(answer)


def main():
    os.umask(0o077)
    os.environ["PATH"] = str(CUDA / "bin") + os.pathsep + os.environ.get("PATH", os.defpath)
    parser = argparse.ArgumentParser(prog="./triad", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="check build tools or inspect the serving host")
    doctor.add_argument("--serve", action="store_true", help="check the serving CPU and GPU inventory")
    sub.add_parser("install", help="install the prebuilt RC6.1 runtime without a compiler")
    make = sub.add_parser("build", help="build the RC6.1 runtime and offline wheels")
    make.add_argument("-j", "--jobs", type=int, default=min(4, os.cpu_count() or 1),
                      help="parallel dependency build jobs (default up to 4)")
    for name, help_text in (("download", "download and verify 19.23 GB from Meta"),
                            ("verify", "check the three model files by SHA-256"),
                            ("serve", "start a local foreground server")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("folder", nargs="?", type=Path, default=HOME / "models",
                       help="directory for the three GGUF files")
        if name == "serve":
            p.add_argument("--learn-profiles", action="store_true",
                           help="save recurring system instructions and tool schemas for both owners locally and prewarm at startup")
            p.add_argument("--context", choices=("896k", "1m"), default="896k",
                           help="F16 KV capacity (default 896k, experimental 1m)")
    sub.add_parser("prepare", help="verify the bundle and install its wheels offline without a GPU")
    sub.add_parser("check", help="check the local API and both owners without generating")
    chat = sub.add_parser("chat", help="send one message to the local model")
    chat.add_argument("prompt", nargs="?", help="omit to type privately outside shell history")
    chat.add_argument("--owner", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.command == "doctor":
        host_checks(not args.serve)
    elif args.command in ("download", "verify"):
        with lock("download.lock"):
            models(args.folder.expanduser().resolve(), fetch=args.command == "download", verify=True)
    elif args.command in ("build", "prepare", "install"):
        with lock("build.lock"):
            if args.command == "build":
                if args.jobs < 1:
                    raise Problem("Use at least one build job.")
                build(args.jobs)
            else:
                if args.command == "install":
                    install()
                prepare()
                say("Runtime verified. No model or GPU was loaded.")
    elif args.command == "serve":
        port = os.environ.get("TRIAD_PORT", "8080")
        if not re.fullmatch("[1-9][0-9]{3,4}", port) or int(port) > 65535:
            raise Problem("Choose a TRIAD_PORT between 1000 and 65535.")
        with lock("serve.lock") as handle:
            handle.truncate(0)
            serve(args.folder.expanduser().resolve(), int(port), handle, args.context, args.learn_profiles)
    elif args.command == "check":
        client()
    elif args.command == "chat":
        client(args.prompt if args.prompt is not None else input("You > "), args.owner)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except ConnectionRefusedError:
        sys.exit("Muse Triad is still starting or has stopped. Check the serving terminal.")
    except (Problem, OSError, subprocess.SubprocessError, ValueError, EOFError) as exc:
        sys.exit(f"Muse Triad: {exc}")
