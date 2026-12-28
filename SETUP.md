# Restore Duet Quick RC2 on Linux

The [private release](https://github.com/calebhren/muse-triple-p100/releases/tag/rc2) contains the tested engine and launcher. The rc2 tag preserves original build commit 4f38c730eee26dfede05fe18a21f685a75a9ecd5. Use main for the additional preflight tool and this guide.

## Download and verify

Sign into GitHub CLI with read access. Start in a fresh location.

```bash
set -eu
umask 077
gh repo clone calebhren/muse-triple-p100
cd muse-triple-p100
export BASE="$HOME/duet-rc2"
mkdir "$BASE"
gh release download rc2 --repo calebhren/muse-triple-p100 --dir "$BASE"
(cd "$BASE" && sha256sum --check SHA256SUMS && tar -xzf duet-quick-rc2.tar.gz)
export APP="$BASE/duet-quick-rc2"
python3 -IB tools/check_rc2.py "$APP"
"$APP/candidate.sh" --verify
```

Archive SHA256 is 833d1b45ce451b728a6de36a7de0d6ad0fe1ef72ad4116b0c6ec993ed4635040. Keep LICENSE and NOTICE.md alongside it. Binaries preserve original compiler paths including a tokenizer RUNPATH. The launcher supplies local library paths.

## Match the machine and supply external dependencies

Target hardware is Linux x86-64, Ubuntu 24.04, three PCIe Tesla P100 16 GiB boards, CUDA 12.9 under /usr/local/cuda-12.9 and a compatible Pascal driver. Check peer access, cooling, power limits and PCI order separately. The tested machine used externally managed 150 W limits and 16 GiB host RAM. The launcher assumes text order 0,2,1 and vision order 1,0,2. Different hardware needs separate validation.

Supply licensed local weights in MODEL_DIR with these exact names.

- Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
- dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
- mmproj-Muse-Glimmer-1.5-30B-INT4.gguf

Use the [documented llama.cpp revision and options](README.md#optional-helpers). These examples assume matching shared builds in build-cpu/bin and build-cuda60/bin. Preserve transitive shared libraries, versioned symlinks and backend modules, including libmtmd in the CUDA build. Never use CUDA link stubs for serving.

```bash
export LLAMA_CPP="$HOME/llama.cpp"
export MG_RUNTIME="$BASE/runtime"
export MODEL_DIR="$HOME/models/muse-glimmer-1.5"
export LOOPBACK_PORT=8080
mkdir "$MG_RUNTIME"
ln -s "$LLAMA_CPP/build-cpu/bin" "$MG_RUNTIME/lib"
ln -s "$LLAMA_CPP/build-cuda60/bin" "$MG_RUNTIME/lib-cuda"
python3.12 -m venv "$BASE/venv"
export SERVE_PYTHON="$BASE/venv/bin/python"
"$SERVE_PYTHON" -m pip install "$LLAMA_CPP/gguf-py" Jinja2 Pillow av
```

Python runs in isolated mode (-I), ignoring PYTHONPATH and user site packages. The video decoder also checks a deps directory adjacent to decoder.py at "$APP/deps". Keep Pillow available to the main server even when using that directory. Prior media tests used PyAV 19.1.0 and Pillow 13.0.0.

## Authentication and startup

Provide two distinct strong secrets outside Git. MG_API_KEY_FILE contains the first raw key. MG_PRIVATE_DIGEST contains the SHA256 hex digest of the exact second Authorization value, including capital B and the space in "Bearer " followed by the second key with no trailing newline. The second client keeps its raw key. Provision these two regular files privately from your local secret store, owned by the serving user with mode 0600. Avoid shell history. A missing, invalid or duplicate digest can prevent second-owner access.

```bash
export MG_API_KEY_FILE="$BASE/owner1.key"
export MG_PRIVATE_DIGEST="$BASE/owner2.digest"
unset MG_READ_POWER
python3 -IB tools/check_rc2.py "$APP" --runtime
"$APP/candidate.sh"
```

The last command starts the model in the foreground on loopback. In subsequent shells set the same environment paths without repeating installation. Both launchers default to 1,024 MiB per owner when the host passes admission. MG_OWNER_MIB=800 reduces the ceiling and MG_OWNER_MIB=0 disables extended parking. See [RC2](RC2.md).

Check /v1/models with each authenticated client separately, then test generation and media. The preflight checks local files, key metadata and imports. It does not validate key contents, model hashes, GPUs or serving behavior. Keep the endpoint private. Desktop controls, boot setup and host-specific configuration are excluded.
