# Build and run Muse Triad on Linux

[Overview](README.md) · [Component build notes](docs/BUILD.md) · [RC3 behavior](RC3.md)

The public checkout contains the three-card engine for Muse Glimmer 1.5 30B INT4, serving scripts and timing records. Supply your own weights, CUDA, llama.cpp libraries and credentials.

## Check the hardware

The tested host used Ubuntu 24.04 x86-64, three 16 GiB PCIe Tesla P100s, a Pascal-compatible R580 driver and 16 GiB system RAM. The compiler requires at least 29 GiB of available RAM at startup. A separate build host can compile the application without GPUs.

The launch profile assumes text order `0,2,1` and vision order `1,0,2` with devices ordered by PCI bus. Verify identities, peer access, airflow and limits independently. The tested system set 150 W per GPU externally. The launcher leaves these settings alone.

## Compile on a trusted build host

Install CUDA Toolkit 12.9 under `/usr/local/cuda-12.9`, GNU C++ 13, CMake, binutils, Python 3.12 with venv, Git and standard Linux build tools. Use an ordinary user and paths without spaces. These options target the tested AVX2 host.

```bash
set -eu
umask 077
export PATH="/usr/local/cuda-12.9/bin:$PATH"
git clone https://github.com/calebhren/muse-triad.git
cd muse-triad
git checkout rc3
export BASE="$HOME/duet-rc3"
mkdir "$BASE"
export LLAMA_CPP="$BASE/llama.cpp"
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
git -C "$LLAMA_CPP" checkout 7e99755453eb8bde3054c969bc737ae8c5433268
common=(-DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_F16C=ON
        -DGGML_AVX512=OFF -DLLAMA_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release)
cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build-cpu" "${common[@]}" -DGGML_CUDA=OFF
cmake --build "$LLAMA_CPP/build-cpu" --target llama -j 2
cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build-cuda60" "${common[@]}" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_FORCE_CUBLAS=ON
cmake --build "$LLAMA_CPP/build-cuda60" --target mtmd -j 2
export APP="$BASE/duet-quick-rc3"
bash tools/package_rc3.sh "$APP"
```

The RC3 tag pins the tested release. Its original documentation uses the former repository name. Use [the current setup guide](https://github.com/calebhren/muse-triad/blob/main/SETUP.md) for the latest links.

The script requires a new output directory. It builds the engine with the corrected Pascal optimization pass, links the helpers, creates a local checksum manifest and tests both launch scripts offline. Keep compiled files private because they can contain local paths. The manifest detects changes after the build.

## Prepare the serving host

If the hosts differ, transfer the application directory and library trees, including versioned symlinks and transitive libraries. Set `APP`, `BASE` and `LLAMA_CPP` to their absolute paths on the serving host. Use compatible Linux and CUDA runtimes. Never serve using link stubs.

Supply licensed weights in `MODEL_DIR` with these exact filenames.

- Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
- dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
- mmproj-Muse-Glimmer-1.5-30B-INT4.gguf

```bash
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
python3 -IB tools/check_rc3.py "$APP" --runtime
"$APP/candidate.sh"
```

The last command starts the model in the foreground on loopback. In subsequent shells set the same environment paths without repeating installation. Both launchers default to 3,072 MiB per owner when the host passes admission. MG_OWNER_MIB=800 reduces the ceiling and MG_OWNER_MIB=0 disables extended parking. See [RC3](RC3.md).

Check /v1/models with each authenticated client separately, then test generation and media. The preflight checks local files, key metadata and imports. It does not validate key contents, model hashes, GPUs or serving behavior. Keep the endpoint private. Desktop controls, boot setup and host-specific configuration are excluded.

## Rollback

Keep each working runtime and configuration in its own directory. Let active requests finish, stop the foreground process and select the earlier launcher. The RC2 tag preserves the earlier source. Changing a parking ceiling alone does not switch engine versions.
