# Install Muse Triad

[Overview](README.md) · [Build on another machine](#build-on-another-machine) · [Connect a client](#connect-a-client) · [Troubleshooting](#troubleshooting)

The Linux package includes the engine, tokenizer, vision helper and both llama.cpp backends. The installer creates a private Python environment and leaves system settings unchanged.

## Prerequisites

| Component | Tested setup |
|:---|:---|
| System | Ubuntu 24.04 x86-64 with Python 3.12, AVX2, BMI2, FMA and F16C |
| Memory | 16 GiB of host RAM and 4 GiB swap |
| GPUs | Three PCIe Tesla P100s, 16 GiB each |
| NVIDIA | Pascal-compatible R580 driver, CUDA 12.9 runtime and cuBLAS under `/usr/local/cuda-12.9` |
| Storage | 19.23 GB for model files plus space for the archive, runtime and Python environment. Allow at least 22 GB free. |

Use the [NVIDIA CUDA 12.9 packages](https://developer.nvidia.com/cuda-12-9-1-download-archive) for your distribution. Keep your existing compatible driver and power policy. Our reference machine uses 150 W per GPU. The prebuilt route requires no compiler.

On Ubuntu, install the remaining system packages once. Run all Triad commands as a regular user.

```bash
sudo apt update
sudo apt install ca-certificates curl python3.12 python3.12-venv libgomp1
```

## Install the prebuilt runtime

**Upgrading from RC5, RC6 or RC6.1?** Install RC7 with the same `TRIAD_HOME` and service account. The new launcher uses separate `rc7` and `python-rc7` directories. Weights, keys and eligible profiles stay in place. Keep the old launcher for rollback. Stop the previous server before starting the new one.

For OpenCode with Context7, start with [profile learning enabled](#prewarm-opencode-and-hermes). If your profile was previously skipped, complete two eligible requests in the same workspace. After the next restart, let preparation finish before sending a message.

**From the release page**, download the [runtime archive](https://github.com/calebhren/muse-triad/releases/download/rc7/muse-triad-rc7-linux-x86_64-sm60.tar.gz) and its [checksum](https://github.com/calebhren/muse-triad/releases/download/rc7/muse-triad-rc7-linux-x86_64-sm60.tar.gz.sha256) into the same directory. The automatic source archives do not include binaries. Verify the runtime before extracting it.

```bash
sha256sum -c muse-triad-rc7-linux-x86_64-sm60.tar.gz.sha256 &&
tar -xzf muse-triad-rc7-linux-x86_64-sm60.tar.gz &&
cd muse-triad-rc7 &&
./triad install
```

**From a current Git checkout**, run `./triad install`. The installer checks the archive against the [pinned checksum](tools/rc7.sha256) before extracting it.

Both routes fetch 12 [hash-pinned Python wheels](tools/runtime.lock) from PyPI during installation. No packages are compiled. Keep the folder containing `triad` for future launches. A repeated install reuses an existing verified RC7 bundle. Run [the model download](#get-the-model) next.

The helper stores data in `~/.local/share/muse-triad`. To use a different private directory, set `TRIAD_HOME` to an absolute path outside the checkout or extracted folder in **every** terminal. To prepare a server without internet access, complete the installation on a matching machine and [transfer the installed runtime](#build-on-another-machine).

## Build the runtime

Skip this section if you installed the prebuilt release. **Only source builds require 29 GiB of available RAM** and the full CUDA Toolkit 12.9. A GPU is optional on the builder. CUDA 13 dropped offline compilation for Pascal. Use a Linux filesystem and paths without spaces. On WSL, build under your Linux home directory.

```bash
sudo apt install git build-essential g++-13 cmake binutils procps
git clone https://github.com/calebhren/muse-triad.git
cd muse-triad
./triad doctor
./triad build
```

The first build fetches [llama.cpp at 7e99755](https://github.com/ggml-org/llama.cpp/tree/7e99755453eb8bde3054c969bc737ae8c5433268), compiles the CPU tokenizer and SM60 vision libraries, packages Python wheels and builds the optimized CUDA engine. Expect several minutes of compilation. Use `./triad build -j 2` to reduce parallelism. The installer can wait up to five minutes for system memory to become available again before starting the engine compiler.

The bundle is ready when the command prints its location. A repeated build verifies and reuses the existing RC7 bundle.

## Get the model

Read Meta's [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/LICENSE) and [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/USAGE_POLICY.md) before downloading.

```bash
./triad download
```

The command fetches the following files from [revision 916bf4e](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) into the local `models` directory. It checks SHA-256 before publishing each download. Repeat the command to resume a partial transfer.

| File | Purpose |
|:---|:---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | Main model |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | Speculative draft model |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | Image and video projector |

**Existing files** can stay in place. Use `./triad verify /path/to/models` for a full checksum check and pass the same directory to `./triad serve /path/to/models`. Startup checks lengths and GGUF headers to avoid rehashing 19 GB on each launch.

## Start the server

Run the following on the inference host. Check that the cards are idle and that the reported power settings match your deployment.

```bash
./triad doctor --serve
./triad serve
```

The first launch creates a Python environment offline from the bundle, prepares two separate client identities and starts the server in the foreground. The device order is fixed by PCI bus ID, with text on `0,2,1` and vision on `1,0,2`. The inventory check cannot establish PCIe peer access or cooling performance.

Leave the terminal open. In a second terminal, enter the same directory and run the following.

```bash
./triad check
./triad chat "Give me three uses for a solar panel."
```

The first command checks readiness, rejection of anonymous model requests and acceptance of both keys. It does not run inference. The second submits one message. Omit the prompt to type it without storing it in your shell history. Use `./triad chat --owner 2` to try the other identity. Each invocation starts a new conversation.

Press **Ctrl+C** in the server terminal to stop. Next time, run only `./triad serve` with the same model directory. The two keys persist. In-memory conversations and cached prefixes do not.

### Prewarm OpenCode and Hermes

Normal `./triad serve` reuses prompt checkpoints in RAM. It forgets them when the process stops. If both users agree to retain their recurring system instructions and tool definitions on this machine, start with the following flag on each launch.

```bash
./triad serve --learn-profiles
```

1. Use a separate key for each person. In each app, start a text chat with your usual agent and tools, then send a follow-up in the same workspace. There is no special prompt.
2. Look for `RC6 saved private template 1 oc` in the server terminal. The number identifies the key. `oc` means OpenCode and `he` means Hermes. Saving requires two matching eligible completions. A cache hit alone does not confirm a disk save.
3. On the next launch with profile learning enabled, allow idle time. A request can interrupt preparation. After 30 quiet seconds the worker retries the unfinished template. Memory pressure, limited cache space or repeated interruptions can leave a template cold. Check `usage.prompt_tokens_details.cached_tokens` on the first matching chat after restart to see how much of the prompt the server reused.

**Privacy** · This opts in both keys. Profiles live in `$TRIAD_HOME/profiles` (default `~/.local/share/muse-triad/profiles`) in owner-only files. The files are signed and **unencrypted**. The server selects the first system message, tool schemas, reasoning effort and owner ID. It excludes user, assistant and tool turns. A client can still embed paths, personal information or secrets in system text or tool schemas. Filters cannot detect every case. Leave the flag off if those fields could contain sensitive data.

To stop saving and loading profiles, omit the flag. To forget saved templates, stop the server and remove the relevant `owner1-oc.json`, `owner1-he.json`, `owner2-oc.json` or `owner2-he.json` from that directory. Leave the keys directory alone. Changed settings, privacy filters and memory limits can prevent reuse. The client must always send its conversation history. [Eligibility](docs/RC6.md) · [Resuming preparation](docs/RC7.md)

### Experimental 1M context

Both the RC7 archive and the source checkout can launch with a 1,048,576-token F16 cache.

Stop the running instance first. Use the same model directory as before.

```bash
./triad serve --context 1m
# With an existing model directory
# ./triad serve /path/to/models --context 1m
```

The 1M check requires at least 16,200 MiB free on **each** GPU at startup. During [validation](docs/BENCHMARKS.md#context-capacity), estimated headroom fell to about 260 MiB on the busiest card. Other GPU allocations can exhaust that margin, fail a request or restart the worker. A restart clears both owners' in-memory checkpoints. Keep conversation history in the client.

Set the client context to 1,048,576 only for this profile. Leave space for the reply. For the default, stop the process with **Ctrl+C**, run `./triad serve` and return the client to 917,504. Neither setting changes the RAM parking budget.

## Connect a client

| Setting | Value |
|:---|:---|
| Provider | OpenAI-compatible chat completions |
| Base URL | `http://127.0.0.1:8080/v1` |
| Model ID | `muse-glimmer-1.5` |
| API key | Contents of the appropriate owner’s key file |
| Allocated context | 917,504 by default or 1,048,576 with `--context 1m`, including the response |

The client files are `~/.local/share/muse-triad/keys/owner1.key` and `owner2.key` in the same folder. Give each person **only their own key** through a secure channel. Never paste a key into a command, ticket or repository. Keep the entire directory private. The server uses the first key and a digest for the second. The local check needs both client keys. If you restore a backup, restore the entire directory together.

The server accepts `GET /v1/models` and `POST /v1/chat/completions`. Send the full message history on each turn. Streaming, tools and reasoning are available. Images and video require a client that forwards the media. The video path uses sampled frames without audio.

The listener is local to the inference host. For a remote client, use a private tunnel with authentication. Keep the API off the public internet. This project does not install a proxy or a service manager.

## Build on another machine

Use matching Ubuntu 24.04 x86-64 hosts. For a source build, the PC needs CUDA Toolkit 12.9 and sufficient memory. The prebuilt installer also works on a matching CPU-only host. The server needs the runtime libraries, driver, three GPUs and Python 3.12 with venv. Use a normal user on both hosts.

1. Run `./triad install` or complete [the build](#build-the-runtime) on the larger machine. In step 3, transfer **only** the resulting `rc7` directory to the server over a trusted private connection. Preserve executable permissions. Avoid copying the whole state directory, which can contain keys and weights.
2. On the server, install the serving tools and clone this repository. Use the same Git commit as the builder. For a fresh installation using default paths, run the following on the server.

```bash
sudo apt update
sudo apt install git curl ca-certificates python3.12 python3.12-venv libgomp1
git clone https://github.com/calebhren/muse-triad.git
cd muse-triad
install -d -m 700 "$HOME/.local/share/muse-triad"
```

3. From the builder, replace `user@server` with your SSH destination. Use a fresh destination with no existing `rc7` directory.

```bash
scp -rp "$HOME/.local/share/muse-triad/rc7" user@server:.local/share/muse-triad/
```

4. On the server, run `./triad prepare` to check the copied files and install the bundled Python packages without contacting a package index. Then [get the model](#get-the-model) and [start the server](#start-the-server).

The installed prebuilt RC7 directory occupies about 167 MiB before creating the Python environment. The checksum manifest detects accidental changes during transfer. Accept bundles only from a builder you trust. Local binaries may contain build paths. Keep them private.

## Troubleshooting

| Symptom | What to do |
|:---|:---|
| Installer cannot retrieve a wheel | Check access to PyPI, Python 3.12 and the x86-64 platform. Retry `./triad install`. Keep hash verification enabled. |
| Missing build tools | Run `./triad doctor`. Check the CUDA toolkit path and the Ubuntu package list above. |
| Build stops or appears quiet | Read `~/.local/share/muse-triad/build.log`. Retry with `./triad build -j 2`. Existing dependency objects are reused. |
| Not enough RAM | The compiler requires 29 GiB available to start and stops below 20 GiB. Use a separate builder. |
| Download stopped | Repeat `./triad download`. For a failed checksum, move the affected file aside before retrying. |
| Port in use | Start with `TRIAD_PORT=8081 ./triad serve`. The local CLI discovers the chosen port. Update other clients manually. |
| Still loading | Watch the serving terminal, wait for the model to load, then repeat `./triad check`. |
| Missing libcuda.so.1 | Install the compatible NVIDIA driver on the serving host. A CPU-only builder can still compile the bundle. Never point the server at toolkit link stubs. |
| GPU memory or peer access error | Check `nvidia-smi` and `nvidia-smi topo -m`. Confirm three idle 16 GiB P100s and compatible PCIe routing. |
| Long conversation resumes slowly | The host can skip or evict saved prefixes under pressure. Check the [RC6 memory policy](docs/RC6.md). |
| Authentication fails | Check the base URL, model ID and both key files. The helper will not silently replace a partial key directory. |

## Updates and rollback

Keep the previous checkout and its complete private state directory until you have tested a new build. Use another `TRIAD_HOME` for a trial. Stop the new process before starting the old one. To restore RC5, use the [RC5 Linux runtime](https://github.com/calebhren/muse-triad/releases/tag/rc5) with its original launcher and state directory.

[Component build instructions](docs/BUILD.md) · [Release history](docs/RELEASES.md) · [Test methodology](docs/BENCHMARKS.md)
