# Install Muse Triad

[Overview](README.md) · [Build on another machine](#build-on-another-machine) · [Connect a client](#connect-a-client) · [Troubleshooting](#troubleshooting)

These steps start **Muse Glimmer 1.5 30B INT4** on Linux. The helper builds the engine and both llama.cpp backends, prepares Python dependencies, and starts an authenticated server on loopback. It installs nothing system-wide. It does not change drivers, clocks, power limits, firewall rules or boot settings.

## Prerequisites

| | Build host | Inference host |
|:---|:---|:---|
| System | Ubuntu 24.04 x86-64 and Python 3.12 | Same, with AVX2, BMI2, FMA and F16C |
| RAM | At least **29 GiB available** at compile time | 16 GiB tested, with 4 GiB swap |
| NVIDIA | CUDA Toolkit 12.9, no GPU required | Three PCIe Tesla P100s, 16 GiB each, Pascal-compatible R580 driver and CUDA 12.9 runtime libraries |
| Storage | Allow several GB for sources, objects and wheels | 19.23 GB for the model files plus the runtime and Python environment |

One workstation can do both jobs. If the server has 16 GiB of RAM, [build on another machine](#build-on-another-machine). Use a Linux filesystem and paths without spaces. For WSL, use a directory under your Linux home.

Install [CUDA Toolkit 12.9](https://developer.nvidia.com/cuda-12-9-1-download-archive) at `/usr/local/cuda-12.9`. Select the toolkit separately if a compatible driver is already installed. CUDA 13 dropped offline compilation for the P100. Keep the server's cooling and power policy in place. The reference setup uses 150 W per card.

Run the following once on a machine that will build and serve. Only installation of system packages requires administrator privileges.

```bash
sudo apt update
sudo apt install git curl ca-certificates build-essential g++-13 cmake binutils procps python3.12 python3.12-venv
git clone https://github.com/calebhren/muse-triad.git
cd muse-triad
./triad doctor
```

## Build the runtime

```bash
./triad build
```

The first build fetches [llama.cpp at 7e99755](https://github.com/ggml-org/llama.cpp/tree/7e99755453eb8bde3054c969bc737ae8c5433268), compiles the CPU tokenizer and SM60 vision libraries, packages Python wheels and builds the optimized CUDA engine. Expect several minutes of compilation. Use `./triad build -j 2` to reduce parallelism. The installer can wait up to five minutes for system memory to become available again before starting the engine compiler.

The helper writes to `~/.local/share/muse-triad`. To choose another private directory, set `TRIAD_HOME` to an absolute path outside the checkout in **every** terminal. The bundle is ready when the command prints its location. A repeated build verifies and reuses the existing RC3 bundle.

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

Leave the terminal open. In a second terminal, enter the same checkout and run the following.

```bash
./triad check
./triad chat "Give me three uses for a solar panel."
```

The first command checks readiness, rejection of anonymous model requests and acceptance of both keys. It does not run inference. The second submits one message. Omit the prompt to type it without storing it in your shell history. Use `./triad chat --owner 2` to try the other identity. Each invocation starts a new conversation.

Press **Ctrl+C** in the server terminal to stop. Next time, run only `./triad serve` with the same model directory. The two keys persist. In-memory conversations and cached prefixes do not.

## Connect a client

| Setting | Value |
|:---|:---|
| Provider | OpenAI-compatible chat completions |
| Base URL | `http://127.0.0.1:8080/v1` |
| Model ID | `muse-glimmer-1.5` |
| API key | Contents of the appropriate owner’s key file |
| Allocated context | 917,504 tokens including the response |

The client files are `~/.local/share/muse-triad/keys/owner1.key` and `owner2.key` in the same folder. Give each person **only their own key** through a secure channel. Never paste a key into a command, ticket or repository. Keep the entire directory private. The server uses the first key and a digest for the second. The local check needs both client keys. If you restore a backup, restore the entire directory together.

The server accepts `GET /v1/models` and `POST /v1/chat/completions`. Send the full message history on each turn. Streaming, tools and reasoning are available. Images and video require a client that forwards the media. The video path uses sampled frames without audio.

The listener is local to the inference host. For a remote client, use a private tunnel with authentication. Keep the API off the public internet. This project does not install a proxy or a service manager.

## Build on another machine

Use matching Ubuntu 24.04 x86-64 hosts. The build PC needs CUDA Toolkit 12.9 and sufficient memory. The server needs the runtime libraries, driver, three GPUs and Python 3.12 with venv. Use a normal user on both hosts.

1. Complete [the build](#build-the-runtime) on the larger machine. In step 3, transfer **only** the resulting `rc3` directory to the server over a trusted private connection. Preserve executable permissions. Avoid copying the whole state directory, which can contain keys and weights.
2. On the server, install the serving tools and clone this repository. Use the same Git commit as the builder. For a fresh installation using default paths, run the following on the server.

```bash
sudo apt update
sudo apt install git curl ca-certificates python3.12 python3.12-venv libgomp1
git clone https://github.com/calebhren/muse-triad.git
cd muse-triad
install -d -m 700 "$HOME/.local/share/muse-triad"
```

3. From the builder, replace `user@server` with your SSH destination. Use a fresh destination with no existing `rc3` directory.

```bash
scp -rp "$HOME/.local/share/muse-triad/rc3" user@server:.local/share/muse-triad/
```

4. On the server, run `./triad prepare` to check the copied files and install the bundled Python packages without contacting a package index. Then [get the model](#get-the-model) and [start the server](#start-the-server).

The tested RC3 bundle occupied about 194 MiB before installing the Python environment. The checksum manifest detects accidental changes during transfer. Accept bundles only from a builder you trust. Local binaries may contain build paths. Keep them private.

## Troubleshooting

| Symptom | What to do |
|:---|:---|
| Missing build tools | Run `./triad doctor`. Check the CUDA toolkit path and the Ubuntu package list above. |
| Build stops or appears quiet | Read `~/.local/share/muse-triad/build.log`. Retry with `./triad build -j 2`. Existing dependency objects are reused. |
| Not enough RAM | The compiler requires 29 GiB available to start and stops below 20 GiB. Use a separate builder. |
| Download stopped | Repeat `./triad download`. For a failed checksum, move the affected file aside before retrying. |
| Port in use | Start with `TRIAD_PORT=8081 ./triad serve`. The local CLI discovers the chosen port. Update other clients manually. |
| Still loading | Watch the serving terminal, wait for the model to load, then repeat `./triad check`. |
| Missing libcuda.so.1 | Install the compatible NVIDIA driver on the serving host. A CPU-only builder can still compile the bundle. Never point the server at toolkit link stubs. |
| GPU memory or peer access error | Check `nvidia-smi` and `nvidia-smi topo -m`. Confirm three idle 16 GiB P100s and compatible PCIe routing. |
| Long conversation resumes slowly | The host can skip or evict saved prefixes under pressure. Check the [RC3 memory policy](RC3.md). |
| Authentication fails | Check the base URL, model ID and both key files. The helper will not silently replace a partial key directory. |

## Updates and rollback

Keep the previous checkout and its complete private state directory until you have tested a new build. Use another `TRIAD_HOME` for a trial. Stop the new process before starting the old one. The original `rc3` tag predates this installer. Use the current checkout for the commands on this page.

[Component build instructions](docs/BUILD.md) · [Release history](docs/RELEASES.md) · [Test methodology](docs/BENCHMARKS.md)
