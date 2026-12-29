![Muse Triad — Three Teslas. One Muse. Glimmer 1.5 30B INT4 on three Tesla P100s.](docs/assets/muse-triad.svg)

# Muse Triad

**Muse Triad runs Muse Glimmer 1.5 30B INT4 on three Tesla P100s.** Its local OpenAI-compatible API supports chat, reasoning, tool calls, images and silent video.

[Installation](SETUP.md) · [API and clients](SETUP.md#connect-a-client) · [Architecture](docs/ENGINEERING.md) · [Benchmarks](docs/BENCHMARKS.md) · [Releases](docs/RELEASES.md)

## Quick start

**[Download the prebuilt Linux runtime](https://github.com/calebhren/muse-triad/releases/download/rc4/muse-triad-rc4-linux-x86_64-sm60.tar.gz)** · [SHA-256](https://github.com/calebhren/muse-triad/releases/download/rc4/muse-triad-rc4-linux-x86_64-sm60.tar.gz.sha256) · [Build from source](SETUP.md#build-the-runtime)

We tested RC4 on Ubuntu 24.04 with **16 GiB of system RAM** and three 16 GiB PCIe P100s. Check the [CPU, driver and CUDA requirements](SETUP.md#prerequisites) before installing.

Run these commands in the [verified, extracted archive](SETUP.md#install-the-prebuilt-runtime) or a fresh clone of `main`. In a clone, the installer downloads the runtime for you. Neither route requires a compiler.

```bash
./triad install
./triad doctor --serve
./triad download
./triad serve
```

The download retrieves **19.23 GB** of [model files from Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) and verifies their checksums. Already have the three files? Skip the download and use `./triad serve /path/to/models`.

Keep the server running. Open a second terminal in the same directory to verify authentication and send a first message.

```bash
./triad check
./triad chat "Explain why the sky is blue in two sentences."
```

The server listens on `http://127.0.0.1:8080/v1`. Two client keys are created locally on first launch. [Connect a client](SETUP.md#connect-a-client) or [troubleshoot startup](SETUP.md#troubleshooting).

## What changes with three GPUs?

The [original Muse engine](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a/engine-mg) kept one P100 for vision. During a text chat, that GPU sat idle. Triad splits each layer across all three cards.

![A sliding-window layer distributes 19,968 feed-forward channels evenly and assigns 12, 12 and 8 query heads to the three GPUs.](docs/assets/partition.svg)

| Component | How Muse Triad distributes the work |
|:---|:---|
| Feed-forward network | Each card handles 6,656 channels in every one of the 52 layers. |
| Attention | Each sliding-window layer assigns 12, 12 and 8 query heads. The global layers rotate which card stores both key/value groups. |
| Speculative decoding | All three cards run DFlash and score the vocabulary. Muse verifies draft tokens before accepting them. |
| Context | The default is 896K. A [1M option](SETUP.md#experimental-1m-context) is available in a current checkout. Both use F16 KV and Q4_K weights for the target and draft. |
| Shared use | One request generates at a time. Each authenticated owner can keep a separate reusable text prefix in system RAM. |
| Media | A separate encoder worker shares the GPUs. The server accepts images and samples timestamped frames from silent video. |

[Follow a token through the engine](docs/ENGINEERING.md) · [How conversation reuse works](RC4.md)

## Original Scream vs. Muse Triad

We compared the original 768K configuration with **Duet Quick RC4** at 896K on the same host. Both used identical model weights, DFlash draft, F16 cache precision and a 150 W limit per GPU.

<!-- rates:start -->

**RC4** · 2026-12-29 · [engine source](https://github.com/calebhren/muse-triad/tree/68a07d4b18ec4164c789825f9697fac6d5ed0f37)

![Original Scream and Muse Triad RC4 generation rates. The next table gives each measurement.](docs/assets/throughput.svg)

| Workload | Original Scream | Muse Triad RC4 | Change |
|:---|---:|---:|---:|
| **Coding · 149 of 336 cached** | 138.04 | 203.01 | **+47.06%** |
| Coding · 335 of 336 cached | 138.12 | 204.13 | +47.78% |
| **Chat · three tasks pooled** | 80.99 | 112.65 | **+39.10%** |
| Dialogue | 85.23 | 114.36 | +34.18% |
| Casual advice | 74.25 | 105.25 | +41.75% |
| Explanation | 84.46 | 119.26 | +41.21% |
| Reasoning and code | 105.65 | 147.84 | +39.93% |
| 54K cached answer | 96.33 | 133.56 | +38.65% |

<!-- rates:end -->

Rates measure **generated tokens per second**, including reasoning. Prompt processing and queue time are excluded. The chat mix pools dialogue, advice and explanation. The cached 54K test repeats a single retrieval question.

Only repeated workloads with equal run counts appear here. Both engines used the December 23 template date. The two engines can produce different continuations. These measurements cover the whole configuration change. See the [methodology and full results](docs/BENCHMARKS.md) for prompt processing, individual trials and earlier builds.

## Does the speedup change answer quality?

We gave the same 51 questions to **llama.cpp**, **original Scream** and **Muse Triad RC4** on December 29, 2026. All three scored **45/51** with Meta's Muse Glimmer 1.5 30B INT4 weights. The llama.cpp reference generated directly from Muse. Both Scream builds used DFlash.

![Each column represents one question. All three engines scored 45/51. RC4 reached six token limits and each baseline reached five and answered one question incorrectly.](docs/assets/quality-rc4.svg)

RC4 passed all six Python programming tasks and all six math questions. It reached the token limit on all six of its misses. Compared with llama.cpp, RC4 missed a scheduling problem and gained a point on a disputed physics question. Excluding three flagged physics items gives **45/48 for llama.cpp, 43/48 for Scream and 44/48 for RC4**.

This is a small regression check. It can reveal a specific failure, but it cannot establish equal reasoning ability across tasks. [Scoring and limitations](docs/BENCHMARKS.md#independent-muse-check) · [Per-question results](docs/benchmarks/quality-rc4.csv)

## Validation and limits

RC4 matched RC3 on all 44 regression responses, including reasoning text and stop reasons. The short attention kernel matched the reference path on 127,694,336 logits. See the [regression checks](docs/BENCHMARKS.md#integrity-checks). A [separate 1M allocation check](docs/BENCHMARKS.md#context-capacity) matched the 896K responses, with roughly 260 MiB left on the tightest card. The longest prompt tested was 54,008 tokens.

The client must resend conversation history. Memory pressure can evict a saved prefix and increase the time to the first token. The [RC4 notes](RC4.md) describe the memory budget and fallback behavior.

## Project resources

- [Build and test individual components](docs/BUILD.md)
- [Review the Pascal kernel changes](REVIEW.md)
- [Compare RC4 with earlier releases](docs/RELEASES.md)
- [Reproduce the published numbers](docs/BENCHMARKS.md#updating-the-results)

## Credits

[@calebhren](https://github.com/calebhren) led the three-GPU port and benchmarking. [@BradBelt444](https://github.com/BradBelt444) hosted the [test system](docs/BENCHMARKS.md#test-system) and helped validate shared use.

Muse Triad is a fork of [Megla123/Scream-P100 at c97ef29](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a) with selected changes through [5d92a63](https://github.com/Megla123/Scream-P100/tree/5d92a63336242bdd98d2914f59cfeef54f727c50). For other model families, see [upstream Scream-P100](https://github.com/Megla123/Scream-P100).

[MIT license](LICENSE) · [Attribution](NOTICE.md) · [Model license and usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main)
