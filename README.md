![Muse Triad — Three Teslas. One Muse. Glimmer 1.5 30B INT4 on three Tesla P100s.](docs/assets/muse-triad.svg)

# Muse Triad

**Muse Triad runs Muse Glimmer 1.5 30B INT4 on three Tesla P100s.** Its local OpenAI-compatible API supports chat, reasoning, tool calls, images and silent video.

[Installation](SETUP.md) · [API and clients](SETUP.md#connect-a-client) · [Architecture](docs/ENGINEERING.md) · [Benchmarks](docs/BENCHMARKS.md) · [Releases](docs/RELEASES.md)

**RC7** retries interrupted OpenCode and Hermes preparation after 30 quiet seconds. It also asks Linux to release clean weight pages during loading to reduce pressure on host RAM. [What changed and when it helps](docs/RC7.md)

## Quick start

**[Download the prebuilt Linux runtime](https://github.com/calebhren/muse-triad/releases/download/rc7/muse-triad-rc7-linux-x86_64-sm60.tar.gz)** · [SHA-256](https://github.com/calebhren/muse-triad/releases/download/rc7/muse-triad-rc7-linux-x86_64-sm60.tar.gz.sha256) · [Build from source](SETUP.md#build-the-runtime)

We tested RC7 on Ubuntu 24.04 with **16 GiB of system RAM** and three 16 GiB PCIe P100s. Check the [CPU, driver and CUDA requirements](SETUP.md#prerequisites) before installing.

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
| Context | The default is 896K. A [1M option](SETUP.md#experimental-1m-context) is available in the release and source checkout. Both use F16 KV and Q4_K weights for the target and draft. |
| Shared use | One request generates at a time. Each key gets up to three private checkpoints sharing a 3 GiB host RAM budget per key. |
| Media | A separate encoder worker shares the GPUs. The server accepts images and samples timestamped frames from silent video. |

[Follow a token through the engine](docs/ENGINEERING.md) · [How conversation reuse works](docs/RC6.md)

## Starting a chat

OpenCode and Hermes send instructions and tool descriptions with every conversation. RC6 can reuse the work of reading that text, even when a title request or a second user intervenes.

| New chat | RC5 first answer text | RC6 with a prepared prefix |
|:---|---:|---:|
| OpenCode | 15.29–15.46 s | **4.36–4.37 s** |
| Hermes | 21.46–21.69 s | **2.87–3.13 s** |

Each range covers two test identities on the same three P100s. Timing starts at the client backend and includes reasoning before visible text. RC6 had already prepared matching templates. Preparation took about 106 seconds of idle GPU time in this test. A cold request or a changed tool list can still take the full time.

RAM reuse works by default. [Opt in to prewarming](SETUP.md#prewarm-opencode-and-hermes) to prepare recurring templates after a restart. [Timings, method and limits](docs/RC6.md#measurements-on-the-three-p100-host)

## Reading long prompts

RC5 moves one third less data between cards when combining large batches of prompt rows. The benefit comes before the first token. A short follow-up that reuses a saved prompt has much less work to skip.

| New tokens to read | RC4 time | RC5 time | RC4 tok/s | RC5 tok/s | Throughput |
|:---|---:|---:|---:|---:|---:|
| 5,897 | 10.91 s | 9.32 s | 540.4 | 632.7 | +17.1% |
| 16,976 | 29.66 s | 26.53 s | 572.3 | 639.9 | +11.8% |

Two reads per size and release on the same three cards. Rates use total fresh tokens divided by total prompt time. [Trial data and method](docs/BENCHMARKS.md#rc5-prompt-processing)

## Original Scream vs. Muse Triad

The last full generation comparison used the original 768K configuration and **Duet Quick RC5** at 896K on the same host. Both used identical model weights, DFlash draft, F16 cache precision and a 150 W limit per GPU.

The [RC5 vs. RC6 control](docs/RC6.md#generation-and-correctness) measured 196.08 vs. 196.10 tok/s on coding and 113.68 vs. 113.83 tok/s on chat. The improvement in RC6 comes before the answer starts. The chart keeps the original RC5 trials and their matched baseline.

<!-- rates:start -->

**RC5** · 2026-12-29 · [engine source](https://github.com/calebhren/muse-triad/tree/2ba28e430178132a7a68b7d1a2217959348186c9)

![Original Scream and Muse Triad RC5 generation rates. The next table gives each measurement.](docs/assets/throughput.svg)

| Workload | Original Scream | Muse Triad RC5 | Change |
|:---|---:|---:|---:|
| **Coding · 149 of 336 cached** | 138.04 | 201.51 | **+45.98%** |
| Coding · 335 of 336 cached | 138.12 | 203.83 | +47.57% |
| **Chat · three tasks pooled** | 80.99 | 112.23 | **+38.57%** |
| Dialogue | 85.23 | 113.88 | +33.62% |
| Casual advice | 74.25 | 104.84 | +41.20% |
| Explanation | 84.46 | 118.89 | +40.77% |
| Reasoning and code | 105.65 | 147.36 | +39.48% |
| 54K cached answer | 96.33 | 135.03 | +40.17% |

<!-- rates:end -->

Rates measure **generated tokens per second**, including reasoning. Prompt processing and queue time are excluded. The chat mix pools dialogue, advice and explanation. The cached 54K test repeats a single retrieval question.

Only repeated workloads with equal run counts appear here. Both engines used the December 23 template date. The two engines can produce different continuations. These measurements cover the whole configuration change. See the [methodology and full results](docs/BENCHMARKS.md) for prompt processing, individual trials and earlier builds.

## Does the speedup change answer quality?

RC6 reproduced all 51 RC5 answers in the [regression check](docs/RC6.md#generation-and-correctness), including the same six token cutoffs.

**Muse Triad RC5, original Scream and llama.cpp each scored 45/51** on a small panel of coding, math, reasoning and retrieval tasks. We replayed the 51 questions on RC5 and compared the results with the earlier runs. RC5 reproduced RC4's visible answers, token counts and stop reasons on every question.

![Each column represents one question. All three engines scored 45/51. RC5 reached six token limits and each baseline reached five and answered one question incorrectly.](docs/assets/quality-rc5.svg)

RC5 passed all six Python programming tasks and all six math questions. It reached the token limit on all six of its misses. Compared with llama.cpp, RC5 missed a scheduling problem and gained a point on a disputed physics question. Excluding three flagged physics items gives **45/48 for llama.cpp, 43/48 for Scream and 44/48 for RC5**.

This is a small regression check. It can reveal a specific failure, but it cannot establish equal reasoning ability across tasks. [Scoring and limitations](docs/BENCHMARKS.md#independent-muse-check) · [Per-question results](docs/benchmarks/quality-rc5.csv)

## Validation and limits

RC5 matched RC4 on [44 regression responses](docs/BENCHMARKS.md#integrity-checks), including reasoning text and stop reasons. We also tested tools, images, silent video, cache rewind and two authenticated users. The longest full prompt used 54,008 tokens. An earlier [RC4 capacity check](docs/BENCHMARKS.md#context-capacity) left about 260 MiB free on the tightest GPU at 1M. RC5 keeps that cache layout.

The client must resend conversation history. Memory pressure can evict a saved prefix and increase the time to the first token. The [RC6 notes](docs/RC6.md) describe the memory budget and fallback behavior.

## Project resources

- [Build and test individual components](docs/BUILD.md)
- [Review the Pascal kernel changes](REVIEW.md)
- [Compare RC7 with earlier releases](docs/RELEASES.md)
- [Reproduce the published numbers](docs/BENCHMARKS.md#updating-the-results)

## Credits

[@calebhren](https://github.com/calebhren) led the three-GPU port and benchmarking. [@BradBelt444](https://github.com/BradBelt444) hosted the [test system](docs/BENCHMARKS.md#test-system) and helped validate shared use.

Muse Triad is a fork of [Megla123/Scream-P100 at c97ef29](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a) with selected changes through [5d92a63](https://github.com/Megla123/Scream-P100/tree/5d92a63336242bdd98d2914f59cfeef54f727c50). For other model families, see [upstream Scream-P100](https://github.com/Megla123/Scream-P100).

[MIT license](LICENSE) · [Attribution](NOTICE.md) · [Model license and usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main)
