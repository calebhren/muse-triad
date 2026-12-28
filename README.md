![Muse Triad — Three Teslas. One Muse. Glimmer 1.5 30B INT4 on three Tesla P100s.](docs/assets/muse-triad.svg)

# Muse Triad

**Run Muse Glimmer 1.5 30B INT4 on three NVIDIA Tesla P100s.** Muse Triad distributes text generation across all three cards and serves the model through a local OpenAI-compatible API. One configuration supports chat, reasoning, tool calls, images and silent video.

[Installation](SETUP.md) · [API and clients](SETUP.md#connect-a-client) · [Architecture](docs/ENGINEERING.md) · [Benchmarks](docs/BENCHMARKS.md) · [Releases](docs/RELEASES.md)

## Quick start

The tested server uses **three 16 GiB PCIe P100s**, Ubuntu 24.04, NVIDIA R580 and CUDA 12.9. Building requires **29 GiB of available system RAM**. A 16 GiB inference server can run a [bundle built on a separate PC](SETUP.md#build-on-another-machine).

Once the [prerequisites](SETUP.md#prerequisites) are installed, run these commands in a Linux terminal.

```bash
git clone https://github.com/calebhren/muse-triad.git
cd muse-triad
./triad build
./triad download
./triad serve
```

The download retrieves **19.23 GB** of [model files from Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) and verifies their checksums. Already have the three files? Skip the download and use `./triad serve /path/to/models`.

Keep the server running. Open a second terminal in the checkout to verify authentication and send a first message.

```bash
./triad check
./triad chat "Explain why the sky is blue in two sentences."
```

The server listens on `http://127.0.0.1:8080/v1`. Two client keys are created locally on first launch. [Connect a client](SETUP.md#connect-a-client) or [troubleshoot startup](SETUP.md#troubleshooting).

## What changes with three GPUs?

In the original [Scream-P100 Muse engine](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a/engine-mg) we measured, two P100s generated text while the third handled vision. Muse Triad puts all three cards to work on each text request. This repository focuses exclusively on Glimmer 1.5 30B. [Upstream Scream-P100](https://github.com/Megla123/Scream-P100) covers other model families.

![A sliding-window layer distributes 19,968 feed-forward channels evenly and assigns 12, 12 and 8 query heads to the three GPUs.](docs/assets/partition.svg)

| Component | How Muse Triad distributes the work |
|:---|:---|
| Feed-forward network | Each card handles 6,656 channels in every one of the 52 layers. |
| Attention | Each sliding-window layer assigns 12, 12 and 8 query heads. The global layers rotate which card stores both key/value groups. |
| Speculative decoding | All three cards run DFlash and score the vocabulary. Muse verifies draft tokens before accepting them. |
| Context | The release allocates 917,504 tokens (896K) with an F16 KV cache. Both the target and draft use Q4_K weights. |
| Shared use | One request generates at a time. Each authenticated owner can keep a separate reusable text prefix in system RAM. |
| Media | A separate encoder worker shares the GPUs. The server accepts images and samples timestamped frames from silent video. |

[Follow a token through the engine](docs/ENGINEERING.md) · [How conversation reuse works](RC3.md)

## Original Scream vs. Muse Triad

The original configuration used two GPUs for text and 768K context. **Duet Quick RC3** uses three GPUs for text and 896K context. We kept the same host, weights, draft model, KV precision and 150 W setting per GPU.

<!-- rates:start -->

**RC3** · 2026-12-28 · [engine source](https://github.com/calebhren/muse-triad/tree/b50f6178d2ed182d02e618f77373fca6b017244e)

![Original Scream and Muse Triad RC3 generation rates. The next table gives each measurement.](docs/assets/throughput.svg)

| Workload | Original Scream | Muse Triad RC3 | Change |
|:---|---:|---:|---:|
| **Chat · three tasks pooled** | 80.99 | 113.82 | **+40.54%** |
| Dialogue | 85.23 | 119.82 | +40.59% |
| Casual advice | 74.25 | 104.75 | +41.09% |
| Explanation | 84.46 | 118.14 | +39.88% |
| Reasoning and code | 105.65 | 146.37 | +38.54% |
| 54K cached answer | 96.33 | 129.71 | +34.65% |

<!-- rates:end -->

Rates measure **generated tokens per second**, including reasoning. Prompt processing and queue time are excluded. The chat mix pools dialogue, advice and explanation. The cached 54K test repeats a single retrieval question.

Only repeated workloads with equal run counts appear here. The template dates differed, so output tokens can differ. These measurements cover the whole configuration change. See the [methodology and full results](docs/BENCHMARKS.md) for coding, prefill, slower cases and earlier builds.

## Validation and limits

RC3 matched RC2 on 44 regression responses, 112 named checks and 226 logit digests. Both versions missed one coding problem. Testing included fixed seeds, tools, cache rewind, images, reversed silent clips and retrieval at 54,008 tokens. We have not tested a fully occupied 896K context.

The client must resend conversation history. Memory pressure can evict a saved prefix and increase the time to the first token. The [RC3 notes](RC3.md) describe the memory budget, two-user tests and fallback behavior.

## Project resources

- [Build and test individual components](docs/BUILD.md)
- [Review the Pascal kernel changes](REVIEW.md)
- [Compare Flow, Duet and Duet Quick](docs/RELEASES.md)
- [Reproduce the published numbers](docs/BENCHMARKS.md#updating-the-results)

Muse Triad is a fork of [Megla123/Scream-P100 at c97ef29](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a) with selected changes through [5d92a63](https://github.com/Megla123/Scream-P100/tree/5d92a63336242bdd98d2914f59cfeef54f727c50). The historical comparison applies to the archived revision. Upstream continues to evolve.

[MIT license](LICENSE) · [Attribution](NOTICE.md) · [Model license and usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main)
