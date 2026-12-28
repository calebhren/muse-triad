![Muse Triad — Three Teslas. One Muse. Glimmer 1.5 30B INT4 on three Tesla P100s.](docs/assets/muse-triad.svg)

# Muse Triad

[Build and run](SETUP.md) · [How it works](docs/ENGINEERING.md) · [Benchmark data](docs/BENCHMARKS.md) · [Release history](docs/RELEASES.md) · [Upstream Scream-P100](https://github.com/Megla123/Scream-P100)

**Muse Triad** runs **Muse Glimmer 1.5 30B INT4** across three 16 GiB NVIDIA Tesla P100s. All three cards participate in text generation. The same engine handles reasoning, tool calls, images and silent video.

The project builds on the [Muse implementation in Scream-P100](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a/engine-mg). For other model families, hardware profiles or the upstream multi-engine installer, use [Scream-P100](https://github.com/Megla123/Scream-P100).

| Component | Tested configuration |
|:---|:---|
| Model | Muse Glimmer 1.5 30B · INT4 Q4_K target and Q4_K DFlash draft |
| Machine | Three PCIe Tesla P100 16 GiB cards · 150 W setting per card · 16 GiB host RAM |
| Context | 896K allocated · 917,504 tokens · F16 key/value cache |
| Runtime | Linux x86-64 · NVIDIA R580 · CUDA 12.9 · Pascal SM60 |
| Server | Authenticated loopback HTTP · streaming · two owners · one active generation |
| Current build | [Duet Quick RC3](RC3.md) · [Source release](https://github.com/calebhren/muse-triad/releases/tag/rc3) · Supply your own weights and vision projector |

## Why a third P100?

In our original setup the outer cards ran Muse. The middle card handled vision and sat idle during ordinary text conversations. Could it help decode every token despite the cost of exchanging data over PCIe?

On the broader test suite, the time to generate 512 coding tokens fell from **3.71 to 2.65 seconds**. Pooled conversation throughput rose from **80.99 to 113.82 tokens/s**. Processing a 54K prompt improved by **25.92%**. The largest reduction in waiting time came from saving enough state to [resume two long conversations](#switching-between-two-conversations).

## How the work is split

![A sliding-window layer splits 19,968 feed-forward channels evenly and assigns 12, 12 and 8 query heads to the three GPUs.](docs/assets/partition.svg)

1. **Feed-forward layers.** Each GPU evaluates 6,656 of the 19,968 channels in all 52 layers. The gate, up and down projections, draft model and final vocabulary scoring all use the third card.
2. **Attention.** Muse has 32 query heads and only two key/value groups. A 12 / 12 / 8 split lets each GPU read what it needs locally. Across the 13 global layers, the loader rotates which card stores both groups. The weights stay in place during generation.
3. **Speculative decoding.** DFlash proposes tokens and Muse verifies them. Predictable code often accepts longer runs than dialogue. One launcher selects kernels for different window sizes, so a user can move between chat and code in the same session.
4. **Serving.** The wrapper handles owner-scoped tokenization, title requests and stable conversation dates. A separate vision worker handles images and timestamped video frames. Clients must forward the media for the model to see it.

[Follow a token through the engine](docs/ENGINEERING.md) · [Explore the source](engine-mg/src) · [Read the Pascal kernel review](REVIEW.md)

## Original Scream vs. Muse Triad

Our archived **two-GPU Muse text configuration** used 768K context. **Duet Quick RC3**, the current Muse Triad release, uses three GPUs and 896K. Both used the same target weights, draft model, KV precision and power settings. The comparison measures the combined engine changes on this machine against the archived upstream revision.

Rates are in **tokens per second**. Runs are listed as original / RC3. Generation includes reasoning and excludes the prompt pass. The 54K prompt processing row measures prefill.

<!-- rates:start -->

**RC3** · 2026-12-28 · [engine source](https://github.com/calebhren/muse-triad/tree/b50f6178d2ed182d02e618f77373fca6b017244e)

![Original Scream and Muse Triad RC3 generation rates. The next table gives each measurement.](docs/assets/throughput.svg)

| Workload | Original Scream | Muse Triad RC3 | Change | Runs |
|:---|---:|---:|---:|---:|
| **Coding · 149 of 336 cached** | 138.04 | 193.28 | **+40.01%** | 2 / 5 |
| Coding · 335 of 336 cached | 138.12 | 192.69 | +39.50% | 2 / 5 |
| **Chat · three tasks pooled** | 80.99 | 113.82 | **+40.54%** | 6 / 6 |
| Dialogue | 85.23 | 119.82 | +40.59% | 2 / 2 |
| Casual advice | 74.25 | 104.75 | +41.09% | 2 / 2 |
| Explanation | 84.46 | 118.14 | +39.88% | 2 / 2 |
| Reasoning and code | 105.65 | 146.37 | +38.54% | 2 / 2 |
| Seeded postcard · temperature 0.7, approximate | 96.69 | 94.05 | −2.73% | 1 / 1 |
| Ring buffer lookup | 125.93 | 176.18 | +39.90% | 1 / 1 |
| Cache rewind | 158.67 | 198.17 | +24.90% | 1 / 1 |
| 13-token answer | 146.73 | 193.74 | +32.04% | 1 / 1 |
| Image answer · decode only | 117.79 | 165.58 | +40.57% | 1 / 1 |
| **54K prompt processing** | 427.18 | 537.92 | **+25.92%** | 1 / 1 |
| 54K answer | 91.16 | 126.54 | +38.82% | 1 / 1 |
| 54K cached answer | 96.33 | 129.71 | +34.65% | 20 / 20 |

<!-- rates:end -->

The chat mix pools dialogue, casual advice and explanation. The image row excludes encoding. The postcard was slower on RC3, with one seeded answer per build and a two-token difference in cache reuse. [Methodology and per-request records](docs/BENCHMARKS.md)

**Why some coding runs exceed 200 tok/s.** The table compares the original December 23 template date with the December 28 RC3 suite. With a December 26 template date the same RC3 engine reached **203.05 tok/s**, versus **203.22** on RC2. Even a date token can change the continuation and how many draft tokens Muse accepts. See the [controlled date experiment](RESULTS.md).

<details>
<summary>Earlier comparison · the same December 23 template date on both engines</summary>

This earlier comparison used **Flow 896K** on three cards. It includes both turns of the multi-turn test, which the RC3 panel omitted. The five-task result therefore covers a different mix from the three-task RC3 row above.

| Workload | Original · 2 GPUs | Flow · 3 GPUs | Change |
|---|---:|---:|---:|
| Coding · 149 of 336 cached | 138.04 | 205.24 | +48.68% |
| Coding · 335 of 336 cached | 138.12 | 205.26 | +48.60% |
| Chat · five tasks pooled | 81.85 | 115.40 | +40.99% |
| Dialogue | 85.23 | 114.38 | +34.21% |
| Casual advice | 74.25 | 105.84 | +42.55% |
| Explanation | 84.46 | 120.41 | +42.56% |
| First turn | 82.02 | 121.38 | +47.99% |
| Follow-up | 89.98 | 130.13 | +44.62% |
| Reasoning and code | 105.65 | 149.00 | +41.03% |
| Seeded postcard · approximate | 96.69 | 136.28 | +40.95% |
| Ring buffer lookup | 125.93 | 161.99 | +28.63% |
| Cache rewind | 158.67 | 204.94 | +29.16% |
| 13-token answer | 146.73 | 205.05 | +39.75% |
| Image answer · generation only | 117.79 | 182.96 | +55.32% |
| 54K prompt processing | 427.18 | 540.62 | +26.55% |
| 54K answer | 91.16 | 148.30 | +62.68% |
| 54K cached answer | 96.33 | 136.13 | +41.31% |

</details>

## Switching between two conversations

When a second person uses the server, the active GPU state changes. The client sends its history again on the next turn. If that history matches a saved prefix for the same authenticated owner, the engine restores the prefix from system RAM and processes the remaining text. A miss costs time, and the full request can still run.

| Time until both streamed answers finished | RC2 | RC3 |
|:---|---:|---:|
| 9,216 and 15,361 input tokens | 5.73 s | 5.72 s |
| 99,648 tokens each, first paired return | 407.90 s | 5.83–5.86 s |

In the long test, RC2 reprocessed both prompts. RC3 restored **99,328 tokens per owner** on eight of eight returns across two launch orders. Each checkpoint used **1.72 GiB**. A cold 99,648-token prompt still took about **204 seconds**. The server queues the second request while it generates the first answer.

RC3 allows up to 3 GiB per owner when resources permit. It can shorten, skip or evict a checkpoint under pressure. Restarting clears the parked state. The model's context limit is independent of parking capacity. [Memory policy and limitations](RC3.md) · [Return timings](docs/benchmarks/returns.csv)

## What we verified

The RC3 regression suite matched RC2 on **44 responses, 112 named checks and 226 logit digests**. The reference missed one coding problem. The checks cover fixed seeds, tool calls, cache rewind, images, reversed silent clips and retrieval at 54,008 tokens. They do not establish identical generations across all hardware layouts or full 896K occupancy.

## Where to start

- **Run Muse** with the [Linux build and startup guide](SETUP.md). The public release ships source. Weights, runtime libraries, credentials and host-specific administration stay outside the repository.
- **Understand the project** through [the evolution from Flow to Duet Quick](docs/RELEASES.md) and [experiments that helped or fell short](docs/ENGINEERING.md#which-changes-earned-their-place).
- **Compare changes** with [the benchmark protocol](docs/BENCHMARKS.md#updating-the-results). Keep earlier data and include regressions alongside gains.

## Credits

This fork builds on [Megla123/Scream-P100 at c97ef29](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a) with selected changes through [5d92a63](https://github.com/Megla123/Scream-P100/tree/5d92a63336242bdd98d2914f59cfeef54f727c50). The comparison above refers to our archived setup. Upstream continues to evolve. See [LICENSE](LICENSE) and [NOTICE](NOTICE.md) for attribution.
