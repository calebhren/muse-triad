![Muse Glimmer 1.5 · 30B INT4 inference on three Tesla P100s](docs/assets/muse.svg)

# Muse Glimmer on three P100s

[Install RC2](SETUP.md)  ·  [Download](https://github.com/calebhren/muse-triple-p100/releases/tag/rc2)  ·  [Engineering notes](docs/ENGINEERING.md)  ·  [Benchmarks](#original-scream-vs-duet-quick-rc2)  ·  [Release history](docs/RELEASES.md)

The third P100 in our original [Scream-P100](https://github.com/Megla123/Scream-P100) setup spent most of a text conversation idle. It handled images while the two outer cards ran the language model. **Duet Quick** puts all three cards to work on every transformer layer and keeps vision available.

On this machine the change took a 512-token coding answer from **3.71 to 2.64 seconds of generation**. For two people alternating between long chats, saving each person's reusable prompt state made an even larger difference to waiting time.

| Model | Hardware | Active context | Serving |
|:---|:---|:---|:---|
| Muse Glimmer 1.5 30B · INT4 Q4_K | 3 × 16 GiB PCIe P100 · 150 W limit each | 896K · 917,504 tokens · F16 KV | Q4_K DFlash · streaming · images · silent video |

## Original Scream vs. Duet Quick RC2

The original text engine used two GPUs and 768K context. RC2 uses three and 896K. Both used the same model weights, draft model, cache precision and configured power limits. The archived requests match, although template dates, warmups and generated answers can differ. These results compare the two complete systems.

All rates are **tokens per second**. Runs are listed as original / RC2. Generation includes reasoning. Only the prompt processing row measures prefill.

<!-- rates:start -->

**RC2** · 2026-12-28 · [engine source](https://github.com/calebhren/muse-triple-p100/tree/4f38c730eee26dfede05fe18a21f685a75a9ecd5)

![Original Scream and RC2 generation rates. The next table gives each measurement.](docs/assets/throughput.svg)

| Workload | Original Scream | RC2 | Change | Runs |
|:---|---:|---:|---:|---:|
| **Coding · 149 of 336 cached** | 138.04 | 194.04 | **+40.56%** | 2 / 5 |
| Coding · 335 of 336 cached | 138.12 | 193.49 | +40.08% | 2 / 5 |
| **Chat · three tasks pooled** | 80.99 | 114.19 | **+40.99%** | 6 / 6 |
| Dialogue | 85.23 | 120.29 | +41.14% | 2 / 2 |
| Casual advice | 74.25 | 104.93 | +41.33% | 2 / 2 |
| Explanation | 84.46 | 118.62 | +40.45% | 2 / 2 |
| Reasoning and code | 105.65 | 147.09 | +39.22% | 2 / 2 |
| Seeded postcard · temperature 0.7, approximate | 96.69 | 93.56 | −3.23% | 1 / 1 |
| Ring buffer lookup | 125.93 | 175.48 | +39.35% | 1 / 1 |
| Cache rewind | 158.67 | 197.67 | +24.58% | 1 / 1 |
| 13-token answer | 146.73 | 194.03 | +32.24% | 1 / 1 |
| Image answer · decode only | 117.79 | 165.62 | +40.60% | 1 / 1 |
| **54K prompt processing** | 427.18 | 538.48 | **+26.05%** | 1 / 1 |
| 54K answer | 91.16 | 126.37 | +38.63% | 1 / 1 |
| 54K cached answer | 96.33 | 129.91 | +34.85% | 20 / 20 |

<!-- rates:end -->

The chat mix pools dialogue, casual advice and explanation. The postcard is one sampled reply per build, with two extra input tokens cached on RC2. The image row measures generation after encoding. [Timing definitions, per-run data and limitations](docs/BENCHMARKS.md)

**Where did the 203 tok/s run go?** The [packaged test](PARKING_RESULTS.md) reached **203.46 tok/s** with the December 26 prompt date. The table uses the December 28 suite. Changing a single date token can change which draft tokens the model accepts. [The controlled date comparison](RESULTS.md) explains why both numbers are useful.

<details>
<summary>Earlier comparison · the same December 23 template date on both engines</summary>

This earlier comparison used **Flow 896K** on three cards. It includes both turns of the multi-turn test, which the latest RC2 panel omitted. The five-task result therefore covers a different mix from the three-task RC2 row above.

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

## How the third GPU helps

![One sliding-window layer has three equal FFN partitions and query-head counts of 12, 12 and 8. Rank two reads both KV groups.](docs/assets/partition.svg)

**Split what divides evenly.** Each of the 52 layers has 19,968 feed-forward channels. Every GPU computes 6,656, including the gate, up and down projections. The output vocabulary and the DFlash drafter also span all three cards.

**Keep attention local.** The model has 32 query heads and two key/value groups. The 12 / 12 / 8 arrangement gives each rank the KV state its queries need. For global layers, the loader rotates which rank needs both groups. The placement is fixed when weights load.

**Spend less time waiting.** The engine chooses verification kernels by how many candidate tokens it needs to check. It combines partial results over PCIe and checks incoming data in groups. The target model still verifies the proposed tokens. [Read the design and experiments](docs/ENGINEERING.md)

## What changes when two people share the server?

The server generates one answer at a time. RC2 keeps one reusable text prefix per authenticated owner, subject to memory pressure. When another user finishes, a returning user can skip most of the work of reading their conversation again.

| Matched two-user workload | RC1 | RC2 engine · 1 GiB per owner |
|:---|---:|---:|
| First token on A's return | 15.95 s | 2.02 s |
| First token on B's queued return | 43.52 s | 5.11 s |
| **Both responses complete** | **44.12 s** | **5.72 s** |
| Six requests including cold opens | 130.70 s | 54.52 s |

B arrived about 180 ms after A. Both prompts were synthetic, with 9,216 and 15,361 input tokens. Saving the first checkpoint added about 0.4–0.5 s per cold open. Solo generation stayed essentially flat. The largest measured checkpoint held **18,432 tokens per owner**. The client still sends conversation history, and the full 896K context stays available on a cache miss. [Memory safeguards and stress tests](PARKING_RESULTS.md)

## Verification and limits

All 44 integrity responses matched the earlier corrected three-GPU reference, including the same missed coding problem. Both scored **43/44**. Across two launches, 112 named checks and 113 prompt/final logit hash pairs matched. Tests included seeded sampling, tools, cache rewind, images, reversed silent clips and retrieval at 54,008 tokens. We did not fill the entire 896K context or establish identical output across every possible two- and three-GPU run.

## Working with the project

- **Run it** with the [Linux setup guide](SETUP.md). Bring compatible runtime libraries, model files, a projector and your own credentials. Check peer access and card order before serving.
- **Build it** with the [CUDA 12.9 and SM60 instructions](docs/BUILD.md). The inference host can run the packaged engine with less memory than the compiler needs.
- **Improve it** using the [benchmark protocol](docs/BENCHMARKS.md#updating-the-results) and [release history](docs/RELEASES.md). Keep the original baseline and record regressions alongside wins.

## Credits

This fork builds on [Megla123/Scream-P100 at c97ef29](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a) with selected changes through [5d92a63](https://github.com/Megla123/Scream-P100/tree/5d92a63336242bdd98d2914f59cfeef54f727c50). The comparison above refers to our archived setup. Upstream continues to evolve. See [LICENSE](LICENSE) and [NOTICE](NOTICE.md) for attribution.
