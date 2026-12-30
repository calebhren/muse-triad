# Engineering Muse Triad for three PCIe P100s

[Overview](../README.md) · [Measurements](BENCHMARKS.md) · [Build](BUILD.md) · [Source](../engine-mg/src)

## The starting point

A third accelerator can increase throughput only when the time it saves exceeds the time spent sharing results with it. That matters on three PCIe Tesla P100s, where a layer can finish its local work and still have to wait for the other cards. Our goal was to use that third card for ordinary text while retaining the model, context, reasoning controls and media support.

The reference is the dual-text configuration we measured from [Scream-P100](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a). We kept the upstream Muse model implementation, quantized operations and DFlash approach as the starting point. We also carried later upstream fixes into the fork. The table describes the configurations in this experiment. It makes no claim about the speed or feature set of upstream HEAD.

| Component | Archived configuration | Muse Triad · Duet Quick RC6 |
|:---|:---|:---|
| Text compute | Two outer cards | All three cards participate in each layer |
| Vision | Third card allocated to the encoder | Split encoder with a separate worker and per-item timeout |
| Context allocation | 786,432 tokens | 917,504 tokens |
| Attention | Two natural groups of 16 queries | 12 / 12 / 8 queries with layer-specific KV placement |
| FFN | Two halves of 9,984 channels | Three slices of 6,656 channels |
| Draft and output | Original two-card text path | Three-way draft computation and vocabulary projection |
| Shared use | Baseline ran under the benchmark wrapper | Two authenticated owners, serialized generation, private prompt checkpoints |

## Following a token through one layer

![Distribution of work on a sliding-window layer](assets/partition.svg)

A **rank** is a GPU's logical position in the engine. The tested text order was outer, outer, middle. It differs from PCI bus order. Check device identities, peer access and physical placement on each new host.

1. **Read local keys and values.** Every 16 query heads share one KV head. On the 39 sliding-window layers, rank 0 takes queries 0-11 and rank 1 takes 20-31. The third rank handles 12-19, crossing the boundary at 16. Keeping both KV groups there lets those queries use local data. The eight heads have work of their own even though the other two ranks each have twelve.
2. **Distribute the expensive history.** The 13 global layers retain keys and values across the full context. Giving the same rank two KV groups on all of them would concentrate the largest allocation on one card. The loader alternates which rank crosses the boundary. This yields 18, 17 and 17 global KV banks. The slices are chosen at upload and stay in place during inference.
3. **Combine the attention result.** Each rank produces a partial output. Kernels exchange the contributions over peer links. The tuned variants inspect several incoming packets before checking again, while retaining the required synchronization and addition order for that path.
4. **Compute the feed-forward network.** The gate projection decides how strongly to pass each feature from the up projection. For one input vector, the hidden features are `SiLU(gate(x)) × up(x)`. Each card computes its third and applies the corresponding down projection. A second exchange combines the contributions. Only the large intermediate dimension splits exactly three ways.

The optional [1M profile](../SETUP.md#experimental-1m-context) adds 131,072 positions. Each global bank stores 512 bytes per position. With 18, 17 and 17 banks that adds 1,152, 1,088 and 1,088 MiB, matching the [measured increase](BENCHMARKS.md#context-capacity). The sliding windows stay fixed.

The 896K allocation needed additional VRAM. In the earlier matched Flow comparison, moving from 768K to 896K used an additional 1,152 / 1,088 / 1,088 MiB at readiness in physical GPU order. The same-date coding difference was only 0.19%. Capacity and the actual length of a request affect different parts of the cost.

**Source** · [model loader and layer execution](../engine-mg/src/mg.cu) · [peer exchange](../engine-mg/src/tp_kernels.cuh) · [FFN kernels](../engine-mg/src/ffn.cuh)

## Why coding and conversation behave differently

DFlash proposes several continuations. Muse checks a window of candidates in a single target pass. A predictable stretch of code can let the server emit several tokens per pass. In dialogue, the first disagreement often comes sooner, so checking a wide window can waste computation. The planner uses recent acceptance to decide how much to verify. The target still checks the candidates and governs which tokens are emitted.

The engine can reuse weight reads across several rows in a verification window. Widths of one to four rows need different launch choices from wider windows. We profiled all 52 layers, tuned the projections and reductions by width and kept settings in one launcher. Users never have to choose a separate engine for code or conversation. Final vocabulary scoring is split as well, in groups of 32 rows.

Since RC4, the engine has used one verification row for an alternate continuation when two draft scores are close and a later guess has low confidence. The two branches share the same verified prefix. If Muse selects the alternate, the engine commits its KV state and hidden features. Otherwise it keeps the main path or stops at the first disagreement. The optimization is limited to eligible short windows. At width eight, the attention kernel processes two queries and two heads together when the key range is contiguous and fits in nine tiles. It falls back at wraparound and for longer ranges.

**Source** · [DFlash](../engine-mg/src/mg_draft.cuh) · [window kernels](../engine-mg/src/mg_win.cuh) · [serving logic](../engine-mg/src/q4e_serve.cpp) · [width settings](../release/flow-auto) · [short-window settings](../release/burst-eval)

## RC5 prompt processing

During prefill, the output projection and the feed-forward down projection each produce a partial row on every card. RC4 sent each partial row to both peers. That took six row transfers, and each GPU repeated the same addition.

RC5 divides the rows in each prefill stream into three contiguous ranges. For one range, two GPUs send partials to the GPU responsible for its sum. That card evaluates `(rank 0 + rank 1) + rank 2` in FP32 and returns the sum to both peers. This takes four transfers per row. It reuses existing inbox storage. CUDA events keep the gather behind the sends and the normalization behind the gather.

The extra synchronization costs time on small batches. A stream with fewer than 128 rows keeps the direct exchange. Generation and DFlash verification keep their existing schedules.

[Transfer order](../engine-mg/src/tp_run.cuh) · [FP32 sum](../engine-mg/src/tp_kernels.cuh) · [CPU checks](../tests/test_prefill.py)

## Which changes earned their place?

These experiments used earlier three-card builds. Each line compares a change against its own contemporaneous control. Their effects interact, so the percentages cannot be added to explain the complete two-to-three-card gain.

| Experiment | Evidence from its own control | Decision |
|:---|:---|:---|
| Adaptive verification | Six 512-token sieve replies took 570 rounds, down from 606. The combined launcher including projection tuning went from 185.41 to 191.13 tok/s. | Keep automatic selection |
| Five- and six-row projections | Six sieve repeats rose from 194.28 to 195.14 tok/s. The 18-reply mixed rate rose 0.28%. | Keep width-specific settings |
| Short verification windows | Across 1,650 chat rounds per side the mean target pass fell from 16.801 to 16.481 ms. The number of rounds stayed the same. | Keep separate short-window tuning |
| CUDA Graphs prototype | Two coding runs fell from 179.15 to 176.12 tok/s. The build also used 186 MiB more on each GPU. | Leave out of the serving profile |

### Isolating communication from computation

In one instrumented Flow build, settings changed only between replies. We rotated among a warmed control and the three changes below. Each setting received the same seven requests in the same order. All 77 requests matched the Short-Windows input, output, cache and finish checks. The largest isolated chat improvement in this run came from synchronization.

| Enabled changes | Five-task chat tok/s | Coding tok/s | Cached coding tok/s |
|:---|---:|---:|---:|
| Warmed control | 114.27 | 195.58 | 194.91 |
| DFlash only | 114.77 | 196.46 | 195.98 |
| FFN only | 115.02 | 196.26 | 195.80 |
| Synchronization only | 115.71 | 196.69 | 196.27 |
| All three | 116.49 | 197.31 | 196.93 |

A host waiting for a CUDA stream may be waiting for the underlying computation too. Adding the host's wait time to the GPU time would double-count work. We used end-to-end timings to decide whether a faster operation mattered to the person waiting for the answer.

## Time before the first token

Generation speed tells only part of the story. A new conversation can require a title request, template rendering, tokenization, prompt processing and a wait behind another owner.

- **Title generation.** The special title rule applies to recognized title requests. Normal replies keep their requested reasoning setting.
- **Tokenization and dates.** Each owner gets a bounded tokenizer cache. A client can supply the conversation's start date in `chat_template_kwargs.current_date` so the first matching tokens remain stable across midnight. Without an override the default date still advances.
- **Parking.** The service can save up to three matching text prefixes per authenticated identity. It checks the owner, tokens and origin before replay and publishes a new entry only after a successful request. Reloading a prefix avoids recomputing it. If admission fails, the server can process the history again.
- **Idle preparation.** With [profile learning](RC6.md) enabled, the server can prepare recurring instructions and tool schemas before the first chat. The worker checks the complete saved tokens even when a client hint matches.
- **Media.** Images and timestamped pairs of video frames use a separate worker. Timeout and malformed-response checks allow the request to fail cleanly. A worker timeout cannot recover a wedged kernel or device. Video is visual only, and clients must actually send the media.

The generic shared parking pool stays disabled. [RC2](../PARKING_RESULTS.md) allowed 1 GiB per owner. [RC3](../RC3.md) compares duplicate global KV data before storing a single copy. That takes the global portion from 26 to 13 KiB per token. Sliding windows, draft features, token IDs and block rounding add other costs. On restore, the engine fills each required GPU bank from the verified copy.

Each owner can use up to 3 GiB subject to live pressure. Two 99,328-token prefixes occupied 3.44 GiB together. New allocations require headroom above the 6 GiB available-memory floor. An isolated stall can suspend new allocations without evicting an existing checkpoint. More serious pressure still shrinks or clears the cache. The client sends history again on every turn.

**Source** · [HTTP wrapper](../engine-mg/serve/video_server.py) · [checkpoint logic](../engine-mg/src/boundary.inc) · [media decoder](../engine-mg/serve/decoder.py)

## What we brought forward from upstream

The [Pascal scheduling correction](https://github.com/Megla123/Scream-P100/issues/103), [tokenizer work](https://github.com/Megla123/Scream-P100/tree/5d92a63336242bdd98d2914f59cfeef54f727c50/engine-m5n), [vision watchdog](https://github.com/Megla123/Scream-P100/pull/104) and [date support](https://github.com/Megla123/Scream-P100/pull/114) informed RC1. Upstream's parking implementation supplied the starting primitives for saving and restoring state. We integrated them with authenticated ownership, the three-way layout and pressure controls.

For the Pascal machine-code optimization, we compared a fresh nvcc build with the rewritten binary. The conservative pass changed 41 of 825 kernel variants and left ambiguous cases alone. RC2 and RC3 retained the corrected RC1 CUDA code sections byte for byte. See the [original offline review](../REVIEW.md) for the disassembly checks and the [later serving results](../PARKING_RESULTS.md) for the hardware evidence.
