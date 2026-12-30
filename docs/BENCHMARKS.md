# Muse Triad benchmark protocol

[Front-page results](../README.md#original-scream-vs-muse-triad) · [Timing records](benchmarks/rc5.csv) · [Renderer](../tools/render_benchmarks.py) · [Release history](RELEASES.md)

## RC6 response latency

[Client measurements](RC6.md#measurements-on-the-three-p100-host) · [Anonymized records](benchmarks/rc6-latency.csv)

The first reasoning and answer times start at the client backend. Prompt processing covers the main request only. The matched generation chart below remains on RC5 because the RC6 controls used a different run schedule.

## How to read the comparison

The question was whether a third PCIe P100 could earn its place in a text-serving machine. We compared the original two-card text configuration against the complete three-card engine on the same host. This measures the effect of the hardware layout, kernels, planner and serving changes together. It cannot isolate the contribution of the third card alone. For smaller controlled experiments, see [engineering notes](ENGINEERING.md#which-changes-earned-their-place).

| Setting | Original Scream | Muse Triad · Duet Quick RC5 |
|:---|:---|:---|
| Physical hardware | 3 × 16 GiB Tesla P100 PCIe | Same |
| Text / vision | 2 text cards, 1 vision card | 3 text cards, split vision |
| Power setting | 150 W per GPU | Same |
| Target / draft / KV | Glimmer 1.5 30B Q4_K / DFlash Q4_K / F16 | Same |
| Context capacity | 786,432 | 917,504 |
| Benchmark date in template | December 23, 2026 | December 23, 2026 |
| Short fixture | Two passes | Two passes |
| Long retrieval | 54,008 inputs, 20 cached repeats | Same |

## Test system

Both configurations ran on the same Core i7-5930K host with about 15.5 GiB of usable RAM, 4 GiB of swap and stock NVIDIA drivers. The CUDA build targeted Pascal SM60.

The RC5 HTTP run peaked at 14,859 / 14,671 / 14,925 MiB and 43 / 56 / 47 °C in physical card order. The largest sampled power reading was 164.24 W with 150 W configured. The separate integrity run peaked at 170.27 W and 57 °C. The driver setting applies over time.

The three PCIe P100s shared forced-air cooling. Each card had its own 150 W driver limit. In the RC4 HTTP run, the three cards peaked at 14,857 / 14,669 / 14,923 MiB of VRAM and 40 / 51 / 44 °C in physical GPU order. The 150 W setting regulates power over time. The highest individual reading in that run was 164.85 W. The separate integrity and two-owner run reached 178.15 W and a peak temperature of 57 °C. See [telemetry limitations](../PARKING_RESULTS.md).

## Evidence and comparability

**Original.** We used the historical short and long archives named `og23short` and `og23long`. The second archive's coding warmup does not count as a timed short run. The short panel provides the 336-token prime sieve, dialogue, casual advice, explanation, reasoning and sampled postcard. The long panel provides the ring retrieval, rewind, short answer, image and 54K tasks.

**RC4 and RC5.** On December 29, 2026 we replayed the original requests through the authenticated HTTP server with the December 23 template date. Both sides have 38 measurements including the sampled postcard. The two coding conditions share the same 336-token prompt. The first reuses 149 tokens and the second reuses 335. Each generated 512 tokens per run. The front page shows only equal counts with at least two observations on each side.

The [RC5 HTTP run](benchmarks/rc5.csv) used the public worker and tokenizer. Its input hashes, cache counts, generated lengths, finishes and complete response hashes matched the [RC4 archive](benchmarks/rc4.csv) on all 38 timed requests. The comparison with original Scream uses the same archived baseline as RC4.

All 38 request hashes and cache splits matched. Only 5 of the 38 output hashes matched original Scream. That corresponds to 4 of 11 distinct requests. The initial 54K query and its 20 cached repeats account for 21 of the 33 differences. Both engines retrieved the correct marker. Hashes include reasoning and do not grade answer quality. The two GPU layouts can choose different tokens at a near tie. For example, the original 54K answer contained 77 tokens and both RC4 and RC5 emitted 74. Repeating the cached request 20 times measures timing variation for one question. It does not add 20 distinct retrieval problems.

The timing harness checked required markers and lengths. It did not execute generated programs or grade open-ended prose. Several requests hit their generation limit, and the 13-token test had no visible answer on either engine. Treat these as speed measurements.

## RC5 prompt processing

On December 29, 2026, we compared the [new reduction](ENGINEERING.md#rc5-prompt-processing) with RC4 on the same three cards at 896K. Two prompts with short retrieval answers were submitted twice per build. We checked the input hash, cache split, full response hash, output length and stop reason against the reference on every read. RC4 readings came from two earlier launches. RC5 used two separate launches, each warmed with the same seeded explanation request that directly preceded the two RC4 prompts. A preliminary read following a long retrieval had a different cache split and was excluded. Rates pool fresh tokens over measured prompt time. The wall clock to the first visible answer also includes queueing, tokenization and any reasoning before the answer.

| Fresh tokens | RC4 mean | RC5 mean | RC4 tok/s | RC5 tok/s | Change |
|---:|---:|---:|---:|---:|---:|
| 5,897 | 10.91 s | 9.32 s | 540.4 | 632.7 | +17.1% |
| 16,976 | 29.66 s | 26.53 s | 572.3 | 639.9 | +11.8% |

[Individual measurements](benchmarks/rc4-vs-rc5-prefill.csv) include the exact cache count on each request. These two sizes illustrate the scale of the improvement on this host. They do not characterize all prompt lengths.

On the separate 54,008-token retrieval request, each build read 53,859 tokens after reusing 149. RC4 processed 539.46 tokens/s and RC5 589.31 (+9.2%). This is one observation per build.

### Single observations

Each row below has one request per engine. The 54K prompt and answer rows time two stages of the same request. These measurements are descriptive and excluded from the front page.

| Workload in tokens/s | Original Scream | RC5 | Change |
|:---|---:|---:|---:|
| Seeded postcard | 96.69 | 101.29 | +4.76% |
| Ring buffer lookup | 125.93 | 166.34 | +32.08% |
| Cache rewind | 158.67 | 198.57 | +25.15% |
| 13-token answer | 146.73 | 194.03 | +32.24% |
| Image answer, generation only | 117.79 | 179.42 | +52.32% |
| 54K prompt processing | 427.18 | 589.31 | +37.95% |
| 54K answer | 91.16 | 147.88 | +62.23% |

### Historical comparison of RC3 and RC4

On the [December 28 template](benchmarks/rc3-vs-rc4.csv), we compared the December 29 RC4 HTTP run with archived RC3 on the same three cards. Five runs per build with 149 cached tokens averaged 193.28 and 196.20 tok/s respectively (+1.51%). Dialogue moved from 119.82 to 118.78 tok/s (−0.87%). These are separate visits to the server. The template date and benchmark protocol both matter when comparing coding results.

The December 29 engine-only test kept the three-card layout, target, draft, sampler and 896K allocation fixed. It ran two launches of each engine in reverse order around a separate experiment. The 31 requests per launch included warmups and cache controls. Only timed requests contributed to these pooled generation rates. Each release generated 9,568 timed tokens. The prime-sieve workload is part of the total.

| Workload | Tokens per release | RC3 tok/s | RC4 tok/s | Change |
|:---|---:|---:|---:|---:|
| Prime sieve | 2,048 | 203.120 | 209.221 | +3.00% |
| Additional conversation tasks | 2,048 | 117.106 | 117.457 | +0.30% |
| Additional coding tasks | 2,048 | 144.332 | 145.831 | +1.04% |
| Seeded generation | 1,536 | 125.611 | 126.136 | +0.42% |
| All timed tasks | 9,568 | 143.330 | 145.037 | +1.19% |

Verification rounds fell from 3,024 to 2,992. Some prompts slowed down, including one explanation task at 116.83 versus 116.02 tok/s. Small differences can fall within timing noise. The 209.221 figure comes from this direct engine test. Use the matched HTTP panel for comparisons with original Scream.

No prompts, outputs, authentication data or account identifiers are in the timing CSV. It reproduces the arithmetic and graphics. Exact model replay requires the private fixtures.

## Historical results

**RC3.** The December 28 RC3 run used a 3 GiB per-owner ceiling and one suite for short and long tasks. We compared input and token hashes, prompt and generated lengths, cache counts, finish reason and output hashes to the corresponding archived RC2 cases. The two coding conditions each have five runs. [RC3 data](benchmarks/rc3.csv) · [RC2 data](benchmarks/rc2.csv)

**RC2 archive.** The short 512-token cases came from `SuppPark` with a 1 GiB ceiling per owner. The postcard and remaining cases came from `QualPark` with an 800 MiB ceiling. Both ran the RC2 engine. The latter run omitted two explanation requests. The separate short panel covered them. Warmups and cache-reset calls are excluded from both datasets. The original runs had fewer warmups.

The earlier RC3 panel used the same HTTP route with a different date in the rendered prompt. The original 768K runs also had fewer warmups. In contrast, the Flow panel below used the same template date as original Scream and included two extra chat tasks.

The archived coding test has two original observations and five on RC3 per cache condition. With 149 tokens cached, the full means were 138.04 and 193.28 tokens/s. Prompt processing at 54K measured 427.18 and 537.92 tokens/s in a single pass. The seeded postcard slowed from 96.69 to 94.05 tokens/s, also in a single pass. These are descriptive results.

**Why some coding runs exceed 200 tok/s.** The original runs used the December 23 template date. RC3 used December 28. With a December 26 template date the same RC3 engine reached **203.05 tok/s**, versus **203.22** on RC2. Even a date token can change the continuation and how many draft tokens Muse accepts. See the [controlled date experiment](../RESULTS.md).

<details>
<summary>Earlier comparison · the same December 23 template date on both engines</summary>

This earlier comparison used **Flow 896K** on three cards. It includes both turns of the multi-turn test, which the RC3 panel omitted. The five-task result therefore covers a different mix from the three-task RC3 chat mix.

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

## Definitions

- **Generation speed** is generated tokens, including reasoning, divided by server decode seconds. The image answer excludes image encoding. The generation clock excludes prompt evaluation, client rendering and queue time.
- **Prompt processing** is newly evaluated tokens divided by prefill seconds. On the 54,008-token retrieval, 149 were already cached and 53,859 were processed. Its answer and prefill rates use the same request.
- **Individual rates** use the arithmetic mean of per-request rates. The table reports percent change as `100 × (RC4 / original - 1)` before rounding. The two coding rows differ only in how much of the prompt was reused. The chart shows both.
- **Chat mix** pools dialogue, advice and explanation. Each side generated 3,072 tokens across six responses. Original Scream took 37.931 seconds of generation. See the CSV for each RC4 timing. Dividing the totals avoids giving a faster request extra weight.
- **First token** is the first nonempty output delta observed by the streaming client, including any initial reasoning and queue wait. **First visible answer** uses the first content delta. **Paired completion** starts at A's submission and stops when both replies finish. These metrics are separate from decode throughput.
- **Timing scope** is local to this host. The ring answers were 96 and 67 tokens, and the long answers were 77 and 74. The single sampled postcard with temperature 0.7, top-p 0.9 and seed 42 reused 149 tokens on both engines. Results with one observation are descriptive. Twenty repetitions of one cached retrieval are still one question.

## Resuming conversations

RC4 and RC5 handling of two synthetic owners was checked separately. Cold requests with 9,216 and 15,361 tokens reused zero tokens. Overlapping returns restored 8,192 and 14,336 tokens respectively. Each owner received the expected distinct answer and repeat responses matched.

### Earlier RC2 and RC3 comparison

The [paired timings](benchmarks/returns.csv) use synthetic text with distinct labels near the beginning. They include first stream deltas and total elapsed time for overlapping HTTP requests. Both use the December 26 template date. A fresh process per order received two cold 99,648-token prompts followed by two rounds of seeded extensions. The second submission followed the first by about 180 ms. Reversing the order swaps authenticated identities while holding prompts and seeds fixed. RC2 has one archived baseline pair. The two RC3 repeat pairs have no separate RC2 repeat control.

The comparison uses earlier RC2 records. Both identities had a warm matching prefix in RC3. Natural pressure stayed below the threshold that would have activated the new retention policy during the long returns. A separate offline replay substituted a 131 ms stall and verified that both slots could be kept without admitting new saves. The paired speedup measures successful prefix reuse. Its magnitude cannot be attributed to the retention change alone.

## Independent Muse check

**RC5 replay.** We reused the exact input token IDs and decoding settings of all 51 RC4 requests. Every final answer after trimming surrounding whitespace, finish reason and output token count matched RC4. The runs generated 69,493 tokens per build, including reasoning. On the 26 greedy cases we also checked reasoning character counts. This replay did not compare every hidden token or re-run the two reference engines. [Per-question results](benchmarks/quality-rc5.csv) retain the original scoring and flags, including the three disputed physics items.

**Original three-engine test**

On December 29, 2026, we ran 51 questions on each of three engines. All three loaded the same [official INT4 Q4_K weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) with an F16 KV cache on the test host. We verified the model file by SHA-256. [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cc) split layers across the three GPUs and decoded directly from the target. [Original Scream](https://github.com/Megla123/Scream-P100/tree/c97ef299230cb0e911e35a5bea4f7be1946e0a2a/engine-mg) used two text GPUs at 768K. RC4 used three at 896K. Both used DFlash.

| Questions | llama.cpp | Original Scream | RC4 |
|:---|---:|---:|---:|
| Reasoning and constraints | 13/14 | 13/14 | 13/14 |
| Code tracing and algorithms | 12/12 | 11/12 | 11/12 |
| GSM8K and MATH | 6/6 | 6/6 | 6/6 |
| HumanEval and MBPP | 6/6 | 6/6 | 6/6 |
| GPQA Main | 3/6 | 4/6 | 4/6 |
| IFEval | 1/3 | 1/3 | 1/3 |
| Supplied conversation history | 2/2 | 2/2 | 2/2 |
| Table retrieval | 2/2 | 2/2 | 2/2 |
| **Total** | **45/51** | **45/51** | **45/51** |
| Of the six misses, how many hit the token limit? | 5 | 5 | 6 |

The [paired results](benchmarks/quality-rc4.csv) list each outcome, generated token count and stop reason. RC4 agreed on pass or fail with each reference on 49 of 51 questions. Against llama.cpp it lost one scheduling problem and gained GPQA 021. Against Scream it lost GPQA 159 and gained GPQA 008. Token limits include reasoning. An unfinished answer scores zero.

### How we scored the answers

We used identical input token IDs and `xhigh` reasoning effort across engines. We sent the rendered IDs directly to llama.cpp after checking them with its tokenizer. This comparison isolates the runtimes from differences in chat templates. All first attempts count, with one point per question.

- **26 greedy questions.** We compared each final integer with a programmatically calculated answer. The output budget was 4,096 tokens. The scores were 25, 24 and 24 in table order.
- **25 sampled questions.** We used seed 42, temperature 1.0, top-p 0.95 and top-k 64. MATH and GPQA allowed 8,192 tokens. The other tasks allowed 4,096. The scores were 20, 21 and 21. The same seed can produce different samples across runtimes.
- **Math and code.** We checked three GSM8K and three MATH answers by value, allowing equivalent notation. Three HumanEval and three MBPP solutions ran against their supplied Python tests in isolated WebAssembly environments. MBPP 474 includes tests in its prompt.
- **Science and instructions.** GPQA required the keyed letter alone. IFEval used the official strict prompt-level checks on three prompts. It measures instruction compliance and leaves factual quality ungraded. All engines ran out of tokens on the same two prompts.
- **History and retrieval.** Two scheduling prompts shared the same structure and supplied prior turns. Two synthetic lookups required the exact eight-digit value from prompts of 5,936 and 16,976 tokens. These probes do not measure full-window recall.

A reviewer flagged potential ambiguity in GPQA Main rows 021, 159 and 193. We kept the original keys and added three independently reviewed items (008, 012 and 108) for every engine. Excluding the flagged rows yields **45/48, 43/48 and 44/48** respectively. These results cover small selections from each dataset. We did not compare with a higher-precision checkpoint.

### Follow-up on the two greedy cutoffs

All engines ran out of tokens counting four-digit numbers. Only llama.cpp completed the scheduling problem, answering correctly in 1,548 tokens. At 12,288 tokens, greedy RC4 solved digit counting in 4,522 tokens but still failed to finish scheduling.

We repeated both questions with RC3 in its normal configuration and with RC4 running the target alone. Both exhausted the 4,096-token allowance on both problems. The complete messages from RC3 with drafting and RC4 without drafting matched each other. These two misses therefore predate RC4 and can occur without speculation.

We retried only those two problems with the same 12,288-token allowance on RC4, using [Meta's sampling settings](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) of temperature 1.0, top-p 0.95 and top-k 64. Both seeds (17 and 42) returned both correct integers. Digit counting took 4,725 and 5,067 tokens. Scheduling took 1,498 and 2,796. The retries do not replace the matched scores above.

### Next-token scores

A separate diagnostic compared the full 202,048-token vocabulary at the last 24 positions of each fixed prompt, 624 positions in all. We checked the diagnostic worker against the release worker across all 826 SM60 GPU code sections. The first-choice token matched llama.cpp at 612/624 positions during prompt processing and 613/624 in eight-row verification. Mean total variation distances between the corresponding softmax distributions were 0.0277 and 0.0280. The largest values were 0.396 and 0.423, so some differences were substantial. The two RC4 paths agreed at 621/624. All three agreed on the first generated token of every prompt.

Two separate llama.cpp builds (8ea3a8cc and 7e997554) produced identical score bytes in the default probe. Repeating the first build with `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` changed the arithmetic of eligible cuBLAS products while retaining the same Q4_K weights and F16 KV. The following comparison changes the reference, keeping RC4 fixed.

| Compared with the FP32 cuBLAS probe | Same top token | Mean total variation | Maximum |
|:---|---:|---:|---:|
| Default llama.cpp | 613/624 | 0.02792 | 0.42093 |
| RC4 prompt processing | 623/624 | 0.00225 | 0.06687 |
| RC4 eight-row verification | 622/624 | 0.00259 | 0.08008 |

Total variation is half the sum of the absolute probability differences across the vocabulary. Zero means identical distributions. The smaller differences point to arithmetic precision as an important factor. This probe does not run the whole model in FP32 or establish which continuation is best.

These positions include shared template text. They do not sample an entire reasoning trace. A high top-choice agreement rate can coexist with different answers over thousands of generated tokens. This small comparison cannot establish broad reasoning equivalence, performance on a software engineering benchmark or reliability at full context.

## Context capacity

On December 29, 2026 we compared one RC4 launch at 1,048,576 positions with the archived 917,504-position RC4 run. Both used the December 28 template date, F16 KV, 1,024-token prefill chunks and the same three-GPU layout. The authenticated benchmark harness supplied the context argument directly. The checkout's [optional launcher](../SETUP.md#experimental-1m-context) has separate offline tests.

| Allocation | GPU 0 peak MiB | GPU 1 peak MiB | GPU 2 peak MiB |
|:---|---:|---:|---:|
| 896K | 14,859 | 14,727 | 14,925 |
| 1M | 16,011 | 15,815 | 16,013 |
| Increase | 1,152 | 1,088 | 1,088 |

All 44 regression messages and stop reasons matched. All 77 additional response hashes matched across the two runs, including repeated prompts. The suite covered seeded generation, tool use, an image, two reversed videos, cache rewind and retrieval from 54,008 tokens. The two owners recovered 8,192 and 14,336 tokens respectively on return. These are capacity and compatibility checks. Neither run filled the full context with user input.

The estimated minimum margin was about 260 MiB after accounting for device-reserved memory. Temperature peaked at 57°C in both runs. The configured limit stayed at 150 W per GPU. The largest sampled board readings were 178.15 W at 896K and 178.96 W at 1M. Those peaks do not measure sustained draw. The performance and 51-question tables above use 896K for RC4.

## Integrity checks

RC5 matched the 44 RC4 regression messages, including reasoning, and all 226 recorded prompt and final logit digests on the same inputs. We also checked seeded sampling, tool use, image input, reversed silent clips, a cache rewind and overlapping requests from two owners. Each owner recovered the correct 8,192- or 14,336-token prefix twice. Those prefix lengths reflect the test prompts. The 44 cases and 51-question comparison are separate checks.

The regression panels used a local build with the CUDA runtime linked statically. The published binary links the host CUDA runtime dynamically. The 38 matched HTTP observations above used that public build. The packaged launcher passed a separate check with two temporary client keys. Both clients received the expected answer and anonymous access was rejected. We did not run the entire question panel a second time on the packaged binary.

With the December 28 template date, RC4 matched the archived RC3 responses on all 44 integrity cases, including reasoning text and stop reasons. All 112 named results and 226 logit audit digests matched across 113 requests. Greedy mode hashes the prompt logits. Sampling also hashes the rows passed to the sampler. These digests do not cover every intermediate greedy prediction. Tool calling and both video-order checks passed. A separate 23-request audit matched 4,790 generated token IDs. The short-window attention check compared 79 eight-row windows against the existing path in the same build. All 127,694,336 logits were finite and bit-identical. A branch replay checked 16 proposals, nine of which used the alternate. Those diagnostic replays are excluded from throughput.


We compare fresh and cached paths separately. Check rendered token IDs, reasoning, visible text, tool messages, completion length, stop reason, prefix reuse and prompt/final logit digests. The [44-case panel](../PARKING_RESULTS.md) compares RC2 against the earlier corrected three-card engine. Stock Scream is outside that 44-case comparison. The shared failure was MBPP/473. A different floating-point reduction order can change near-ties across engine layouts.

For a new candidate, repeat the long retrieval, cache rewind, sampled seeds, tool use, vision and reversed silent clips. Exercise two owners with identical inputs and changed prefixes. Each owner’s first request must never restore the other user's cached state. Check both cancelled requests and low-memory fallback. The current suite did not fill all 917,504 slots.

## Updating the results

1. Save the candidate's exact commit, package checksum, GPU layout, driver, model and drafter identifiers, power limits, context, template date and sampling settings. Use a separate private test instance. Keep original Scream frozen as the historical baseline.
2. For release comparisons, alternate control and candidate launches. Use identical warmups, prompt IDs and cache state on each side. Test the same template date and a separate live-date control. Report mismatches. Retain per-run counters and include slower cases. Do not mix profiling runs into timing-only claims.
3. Add a **new** CSV in [benchmarks](benchmarks) named after the release tag. Copy the original rows from [rc2.csv](benchmarks/rc2.csv) unchanged. For each eligible measured request, record the build tag, case, cached input tokens, new input tokens, generated tokens, decode milliseconds and prompt milliseconds. Use the existing case identifiers. Keep incomplete experiments out of the headline panel and document them separately.
4. Update [current.json](benchmarks/current.json) with the tag, short label, source commit and UTC measurement date. From the root, run the following with Python 3.12.

```bash
python3 tools/render_benchmarks.py
python3 tools/render_benchmarks.py --check
git diff --check
```

5. Review the generated README region and [chart](assets/throughput.svg). The renderer checks coverage and basic cache and length agreement. A human still needs to verify request hashes, generation settings, context, dates and claims in the surrounding text. Choose eligible series for the chart. The renderer rejects single or unequal samples and excludes them from the front-page table. Record the control, exclusions and caveats in [release history](RELEASES.md) and add a new report for changes to first-token latency or memory.
6. Verify the package from a clean checkout using [SETUP.md](../SETUP.md). Publish only reviewed source, documentation and anonymous timing counters. Keep raw logs and local binaries private. Preserve previous release tags and their evidence.
