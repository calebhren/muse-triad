# Muse Triad benchmark protocol

[Front-page results](../README.md#original-scream-vs-muse-triad) · [Timing records](benchmarks/rc3.csv) · [Renderer](../tools/render_benchmarks.py) · [Release history](RELEASES.md)

## How to read the comparison

The question was whether a third PCIe P100 could earn its place in a text-serving machine. We compared the original two-card text configuration against the complete three-card engine on the same host. This measures the effect of the hardware layout, kernels, planner and serving changes together. It cannot isolate the contribution of the third card alone. For smaller controlled experiments, see [engineering notes](ENGINEERING.md#which-changes-earned-their-place).

| Setting | Original Scream | Muse Triad · Duet Quick RC3 |
|:---|:---|:---|
| Physical hardware | 3 × 16 GiB Tesla P100 PCIe | Same |
| Text / vision | 2 text cards, 1 vision card | 3 text cards, split vision |
| Power setting | 150 W per GPU | Same |
| Target / draft / KV | Glimmer 1.5 30B Q4_K / DFlash Q4_K / F16 | Same |
| Context capacity | 786,432 | 917,504 |
| Benchmark date in template | December 23, 2026 | December 28, 2026 |
| Short fixture | Two passes | Two passes, five measured coding pairs |
| Long retrieval | 54,008 inputs, 20 cached repeats | Same |

## Test system

Both configurations ran on the same Core i7-5930K host with about 15.5 GiB of usable RAM, 4 GiB of swap and stock NVIDIA drivers. The CUDA build targeted Pascal SM60.

The three PCIe P100s shared forced-air cooling. Each card had its own 150 W driver limit. Individual board power samples could briefly exceed that limit. See [telemetry limitations](../PARKING_RESULTS.md).

## Evidence and comparability

**Original.** We used the historical short and long archives named `og23short` and `og23long`. The second archive's coding warmup does not count as a timed short run. The short panel provides the 336-token prime sieve, dialogue, casual advice, explanation, reasoning and sampled postcard. The long panel provides the ring retrieval, rewind, short answer, image and 54K tasks.

**RC3.** The December 28 RC3 run used a 3 GiB per-owner ceiling and one suite for short and long tasks. We compared input and token hashes, prompt and generated lengths, cache counts, finish reason and output hashes to the corresponding archived RC2 cases. The two coding conditions each have five runs. [Current data](benchmarks/rc3.csv) · [RC2 data](benchmarks/rc2.csv)

**RC2 archive.** The short 512-token cases came from `SuppPark` with a 1 GiB ceiling per owner. The postcard and remaining cases came from `QualPark` with an 800 MiB ceiling. Both ran the RC2 engine. The latter run omitted two explanation requests. The separate short panel covered them. Warmups and cache-reset calls are excluded from both datasets. The original runs had fewer warmups.

Requests went through a local authenticated HTTP wrapper. Each measured row passed the workload's output and cache checks. Before export we compared request hashes and total input counts against the original. A request hash covers the caller's request. The server injects a date when formatting the model input. As a result, the model can see different rendered tokens even with the same request hash. The [December 23 comparison](#historical-results) in the archive below preserves the earlier Flow comparison with a matched template date. It uses five chat tasks, including a first turn and follow-up that the RC3 panel omitted.

No prompts, model outputs, authentication data or account identifiers are in the timing CSV. It reproduces the arithmetic and graphics. Replaying the exact model requests requires the original private fixtures.

## Historical results

The front page includes a workload only when both builds have the same number of observations and each build has at least two. This filter applies regardless of which version was faster. All observations are retained in the [raw timing records](benchmarks/rc3.csv).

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
- **Individual rates** use the arithmetic mean of per-request rates. The table reports percent change as `100 × (RC3 / original - 1)` before rounding. The two coding rows differ only in how much of the prompt was reused. The chart uses the 149-token reuse case.
- **Chat mix** pools dialogue, advice and explanation. Each side generated 3,072 tokens across six responses. Original Scream took 37.931 seconds of generation. See the CSV for each RC3 timing. Dividing the totals avoids giving a faster request extra weight.
- **First token** is the first nonempty output delta observed by the streaming client, including any initial reasoning and queue wait. **First visible answer** uses the first content delta. **Paired completion** starts at A's submission and stops when both replies finish. These metrics are separate from decode throughput.
- **Timing scope** is local to this host. The ring answers were 96 and 67 tokens, and the long answers were 77 and 82. The single sampled postcard with temperature 0.7, top-p 0.9 and seed 42 reused 149 and 151 tokens. Results with one observation are descriptive. Twenty repetitions of one cached retrieval are still one question.

## Resuming conversations

The [paired timings](benchmarks/returns.csv) use synthetic text with distinct labels near the beginning. They include first stream deltas and total elapsed time for overlapping HTTP requests. Both use the December 26 template date. A fresh process per order received two cold 99,648-token prompts followed by two rounds of seeded extensions. The second submission followed the first by about 180 ms. Reversing the order swaps authenticated identities while holding prompts and seeds fixed. RC2 has one archived baseline pair. The two RC3 repeat pairs have no separate RC2 repeat control.

The comparison uses earlier RC2 records. Both identities had a warm matching prefix in RC3. Natural pressure stayed below the threshold that would have activated the new retention policy during the long returns. A separate offline replay substituted a 131 ms stall and verified that both slots could be kept without admitting new saves. The paired speedup measures successful prefix reuse. Its magnitude cannot be attributed to the retention change alone.

## Integrity checks

We compare fresh and cached paths separately. Check rendered token IDs, reasoning, visible text, tool messages, completion length, stop reason, prefix reuse and prompt/final logit digests. The [44-case panel](../PARKING_RESULTS.md) compares RC2 against the earlier corrected three-card engine. Stock Scream is outside that 44-case comparison. The shared failure was MBPP/473. A different floating-point reduction order can change near-ties across engine layouts.

For a new candidate, repeat the long retrieval, cache rewind, sampled seeds, tool use, vision and reversed silent clips. Exercise two owners with identical inputs and changed prefixes. A user's first request must never restore the other user's cached state. Check both cancelled requests and low-memory fallback. The current suite did not fill all 917,504 slots.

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

5. Review the generated README region and [chart](assets/throughput.svg). The renderer checks coverage and basic cache and length agreement. A human still needs to verify request hashes, generation settings, context, dates and claims in the surrounding text. Choose five eligible series for the chart. The renderer rejects single or unequal samples and excludes them from the front-page table. Record the control, exclusions and caveats in [release history](RELEASES.md) and add a new report for changes to first-token latency or memory.
6. Verify the package from a clean checkout using [SETUP.md](../SETUP.md). Publish only reviewed source, documentation and anonymous timing counters. Keep raw logs and local binaries private. Preserve previous release tags and their evidence.
