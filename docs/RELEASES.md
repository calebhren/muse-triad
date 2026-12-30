# Muse Triad release history

[Project overview](../README.md) · [Update protocol](BENCHMARKS.md#updating-the-results) · [Install](../SETUP.md)

Muse Triad is the project name. Flow, Duet and Duet Quick identify successive builds of the three-GPU engine. Each benchmark below retains the name of the build that produced it.

## RC7 · Resumable prewarming and lower loading pressure

RC7 retries interrupted preparation in the background and asks Linux to release clean file pages after each layer upload. The shared budget stays at 3 GiB per owner. Preparing profiles consumes idle GPU time, and the first request after startup can still be cold. The release retains RC6.1's Context7 fix and the existing projection schedule.

A 917,248-token inventory lookup passed, including exact reuse. A separate single-token repetition stress case failed retrieval. The video checks reproduced both directions and color sequences.

[Measurements and limitations](RC7.md) · [Install](../SETUP.md) · [RC6.1 rollback](https://github.com/calebhren/muse-triad/releases/tag/rc6)

## RC6.1 · Context7 compatibility

[RC6.1](RC6.md#context7-in-opencode) restores optional profile learning for OpenCode sessions with the standard Context7 instructions. Synthetic tests cover signed reloads for both owners, unchanged text, altered instructions, credential markers and nested tool schemas. The GPU binaries, memory budget and decoding settings are unchanged. Performance and quality results below still refer to the original RC6 trials.

[Install alongside RC6](../SETUP.md#install-the-prebuilt-runtime). To roll back, stop RC6.1 and run the original RC6 launcher with the same model directory. The older filter may skip a Context7 profile.

## Duet Quick RC6 · December 29, 2026

[Setup](../SETUP.md#prewarm-opencode-and-hermes) · [Results and misses](RC6.md) · [Trial data](benchmarks/rc6-latency.csv)

RC6 retains three exact prompt checkpoints per key within the existing 3 GiB allowance. Optional startup preparation reduced time to first answer text for both clients in matched tests. OpenCode follow-ups were roughly unchanged. A foreground request during warmup waited 1.45 seconds for work already in flight. Host memory stayed above 6.95 GiB available in the prepared runs.

The benchmark wrapper matched all 51 stored RC5 responses. Public profile learning is off by default. Keep the [RC5 runtime](https://github.com/calebhren/muse-triad/releases/tag/rc5) for rollback. Keys and model files are reusable.

## Duet Quick RC5 · December 29, 2026

[Release notes](../RC5.md) · [Generation](benchmarks/rc5.csv) · [Prompt timings](benchmarks/rc4-vs-rc5-prefill.csv) · [Quality](benchmarks/quality-rc5.csv)

RC5 splits large prompt reductions by token row. On the same host, processing 5,897 new tokens improved by +17.1% and 16,976 by +11.8% over RC4. The original Scream comparison measured 201.51 tok/s on coding and 112.23 on the pooled chat mix. The optimization leaves the decoding path unchanged.

All 51 final answers and all 44 regression messages matched RC4. The alternate drafter lost coding throughput in screening. Reducing global KV replication saved VRAM but slowed long-context processing. Neither experiment ships. RC5 retains the 896K default, the optional 1M allocation, F16 cache and owner memory limits. The prebuilt archive now supports the optional context directly.

To roll back, stop RC5 and start the saved [RC4 launcher](https://github.com/calebhren/muse-triad/releases/tag/rc4) with the original model directory and Triad home. Restarting clears cached prompts.

## Duet Quick RC4 · December 29, 2026

[Release notes](../RC4.md) · [HTTP timings](benchmarks/rc4.csv) · [RC3 comparison](BENCHMARKS.md#historical-comparison-of-rc3-and-rc4)

RC4 uses a spare verification opportunity to check a close alternate and processes pairs of queries and heads together in eligible eight-row windows. On the same three cards, the prime sieve improved from 203.12 to 209.22 tok/s in the direct engine test. Across 9,568 tokens the gain was 1.19%. Some individual prompts were slower. A separate attempt to overlap projection work with peer transfers dropped the pooled rate to 139.92 tok/s and was excluded.

All 44 integrity responses matched RC3. Both video-order fixtures passed. In a [51-question comparison](BENCHMARKS.md#independent-muse-check), RC4, original Scream and llama.cpp each scored 45. RC4 reached the output limit six times and each reference reached it five times. The 896K allocation, weights, F16 cache and owner-specific memory policy carry over from RC3. The largest measured retrieval in the HTTP panel used 54,008 tokens. To roll back, stop RC4 and use the complete [RC3 runtime](https://github.com/calebhren/muse-triad/releases/tag/rc3) and its saved configuration. In-memory checkpoints do not survive a restart.

### Checkout option for RC4

The [RC4-era source launcher](https://github.com/calebhren/muse-triad/tree/3f3f51269284169783bd8229ef020f7f55528b3b) supported 1M with a verified RC4 installation. The original archive and the default 896K launcher remain unchanged. The [capacity check](BENCHMARKS.md#context-capacity) matched 44 regression messages and 77 additional response hashes, with little VRAM left for other GPU activity.

## Duet Quick RC3 · December 28, 2026

[Release notes](../RC3.md) · [Throughput](benchmarks/rc3.csv) · [Paired returns](benchmarks/returns.csv)

RC3 preserves all 825 audited CUDA code sections from RC2. It changes how the host saves and admits checkpoints. A byte comparison rules out unequal copies of global KV before deduplication. Eligible hosts use a 3 GiB ceiling per owner with a 6 GiB available-memory floor. Strong pressure can still trigger eviction.

Both identities restored 99,328 tokens in both launch orders. The first paired returns took 5.83 and 5.86 seconds, versus 407.90 seconds in the earlier RC2 run. Cold processing remained about 204 seconds per prompt. The earlier prototype sometimes missed a save or evicted a valid checkpoint under pressure. The updated eviction decision was exercised in simulation. Both live runs were ordinary cache hits.

On the December 26 template date, coding changed from 203.22 to 203.05 tok/s and casual chat from 110.54 to 110.32. Across the December 28 suite, all 44 integrity answers, 112 checks and 226 logit digests matched the RC2 reference. The single seeded postcard remained slower than the original dual-card configuration. See the [protocol](BENCHMARKS.md) for limitations.

For rollback, keep a complete earlier runtime and launch profile. A smaller ceiling only changes the policy. Use [the prebuilt runtime](../SETUP.md#install-the-prebuilt-runtime) or compile from source. The Linux asset was added after the original RC3 source tag. It preserves the 825 checked CUDA code sections. The archive omits credentials, model weights and NVIDIA libraries. The installer retrieves precompiled Python wheels separately.

## Duet Quick RC2 · December 28, 2026

[Source](https://github.com/calebhren/muse-triad/tree/4f38c730eee26dfede05fe18a21f685a75a9ecd5) · [Timing data](benchmarks/rc2.csv) · [Detailed results](../PARKING_RESULTS.md)

**What changed.** The two authenticated owners can each park one compatible text prefix in RAM. The launcher chooses a 1 GiB ceiling per owner when host checks pass. The ceiling is an upper bound, with no up-front 2 GiB reservation. The same slot handles the existing short-prefix path. The generic shared pool stays off.

**What improved.** In the paired synthetic workload, RC1 took 44.12 seconds and the 1 GiB candidate took 5.72 seconds to complete both returns. A separate packaged run took 5.29 seconds. The first two cold saves cost about half a second extra each. In the matched December 26 coding fixture, RC1 and the candidate measured 203.28 and 203.36 tok/s. The main benefit was time spent resuming conversations.

**What we checked.** The 44-case panel matched the three-card control with 43 correct. Both missed MBPP/473. The 896K allocation and all 825 CUDA kernel sections were retained. The largest measured checkpoint restored 18,432 tokens per owner.

**Resource limits.** In the packaged run, 91.7 MiB of host swap writes occurred during model loading and none after readiness. System-wide swap occupancy alone cannot indicate active pressure. When testing larger budgets, separate startup from steady state, measure free and reclaimable pages, and check memory stalls while allocating pinned CUDA buffers. RC2's 9 GiB available-memory reserve is a conservative policy choice. It has not been established as a minimum hardware requirement.

**Rollback.** Keep the previous known-good package and launch settings together. Setting `MG_OWNER_MIB=0` disables the extended path and clean-page advice. This leaves the RC2 binary installed.

## Duet Quick RC1 · December 28, 2026

[Source](https://github.com/calebhren/muse-triad/tree/55de04d51a0c38872d826933749d233dbf7db2dd) · [Date comparison](../RESULTS.md) · [Pascal review](../REVIEW.md)

RC1 carried the conservative Pascal scheduling corrections, owner-scoped tokenizer reuse, the vision watchdog and explicit per-thread dates. Controlled reruns showed how a change of date in the prompt could move coding throughput by roughly 4-5% on the same build. RC1 retained the short-prefix checkpoints. Extended parking remained experimental.

## Earlier three-card work

Flow combined tuned verification kernels, DFlash projection settings and PCIe synchronization. An alternating context test measured 205.63 tok/s at 768K and 205.24 at 896K on the same December 23 coding fixture. Duet added authenticated ownership. Duet Quick added title-specific routing and earlier prompt checkpoints. See [engineering notes](ENGINEERING.md) for the experiments behind those choices.
