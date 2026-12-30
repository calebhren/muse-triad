# RC6 · Faster starts in OpenCode and Hermes

[Installation and privacy](../SETUP.md#prewarm-opencode-and-hermes) · [Latency records](benchmarks/rc6-latency.csv) · [Release history](RELEASES.md)

RC6 keeps the RC5 target, sampling, DFlash verification, 896K default context, F16 KV and prefill kernels. The change is how often the engine needs to read the same tokens again.

## Context7 in OpenCode

RC6.1 fixes a false positive in optional profile learning. A public Context7 instruction contains “basic language”, which matched the filter for HTTP Basic credentials. RC6 could serve the chat normally while skipping the profile save.

The fix recognizes that exact instruction line only in OpenCode system text containing Context7. It preserves the original text for signing and inference. Tool descriptions, schemas and other lines still pass through the same privacy checks. [Installation and upgrade](../SETUP.md#install-the-prebuilt-runtime)

## What changes

Both clients send substantial instructions and tool schemas before the user's message. A title request or a switch between clients can displace this work. The worker now has space for three checkpoints per authenticated owner, including when only one person is active. They share the previous **3 GiB per owner** budget. Pressure checks can reduce the number or size of checkpoints or skip the save entirely.

On a lookup, the worker checks owner, origin, complete saved token sequence, snapshot geometry and the saved draft origin. It can replay draft state from an exact checkpoint. A partial match can suggest a shorter boundary for a future save. The worker never cuts a saved sliding window down to fit a different prompt. It reconstructs a shorter checkpoint by processing the actual input. Media requests and the first request after media stay on the original path.

## How prewarming works

The standard launcher enables exact RAM reuse, tool-prefix hints and TCP_NODELAY for streaming. Disk profiles require `./triad serve --learn-profiles`. Each key can retain one OpenCode and one Hermes template. A changed workspace can replace a template after two more eligible completions. Restarting without the flag leaves these files unused.

The automatic path recognizes a system message followed by a user turn, a familiar set of client tools, a supported effort and a completed text request of 4,097 to 32,768 input tokens. It rejects unfamiliar formats and scans for credential and conversation markers. It can skip a perfectly usable client request. A skipped save does not block inference. Never depend on the filter to remove sensitive information.

Files are restricted to the serving account and checked against the authenticated owner on load. The launcher uses synthetic text for the warmup turn and a short synthetic title to exercise a second prefix position. Every real request still passes the full prefix checks.

Operators using the wrapper directly can instead supply `MG_PREP6=1` and `MG_BOOT_PROFILE6` pointing to a private local JSON array of at most 12 reviewed entries. Each entry needs an integer `owner` (1 or 2), a `system` string, a `tools` array and an `effort` string. Limit the file to 1 MiB and mode 600. Keep it out of Git. Do not combine manual profiles with automatic learning.

Preparation waits at least 12 seconds after readiness and only starts under low memory pressure. It stops accepting preparation work after the first foreground request and requests cancellation if preparation is running. An in-progress GPU operation may still need to finish. A new system prompt, date, workspace, tool list or initial cache state can reduce reuse. A cold, unprepared request still pays the full cost of reading new tokens.

## Verification

Run `python3 -B -m unittest discover -s tests` and `python3 -IB tests/rc6/run.py` on Linux with g++ 13. The second command builds standalone tests in a temporary directory using the production boundary code with mocked GPU transfers and memory pressure. The tests cover owner changes, cancellation, altered input, memory allocation failures, slot eviction and the 52-layer memory budget.

Use the [RC5 launcher](https://github.com/calebhren/muse-triad/releases/tag/rc5) and RC5 runtime to roll back. No cache migration is required.

## Measurements on the three-P100 host

On December 29, 2026 we compared RC5 and RC6 at 896K. The [16 timing records](benchmarks/rc6-latency.csv) contain only aggregate counters per request. We used synthetic sessions in the installed OpenCode 2.6.7 backend (12 tools) and Hermes Desktop agent (20 tools). Each ran with two isolated test identities and identical requests, seeds and template dates across builds. The timer starts with the backend action and includes title interference, queueing and prompt processing. It excludes program startup and GUI rendering. Each range covers two owners on one launch, so these timings describe the test workload, not a population estimate.

| Action | RC5 first reasoning | RC6 first reasoning | RC5 first answer text | RC6 first answer text |
| --- | ---: | ---: | ---: | ---: |
| New OpenCode chat | 13.69–13.86 s | 2.80–2.81 s | 15.30–15.47 s | 4.36–4.37 s |
| OpenCode follow-up | 0.55–0.56 s | 0.41–0.58 s | 0.72–0.77 s | 0.62–0.80 s |
| New Hermes chat | 21.10–21.30 s | 2.52–2.82 s | 21.46–21.69 s | 2.87–3.13 s |
| Hermes follow-up after a title | 19.81–19.89 s | 1.11–1.12 s | 19.97–20.05 s | 1.27 s |

RC6 had prepared matching test templates before these requests. We measured the prepared worker with fixed, synthetic client profiles. The opt-in learning adapter was added afterward and tested separately. These results do not measure the public adapter’s automatic match rate or the first launch on an empty system. In two overlapping Hermes and OpenCode sequences with the roles reversed, total elapsed time went from 59.21 s to 8.43 s. Each engine ran one generation at a time. Both the initial and final benchmark wrappers matched all 38 RC5 messages and 76 prompt and cumulative decode digests in the same request order. The earlier wrapper took 8.33 s on the overlapping sequences.

The worker reserved 1.82 GiB for each identity's three checkpoints. Available host memory stayed above 6.95 GiB during both prepared runs. No swap-out occurred after loading settled. The cards retained their 150 W driver settings. Instantaneous telemetry sometimes exceeded the setpoint.

### Cost of a cache miss

Preparation took about 106 seconds plus a 12-second idle delay after model readiness. In a separate test an incoming request cancelled preparation for the other identity. It waited 1.45 seconds for the current GPU work. Its first OpenCode reasoning arrived at 15.44 seconds and its second new chat at 2.22 seconds. Hermes needed 21.39 seconds initially and 20.24 seconds on the first follow-up. Repeating the two applications for that identity after normal cache learning took 2.67 and 2.49 seconds respectively for the opening turns. All 32 responses matched. Real tool or workspace changes can lead to misses.

An earlier trial delayed the title call to start main generation sooner. Its next OpenCode follow-up took 2.52 seconds compared with roughly half a second under the normal order. The candidate keeps the original queue policy.

### Generation and correctness

On the matched 896K control, RC5 and RC6 generated 196.08 and 196.10 tokens/s on five coding runs, 113.68 and 113.83 on six chat runs, and 147.27 and 147.53 on two reasoning runs. The 54K prefill measured 585.95 and 585.72 tokens/s. One queued long-chat return took 93 ms longer and its repeat took 13 ms less. These small differences do not establish a throughput change.

The initial RC6 wrapper matched all 44 regression messages and 238 logit digests in the complete suite. Checks included three sampling seeds, a tool call, image, two video directions, a long prompt, rewind and two owners. After removing the experimental queue and tightening preparation checks, the final benchmark wrapper matched the stored RC5 outputs and 102 digests on the separate [51-question panel](benchmarks/quality-rc5.csv). That preserves the 45 passes and six token cutoffs. This is finite regression coverage. It does not establish identical results on arbitrary prompts or an entire 896K sequence.
