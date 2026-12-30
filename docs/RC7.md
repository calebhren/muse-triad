# RC7 on three Tesla P100s

If a request arrives during startup, RC7 serves it and retries unfinished work after the server has been idle for 30 seconds. The scheduler skips completed templates on retry. Normal memory limits still apply. [Profile learning](../SETUP.md#prewarm-opencode-and-hermes) remains opt-in. The loader runs by default.

## Preparing unused profiles

With the existing prefix and preparation options enabled, `MG_RESUME7=1` runs a private prefill transaction for each template. The scheduler interleaves owners, gives frequently observed applications priority within an owner and reloads signed profiles after a recurring template changes. It stores no additional workspace files. The three checkpoint slots per owner and their shared per-owner byte ceiling still apply.

A foreground request can interrupt work at a chunk boundary. The worker restores the previous conversation before accepting the next command. After 30 quiet seconds the wrapper retries the unfinished template from its beginning. Completed templates stay off the queue. Four interruptions exhaust a job's retry budget. Preparation yields to memory pressure and cannot evict a full checkpoint slot to make room.

The worker temporarily copies affected global rows, window rings and draft rings into spare space inside allocated global KV banks. It rejects insufficient space before copying and skips media state. It clears the scratch copies after restoration. The copies add GPU memory traffic and can delay an incoming request until a chunk finishes and restoration completes.

## Reducing memory pressure during loading

With `MG_OWNER_RECLAIM=1`, `MG_RECLAIM7=1` asks Linux to release clean file pages from each large target tensor after all three upload threads have consumed that layer. Files stay read-only and mapped. This advice applies only to complete pages inside the original layer tensors. Linux decides how much memory to reclaim.

The scheduler waits for the same 1 GiB of free swap and 7,296 MiB of available memory that the worker checks before allocating. The worker still checks actual allocation headroom, swap activity, stalls and per-owner budgets. Use `python3 -IB tests/reclaim7.py` for the synthetic three-reader file check.

## Validation

Run `python3 -B -m unittest discover -s tests` and `python3 -IB tests/rc6/run.py` on Linux. CPU fixtures check scheduling, bounds, ownership and restoration after cancellation. The measurements below cover the two features together in development builds with experimental transfer modes disabled. The release omits those modes.

For rollback, stop RC7 and start the [RC6.1 launcher](https://github.com/calebhren/muse-triad/releases/tag/rc6) using the same state directory. No profile migration is required.

## Interrupted startup on three P100s

Four separate launches used the order RC6.1, candidate, candidate, RC6.1. The candidate enabled preparation resume and per-layer page release together. Both sides used synthetic profiles with the same request date, two temporary owner identities, the same INT4 weights and F16 cache, 896K context, 3 GiB per owner and a 6 GiB host reserve. Both launched the workers directly with default decoding flags. Times below include the request path through the private wrapper. They exclude application startup and network latency outside the test host.

| Time to first streamed reasoning or text | RC6.1 | Candidate |
|---|---:|---:|
| Request 15 seconds after startup readiness | 12.23 s | 12.08 s |
| Same conversation after idle time | 0.40 s | 0.41 s |
| Other owner's OpenCode request including the preceding title call | 13.16 s | 2.35 s |
| Return to the first owner | 11.45 s | 0.59 s |
| Other owner's Hermes request | 20.64 s | 0.93 s |

[Per-request timings](benchmarks/rc7-startup.csv) include both title and main calls as separate rows. The OpenCode total uses the title wall time plus the main request time to first token.

The reference waited 31 seconds after the first reply. The candidate waited for background preparation to finish, about 113 seconds including a 30-second quiet period. The measurements describe latency after preparation. They do not establish the same benefit during those first two minutes. The candidate prepared five of six jobs in addition to an existing foreground checkpoint. It recovered 7,210 tokens for OpenCode and 12,288 for Hermes. The reference missed the prior conversation on both measured returns. An earlier reference trial where the checkpoint fit returned in 0.58 seconds.

The 12 candidate replies matched the corresponding reference outputs and reasoning, as did the 24 logged digest markers. For greedy replies two markers can cover the same prompt logits. These are synthetic checks. They do not measure general intelligence or prove parity for every sequence.

In a separate negative control, different dates left just 39 shared tokens in both templates and the cache correctly missed. In two scheduler-only trials, low free swap prevented all background saves. The page-release experiment addresses that loading pressure. It leaves the existing admission limits in place.

## Cold prefill screening

Two RC6.1 references bracketed one run of each of three DMA schedules. Pooled over fresh 4,096 and 8,192 token prompts, they reached 617, 650 and 623 tokens/s against a 655 tokens/s reference. A separate direct peer store experiment reached 391 tokens/s. RC7 keeps the original reduction schedule.

## Release preset and resource checks

A separate pair of launches used all 19 numeric settings from the RC6.1 Flow launcher. Each recorded two 512-token coding completions, four chat completions and two reasoning completions with logit hashing disabled for speed measurements. RC6.1 and the candidate respectively generated 186.57 and 186.63 tokens/s on coding, 95.89 and 95.93 on chat, and 129.05 and 129.10 on reasoning. This short panel provides no evidence of a throughput gain. Its prompt mix and order differ from the release charts.

Across five launches of the revised candidate, 53 foreground requests matched the corresponding reference on input digest, output, reasoning, token count and completion status. All 74 available logit digest markers matched. Coverage includes two sampling seeds, a still image and a 54,000-token lookup. The long lookup measured 595 versus 588 tokens/s in one pair under default decoding flags. The development comparison did not rerun the complete quality panel. See the separate release checks below.

On the 16 GiB host the revised launches recorded zero swap writes and a minimum of 7,128 MiB available. Peak VRAM use was 14,861, 14,673 and 14,927 MiB. The hottest sample was 55 degrees Celsius. All three NVIDIA limits remained set to 150 W. Reported draw peaked at 171.5 W on one card. The configured limit does not establish an instantaneous electrical ceiling.

## Release checks on three 16 GiB P100s

The final CUDA 12.9 build used the same 19 Flow settings and 917,504-position context. The primer, coding case, two seeded reasoning cases and still-image case matched RC6.1 on request, output and reasoning digests, generated token count and finish reason. The coding and reasoning cases were capped at 512 generated tokens. These checks compare the generated prefixes only.

**Interrupted preparation.** A synthetic client sent a foreground request 15 seconds after readiness. Preparation paused and finished its queue about 94 seconds after the reply. The second owner reused 7,210 tokens on OpenCode and 12,288 tokens on Hermes. The API processed 47 and 278 fresh input tokens respectively.

**Video.** Two 4-second silent MP4s showed the same motion and colors in reverse order. The authenticated API decoded four frame pairs per clip at 0, 1, 2.125 and 3.25 seconds. Both longer descriptions reached the 400-token limit and described overlapping circles. In a separate short-answer check, the model correctly reported blue to red moving left and red to blue moving right. It placed both color changes at 1.5 seconds. The source frames changed at 2.0 seconds. These checks cover the API only. Client attachment support varies.

**896K context.** Both trials used 917,248 input tokens and left 256 positions for generation and engine overhead. The server rejected an over-capacity request in each trial.

- A stress prompt that repeated the same filler token almost a million times completed prefill but returned chat delimiters instead of the requested label. The harness stopped at this failure. We have no matched RC6.1 run for this prompt, so its cause remains unresolved.
- A separate test placed one access word on a cover sheet before 43,647 varied synthetic inventory records. RC7 read all 917,248 tokens in 4,630.10 seconds and correctly returned the word. Repeating the request reused 917,247 tokens, read one token and reproduced the same answer and reasoning digests. Time to first streamed token was 1.99 seconds on repeat. Each owner then received a correct answer on a different 2,048-token prompt, with zero reused tokens after each owner switch.

This verifies near-capacity processing, one successful retrieval and exact repeat reuse. Answer quality across arbitrary 896K inputs remains unmeasured. The repeat hit came from the live GPU cache. The 3 GiB host allowance per owner cannot park a full 896K conversation.

Across the three release checks, peak memory use was 14,861, 14,729 and 14,927 MiB on the three cards. Peak sampled temperature was 57 °C. All three limits stayed at 150 W, with a maximum observed power sample of 185.68 W. The host recorded zero swap writes.
