# Offline review and release gates

> **Pre-RC1 kernel review.** This page records an earlier configuration. See [RC4](RC4.md) for current defaults and memory limits.

Reference builds used the archived Duet Quick source. The unsuccessful Warm prefetch experiment was excluded. Baseline engine SHA-256 d50efca061515131ddeecf9ac52791ab68576583cd6d5fe24954c6e1080e2f16 and wrapper d3957572a46c0b163e0b15aaa63d27bcc067535615b98e8ee403cecf8b1d96c6 match the saved release. No server access or change was made for this review.

## 1. Pascal SASS correctness first

[Issue 103](https://github.com/Megla123/Scream-P100/issues/103) and commits 7024f52 and 14ff12a address delayed reads after register renaming. Duet Quick used the earlier algorithm despite its December 26 build date. CUDA 12.9 also prints some paired instructions over two lines. The local parser assembles the opcode with the instruction, checks offsets and grouping, and checks control fields against the binary for candidate functions. Original unplanned-symbol checks are retained. A conservative filter skips whole functions that the checker flags before optimization.

| Comparison against fresh nvcc | Changed kernels out of 825 | Changed instructions | Changed control words |
|---|---:|---:|---:|
| Archived Duet Quick | 345 | 153,246 | 0 |
| Corrected experimental build | 41 | 35,147 | 0 |

The checker flagged all 345 old rewritten variants. It also flags plain CUDA on 304 of these, so that count is unsuitable as a measure of runtime errors. On the other 41 variants it found 6,851 old warnings, zero plain warnings and zero corrected warnings. All 304 ambiguous variants now stay untouched. This can cost decode speed. The 41 selected variants have 19,028 → 4,715 estimated bank conflicts. This describes scheduled instructions, not timing or semantic equivalence.

- Plain SHA-256 984c5509f5356ec8a911af30994770713002cce668676a5be1f0ba590936fb5e
- Corrected SHA-256 2ecbf410d5a1bec6a848c23165f38ed414f66c460fae4480ab5330ada8ccf13d
- Rebuilt split vision SHA-256 c97746dd1da3a90c35ba2fb1f2624ba0c77a5ca6fb6361e78507a0856e79ed8a, identical to the archived encoder

## 2. Request path

[Vision #104](https://github.com/Megla123/Scream-P100/pull/104) now covers both images and frame pairs. Startup deadline 120 seconds, MG_VIS_TIMEOUT default 30 seconds on GPU and 300 seconds on CPU. A missing or malformed reply fails the request, drops the encoder and removes temporary files. A later request can start a new child. This cannot guarantee recovery from a kernel or GPU hang. Mock tests cover partial replies, EOF, failed startup, malformed output, cache isolation and restart. Two real silent MP4s each decoded to four pairs at 0, 1, 2.125 and 3.25 seconds. Model perception remains untested.

[Date #114](https://github.com/Megla123/Scream-P100/pull/114) forwards chat_template_kwargs.current_date in YYYY-MM-DD format to generation and template rendering. The caller must reuse its thread date. MG_CURRENT_DATE is a process-wide fallback, unset by default. Avoid globally freezing dates. With neither provided the template still uses the local day. An archived midnight crossover changed token 39. All nine synthetic requests kept the original title classification with and without the date, three titles and six ordinary requests. Desktop forwarding needs separate verification.

[Tokenizer](https://github.com/Megla123/Scream-P100/commit/b58f4c5) has two separate owner caches, defaults off, ignores unknown owners and avoids Tekken-specific newline cuts. The integrated CPU tests matched the earlier helper for 954 inputs per vocabulary per mode, using disabled, shadow and cached modes on Llama BPE and Qwen2 fixtures. Owner and eviction checks passed. Median changed-suffix times over 20 interleaved repeats were 0.925 → 0.388 ms at 5,610 tokens and 2.714 → 2.760 ms at 6,326 tokens. Edits inside one fragment had no benefit. Validate the real vocabulary and rendered conversations before enabling. The wrapper always disables the upstream shared helper cache.

## 3. Experimental options

[Permutation](https://github.com/Megla123/Scream-P100/blob/5d92a63336242bdd98d2914f59cfeef54f727c50/engine-mg/tools/sassperm.py) ran on the corrected sm_60 cubin only. Across 30 k_gemm3 variants, it changed 15 functions and 9,578 instructions. Its separate cost model fell from 2,815 to 2,784 conflicts (1.10%). A separate reuse-only pass changed 4,453 control words in 30 kernels and no instructions. Both passed readback and the static checker against plain CUDA. Neither experiment is linked into the binaries. Measure prefill and correctness separately before considering either.

[Parking](https://github.com/Megla123/Scream-P100/blob/main/engine-mg/src/mg_park.cuh) is already ported. Full conversation matching lacks owner checks. The current owner switch rejects a positive parking budget. The separate prefix checkpoints provide substantial reuse today. Each of two historical synthetic runs reused 6,186 prompt tokens at all three lead requests, leaving only 116 uncached. The queued 594-token titles were cold. This fixture does not estimate a different long conversation returning after the other user.

One saved 6,186-token conversation needs about 544 MiB of pinned storage, 8,192 needs 640 MiB, 16,384 needs 832 MiB, and 896K global KV alone needs 22.75 GiB. These estimates exclude IDs, scratch and retained pool blocks. Existing Duet checkpoints use additional DFlash history and origin data and cost about 743 MiB each. Adding a second copy per user would overrun the present budget.

First measure potential hits with metadata only on interleaved A/B/A/B conversations. Time from before select_owner through the first visible text. Save only a completed text prompt, scoped by authenticated owner, exact tokens and execution state. Reuse the current 800 MiB per-owner allowance, including the free pinned pool and live allocations. Prefer existing prefix reuse where better. Skip on media, cancellation, pressure, mismatch or invalid rewind. Cross-owner identical prompts must have zero shared hits. Reject swap growth or degraded solo latency. Never turn on generic parking as a shortcut.

## 4. What remains

Use a separate approved GPU window. Check the archived reference, unmodified CUDA and corrected build with identical weights, topology, seeds and launch profile. Start with CUDA output. Collect matching non-empty full-vocabulary logits.bin and out_tokens.bin dumps, aligning --last with the start of any --win segment. Compare with tests/compare_dumps.py REFERENCE CANDIDATE --rows ROWS --gen COUNT, optionally --draft for matching 0.plain and 0.drafts files. Check widths 1–8, short and long prefill, DFlash, sampled seeds, reasoning, coding and all 44 integrity cases. Test both users, cache rewind, isolation, tools, real images and reversed clips, long retrieval and 896K allocation. Compare warm alternating throughput, TTFT and memory pressure at fixed 150 W limits. Investigate any drift against plain CUDA before proceeding. No real inference measurements or full-context correctness claims are made here.
