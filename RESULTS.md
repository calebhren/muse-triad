# Duet Quick RC1 benchmark investigation

The date in the chat template explains the apparent regression on the 336-token coding benchmark. An older Duet Warm experiment crossed server-local midnight on Dec 26/27. Its same-build C1 and C2 coding rates went from 203.65 to 194.11 tok/s. The archived 203.65 Duet Quick baseline and the recent 195.07 control use the same Duet Quick release binary. That control predates activating any of the four proposed changes. No governor, hardware, context, model precision or sampler change was necessary to reproduce the gap.

## Controlled test on the three P100s

One resident process per engine. Within each, alternate only the caller-provided date, including on the preceding short reset. After warmup run six matched pairs per date and then single checks for Dec 27 and the unpinned local day. Measure full 512-token greedy low-effort responses at seed 42 with a 336-token rendered prompt. Each primary request reuses 149 tokens, then a cached repeat reuses 335. Pooled decode rates in tokens per second.

| Engine | Dec 26 | Dec 28 | Dec 26 cached | Dec 28 cached |
|---|---:|---:|---:|---:|
| Archived Quick with date-capable wrapper, original helper |204.033|195.205|204.595|194.623|
| Corrected SASS plus cached tokenizer and new wrapper |203.386|194.586|203.962|194.006|
| Plain CUDA plus cached tokenizer and new wrapper |203.274|194.467|203.853|193.871|

The exact user request before date injection had the same digest. Rendered token arrays differed only at index 39. No override produced the Dec 28 token array. Every primary response took 89 windows with 422 of 499 drafts accepted for Dec 26 and 97 windows with 414 of 502 for Dec 28. A Dec 27 check took 98 windows with 413 of 500. These steps include full target verification. RC1 took 2,517 vs 2,631 ms. Its sampled mean core clocks were 1322/1325/1320 vs 1323/1323/1317 MHz. Sampled HBM clocks were 715 MHz with 150 W configured per GPU. No evidence of a material clock change. The corrected path trailed Quick by about 0.32% and slightly exceeded plain CUDA for both dates.

In total 96 responses including warmups and spot checks matched their archived message hashes by date and cache path. The Dec 26 cached and less-cached messages differ from each other even on historical Quick. No claim of invariant text across cache paths or dates. This experiment checks exact reproduction. It does not independently score model intelligence. The prior three-engine panel passed 43/44 on all builds with one shared coding miss. Full logit files matched plain CUDA across all nine verification dumps. The four serving changes also passed the prior isolated serving checks.

Use a fixed date for benchmark fixtures and keep a second live-date control. Retain both hashes, cache counts, DFlash windows, throughput and context settings. Do not freeze the server clock or use a stale date for new chats to improve this number. Long conversations can retain their start date through explicit per-thread chat_template_kwargs.current_date. The client must send it.

## Candidate

The private release package includes the corrected SASS binary, guarded vision and video wrapper, per-owner tokenizer at 8 MiB each, date support and the same three-card launcher settings. It needs the existing compatible runtime libraries, Python environment and sibling decoder dependencies. Weights and credentials are excluded. Use the existing authenticated setup and keep generic parking off. The installer, service, production shortcut, API keys, power settings and boot configuration were left untouched. See PARKING.md for full conversation parking admission research.

The release launcher itself then passed a separate smoke run. All 16 coding messages matched the RC measurement for their date and cache state. Both synthetic identities and an invalid-key check passed, along with zero reuse at all three owner transitions. The two timed historical runs reached 203.47 and 203.40 tok/s. The two Dec 28 runs reached 194.62 and 194.50. Unpinned control reached 194.54. After shutdown all cards showed 0 MiB used, 150 W configured and zero volatile uncorrected ECC errors. This exercise did not test actual production keys. The original compare203 script assumed equal cached and fresh replies and correctly stopped when that assumption failed. audit203 uses separate historical references.
