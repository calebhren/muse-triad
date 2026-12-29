# Guarded conversation parking on three P100s

> **RC2 parking trials.** This page records an earlier configuration. See [RC4](RC4.md) for current defaults and memory limits.

## Decision

Keep RC1 as the rollback. This private experiment uses its existing two checkpoint slots. The experimental launcher defaults to 800 MiB per authenticated identity. Allow 1,024 MiB only as an opportunistic ceiling on this specific host. No additional conversation pool, disk cache or swap budget is allocated. There is no deployment change.

Source starts from RC1 55de04d51a0c38872d826933749d233dbf7db2dd. Engine revision 5464f49f61980d7a3a238b111a29a099f772e22e, Linux x86-64 CUDA 12.9 sm_60, SHA-256 c629cddd0f471ed17ec4dc4b0652cb5123309c17ff6c879999b4eb212eae7d49. The 825 CUDA kernel code sections compare byte for byte with the corrected RC1 binary. Model, Q4_K DFlash, INT4 target, F16 KV cache, three PCIe P100s, 917,504 context slots and external 150 W limits remain unchanged.

## Behavior

- One slot per authenticated identity, shared with the existing short-prefix path. Live same-owner reuse has priority. A switch does not copy or expose the previous owner's history. Clients continue to submit history as usual. Eviction only removes an acceleration opportunity.
- Admit new extended checkpoints only after both identities have appeared, with a two-owner memory permit, an eligible text prefix and no competing generic pool. The prefix must have a short origin of at most 256 tokens. New extended entries cover requests with more than 7,168 and at most 65,536 tokens after that origin. They never displace an established short checkpoint to create an extended one. Larger requests retain normal inference.
- Save exact token IDs, origin state, aligned target KV and sliding rings. Retain three 65 MiB blocks of DFlash features after checking redundant copies. Rebuild draft state for the actual suffix. Preserve the normal 1,024-token prefill boundaries and at least 64 tail tokens at save. Media and prior-media paths skip extension. Publish only on success. Restore requires an exact owner, token prefix and matching origin.
- The engine takes its pressure decision from the host and checks available memory, immediate free memory, swap and full memory stalls during construction. Admission needs at least 10 GiB available, a projected 9 GiB reserve, 768 MiB immediately free beyond the required allocation, at least 1 GiB free swap and full pressure avg10 at most 1.5%. Abort construction on missing counters, 256 pages of swap writes, more than 1 MiB free swap loss, or 50 ms of cumulative full stalls since the initial check. Existing low-memory trims apply between requests. This is sampled admission control. Other processes can still consume RAM after the checks.
- The launcher disables the extension on unsupported or memory-constrained cgroup hierarchies and hosts with less than 15,800 MiB physical RAM. To allow immediate allocation without swapping active data, the experiment advises release of clean file-backed target weight pages without invalidating the mapping after GPU upload with RAM embeddings enabled and advises the kernel on roughly the last 5 GiB of the target file. The OS may ignore the advice. Reload cost can vary. No machine-wide flush.
- Use release/owner-park.sh in the private package with MG_OWNER_MIB set to 800 (default), 1024, or 0 (extension off). Zero also disables the clean-page advice. For a full rollback use the unchanged RC1 package and its own launcher. The model, libraries, decoder dependencies, Python environment, key file and second credential digest stay external. --verify checks the packaged file hashes. No credentials or private messages are included in the source.

## Measurements

One authenticated private loopback process at a time with synthetic keys. Startup health, both identities, invalid-key refusal and context checked. No production-key use. The speed fixture pins the historical Dec 26 chat date on each request for comparability. It does not change live dates. See [RC1 date comparison](RESULTS.md). Decode throughput divides total generated tokens by decode time across three measured repetitions after warmup. These are short tests on the actual machine, with no statistical guarantee for unrelated workloads. Times below include queuing and end at the first stream delta, which can be reasoning. The paired total measures completion of both responses.

| Matched pair workload | RC1 Ref2 | 800 Check8 | 1,024 Final1G |
|---|---:|---:|---:|
| Coding tok/s, 336 input, 512 output |203.28|203.30|203.36|
| Coding repeated tok/s |203.87|203.93|203.94|
| Casual tok/s |110.57|110.63|110.60|
| First A, 9,216 tokens, seconds |15.96|16.36|16.41|
| First B, 15,361 tokens, seconds |26.51|26.94|27.02|
| Return A, seconds |15.95|2.02|2.02|
| Queued return B, seconds |43.52|10.44|5.11|
| B queue component, seconds |16.95|3.01|3.03|
| First visible answer A / B, seconds |17.16 / 43.94|3.22 / 10.86|3.23 / 5.53|
| Both overlapping responses complete, seconds |44.12|11.04|5.72|
| Subsequent serial A / B, seconds |15.90 / 26.66|1.99 / 7.36|2.02 / 2.03|
| Six-request active time, seconds |130.70|65.02|54.52|
| Restored prefix tokens A / B |0 / 0|8,192 / 11,264|8,192 / 14,336|
| Minimum available MiB, two-user interval |11,312|9,810|9,747|
| System swap writes MiB, two-user interval |0.1|0|0|

A and B use distinct label-recall prompts with repetitive filler. Their first opens were cold. B submits about 180 ms after A on return. Seeds 42 and 911. These timings include the initial cost of checkpoint creation in the six-request total. No concurrent decoding. The larger budget helps B because the shorter A already fits.

The full solo and alternating workload (RefP / Final8) reproduced coding 203.25 / 203.16 tok/s and casual 110.17 / 110.31 tok/s. Solo opening took 15.92 / 15.83 seconds and the follow-up 105 / 101 ms. The extended A request took 18.42 / 4.58 seconds. Paired completion was 44.08 / 11.05 seconds and the six requests took 130.25 / 64.94 seconds. A settling interval before switching is excluded from totals. Check8, Ref2 and Final1G use the same 12-second pause. RefP had no pause.

## Ceiling and rejected trials

On the 15,896 MiB host, Peak1G submitted identical 18,752-token inputs from both owners. The first request of each read zero cached tokens. Admission initially allowed one slot, so A had a second cold pass before both slots filled. Each eventually held 18,432 tokens costing 1,009,852,416 bytes (963.07 MiB) per owner. Subsequent restores took roughly 190 ms each and first tokens arrived in about 1.0 seconds instead of about 33 seconds. All six requests matched output and both diagnostic hashes. Minimum immediately free memory in the two-user interval was 2,759 MiB, minimum available 9,550.5 MiB, just 334.5 MiB above the 9 GiB reserve. No swap writes in that interval. Actual payload varies with origin, alignment and tensors. The largest supported cap tested is 1,024 MiB. We have no evidence for a safe larger reservation.

An early zero-write prototype frequently skipped admission. The next version allowed roughly 1,006 MiB of system swap writes in the two-user 1 GiB trial and B waited 45.49 seconds for a first token. Rejected. The final version added the clean-page advice and immediate-free requirement. Startup still shows system-wide swap activity. Across RefP / Ref2 and Final8 / Check8 / Final1G the entire run including loading saw 73.5–1,642.6 and 14–1,449.2 MiB of swap writes respectively. These counters include other processes. No claim of zero swap from boot or guaranteed immunity to OOM. Neither the 9 GiB threshold nor swap is extra usable checkpoint budget.

## Correctness and scope

The C++ mock compiles the serving headers and exercises owner isolation, prefix mutation, allocation failure, cancellation, media, partial saves, replay, extension, swap and pressure. Run tests/test_owner_park.sh and tests/budget_owner.py for the mocked engine and capacity checks. Fresh full comparisons matched request, response, reasoning, content, finish and length for 33 common records with 15 corresponding prompt/final hash pairs. Short paired trials matched 19 records and seven hash pairs. Tests include changed-prefix misses and an identical prompt under another key. No test establishes correctness on all possible requests.

The separate packaged launcher run Release1G used 1,024 MiB with internal timing diagnostics disabled. All 19 requests matched both the direct 1 GiB run and RC1 on input, identity index, output, reasoning, content, length and finish. First opens reused zero tokens. Returns reused 8,192 and 14,336. Coding was 203.46 tok/s, casual 110.60 tok/s. Paired completion took 5.289 s and six requests took 54.177 s. Minimum available was 9,659 MiB and minimum immediately free was 2,022 MiB during the two-user interval. No swap writes in that interval, 91.7 MiB including startup.

QualPark used 800 MiB. All 44 integrity responses, including reasoning, matched the prior F1 panel, previously checked against plain CUDA. That panel earned 43/44 including the same MBPP/473 miss. The longer suite covers 54,008-token retrieval, repeated live cache hits, rewind, sampled seeds, tools, vision and reversed silent MP4s. Full 917,504-token prefill was not tested. The quality panel checks ordinary serving and regression behavior. It does not exercise parked reuse in every task. Controlled long-prefix and two-owner tests separately check the parked path.

The original scorePark.py correctly stopped because the primary harness omitted two explanation prompts from F1. The primary run matched all 110 shared named records and 111 prompt/final logit digest pairs after accounting for the two missing requests. The supplemental 1,024 MiB launch (SuppPark) independently matched all 30 named results and 30 digest pairs in the warmed speed subset, including both missing explanation requests. Across the two launches, scoreExtended.py verified all 112 distinct named results and 113 pairs from F1. These hashes cover sampled boundaries, not all intermediate logits.

The server's stock driver reported 150 W limits throughout. Sampled board-power peaks can exceed that setting. The maximum reported among RefP/Ref2 was 173.02 W, and among Final8/Check8/Final1G it was 181.30 W. This test did not characterize sustained electrical draw. No changes to clocks, caps or driver. After the final shutdown all three cards reported 0 MiB used and zero uncorrected volatile ECC errors. The primary quality run peaked at 14,857 / 14,725 / 14,923 MiB VRAM and 43 / 57 / 46 C.

## Saved evidence

In the private parking1 evidence directory, dataParking.json stores the matched measurements, analyze.py derives report.json, Peak1G-peak.json records the ceiling trial and Release1G-summary.json covers the launcher. The trial folder on the host retains the original synthetic diagnostics. The private owner-park.tar.gz includes the executable package with its checksum manifest. The independent source bundle preserves the experiment and RC1 history. Restore RC1 by using its unchanged package. The existing production install and shortcuts were never switched.
