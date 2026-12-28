# Owner-isolated conversation parking on a 16 GiB host

> Historical RC1 design. See [implementation and measured results](PARKING_RESULTS.md) for the separate experiment.

## Decision

Keep full parking disabled in RC1. The existing two authenticated prefix checkpoints and their memory-pressure control stay enabled. Prefix reuse and conversation parking both target prompt processing time. They cannot change draft acceptance during decoding.

The server reports 15,896 MiB physical memory and 4,095 MiB swap. During repeated model launches the highest observed swap usage in the serving comparison reached 3,583 MiB. Host-wide swap activity includes unrelated processes, so these samples cannot establish normal steady-state memory cost. Do not count swap as usable checkpoint space.

## Candidate design

* No second pool. One entry per authenticated owner, either a reusable prefix or a completed conversation snapshot. Retain 800 MiB per owner and 1,600 MiB combined ceilings for optional checkpoints. Include page-locked pool capacity, retained free blocks, IDs, metadata, allocator overhead, DFlash, scratch and temporary copies. The 8 MiB tokenizer payload budget per owner is separate. Active model, ordinary inference buffers, vision, OS and other services also need RAM.
* Use only the owner authenticated by the wrapper. No owner in a caller-provided request can authorize reuse. Save the outgoing owner's completed text state before select_owner clears it. Validate the incoming owner, model, position, exact token IDs and origin, disallow prior or current media, and verify all three GPU ring states, high-water marks and DFlash injection bounds. Refuse partial/cancelled work. Do not restore a snapshot across owner reassignment or restart. Do not write prompts to disk.
* Select a parked copy only if it beats live reuse and existing prefix recovery. Never evict the other owner to save a new entry. If the replacing slot cannot be released without losing a better prefix, skip. Account every block, including the actual free list. Release returned pinned capacity to the OS under pressure. Do not publish partially copied data. Normal fallback is prefill from the submitted history.
* Initial planning window of 4,096–8,192 tokens. Estimated pinned costs for one set of global KV and rings are 544 MiB at 6,186 and 640 MiB at 8,192. An illustrative 48 MiB scratch and object allowance yields 592 and 688 MiB. These estimates cannot authorize a save without actual capacity accounting. At 16,384 tokens pinned state alone costs 832 MiB. Full-window global KV alone costs 22.75 GiB.
* Initial admission requires permit 2, at least 10 GiB available, 9 GiB after allocation, at least 2 GiB swap free, and 30 consecutive seconds without observed swap activity or full memory stalls. Require current host and applicable cgroup headroom. Reject stale or missing samples, pressure, counter resets, unknown limits or over-budget requests. Recheck during transfer. Eviction must also be independent of new requests when idle. No policy inside one process can guarantee the entire host never runs out of RAM.

## Offline evidence

tests/parking_shadow.py is a decision model only. It cannot park or recover any KV. Its replay omits unknown admission and PSI average checks by assuming favorable values to estimate opportunity. Input records are sampled host counters, never prompt text. No snapshot bytes are allocated. A203, B203, C1, T1 and W1 supplied 147, 153, 245, 257 and 252 samples. Zero of 1,054 qualified even before checking for a useful returning conversation. The longest swap- and stall-free segment was about 9.3 seconds. These short reload-heavy traces do not justify relaxing the safety rules.

Next evaluate longer steady-state A/B/A/B and solo workloads in metadata-only mode. Compare a second variant that reuses an already-reserved owner allocation with zero new pinned blocks. Use real allocation accounting and measured useful hits before any allocator changes. Require logit and answer parity versus the exact corresponding cache path, zero cross-owner hits, preserved prefixes, no attributable swap growth and improved title-through-first-text times including all transfer and queue costs. Enabling the generic upstream pool would bypass these constraints.
