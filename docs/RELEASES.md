# Release history

[Project overview](../README.md) · [Update protocol](BENCHMARKS.md#updating-the-results) · [Install](../SETUP.md)

## Duet Quick RC2 · December 28, 2026

[Private release](https://github.com/calebhren/muse-triple-p100/releases/tag/rc2) · [Source](https://github.com/calebhren/muse-triple-p100/tree/4f38c730eee26dfede05fe18a21f685a75a9ecd5) · [Timing data](benchmarks/rc2.csv) · [Detailed results](../PARKING_RESULTS.md)

**What changed.** The two authenticated owners can each park one compatible text prefix in RAM. The launcher chooses a 1 GiB ceiling per owner when host checks pass. The ceiling is an upper bound, with no up-front 2 GiB reservation. The same slot handles the existing short-prefix path. The generic shared pool stays off.

**What improved.** In the paired synthetic workload, RC1 took 44.12 seconds and the 1 GiB candidate took 5.72 seconds to complete both returns. A separate packaged run took 5.29 seconds. The first two cold saves cost about half a second extra each. In the matched December 26 coding fixture, RC1 and the candidate measured 203.28 and 203.36 tok/s. The main benefit was time spent resuming conversations.

**What we checked.** The 44-case panel matched the three-card control with 43 correct. Both missed MBPP/473. The 896K allocation and all 825 CUDA kernel sections were retained. The largest measured checkpoint restored 18,432 tokens per owner.

**Resource limits.** In the packaged run, 91.7 MiB of host swap writes occurred during model loading and none after readiness. System-wide swap occupancy alone cannot indicate active pressure. When testing larger budgets, separate startup from steady state, measure free and reclaimable pages, and check memory stalls while allocating pinned CUDA buffers. RC2's 9 GiB available-memory reserve is a conservative policy choice. It has not been established as a minimum hardware requirement.

**Rollback.** Keep the previous known-good package and launch settings together. Setting `MG_OWNER_MIB=0` disables the extended path and clean-page advice. This leaves the RC2 binary installed.

## Duet Quick RC1 · December 28, 2026

[Source](https://github.com/calebhren/muse-triple-p100/tree/55de04d51a0c38872d826933749d233dbf7db2dd) · [Date comparison](../RESULTS.md) · [Pascal review](../REVIEW.md)

RC1 carried the conservative Pascal scheduling corrections, owner-scoped tokenizer reuse, the vision watchdog and explicit per-thread dates. Controlled reruns showed how a change of date in the prompt could move coding throughput by roughly 4–5% on the same build. RC1 retained the short-prefix checkpoints. Extended parking remained experimental.

## Earlier three-card work

Flow combined tuned verification kernels, DFlash projection settings and PCIe synchronization. An alternating context test measured 205.63 tok/s at 768K and 205.24 at 896K on the same December 23 coding fixture. Duet added authenticated ownership. Duet Quick added title-specific routing and earlier prompt checkpoints. See [engineering notes](ENGINEERING.md) for the experiments behind those choices.
