# Duet Quick RC2

The private candidate contains the same executable engine as the verified 1 GiB trial at c427dd0. Only the release launchers and documentation changed. Both candidate.sh and owner-park.sh now apply the same memory checks. MG_OWNER_MIB defaults to 1024 and supports 800 or 0 to reduce or disable extended parking. A host that fails admission skips the extension. Keep credentials, models, Python, runtime libraries and decoder dependencies external as in RC1. The private package supports --verify. For rollback, use the separate original RC1 package.

## Capacity

The active 896 Ki-token context allows 917,504 total tokens, including input and generated output. Separate RAM checkpoints accelerate reuse of eligible matching prefixes when owners switch. They never truncate the conversation. A client still supplies its history. Under pressure the engine can skip a checkpoint and process the full prompt again.

For a fresh prefix, the tested checkpoint saved 18,432 tokens per identity, 36,864 combined. A pre-existing origin of up to 256 tokens can shift the aligned endpoint to 18,688 in the capacity model. The latter is a projection. The engine saves complete 1,024-token chunks and leaves at least 64 tokens for reprocessing when creating a checkpoint. The global F16 KV state alone costs 26 KiB per token across the three ranks, allowing 40,329 tokens per GiB before all other state. The actual checkpoint also needs the sliding attention rings, DFlash features, block rounding, token IDs and scratch space.

| Zero-origin saved tokens | Estimated MiB including overhead |
|---|---:|
| 18,432 | 969.07 |
| 19,456 | 1,033.07 |
| 100,000 | 3,017.38 |

The last line extrapolates storage cost only. This build does not create extended checkpoints for input spans above 65,536 tokens. The full model context is available regardless of parking eligibility. See [the measured evidence](PARKING_RESULTS.md) for the original experiment and limits. Its 800 MiB default describes the earlier test launcher. RC2 chooses the tested 1,024 MiB setting with dynamic admission.
