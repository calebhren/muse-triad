# Muse Triad · Duet Quick RC4

RC4 improves short-context generation for Muse Glimmer 1.5 30B on three 16 GiB Tesla P100 PCIe cards. It uses the same Q4_K target and DFlash draft, F16 KV cache and 917,504-token allocation as RC3.

The [RC4-era checkout](https://github.com/calebhren/muse-triad/blob/3f3f51269284169783bd8229ef020f7f55528b3b/SETUP.md#experimental-1m-context) also supported an experimental 1M allocation. The published 51-question comparison used 896K.

## Verification

When the next draft token has a close alternative and a later guess is weak, the engine can spend that last verification row on the alternative. Muse scores both paths. Only the verified path advances the cache. At width eight, a specialized kernel handles pairs of queries and heads together for short, contiguous attention windows. Longer or wrapped windows use the existing path.

## Memory and clients

- Each authenticated owner has a separate text checkpoint. The default ceiling is 3,072 MiB per owner on eligible hosts. Memory is allocated on demand. Admission checks include a 6 GiB available-memory floor, swap, immediately free pages and memory pressure.
- The engine compares global KV copies before saving one. It checks owner identity and the exact token prefix on restore. Eligible prompts can save up to 102,400 tokens. This is separate from the model context limit.
- Clients must resend conversation history. Memory pressure can shorten, skip or evict checkpoints. A process restart clears them. Set `MG_OWNER_MIB=1024` for a smaller ceiling or `MG_OWNER_MIB=0` to disable extended parking.
- The API, tokenizer cache, title handling, media watchdog and optional conversation date are unchanged. One request generates at a time.

## Upgrading

Use the RC4 launcher and engine together. Keep the complete RC3 installation until verification is complete. Stop RC4 and start the previous launcher with its original state directory to roll back. Existing GGUF files can be reused.

[Measured results and limitations](https://github.com/calebhren/muse-triad/blob/rc4/docs/BENCHMARKS.md) · [Installation](https://github.com/calebhren/muse-triad/blob/rc4/SETUP.md)
