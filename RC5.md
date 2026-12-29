# Muse Triad · Duet Quick RC5

RC5 reduces the time Muse Glimmer 1.5 30B spends reading long prompts on three 16 GiB Tesla P100s. It retains RC4's target and Meta DFlash weights, verification, sampling, vision and F16 cache layout.

## What changed

During prompt processing, each card computes a partial result for every token. RC4 copied the full result to both peers. RC5 gives each GPU a third of the rows to sum, then sends those sums to the other two. For each eligible reduction this cuts transfers from six full row sets to four. Addition stays in the original FP32 order. Batches with fewer than 128 rows per prefill stream use the direct path.

The benefit depends on how much new text Muse has to read. A short follow-up with a warm cache can spend almost all its time generating the answer.

## Memory and compatibility

The default context is 917,504 tokens. The optional 1,048,576-token allocation requires more VRAM and leaves little room for other processes. RC5 keeps full copies of global attention history at both sizes.

Each authenticated owner can retain a separate prompt checkpoint of up to 102,400 tokens, subject to a 3,072 MiB per-owner budget and host memory checks. The server can skip or evict checkpoints under pressure. Clients must continue to send conversation history. Set `MG_OWNER_MIB=1024` for a smaller ceiling or `MG_OWNER_MIB=0` to disable extended parking.

## Upgrade and rollback

RC5 installs alongside RC4 and can reuse the existing weights and client credentials. Stop the current process before starting another version. To roll back, start the RC4 launcher with its original Triad home and model directory. Restarting clears in-memory checkpoints.

[Install](https://github.com/calebhren/muse-triad/blob/rc5/SETUP.md) · [Benchmarks](https://github.com/calebhren/muse-triad/blob/rc5/docs/BENCHMARKS.md)
