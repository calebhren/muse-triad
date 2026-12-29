# Experimental Muse CPU tokenizer

> **Standalone tokenizer.** The [RC4 launcher](../../../release/candidate.sh) enables an 8 MiB tokenizer cache per owner. The defaults below describe the standalone helper.

This helper adapts Megla123/Scream-P100 engine-m5n/serve/m5n_tok.cpp from b58f4c573964ba8c6436d7455efab0c5f091cf61 for two authenticated owners. It preserves the original response format and disables caching by default. It does not change model weights, GPU kernels, rendering or sampling.

The upstream tokenizer uses one cache per process and a Tekken-specific newline split. Here each authenticated owner gets separate entries, lifetime counters and eviction. The helper cuts only around unambiguous special tokens. A failed vocabulary or self-test check, missing owner, invalid cache budget, input larger than one sixteenth of the budget, or more than 4096 less-than characters falls back to whole-text tokenization. The per-owner budget estimates retained payload including string capacities and an entry allowance. It is not a bound on process RSS or temporary scratch. Text and token IDs can remain in process memory until eviction or exit. Restart the tokenizer when reassigning owner slots. There is no disk cache. The wrapper supplies the owner from authentication and explicitly disables the upstream global cache.

## CPU validation

From this directory, supply paths to an independently compiled CPU llama.cpp tree with build-cpu/bin, the unchanged m5n_tok executable built against the same library, a test GGUF, and a disposable copy of the wrapper. The original baseline is c97ef299230cb0e911e35a5bea4f7be1946e0a2a.

```bash
bash build.sh "$LLAMA_CPP"
python3 test.py "$GGUF" "$ORIGINAL_TOK"
python3 test_wrapper.py "$GGUF" "$ORIGINAL_TOK" "$WRAPPER"
```

The patched wrapper accepts the old helper as well. To shadow-test the new helper on an isolated test instance, select the CPU binary via the wrapper's existing --tok option. Set MG_TOK_MIB=8 for each of two owner slots and MG_TOK_CHECK=1. Shadow mode returns whole-text IDs and logs discrepancies by count only, then disables caching for the affected owner. MG_TOK_STATS=1 prints aggregate cache counts on exit. Ensure both caches actually enabled and no mismatch occurred. Keep default caching off until full ID parity is verified using the real Muse GGUF and rendered text, special tokens, tool schemas, mixed media markers, warmups, both owners and long prompts. Retest actual server latency with validation mode off. Roll back by unsetting MG_TOK_MIB and restarting the isolated helper, or restore the previous helper and wrapper pair.

## Local evidence

WSL CPU llama.cpp 7e99755453eb8bde3054c969bc737ae8c5433268 with the ggml-vocab-llama-bpe.gguf vocabulary fixture passed 954 cases per mode in cache, check and disabled modes, with both BOS choices. Independent owner reads and pressure eviction passed. The Duet Quick and paced Warm text paths passed with both the original and candidate helper. A synthetic 5610-token prefix changing after a special boundary measured 0.957 ms original versus 0.407 ms candidate over 20 interleaved warm repeats, including Python ID parsing. Editing inside one ordinary fragment measured 0.936 ms versus 0.951 ms. Neither is a Muse or server performance measurement.

The ggml-vocab-qwen2.gguf fixture also passed all 954 cases per mode and owner checks. Using the same Llama-style delimiters on that vocabulary provided no meaningful benefit (2.809 ms original versus 2.845 ms candidate for suffix changes). The cache needs genuine special-token boundaries in the rendered text.
