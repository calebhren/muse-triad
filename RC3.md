# Muse Glimmer 1.5 30B on three P100s · Duet Quick RC3

This release targets the INT4 Q4_K Muse model and Q4_K DFlash draft on three 16 GiB PCIe P100s. The launch profile sets a 917,504-token context and keeps F16 KV. Model files and runtime libraries are separate.

RC3 preserves the three-way inference path, cached tokenizer, title handling, date input and vision watchdog of RC2. Its main change is how it saves a conversation prefix in host RAM when two authenticated users alternate.

- The default per-owner ceiling is 3,072 MiB on eligible hosts. Memory is allocated on demand. The 6 GiB available-memory floor includes separate safety checks for new allocations, immediately free pages, swap and memory stalls. This is application policy, not a reserved OS partition.
- The engine compares redundant global KV banks byte for byte before retaining one copy. A mismatch prevents publication. Restore checks the owner and token prefix and rebuilds the redundant banks.
- Eligible long text requests can save up to 102,400 tokens when the input beyond its origin is at most 131,072 tokens. The measured 99,648-token inputs each saved 99,328 tokens using 1,763 MiB. The saved prefix and model context have separate limits.
- Brief stalls can suspend new saves while allowing both existing entries to be reused. Stronger pressure can still shorten, skip or discard entries. The client must send history on each request. Restarting clears in-memory entries.
- Set `MG_OWNER_MIB=1024` for a smaller ceiling or `MG_OWNER_MIB=0` to turn off extended parking. For the old algorithm, switch back to the complete RC2 package.

With two synthetic users, both long prefixes were recovered in all eight returns. Four pairs took 5.55–5.86 seconds from first submission to final completion. The archived RC2 pair took 407.90 seconds with zero reuse. This result requires exact prefix matches. First processing still took about 204 seconds per long prompt. The new transient-stall decision was verified in offline replay. It was not triggered by these live returns.

Against the archived RC2 references, all 44 integrity responses, 112 named checks and 226 logit digests matched. This is bounded regression evidence. Full-window occupancy and sustained memory pressure were not exercised.
