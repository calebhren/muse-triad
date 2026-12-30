# Muse Triad RC6

RC6 improves startup latency for OpenCode and Hermes. Each authenticated owner has up to three exact prompt checkpoints within a shared 3 GiB allowance per owner. The default context remains 896K with F16 KV. The target, draft, verification kernels and decoding settings match RC5.

Run `./triad serve` for in-memory reuse. With both users' consent, run `./triad serve --learn-profiles` to retain eligible system instructions and tool schemas locally for future startups. These files may contain private workspace details. Matching inputs, memory headroom and idle time are required.

[Setup and privacy](https://github.com/calebhren/muse-triad/blob/rc6/SETUP.md#prewarm-opencode-and-hermes) · [Measurements and limitations](https://github.com/calebhren/muse-triad/blob/rc6/docs/RC6.md) · [RC5 rollback](https://github.com/calebhren/muse-triad/releases/tag/rc5)
