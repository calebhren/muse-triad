# Muse Glimmer on three Tesla P100s

[Set up a new machine](SETUP.md) | [Private RC2 release](https://github.com/calebhren/muse-triple-p100/releases/tag/rc2) | [Throughput](#original-scream-vs-duet-quick-rc2) | [Parking and integrity](PARKING_RESULTS.md)

Private Duet Quick 896K implementation, based on [Scream-P100](https://github.com/Megla123/Scream-P100). The release target is three 16 GiB PCIe P100s, full peer access, INT4 Q4_K target and DFlash weights, F16 KV, 917,504 total context tokens and the existing external 150 W limits. No driver modifications are part of this project.

This private [Duet Quick RC2](RC2.md) package carries forward the guarded Pascal build, owner-scoped tokenizer, vision watchdog and per-thread date support. It adds [owner-isolated conversation checkpoints](PARKING_RESULTS.md) with a guarded 1 GiB ceiling per identity. The generic pool remains disabled. See [RC1 measurements](RESULTS.md) for the prior release. No production deployment is implied.

The release directory contains the profile and local launcher template. The private runtime package additionally supplies the verified binaries, wrapper, decoder and manifest. The source checkout alone cannot start the model. Keep the original model paths, external authentication, Python environment, libraries, projector and decoder dependencies separate.

## Original Scream vs. Duet Quick RC2

**Coding was 40.6% faster and three chat tasks together were 41.0% faster** on the latest comparable RC2 runs. Both configurations used Muse Glimmer 1.5 30B INT4, Q4_K DFlash, F16 KV and 150 W limits per P100. Original Scream used two cards for text at 768K, with the third reserved for vision. RC2 used all three cards for text at 896K.

Rates are tokens per second. Higher is better. Counts show measured repetitions for original Scream / RC2. The change column uses unrounded rates.

| Workload | Original · 2 GPUs | RC2 · 3 GPUs | Change | Runs |
|---|---:|---:|---:|---:|
| **Coding** · 149 of 336 input tokens cached | 138.04 | **194.04** | **+40.56%** | 2 / 5 |
| Coding · 335 of 336 cached | 138.12 | 193.49 | +40.08% | 2 / 5 |
| **Chat** · dialogue, advice and explanation pooled | 80.99 | **114.19** | **+40.99%** | 6 / 6 |
| Dialogue | 85.23 | 120.29 | +41.14% | 2 / 2 |
| Casual advice | 74.25 | 104.93 | +41.33% | 2 / 2 |
| Explanation | 84.46 | 118.62 | +40.45% | 2 / 2 |
| Reasoning and code | 105.65 | 147.09 | +39.22% | 2 / 2 |
| Seeded postcard · temperature 0.7, approximate | 96.69 | 93.56 | −3.23% | 1 / 1 |
| Ring buffer lookup | 125.93 | 175.48 | +39.35% | 1 / 1 |
| Cache rewind | 158.67 | 197.67 | +24.58% | 1 / 1 |
| 13-token answer | 146.73 | 194.03 | +32.24% | 1 / 1 |
| Image answer · generation only | 117.79 | 165.62 | +40.60% | 1 / 1 |
| **54,008-token prompt** · prefill | 427.18 | **538.48** | **+26.05%** | 1 / 1 |
| 54K answer | 91.16 | 126.37 | +38.63% | 1 / 1 |
| 54K cached answer | 96.33 | 129.91 | +34.85% | 20 / 20 |

**Why you may also see 203 tok/s.** The [packaged RC2 test](PARKING_RESULTS.md) measured **203.46 tok/s** on the December 26 coding fixture. The table uses the December 28 suite for consistent coverage. The [date experiment](RESULTS.md) shows how a single template token can change draft acceptance. These are historical comparisons, and a specific prompt can be faster or slower.

<details>
<summary>How we compared the runs</summary>

The original December 23 fixture used the archived `og23short` and `og23long` runs. For RC2, the 512-token tasks use `SuppPark` with a 1 GiB checkpoint ceiling. Postcard, cache, image and long-context checks use `QualPark` with the same engine and an 800 MiB ceiling. Both are pre-deployment validation runs. The table excludes warmups. The three chat tasks produced 3,072 tokens in 37.931 s on original Scream and 26.904 s on RC2.

For each row we checked the request hash and total input token count against the original. Template dates and warmup sequences differed. The postcard reused 151 input tokens on RC2 and 149 on the original. All other listed cache counts matched. The single postcard result is too small a sample to establish a general change in sampled chat.

Generation includes reasoning tokens and excludes prompt processing, queueing and image encoding. Individual rows average per-request rates. The chat aggregate divides total generated tokens by total decode seconds. Changes use 100 × (new / original − 1). The ring lookup produced 96 versus 67 tokens and long retrieval produced 77 versus 82. Repeated runs of one prompt do not measure reasoning quality. See [parking and integrity tests](PARKING_RESULTS.md) for separate correctness and two-user latency checks.

</details>

<details>
<summary>Original comparison table · same December 23 template date on both builds</summary>

This earlier comparison used **Flow 896K** on three cards. It includes both turns of the multi-turn test, which the latest RC2 panel omitted. The five-task result therefore covers a different mix from the three-task RC2 row above.

| Workload | Original · 2 GPUs | Flow · 3 GPUs | Change |
|---|---:|---:|---:|
| Coding · 149 of 336 cached | 138.04 | 205.24 | +48.68% |
| Coding · 335 of 336 cached | 138.12 | 205.26 | +48.60% |
| Chat · five tasks pooled | 81.85 | 115.40 | +40.99% |
| Dialogue | 85.23 | 114.38 | +34.21% |
| Casual advice | 74.25 | 105.84 | +42.55% |
| Explanation | 84.46 | 120.41 | +42.56% |
| First turn | 82.02 | 121.38 | +47.99% |
| Follow-up | 89.98 | 130.13 | +44.62% |
| Reasoning and code | 105.65 | 149.00 | +41.03% |
| Seeded postcard · approximate | 96.69 | 136.28 | +40.95% |
| Ring buffer lookup | 125.93 | 161.99 | +28.63% |
| Cache rewind | 158.67 | 204.94 | +29.16% |
| 13-token answer | 146.73 | 205.05 | +39.75% |
| Image answer · generation only | 117.79 | 182.96 | +55.32% |
| 54K prompt processing | 427.18 | 540.62 | +26.55% |
| 54K answer | 91.16 | 148.30 | +62.68% |
| 54K cached answer | 96.33 | 136.13 | +41.31% |

</details>

## Architecture

- The 52-layer engine splits the 19,968-wide FFN into three 6,656-wide parts. The noncompact attention path assigns 12, 12 and 8 query heads and rotates the rank that spans both KV groups on global layers. The vocabulary and DFlash also use three GPUs.
- The wrapper streams one generation at a time. Two authenticated owners can each keep one guarded prompt prefix. The generic pool stays off. RC2 reuses eligible prefixes within each guarded owner slot. Owner routing, the title-specific effort rule and the cache admission tests are specific to this fork.
- Still images and silent video frame pairs use a separate projector process. Its deadline is per image or pair. Production model paths, boot helpers, model weights, desktop integration and credentials are excluded.

## Build and check locally

Use Linux, CUDA 12.9 on PATH with sm_60 compilation support, GNU C++ 13, Python 3.12 and binutils. The inherited compiler guard requires 29 GiB available at startup and stops the build below 20 GiB. Use a separate build host if the inference server has less RAM.

    mkdir -p build
    MG_SASSFIX=0 bash engine-mg/build.sh "$PWD/build/plain"
    MG_SASSFIX=1 bash engine-mg/build.sh "$PWD/build/fixed"
    python3 -m unittest discover -s tests
    python3 tests/parking_budget.py
    (cd build && cuobjdump -xelf sm_60 plain && cuobjdump -xelf sm_60 fixed)
    python3 tests/audit_cubin.py build/plain.2.sm_60.cubin build/fixed.2.sm_60.cubin
    python3 engine-mg/tools/sassfix_hazards.py build/plain.2.sm_60.cubin build/fixed.2.sm_60.cubin

Confirm the extracted filenames with cuobjdump on other toolchains. Use new output filenames. The default build uses plain nvcc. The optimized build uses a fresh plan cache and validates the disassembly. Never enable Python optimization flags when running these checks. The standalone permutation tool is excluded from both builds.

## Optional helpers

Use [llama.cpp](https://github.com/ggml-org/llama.cpp) at 7e99755453eb8bde3054c969bc737ae8c5433268. LLAMA_CPP points to its absolute directory. The local checks used existing shared builds under build-cpu/bin and build-cuda60/bin. Use GGML_NATIVE=OFF with AVX2/F16C and without AVX512 for the target CPU. The GPU build requires sm_60, GGML_CUDA_FORCE_CUBLAS=ON and the mtmd library. Use the [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/LICENSE) when redistributing dependencies.

    (cd engine-mg/serve/tokenizer && bash build.sh "$LLAMA_CPP")
    bash engine-mg/serve/build-vision.sh "$LLAMA_CPP" build/vis3

The wrapper requires gguf-py and Jinja2. The isolated decoder imports PyAV and Pillow from a sibling deps directory or the Python environment. CPU decode checks used av 19.1.0 and Pillow 13.0.0. Supply matching runtime library directories under MG_RUNTIME/lib and MG_RUNTIME/lib-cuda separately. Never serve using CUDA link stubs. [Tokenizer validation](engine-mg/serve/tokenizer/README.md) covers shadow mode.

Historical layout, to be rechecked against actual topology before deployment, used PCI bus order, text ranks outer/outer/middle and vision ranks middle/outer/outer. Split vision used MG_SPLIT_VISION=1, GGML_CUDA_DEVICES=1, VISION_0=340 and VISION_2=860 with FP32 projector computation. The historical 1,588 MiB allocation left 388 MiB on the middle GPU. Do not rely on the helper defaults. The engine used MG_CHUNK=1024 with MG_BOUNDARY=4, MG_SHARED_SNAP=0 and MG_PARK_MIB=0. The new wrapper enforces those isolation settings for its child and rejects MG_READ_POWER. Preserve the production profile's remaining dispatch options when testing. The wrapper requires explicit context configuration for 896K. Use candidate.sh from the extracted package to launch manually. No automatic installer is included.

## Provenance

Based on Scream-P100 c97ef299230cb0e911e35a5bea4f7be1946e0a2a with local three-way changes and selective ports through 5d92a63336242bdd98d2914f59cfeef54f727c50. See LICENSE and the full original upstream NOTICE.md. Some upstream notice paths refer to files outside this source subset. Do not include user histories, keys, weights, server configuration or private captures in a public release.
