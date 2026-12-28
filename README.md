# Muse Glimmer on three Tesla P100s

[Set up a new machine](SETUP.md) | [Private RC2 release](https://github.com/calebhren/muse-triple-p100/releases/tag/rc2) | [Benchmark results](PARKING_RESULTS.md)

Private Duet Quick 896K implementation, based on [Scream-P100](https://github.com/Megla123/Scream-P100). The release target is three 16 GiB PCIe P100s, full peer access, INT4 Q4_K target and DFlash weights, F16 KV, 917,504 total context tokens and the existing external 150 W limits. No driver modifications are part of this project.

This private [Duet Quick RC2](RC2.md) package carries forward the guarded Pascal build, owner-scoped tokenizer, vision watchdog and per-thread date support. It adds [owner-isolated conversation checkpoints](PARKING_RESULTS.md) with a guarded 1 GiB ceiling per identity. The generic pool remains disabled. See [RC1 measurements](RESULTS.md) for the prior release. No production deployment is implied.

The release directory contains the profile and local launcher template. The private runtime package additionally supplies the verified binaries, wrapper, decoder and manifest. The source checkout alone cannot start the model. Keep the original model paths, external authentication, Python environment, libraries, projector and decoder dependencies separate.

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
