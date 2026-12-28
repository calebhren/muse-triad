# Muse Triad component builds and local checks

Run from the repository root. For the complete RC3 build and launch procedure, use [source setup](../SETUP.md).

Use Linux, CUDA 12.9 on PATH with sm_60 compilation support, GNU C++ 13, Python 3.12 and binutils. The inherited compiler guard requires 29 GiB available at startup and stops the build below 20 GiB. Use a separate build host if the inference server has less RAM.

    mkdir -p build
    MG_SASSFIX=0 bash engine-mg/build.sh "$PWD/build/plain"
    MG_SASSFIX=1 bash engine-mg/build.sh "$PWD/build/fixed"
    python3 -m unittest discover -s tests
    python3 tests/budget_owner.py
    bash tests/test_owner_park.sh
    (cd build && cuobjdump -xelf sm_60 plain && cuobjdump -xelf sm_60 fixed)
    python3 tests/audit_cubin.py build/plain.2.sm_60.cubin build/fixed.2.sm_60.cubin
    python3 engine-mg/tools/sassfix_hazards.py build/plain.2.sm_60.cubin build/fixed.2.sm_60.cubin

Confirm the extracted filenames with cuobjdump on other toolchains. Use new output filenames. The default build uses plain nvcc. The optimized build uses a fresh plan cache and validates the disassembly. Never enable Python optimization flags when running these checks. The standalone permutation tool is excluded from both builds.

## Optional helpers

Use [llama.cpp](https://github.com/ggml-org/llama.cpp) at 7e99755453eb8bde3054c969bc737ae8c5433268. LLAMA_CPP points to its absolute directory. The local checks used existing shared builds under build-cpu/bin and build-cuda60/bin. Use GGML_NATIVE=OFF with AVX2/F16C and without AVX512 for the target CPU. The GPU build requires sm_60, GGML_CUDA_FORCE_CUBLAS=ON and the mtmd library. Use the [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/LICENSE) when redistributing dependencies.

    (cd engine-mg/serve/tokenizer && bash build.sh "$LLAMA_CPP")
    bash engine-mg/serve/build-vision.sh "$LLAMA_CPP" build/vis3

The wrapper requires gguf-py and Jinja2. The isolated decoder imports PyAV and Pillow from a sibling deps directory or the Python environment. CPU decode checks used av 19.1.0 and Pillow 13.0.0. Supply matching runtime library directories under MG_RUNTIME/lib and MG_RUNTIME/lib-cuda separately. Never serve using CUDA link stubs. [Tokenizer validation](../engine-mg/serve/tokenizer/README.md) covers shadow mode.
