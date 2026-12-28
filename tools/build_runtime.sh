#!/usr/bin/env bash
# Build both helper backends in a private, resumable cache. Called by ./triad build.
set -euo pipefail
umask 077
cache=$1
jobs=$2
rev=7e99755453eb8bde3054c969bc737ae8c5433268
ll="$cache/llama.cpp"
mkdir -p "$cache"
if [[ ! -d "$ll/.git" ]]; then
    git init -q "$ll"
fi
if ! git -C "$ll" cat-file -e "$rev^{commit}" 2>/dev/null; then
    echo "Fetching llama.cpp at $rev"
    git -C "$ll" fetch --no-tags --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
fi
git -C "$ll" checkout -q --detach "$rev"
if [[ $(git -C "$ll" rev-parse HEAD) != "$rev" ]] || ! git -C "$ll" diff --quiet HEAD --; then
    echo "Unexpected llama.cpp revision or local changes. Use a fresh TRIAD_HOME." >&2
    exit 1
fi
common=(-DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_F16C=ON
        -DGGML_AVX512=OFF -DLLAMA_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF)
echo "Building the CPU tokenizer libraries"
cmake -S "$ll" -B "$ll/build-cpu" "${common[@]}" -DGGML_CUDA=OFF
cmake --build "$ll/build-cpu" --target llama --parallel "$jobs"
echo "Building the Pascal vision libraries"
cmake -S "$ll" -B "$ll/build-cuda60" "${common[@]}" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_FORCE_CUBLAS=ON
cmake --build "$ll/build-cuda60" --target mtmd --parallel "$jobs"
