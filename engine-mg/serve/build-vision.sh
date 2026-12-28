#!/usr/bin/env bash
# Build only the split projector helper. No GPU access is needed to link it.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
L=$(realpath "$1")
C=$(realpath "${CUDA_HOME:-/usr/local/cuda-12.9}")
OUT=${2:-"$D/vis3"}
LIB="$L/build-cuda60/bin"
STUB=$(mktemp -d)
trap 'rm -f "$STUB/libcuda.so.1"; rmdir "$STUB"' EXIT
ln -s "$C/lib64/stubs/libcuda.so" "$STUB/libcuda.so.1"
g++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" -I"$C/include" \
    "$D/mg_video.cpp" "$D/split.cpp" -o "$OUT" -L"$LIB" -Wl,-rpath-link,"$LIB" \
    -Wl,-rpath-link,"$C/lib64" -Wl,-rpath-link,"$STUB" -L"$C/lib64/stubs" -L"$C/lib64" \
    -lmtmd -lllama -lggml -lggml-base -lcuda -lcudart -ldl -Wl,--export-dynamic
nm -D "$OUT" | grep -E ' T (cudaMalloc|cudaFree)$'
