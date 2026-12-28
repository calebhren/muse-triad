#!/bin/bash
set -eu
ll=${1:-../llama.cpp}
ll=$(realpath "$ll")
g++ -std=c++17 -pthread -O3 -Wall -Wextra -I"$ll/include" -I"$ll/ggml/include" muse_tok.cpp -L"$ll/build-cpu/bin" -Wl,-rpath,"$ll/build-cpu/bin" -lllama -o muse_tok
