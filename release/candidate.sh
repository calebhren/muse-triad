#!/usr/bin/env bash
# Private staged candidate only. Requires the existing serving runtime and two external identities.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here"
sha256sum --check --strict SHA256SUMS >/dev/null
if [[ ${1:-} == --verify && $# == 1 ]]; then
    echo "RC1 payload verified"
    exit 0
fi
[[ $# == 0 ]]
: "${MG_RUNTIME:?}" "${MG_API_KEY_FILE:?}" "${MG_PRIVATE_DIGEST:?}" "${MODEL_DIR:?}" "${SERVE_PYTHON:?}" "${LOOPBACK_PORT:?}"
[[ -s "$MG_API_KEY_FILE" && -s "$MG_PRIVATE_DIGEST" && -x "$SERVE_PYTHON" ]]
[[ "$LOOPBACK_PORT" =~ ^[1-9][0-9]{3,4}$ && "$LOOPBACK_PORT" -le 65535 ]]
export MG_TOK_MIB=8 MG_TOK_CHECK=0 MG_QUICK_TITLE=1 MG_VIS_TIMEOUT=30
export MG_PARK_MIB=0 MG_SHARED_SNAP=0 MG_BOUNDARY=4 MG_CHUNK=1024 MG_EMB_RAM=1
export MG_VISION_GPU=1,0,2 MG_SPLIT_VISION=1 GGML_CUDA_DEVICES=1 VISION_0=340 VISION_2=860
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2,1
export LD_LIBRARY_PATH="$MG_RUNTIME/lib:/usr/local/cuda-12.9/lib64"
unset MG_CURRENT_DATE MG_LOG_TOKS TTFT_AUDIT TTFT_TIMING_FILE MG_TOK_STATS
exec "$SERVE_PYTHON" -I "$here/video_server.py" --host 127.0.0.1 --port "$LOOPBACK_PORT" \
 --engine "$here/flow-auto" --tok "$here/muse_tok" --model "$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
 --drafter "$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --no-webui -c 917504 \
 --mmproj "$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" --vis "$here/vis3" --vis-gpu --vis-max-tokens 512
