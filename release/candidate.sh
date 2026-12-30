#!/usr/bin/env bash
# Muse Glimmer 1.5 30B on three P100s. Requires the existing serving runtime and two external identities.
set -euo pipefail
umask 077
context=917504
# The CLI supplies the verified bundle path for the optional larger cache.
if [[ $# == 2 && $1 == --context-1m && $2 == /* ]]; then
    context=1048576
    here=$2
    shift 2
else
    here=$(cd -- "$(dirname -- "$0")" && pwd)
fi
cd "$here"
sha256sum --check --strict SHA256SUMS >/dev/null
if [[ ${1:-} == --verify && $# == 1 ]]; then
    echo "Duet Quick RC7 payload verified"
    exit 0
fi
[[ $# == 0 ]]
: "${MG_RUNTIME:?}" "${MG_API_KEY_FILE:?}" "${MG_PRIVATE_DIGEST:?}" "${MODEL_DIR:?}" "${SERVE_PYTHON:?}" "${LOOPBACK_PORT:?}"
[[ -s "$MG_API_KEY_FILE" && -s "$MG_PRIVATE_DIGEST" && -x "$SERVE_PYTHON" ]]
[[ "$LOOPBACK_PORT" =~ ^[1-9][0-9]{3,4}$ && "$LOOPBACK_PORT" -le 65535 ]]
case "${MG_OWNER_MIB:-3072}" in
    800|1024|1280|1536|2048|2560|3072|0) export MG_OWNER_MIB="${MG_OWNER_MIB:-3072}" ;;
    *) echo "Choose an approved parking capacity in MiB." >&2; exit 1 ;;
esac
# These host-wide admission checks apply to this machine's unbounded cgroup.
# Decline extended parking on a different or constrained memory hierarchy.
if [[ $MG_OWNER_MIB != 0 ]]; then
    if ! python3 -IB - <<'PY'
import pathlib
P=pathlib.Path
root=P('/sys/fs/cgroup')
path=next(x[3:] for x in P('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
cg=(root/path.lstrip('/')).resolve(strict=True)
if not cg.is_relative_to(root) or not (root/'cgroup.controllers').is_file():
    raise SystemExit(1)
while cg!=root:
    for name in ('memory.high','memory.max'):
        if (cg/name).read_text().strip()!='max':
            raise SystemExit(1)
    cg=cg.parent
if int(P('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])<15800*1024:
    raise SystemExit(1)
PY
    then
        echo "Extended parking disabled by host admission." >&2
        export MG_OWNER_MIB=0
    fi
fi
unset MG_PREFIX6_CHUNKS
export MG_PREFIX6=1 MG_HINT6=1 MG_FAST_STREAM6=1
export MG_OWNER_RECLAIM=1 MG_RECLAIM7=1 MG_RESUME7=1
export MG_TOK_MIB=8 MG_TOK_CHECK=0 MG_QUICK_TITLE=1 MG_VIS_TIMEOUT=30
export MG_PARK_MIB=0 MG_SHARED_SNAP=0 MG_BOUNDARY=4 MG_CHUNK=1024 MG_EMB_RAM=1
export MG_VISION_GPU=1,0,2 MG_SPLIT_VISION=1 GGML_CUDA_DEVICES=1 VISION_0=340 VISION_2=860
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2,1
export LD_LIBRARY_PATH="$MG_RUNTIME/lib:/usr/local/cuda-12.9/lib64"
unset MG_CURRENT_DATE MG_LOG_TOKS TTFT_AUDIT TTFT_TIMING_FILE MG_TOK_STATS
exec "$SERVE_PYTHON" -I "$here/video_server.py" --host 127.0.0.1 --port "$LOOPBACK_PORT" \
 --engine "$here/flow-auto" --tok "$here/muse_tok" --model "$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
 --drafter "$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --no-webui -c "$context" \
 --mmproj "$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" --vis "$here/vis3" --vis-gpu --vis-max-tokens 512
