#!/usr/bin/env bash
# Staged experiment. Retain the RC1 launcher and authentication requirements.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ ${1:-} == --verify && $# == 1 ]]; then
    exec "$here/candidate.sh" --verify
fi
case "${MG_OWNER_MIB:-800}" in
    800|1024|0) export MG_OWNER_MIB="${MG_OWNER_MIB:-800}" ;;
    *) echo "Choose MG_OWNER_MIB=0, 800 or 1024." >&2; exit 1 ;;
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
export MG_OWNER_RECLAIM=1
exec "$here/candidate.sh" "$@"

