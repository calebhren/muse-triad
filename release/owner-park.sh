#!/usr/bin/env bash
# Historical entry point, now identical to the RC6 default.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "$here/candidate.sh" "$@"
