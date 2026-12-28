#!/bin/bash
# Compiles the real parking decision logic against a mock 3-rank device.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f -- "$work"/{boundary.inc,mg_park.cuh,check,meminfo,vmstat,pressure_mock}; rmdir -- "$work"' EXIT
cd "$work"
for h in mg_park.cuh boundary.inc; do
    sed 's@/proc/pressure/memory@pressure_mock@g;s@/proc/@@g' "$root/engine-mg/src/$h" > "$h"
done
g++-13 -O1 -std=c++17 -I. "$root/tests/test_owner_park.cpp" -o check
./check

