#!/usr/bin/env bash
# Create a local, model-free RC7 directory. Compile as the build user.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${LLAMA_CPP:?Set LLAMA_CPP to the llama.cpp checkout with build-cpu and build-cuda60}"
ll=$(realpath "$LLAMA_CPP")
dest=$(realpath -m "${1:-build/duet-quick-rc7}")
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo 'Use a new output directory.' >&2; exit 1; }
[[ -d "$ll/build-cpu/bin" && -d "$ll/build-cuda60/bin" ]] || { echo 'Build both llama.cpp variants first.' >&2; exit 1; }
mkdir -p "$(dirname "$dest")"
work=$(mktemp -d "$(dirname "$dest")/.rc6-build.XXXXXXXX")
app="$work/duet-quick-rc7"
mkdir "$app" "$work/tok"
echo "Build workspace $work"
MG_SASSFIX=1 bash engine-mg/build.sh "$work/burstflow"
cp engine-mg/serve/tokenizer/{muse_tok.cpp,build.sh} "$work/tok/"
(cd "$work/tok" && bash build.sh "$ll")
install -m 700 "$work/tok/muse_tok" "$app/muse_tok"
bash engine-mg/serve/build-vision.sh "$ll" "$app/vis3"
install -m 700 "$work/burstflow" "$app/burstflow"
install -m 700 release/{candidate.sh,owner-park.sh,flow-auto,burst-auto,burst-eval} "$app/"
install -m 600 engine-mg/serve/{video_server.py,decoder.py} RC7.md LICENSE NOTICE.md "$app/"
(cd "$app" && sha256sum -- * > SHA256SUMS)
python3 -IB tools/check_rc6.py "$app"
"$app/candidate.sh" --verify
python3 -IB tests/rc2_launch.py "$app"
mv -T --no-clobber "$app" "$dest"
test ! -d "$app"
echo "RC7 assembled at $dest. Keep local build outputs private."
