#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
src="${1:?Usage: bash tools/prepare_local_ios.sh /path/to/installed-game}"
src="$(realpath "$src")"
tu="content/0000000000000000/4156091D/000B0000/tu00000001_00000000"
for f in extracted/game/default.xex extracted/game/default_zm.xex "$tu/default.xexp" "$tu/default_zm.xexp"; do
    if [[ ! -s "$src/$f" ]]; then
        echo "Missing or empty input: $src/$f" >&2
        exit 1
    fi
done
mkdir -p extracted/game "$tu"
for f in extracted/game/default.xex extracted/game/default_zm.xex "$tu/default.xexp" "$tu/default_zm.xexp"; do
    cp -- "$src/$f" "$f"
done
bash tools/prepare.sh
for mode in mp zm; do
    if ! compgen -G "ppc/$mode/ppc_recomp.*.cpp" >/dev/null; then
        echo "Recompilation output missing for $mode" >&2
        exit 1
    fi
    echo "$mode: $(find "ppc/$mode" -name 'ppc_recomp.*.cpp' | wc -l) generated C++ units"
done
echo "Generated sources remain local. Do not commit or upload them to this public fork."
