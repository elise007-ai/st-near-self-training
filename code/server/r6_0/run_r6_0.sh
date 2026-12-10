#!/usr/bin/env bash
# run_r6_0.sh -- Chapter 3, R6 step R6-0 (PREREG/PREREG_R6.md, locked 2026-11-18, sha256 ee831f8f...7918). CPU, ground
# truth only, no model, minutes. Inventories HEI-MED (label maps decoded as the dataset's own Dmed.getGT), fixes the
# patient units and the pool / test split, checks abort R6-A0, writes a data manifest. Packs whatever the gate says.
# USE:  HEIMED=/path/to/HEI-MED/DMED bash r6_0_pkg/run_r6_0.sh
#       DRY=1 HEIMED=... bash r6_0_pkg/run_r6_0.sh      smoke run on 5 images into a temp folder
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; OUT="${OUT:-$(pwd)/r6_0_out}"
stop(){ echo "STOP: $*"; exit 1; }
[ -n "${HEIMED:-}" ] && [ -d "$HEIMED" ] || stop "set HEIMED to the HEI-MED DMED folder (the one holding (00000003).jpg)"
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
[ "$(sha256sum "$H/pack_s62h.py" | cut -d' ' -f1)" = 53797a8479494cb13d08a9a662461c4585e73be46bc442181dfe3ed75a1dc74f ] || stop "pack_s62h.py changed"
"$PY" -c "import numpy, scipy, PIL" || stop "numpy, scipy and Pillow are needed"
if [ "$DRY" = 1 ]; then
  T="$(mktemp -d)"
  "$PY" "$H/heimed_inventory.py" --out "$T" --root "$HEIMED" --limit 5 || stop "smoke run failed"
  echo "[dry] smoke run OK (output in $T; its gate line uses 5 images and means nothing). Real run: same command without DRY=1"
  exit 0
fi
[ -e "$OUT" ] && stop "$OUT exists; move it aside"
mkdir -p "$OUT"
MARK="$OUT/.heimed_unchanged_since"; touch "$MARK"
"$PY" "$H/heimed_inventory.py" --out "$OUT" --root "$HEIMED" 2>&1 | tee "$OUT/r6_0_console.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop "inventory failed; see $OUT/r6_0_console.txt"
c="$(find "$HEIMED" -newer "$MARK" -type f | head -3)"
[ -z "$c" ] || stop "files in $HEIMED changed during R6-0: $c"
echo "[r6_0] HEI-MED folder unchanged" | tee -a "$OUT/r6_0_console.txt"
cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r6_0_return_part*.zip >/dev/null 2>&1 && stop "r6_0_return_part*.zip exist in $(pwd); move them aside"
"$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r6_0_return" 18
echo "send back every r6_0_return_partNN.zip"
