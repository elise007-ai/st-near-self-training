#!/usr/bin/env bash
# run_r2s2_0.sh -- Chapter 3, plan R2 stage 2, step S2-0 (PREREG/PREREG_R2S2.md). CPU, ground truth only, no model.
# Runs the pinned R0 inventory on e-ophtha-EX and fixes the pool/test split; checks abort S2-A0. Packs the result.
# USE:  EOPHTHA=/path/to/e_optha_EX bash r2s2_0_pkg/run_r2s2_0.sh
#       DRY=1 EOPHTHA=... bash r2s2_0_pkg/run_r2s2_0.sh      smoke run on 3 images into a temp folder
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; OUT="${OUT:-$(pwd)/r2s2_0_out}"
stop(){ echo "STOP: $*"; exit 1; }
[ -n "${EOPHTHA:-}" ] && [ -d "$EOPHTHA" ] || stop "set EOPHTHA to the e-ophtha-EX folder"
for f in eophtha_split.py retina_inventory.py pack_s62h.py; do [ -f "$H/$f" ] || stop "missing $H/$f"; done
[ "$(sha256sum "$H/retina_inventory.py" | cut -d' ' -f1)" = a06cf0913eacd3ad61ebea13ba59504f9db4f87d66100fba485ffa803f8f1796 ] || stop "retina_inventory.py is not the R0 version"
[ "$(sha256sum "$H/pack_s62h.py" | cut -d' ' -f1)" = 53797a8479494cb13d08a9a662461c4585e73be46bc442181dfe3ed75a1dc74f ] || stop "pack_s62h.py changed"
"$PY" -c "import numpy, scipy, PIL" || stop "numpy, scipy and Pillow are needed"
if [ "$DRY" = 1 ]; then
  T="$(mktemp -d)"
  "$PY" "$H/eophtha_split.py" --out "$T" --root "$EOPHTHA" --limit 3 || stop "smoke run failed"
  echo "[dry] smoke run OK (output in $T). Real run: same command without DRY=1"; exit 0
fi
[ -e "$OUT" ] && stop "$OUT exists; move it aside"
mkdir -p "$OUT"
"$PY" "$H/eophtha_split.py" --out "$OUT" --root "$EOPHTHA" 2>&1 | tee "$OUT/r2s2_0_console.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop "inventory/split failed; see $OUT/r2s2_0_console.txt"
"$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r2s2_0_return" 18
echo "send back every r2s2_0_return_partNN.zip"
