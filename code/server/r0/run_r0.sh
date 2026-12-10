#!/usr/bin/env bash
# run_r0.sh -- Chapter 3, retinal transfer test, step R0: ground-truth inventory of DDR and IDRiD. CPU only, no model.
# USE:  DDR=/path/to/DDR IDRID=/path/to/IDRiD bash r0_pkg/run_r0.sh
#       DRY=1 DDR=... IDRID=... bash r0_pkg/run_r0.sh      # checks paths, smoke run on 3 images, writes into /tmp
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; OUT="${OUT:-$(pwd)/r0_out}"
stop(){ echo "STOP: $*"; exit 1; }
[ -n "${DDR:-}" ] && [ -d "$DDR" ] || stop "set DDR to the DDR lesion-segmentation folder"
[ -n "${IDRID:-}" ] && [ -d "$IDRID" ] || stop "set IDRID to the IDRiD Segmentation folder"
for f in retina_inventory.py pack_s62h.py; do [ -f "$H/$f" ] || stop "missing $H/$f"; done
[ "$(sha256sum "$H/pack_s62h.py" | cut -d' ' -f1)" = 53797a8479494cb13d08a9a662461c4585e73be46bc442181dfe3ed75a1dc74f ] || stop "pack_s62h.py changed"
"$PY" -c "import numpy, scipy, PIL" || stop "numpy, scipy and Pillow are needed"
if [ "$DRY" = 1 ]; then
  T="$(mktemp -d)"
  "$PY" "$H/retina_inventory.py" --out "$T" --root "ddr=$DDR" --root "idrid=$IDRID" --limit 3 || stop "smoke run failed"
  echo "[dry] smoke run OK (3 images per dataset, output in $T). Real run: same command without DRY=1"; exit 0
fi
[ -e "$OUT" ] && stop "$OUT exists; move it aside"
mkdir -p "$OUT"
"$PY" "$H/retina_inventory.py" --out "$OUT" --root "ddr=$DDR" --root "idrid=$IDRID" 2>&1 | tee "$OUT/r0_console.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop "inventory failed; see $OUT/r0_console.txt"
"$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r0_return" 18
echo "send back every r0_return_partNN.zip"
