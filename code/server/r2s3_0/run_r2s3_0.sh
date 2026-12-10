#!/usr/bin/env bash
# run_r2s3_0.sh -- Chapter 3, plan R2 stage 3, step S3-0 (PREREG/PREREG_R2S3.md). CPU, ground truth only, no model.
# Inventories M&Ms, fixes case units, roles and the source validation cases; checks vendorB case-disjointness and
# abort S3-A0; writes a data manifest. Packs the result whatever the gates say.
# USE:  MNMS=/opt/data/private/data/mnms bash r2s3_0_pkg/run_r2s3_0.sh
#       DRY=1 MNMS=... bash r2s3_0_pkg/run_r2s3_0.sh      smoke run on 3 images per folder into a temp folder
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; OUT="${OUT:-$(pwd)/r2s3_0_out}"
stop(){ echo "STOP: $*"; exit 1; }
[ -n "${MNMS:-}" ] && [ -d "$MNMS" ] || stop "set MNMS to the M&Ms folder that holds vendorA..vendorD"
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
[ "$(sha256sum "$H/pack_s62h.py" | cut -d' ' -f1)" = 53797a8479494cb13d08a9a662461c4585e73be46bc442181dfe3ed75a1dc74f ] || stop "pack_s62h.py changed"
"$PY" -c "import numpy, PIL" || stop "numpy and Pillow are needed"
if [ "$DRY" = 1 ]; then
  T="$(mktemp -d)"
  "$PY" "$H/mnms_inventory.py" --out "$T" --root "$MNMS" --limit 3 || stop "smoke run failed"
  echo "[dry] smoke run OK (output in $T). Real run: same command without DRY=1"; exit 0
fi
[ -e "$OUT" ] && stop "$OUT exists; move it aside"
mkdir -p "$OUT"
"$PY" "$H/mnms_inventory.py" --out "$OUT" --root "$MNMS" 2>&1 | tee "$OUT/r2s3_0_console.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop "inventory failed; see $OUT/r2s3_0_console.txt"
"$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r2s3_0_return" 18
echo "send back every r2s3_0_return_partNN.zip"
