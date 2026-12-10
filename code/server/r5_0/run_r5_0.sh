#!/usr/bin/env bash
# run_r5_0.sh -- Chapter 3, R5 step F-0 (PREREG/PREREG_R5.md, locked 2026-11-17, sha256 daa7273c...5de3). CPU only, no
# training, minutes. Measures st-near's coverage and cost on the existing teacher pool dumps of R1 (IDRiD), stage 2
# (e-ophtha) and stage 3 (M&Ms vendorB), and applies gate G-R5 (f chosen on IDRiD EX). All three folders are read
# only and checked unchanged afterwards. Packs the result whatever the gate says.
# USE (in code_1, next to r1_out, r2s2_out, r2s3_out):  bash r5_0_pkg/run_r5_0.sh
#     DRY=1 bash r5_0_pkg/run_r5_0.sh       checks inputs, smoke run on 2 images per pool into a temp folder
#     R1_OUT=... R2S2_OUT=... R2S3_OUT=... OUT=... to point elsewhere
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; OUT="${OUT:-$(pwd)/r5_0_out}"
R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; R2S2_OUT="${R2S2_OUT:-$(pwd)/r2s2_out}"; R2S3_OUT="${R2S3_OUT:-$(pwd)/r2s3_out}"
CFG="$H/r5_0_config.json"
stop(){ echo "STOP: $*"; exit 1; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
[ "$(filesha "$H/r1_core.py")" = e556dd15cce61fe4911bd937dc805feeb2131f8fc87baee1384106e07aadb351 ] || stop "r1_core.py changed"
[ "$(filesha "$H/r4_core.py")" = c8fcdd558e50b165bae85e91945068b6c37e39dfb622655d2a16f6ad19bbc1b1 ] || stop "r4_core.py changed"
[ "$(filesha "$H/pack_s62h.py")" = 53797a8479494cb13d08a9a662461c4585e73be46bc442181dfe3ed75a1dc74f ] || stop "pack_s62h.py changed"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for d in "$R1_OUT" "$R2S2_OUT" "$R2S3_OUT"; do [ -f "$d/prep_index.csv" ] || stop "$d/prep_index.csv missing (set R1_OUT, R2S2_OUT, R2S3_OUT)"; done
ARGS=(--r1 "$R1_OUT" --s2 "$R2S2_OUT" --s3 "$R2S3_OUT")
if [ "$DRY" = 1 ]; then
  T="$(mktemp -d)"
  "$PY" "$H/r5_gate.py" "$T" "$CFG" "${ARGS[@]}" --limit 2 || stop "smoke run failed"
  echo "[dry] smoke run OK (output in $T; its gate line uses 2 images and means nothing). Real run: same command without DRY=1"
  exit 0
fi
[ -e "$OUT" ] && stop "$OUT exists; move it aside"
mkdir -p "$OUT"
MARK="$OUT/.inputs_unchanged_since"; touch "$MARK"
"$PY" "$H/r5_gate.py" "$OUT" "$CFG" "${ARGS[@]}" 2>&1 | tee "$OUT/r5_0_console.txt"
[ "${PIPESTATUS[0]}" = 0 ] || stop "gate script failed; see $OUT/r5_0_console.txt"
for d in "$R1_OUT" "$R2S2_OUT" "$R2S3_OUT"; do
  c="$(find "$d" -newer "$MARK" -type f | head -3)"
  [ -z "$c" ] || stop "files in $d changed during F-0: $c"
done
echo "[r5_0] R1, stage 2 and stage 3 output folders unchanged" | tee -a "$OUT/r5_0_console.txt"
cp "$CFG" "$OUT/r5_0_config_used.json"; cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r5_0_return_part*.zip >/dev/null 2>&1 && stop "r5_0_return_part*.zip exist in $(pwd); move them aside"
"$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r5_0_return" 18
echo "send back every r5_0_return_partNN.zip"
