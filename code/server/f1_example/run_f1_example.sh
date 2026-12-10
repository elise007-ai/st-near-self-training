#!/usr/bin/env bash
# run_f1_example.sh -- one command for the F1 real example. CPU only. Run from /opt/data/private/SynFoC/code_1:
#   unzip -o f1_example_pkg.zip -d f1_example && bash f1_example/run_f1_example.sh
# Reads, never writes: $R1_OUT (default ./r1_out). Writes ./f1_example_out/ and ./f1_example_sendback.zip, never overwrites.
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R1_OUT="${R1_OUT:-$(pwd)/r1_out}"
OUT="$(pwd)/f1_example_out"
ZIP="$(pwd)/f1_example_sendback.zip"
LOG="$(pwd)/f1_example_run.log"
PY="${PY:-python3}"
stop() { echo "STOP: $*" | tee -a "$LOG"; exit 1; }
: > "$LOG"
echo "[f1] package $H; R1_OUT $R1_OUT; python $($PY --version 2>&1)" | tee -a "$LOG"
for f in f1_example.py r1_core.py r5_core.py MANIFEST.sha256; do [ -f "$H/$f" ] || stop "$H/$f missing (unzip the package first)"; done
( cd "$H" && sha256sum -c MANIFEST.sha256 ) >> "$LOG" 2>&1 || stop "package MANIFEST check failed (see $LOG)"
echo "[f1] package MANIFEST OK" | tee -a "$LOG"
[ -f "$R1_OUT/prep_index.csv" ] || stop "$R1_OUT/prep_index.csv missing (set R1_OUT=/path/to/r1_out)"
[ -d "$R1_OUT/dumps/prep/idrid_train/img" ] || stop "$R1_OUT/dumps/prep/idrid_train/img missing"
TD="$R1_OUT/dumps/prob/teacher_seed0/idrid_train"
[ -d "$TD" ] || stop "$TD missing (R1 teacher seed 0 dump of the IDRiD pool)"
echo "[f1] teacher dump PNGs: $(ls "$TD" | grep -c '\.png$')" | tee -a "$LOG"
[ -e "$OUT" ] && stop "$OUT exists; move it aside"
[ -e "$ZIP" ] && stop "$ZIP exists; move it aside"
$PY -c "import numpy, scipy, pandas, PIL" 2>> "$LOG" || stop "numpy, scipy, pandas and Pillow are needed (see $LOG)"
$PY "$H/f1_example.py" "$R1_OUT" "$TD" "$OUT" 2>&1 | tee -a "$LOG"
[ -f "$OUT/info.json" ] || stop "no info.json written"
cp "$LOG" "$OUT/run.log"
cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
( cd "$OUT" && sha256sum * > MANIFEST.sha256 )
$PY - "$OUT" "$ZIP" <<'EOF'
import os, sys, zipfile
src, dst = sys.argv[1:3]
with zipfile.ZipFile(dst, 'x', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(src)):
        z.write(os.path.join(src, f), os.path.join('f1_example_out', f))
EOF
echo "[f1] DONE. Send back: $ZIP  sha256 $(sha256sum "$ZIP" | cut -d' ' -f1)"
