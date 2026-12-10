#!/usr/bin/env bash
# run_r3.sh -- Chapter 3, R3 step R3-0 (PREREG/PREREG_R3.md, locked 2026-11-15, sha256 3f96d6ff...cbad).
# Inference only. Reuses the R1 server output read-only: preprocessed images, the three R1 teachers (sha256-pinned)
# and their stored probability dumps. Per seed: adabn, tta and adabn+tta signal maps on the IDRiD pool and DDR valid
# (r3_signal.py, GPU); then the ensemble, the counts, pooled AP and the gate G-R3 (r3_measure.py, CPU); pack.
# No IDRiD test image is read and no student is trained in R3-0.
# USE (in code_1, next to r1_out):  bash r3_pkg/run_r3.sh
#     DRY=1 bash r3_pkg/run_r3.sh     checks inputs and prints the plan; runs nothing
#     R1_OUT=/path/to/r1_out OUT=/path/to/r3_out bash r3_pkg/run_r3.sh
# Reruns skip finished steps; a partial step stops the run (move it aside).
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"
R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; OUT="${OUT:-$(pwd)/r3_out}"; CFG="$H/r3_config.json"; R1CFG="$H/r1_config.json"
SPY="$H/r3_signal.py"; SEEDS="${SEEDS:-0 1 2}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r3] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R3_TEST:-0}" = 1 ]; then
  SPY="${SIGNAL_PY:?R3_TEST needs SIGNAL_PY}"
  echo "[r3] TEST MODE: signal script replaced by $SPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }

# ---------- check ----------
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r1_torch.py r1_config.json pack_s62h.py; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f is not the R1 version"
done
[ -d "$R1_OUT" ] || stop "R1 output not found at $R1_OUT (set R1_OUT)"
[ -f "$R1_OUT/prep_index.csv" ] || stop "$R1_OUT/prep_index.csv missing"
ALLSEEDS="$(cfg "' '.join(str(s) for s in c['seeds'])")"
for s in $ALLSEEDS; do
  want="$(cfg "c['teacher_sha256']['$s']")"
  dj="$R1_OUT/runs/teacher_seed$s/done.json"
  [ -f "$dj" ] || stop "missing $dj"
  got="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['ckpt_sha256'])" "$dj" | tr -d '\r')"
  [ "$got" = "$want" ] || stop "teacher seed $s: done.json sha256 $got, pinned $want"
  ck="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['ckpt'])" "$dj" | tr -d '\r')"
  [ -f "$ck" ] || stop "teacher seed $s checkpoint $ck missing"
  [ "$(filesha "$ck")" = "$want" ] || stop "teacher seed $s checkpoint file does not match its pin"
  for d in "dumps/prob/teacher_seed$s/idrid_train" "dumps/prob/teacher_seed$s/ddr_valid"; do
    [ -d "$R1_OUT/$d" ] || stop "missing $R1_OUT/$d"
  done
done
if [ "${R3_TEST:-0}" != 1 ]; then "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"; fi

if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. R1 teachers pinned and present. Plan (seeds $SEEDS, output $OUT):"
  echo "  1 smoke: 4 images per split, seed 0, every step once, into a temp folder"
  echo "  2 per seed: adabn (BN statistics on the 54 pool images), tta, adabn+tta on the pool and DDR valid"
  echo "  3 ensemble of the three R1 teachers; counts, pooled AP and gate G-R3 -> gates_r3.json"
  echo "  4 R1's folder checked unchanged; pack. No student is trained; no IDRiD test image is read."
  exit 0
fi

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s
  local lim=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && seeds=0
  mkdir -p "$O"
  if [ "${R3_TEST:-0}" != 1 ]; then run "$PY" "$H/r1_torch.py" env "$O"; fi
  for s in $seeds; do
    log "signals seed $s (adabn, tta, adabn+tta)"
    run "$PY" "$SPY" "$R1_OUT" "$O" "$CFG" "$R1CFG" "$s" ${lim[@]+"${lim[@]}"}
  done
  log "ensemble, counts, pooled AP, gate"
  run "$PY" "$H/r3_measure.py" "$R1_OUT" "$O" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r3_console.txt") 2>&1
log "start; package $H; R1 output $R1_OUT (read only); output $OUT; seeds $SEEDS"
MARK="$OUT/.r1_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r3_smoke.XXXXXX")"
  log "smoke phase in $SM"
  pipeline "$SM" 4 1 || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
pipeline "$OUT" 0 0 || stop "pipeline failed"
changed="$(find "$R1_OUT" -newer "$MARK" -type f | head -5)"
[ -z "$changed" ] || stop "files in $R1_OUT changed during R3-0: $changed"
log "R1 output unchanged"
[ -f "$OUT/r3_config_used.json" ] || cp "$CFG" "$OUT/r3_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r3_return_part*.zip >/dev/null 2>&1 && stop "r3_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r3_return" 18
echo "send back every r3_return_partNN.zip"
