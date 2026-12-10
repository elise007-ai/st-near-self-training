#!/usr/bin/env bash
# run_r1.sh -- Chapter 3, R1 (PREREG/PREREG_R1.md, locked 2026-11-14, sha256 c89a1adb...018e).
# Order fixed by the prereg: prep -> smoke -> teachers (DDR) -> DDR-valid inference -> fit + A1 + G (no IDRiD output
# exists yet) -> only if decision = go: IDRiD inference, pseudo-labels, students, scoring -> pack.
# USE:  DDR=/path/to/lesion_segmentation IDRID="/path/to/A. Segmentation" bash r1_pkg/run_r1.sh
#       DRY=1 DDR=... IDRID=... bash r1_pkg/run_r1.sh      checks inputs and prints the plan; runs nothing
# Reruns skip finished steps; a partial step stops the run (move it aside, never delete results you need).
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; WORKERS="${WORKERS:-8}"
OUT="${OUT:-$(pwd)/r1_out}"; CFG="$H/r1_config.json"; SEEDS="${SEEDS:-0 1 2}"; TPY="$H/r1_torch.py"
ARMS="none size sel oracle"; TAGS="st-none st-size st-sel st-oracle ft-src"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r1] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R1_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R1_TEST needs TORCH_PY}"
  echo "[r1] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi

# ---------- check ----------
[ -n "${DDR:-}" ] && [ -d "$DDR" ] || stop "set DDR to the DDR lesion_segmentation folder"
[ -n "${IDRID:-}" ] && [ -d "$IDRID" ] || stop "set IDRID to the IDRiD 'A. Segmentation' folder"
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
[ "$(sha256sum "$H/pack_s62h.py" | cut -d' ' -f1)" = 53797a8479494cb13d08a9a662461c4585e73be46bc442181dfe3ed75a1dc74f ] || stop "pack_s62h.py changed"
[ "$(sha256sum "$H/retina_inventory.py" | cut -d' ' -f1)" = a06cf0913eacd3ad61ebea13ba59504f9db4f87d66100fba485ffa803f8f1796 ] || stop "retina_inventory.py is not the R0 version"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
if [ "${R1_TEST:-0}" != 1 ]; then "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"; fi

if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. Plan (seeds $SEEDS, output $OUT):"
  echo "  1 prep: crop + resize all 838 images to 1024 px (CPU, $WORKERS workers)"
  echo "  2 smoke: 4 images per split, teacher 30 it, 5 students 20 it, every step once, into a temp folder"
  echo "  3 per seed: teacher train on DDR train, infer DDR valid (dump)"
  echo "  4 fit operators on DDR valid, A1 and G -> gates.json; stop here unless decision = go"
  echo "  5 per seed: teacher infer DDR test, IDRiD train (unlabelled), IDRiD test; pseudo-labels ($ARMS)"
  echo "  6 per seed: students $TAGS; each inferred on IDRiD test and DDR test"
  echo "  7 score (descriptive), pack r1_return_partNN.zip"
  exit 0
fi

pipeline(){ # $1 out dir, $2 limit (0 = all), $3 smoke (1 or 0)
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s t a
  local lim=() itt=() its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; itt=(--iters 30 --val-every 10); its=(--iters 20); }
  run "$PY" "$TPY" env "$O"
  log "prep"
  run "$PY" "$H/r1_prep.py" "$O" "$CFG" "ddr=$DDR" "idrid=$IDRID" ${lim[@]+"${lim[@]}"} --workers "$WORKERS"
  for s in $seeds; do
    log "teacher seed $s: train"
    run "$PY" "$TPY" train "$O" "$CFG" --mode teacher --seed "$s" --run "$O/runs/teacher_seed$s" \
        --ckpt "$O/dumps/ckpt/teacher_seed$s.pt" ${lim[@]+"${lim[@]}"} ${itt[@]+"${itt[@]}"}
    run "$PY" "$TPY" infer "$O" "$CFG" --run "$O/runs/teacher_seed$s" --ds ddr --split valid --tag teacher \
        --metrics "$O/metrics/teacher_seed${s}_ddr_valid.csv" --labelled --dump "$O/dumps/prob/teacher_seed$s/ddr_valid" \
        ${lim[@]+"${lim[@]}"}
  done
  local sc; sc="$(echo $seeds | tr ' ' ',')"
  log "fit operators, A1, G on DDR valid (no IDRiD output exists yet)"
  run "$PY" "$H/r1_ops.py" fit "$O" "$CFG" "$sc" ${lim[@]+"${lim[@]}"}
  local dec; dec="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['decision'])" "$O/gates.json" | tr -d '\r')"
  if [ "$dec" != go ] && [ "$S" != 1 ]; then
    log "decision $dec: the prereg stops here; no IDRiD prediction is made"; return 3
  fi
  for s in $seeds; do
    t="$O/runs/teacher_seed$s"
    log "teacher seed $s: infer DDR test, IDRiD train (unlabelled), IDRiD test; pseudo-labels"
    run "$PY" "$TPY" infer "$O" "$CFG" --run "$t" --ds ddr --split test --tag teacher \
        --metrics "$O/metrics/teacher_seed${s}_ddr_test.csv" --labelled ${lim[@]+"${lim[@]}"}
    run "$PY" "$TPY" infer "$O" "$CFG" --run "$t" --ds idrid --split train --tag teacher \
        --metrics "$O/metrics/teacher_seed${s}_idrid_train.csv" --dump "$O/dumps/prob/teacher_seed$s/idrid_train" \
        ${lim[@]+"${lim[@]}"}
    run "$PY" "$TPY" infer "$O" "$CFG" --run "$t" --ds idrid --split test --tag teacher \
        --metrics "$O/metrics/teacher_seed${s}_idrid_test.csv" --labelled --dump "$O/dumps/prob/teacher_seed$s/idrid_test" \
        ${lim[@]+"${lim[@]}"}
    run "$PY" "$H/r1_ops.py" pseudo "$O" "$CFG" "$s" ${lim[@]+"${lim[@]}"}
    for a in $ARMS; do
      log "student st-$a seed $s"
      run "$PY" "$TPY" train "$O" "$CFG" --mode student --seed "$s" --init-run "$t" --pseudo "$O/dumps/pseudo/${a}_seed$s" \
          --run "$O/runs/st-${a}_seed$s" --ckpt "$O/dumps/ckpt/st-${a}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
    done
    log "student ft-src seed $s (DDR only)"
    run "$PY" "$TPY" train "$O" "$CFG" --mode student --seed "$s" --init-run "$t" \
        --run "$O/runs/ft-src_seed$s" --ckpt "$O/dumps/ckpt/ft-src_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
    for a in $TAGS; do
      for ds_sp in "idrid test" "ddr test"; do
        set -- $ds_sp
        run "$PY" "$TPY" infer "$O" "$CFG" --run "$O/runs/${a}_seed$s" --ds "$1" --split "$2" --tag "$a" \
            --metrics "$O/metrics/${a}_seed${s}_$1_$2.csv" --labelled ${lim[@]+"${lim[@]}"}
      done
    done
  done
  log "score (descriptive)"
  run "$PY" "$H/r1_ops.py" score "$O" "$CFG" "$sc" ${lim[@]+"${lim[@]}"}
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r1_console.txt") 2>&1
log "start; package $H; output $OUT; seeds $SEEDS"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r1_smoke.XXXXXX")"
  log "smoke phase in $SM"
  pipeline "$SM" 4 1; rc=$?
  [ "$rc" = 0 ] || stop "smoke phase failed (rc $rc); see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
pipeline "$OUT" 0 0; rc=$?
[ "$rc" = 0 ] || [ "$rc" = 3 ] || stop "pipeline failed (rc $rc)"
[ -f "$OUT/r1_config_used.json" ] || cp "$CFG" "$OUT/r1_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r1_return_part*.zip >/dev/null 2>&1 && stop "r1_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r1_return" 18
echo "send back every r1_return_partNN.zip"
