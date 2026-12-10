#!/usr/bin/env bash
# run_r2s2.sh -- Chapter 3, plan R2 stage 2, step S2-1 (PREREG/PREREG_R2S2.md, locked 2026-11-16, sha256 ed32e67e...164e).
# Confirms st-posonly on e-ophtha EX. Reuses the R1 server output read-only (the three pinned teachers, R1's
# preprocessed DDR train and test). e-ophtha files are checked against the pinned data manifest; the split is the one
# frozen by S2-0. Steps: prep (CPU) -> per seed: teacher infer on the e-ophtha pool (unlabelled, dump) and test ->
# pseudo-labels (none, posonly; CPU) -> students st-none and st-posonly per seed -> infer on e-ophtha test and DDR
# test -> R1's folder checked unchanged -> pack.
# USE (in code_1, next to r1_out):  EOPHTHA=/path/to/e_optha_EX bash r2s2_pkg/run_r2s2.sh
#     DRY=1 EOPHTHA=... bash r2s2_pkg/run_r2s2.sh     checks inputs and prints the plan; runs nothing
#     R1_OUT=/path/to/r1_out OUT=/path/to/r2s2_out ...
# Reruns skip finished steps; a partial step stops the run (move it aside).
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; WORKERS="${WORKERS:-8}"
R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; OUT="${OUT:-$(pwd)/r2s2_out}"; CFG="$H/r2s2_config.json"; R1CFG="$H/r1_config.json"
TPY="$H/r1_torch_s2.py"; SEEDS="${SEEDS:-0 1 2}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r2s2] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R2S2_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R2S2_TEST needs TORCH_PY}"
  echo "[r2s2] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }

# ---------- check ----------
[ -n "${EOPHTHA:-}" ] && [ -d "$EOPHTHA" ] || stop "set EOPHTHA to the e-ophtha-EX folder that holds EX/, healthy/ and Annotation_EX/"
for d in EX healthy Annotation_EX; do [ -d "$EOPHTHA/$d" ] || stop "$EOPHTHA/$d missing"; done
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r1_torch_s2.py r1_config.json pack_s62h.py r4_core.py retina_inventory.py eophtha_split.csv eophtha_data_manifest.csv; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
[ -d "$R1_OUT" ] || stop "R1 output not found at $R1_OUT (set R1_OUT)"
[ -f "$R1_OUT/prep_index.csv" ] || stop "$R1_OUT/prep_index.csv missing"
for sp in train test; do [ -d "$R1_OUT/dumps/prep/ddr_$sp" ] || stop "missing $R1_OUT/dumps/prep/ddr_$sp"; done
for s in $SEEDS; do
  want="$(cfg "c['teacher_sha256']['$s']")"
  dj="$R1_OUT/runs/teacher_seed$s/done.json"
  [ -f "$dj" ] || stop "missing $dj"
  got="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['ckpt_sha256'])" "$dj" | tr -d '\r')"
  [ "$got" = "$want" ] || stop "teacher seed $s: done.json sha256 $got, pinned $want"
  ck="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['ckpt'])" "$dj" | tr -d '\r')"
  [ -f "$ck" ] || stop "teacher seed $s checkpoint $ck missing"
  [ "$(filesha "$ck")" = "$want" ] || stop "teacher seed $s checkpoint file does not match its pin"
done
if [ "${R2S2_TEST:-0}" != 1 ]; then "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"; fi

if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. R1 teachers pinned and present. Plan (seeds $SEEDS, output $OUT):"
  echo "  1 smoke: 4 images per split, seed 0, both arms, 20 iterations, into a temp folder"
  echo "  2 prep: e-ophtha files checked against the pinned manifest, preprocessed as R1 (frozen split pool 42 / test 40)"
  echo "  3 per seed: teacher predicts the e-ophtha pool (unlabelled) and test; pseudo-labels none and posonly"
  echo "  4 per seed: students st-none and st-posonly; each inferred on e-ophtha test and DDR test"
  echo "  5 R1's folder checked unchanged; pack"
  exit 0
fi

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s a t
  local lim=() its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; its=(--iters 20); }
  mkdir -p "$O"
  if [ "${R2S2_TEST:-0}" != 1 ]; then run "$PY" "$TPY" env "$O"; fi
  log "prep"
  run "$PY" "$H/r2s2_prep.py" "$R1_OUT" "$O" "$EOPHTHA" "$CFG" "$R1CFG" ${lim[@]+"${lim[@]}"} --workers "$WORKERS"
  for s in $seeds; do
    t="$R1_OUT/runs/teacher_seed$s"
    log "teacher seed $s: predict e-ophtha pool (unlabelled) and test"
    run "$PY" "$TPY" infer "$O" "$R1CFG" --run "$t" --ds eophtha --split pool --tag teacher \
        --metrics "$O/metrics/teacher_seed${s}_eophtha_pool.csv" --dump "$O/dumps/prob/teacher_seed$s/eophtha_pool" \
        ${lim[@]+"${lim[@]}"}
    run "$PY" "$TPY" infer "$O" "$R1CFG" --run "$t" --ds eophtha --split test --tag teacher \
        --metrics "$O/metrics/teacher_seed${s}_eophtha_test.csv" --labelled ${lim[@]+"${lim[@]}"}
  done
  log "pseudo-labels"
  run "$PY" "$H/r2s2_pseudo.py" "$O" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  for s in $seeds; do
    for a in none posonly; do
      log "student st-$a seed $s"
      R1_POOL_DS=eophtha R1_POOL_SPLIT=pool run "$PY" "$TPY" train "$O" "$R1CFG" --mode student --seed "$s" \
          --init-run "$R1_OUT/runs/teacher_seed$s" --pseudo "$O/dumps/pseudo/${a}_seed$s" \
          --run "$O/runs/st-${a}_seed$s" --ckpt "$O/dumps/ckpt/st-${a}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for ds_sp in "eophtha test" "ddr test"; do
        set -- $ds_sp
        run "$PY" "$TPY" infer "$O" "$R1CFG" --run "$O/runs/st-${a}_seed$s" --ds "$1" --split "$2" --tag "st-$a" \
            --metrics "$O/metrics/st-${a}_seed${s}_$1_$2.csv" --labelled ${lim[@]+"${lim[@]}"}
      done
    done
  done
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r2s2_console.txt") 2>&1
log "start; package $H; R1 output $R1_OUT (read only); e-ophtha $EOPHTHA (read only); output $OUT; seeds $SEEDS"
MARK="$OUT/.r1_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r2s2_smoke.XXXXXX")"
  log "smoke phase in $SM"
  pipeline "$SM" 4 1 || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
pipeline "$OUT" 0 0 || stop "pipeline failed"
changed="$(find "$R1_OUT" -newer "$MARK" -type f | head -5)"
[ -z "$changed" ] || stop "files in $R1_OUT changed during stage 2: $changed"
log "R1 output unchanged"
[ -f "$OUT/r2s2_config_used.json" ] || cp "$CFG" "$OUT/r2s2_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r2s2_return_part*.zip >/dev/null 2>&1 && stop "r2s2_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r2s2_return" 18
echo "send back every r2s2_return_partNN.zip"
