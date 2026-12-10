#!/usr/bin/env bash
# run_r4.sh -- Chapter 3, R4 (PREREG/PREREG_R4.md, locked 2026-11-16, sha256 e33a2f76...9656).
# Reuses the R1 server output read-only: preprocessed images and labels, the three R1 teachers (sha256-pinned), their
# IDRiD-pool and DDR-valid probability dumps and R1's 'none' pseudo-labels.
# R4-0 (CPU): G0, detector thresholds on DDR valid, masks and pseudo-labels for both arms, counts, gate G-R4.
# R4-1 (GPU): students st-posonly (always) and st-cand (only if the gate passes), 3 seeds, inferred on IDRiD test and
# DDR test. Then R1's folder is checked unchanged and the return is packed.
# USE (in code_1, next to r1_out):  bash r4_pkg/run_r4.sh
#     DRY=1 bash r4_pkg/run_r4.sh     checks inputs and prints the plan; runs nothing
#     R1_OUT=/path/to/r1_out OUT=/path/to/r4_out bash r4_pkg/run_r4.sh
# Reruns skip finished steps; a partial step stops the run (move it aside).
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"
R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; OUT="${OUT:-$(pwd)/r4_out}"; CFG="$H/r4_config.json"; R1CFG="$H/r1_config.json"
TPY="$H/r1_torch.py"; SEEDS="${SEEDS:-0 1 2}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r4] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R4_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R4_TEST needs TORCH_PY}"
  echo "[r4] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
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
for s in $SEEDS; do
  want="$(cfg "c['teacher_sha256']['$s']")"
  dj="$R1_OUT/runs/teacher_seed$s/done.json"
  [ -f "$dj" ] || stop "missing $dj"
  got="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['ckpt_sha256'])" "$dj" | tr -d '\r')"
  [ "$got" = "$want" ] || stop "teacher seed $s: done.json sha256 $got, pinned $want"
  ck="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['ckpt'])" "$dj" | tr -d '\r')"
  [ -f "$ck" ] || stop "teacher seed $s checkpoint $ck missing"
  [ "$(filesha "$ck")" = "$want" ] || stop "teacher seed $s checkpoint file does not match its pin"
  for d in "dumps/prob/teacher_seed$s/idrid_train" "dumps/prob/teacher_seed$s/ddr_valid" "dumps/pseudo/none_seed$s"; do
    [ -d "$R1_OUT/$d" ] || stop "missing $R1_OUT/$d"
  done
done
if [ "${R4_TEST:-0}" != 1 ]; then "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"; fi

if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. R1 teachers pinned and present. Plan (seeds $SEEDS, output $OUT):"
  echo "  1 smoke: 4 images per split, seed 0, both arms, 20 iterations, into a temp folder"
  echo "  2 R4-0 (CPU): G0, thresholds on DDR valid, masks, pseudo-labels (posonly, cand), counts, gate -> gates_r4.json"
  echo "  3 R4-1 (GPU): per seed st-posonly, and st-cand only if the gate passes; each inferred on IDRiD test and DDR test"
  echo "  4 R1's folder checked unchanged; pack"
  exit 0
fi

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s a arms
  local lim=() its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; its=(--iters 20); }
  mkdir -p "$O"
  if [ "${R4_TEST:-0}" != 1 ]; then run "$PY" "$TPY" env "$O"; fi
  log "R4-0: G0, thresholds, masks, pseudo-labels, counts, gate"
  run "$PY" "$H/r4_pseudo.py" "$R1_OUT" "$O" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  local cand; cand="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['cand_runs'])" "$O/gates_r4.json" | tr -d '\r')"
  arms="posonly"
  if [ "$cand" = True ] || [ "$S" = 1 ]; then arms="posonly cand"; fi
  log "R4-1: arms $arms (gate cand_runs=$cand$([ "$S" = 1 ] && echo ', smoke runs both'))"
  for s in $seeds; do
    for a in $arms; do
      log "student st-$a seed $s"
      run "$PY" "$TPY" train "$R1_OUT" "$R1CFG" --mode student --seed "$s" --init-run "$R1_OUT/runs/teacher_seed$s" \
          --pseudo "$O/dumps/pseudo/${a}_seed$s" --run "$O/runs/st-${a}_seed$s" --ckpt "$O/dumps/ckpt/st-${a}_seed$s.pt" \
          ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for ds_sp in "idrid test" "ddr test"; do
        set -- $ds_sp
        run "$PY" "$TPY" infer "$R1_OUT" "$R1CFG" --run "$O/runs/st-${a}_seed$s" --ds "$1" --split "$2" --tag "st-$a" \
            --metrics "$O/metrics/st-${a}_seed${s}_$1_$2.csv" --labelled ${lim[@]+"${lim[@]}"}
      done
    done
  done
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r4_console.txt") 2>&1
log "start; package $H; R1 output $R1_OUT (read only); output $OUT; seeds $SEEDS"
MARK="$OUT/.r1_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r4_smoke.XXXXXX")"
  log "smoke phase in $SM"
  pipeline "$SM" 4 1 || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
pipeline "$OUT" 0 0 || stop "pipeline failed"
changed="$(find "$R1_OUT" -newer "$MARK" -type f | head -5)"
[ -z "$changed" ] || stop "files in $R1_OUT changed during R4: $changed"
log "R1 output unchanged"
[ -f "$OUT/r4_config_used.json" ] || cp "$CFG" "$OUT/r4_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r4_return_part*.zip >/dev/null 2>&1 && stop "r4_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r4_return" 18
echo "send back every r4_return_partNN.zip"
