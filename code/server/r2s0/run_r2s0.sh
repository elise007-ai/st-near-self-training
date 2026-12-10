#!/usr/bin/env bash
# run_r2s0.sh -- Chapter 3, plan R2 stage 0 (PREREG/PREREG_R2S0.md, locked 2026-11-15, sha256 39bdd844...1311).
# Reuses the R1 server output read-only: preprocessed images, the three R1 teachers (sha256-pinned), their IDRiD-pool
# probability dumps and R1's 'none' / 'oracle' pseudo-labels. Builds the stage 0 pseudo-labels (G0 first), trains the
# students, infers them on IDRiD test and DDR test, packs.
# USE (in code_1, next to r1_out):  bash r2s0_pkg/run_r2s0.sh
#     DRY=1 bash r2s0_pkg/run_r2s0.sh     checks inputs and prints the plan; runs nothing
#     R1_OUT=/path/to/r1_out OUT=/path/to/r2s0_out bash r2s0_pkg/run_r2s0.sh
# Reruns skip finished steps; a partial step stops the run (move it aside).
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"
R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; OUT="${OUT:-$(pwd)/r2s0_out}"; CFG="$H/r2s0_config.json"; R1CFG="$H/r1_config.json"
TPY="$H/r1_torch.py"; SEEDS="${SEEDS:-0 1 2}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r2s0] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R2S0_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R2S0_TEST needs TORCH_PY}"
  echo "[r2s0] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }

# ---------- check ----------
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r1_torch.py r1_config.json pack_s62h.py; do
  [ "$(sha256sum "$H/$f" | cut -d' ' -f1)" = "$(cfg "c['pins']['$f']")" ] || stop "$f is not the R1 version"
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
  got_f="$("$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$ck" | tr -d '\r')"
  [ "$got_f" = "$want" ] || stop "teacher seed $s checkpoint file does not match its pin"
  for d in "dumps/prob/teacher_seed$s/idrid_train" "dumps/pseudo/none_seed$s" "dumps/pseudo/oracle_seed$s"; do
    [ -d "$R1_OUT/$d" ] || stop "missing $R1_OUT/$d"
  done
done
if [ "${R2S0_TEST:-0}" != 1 ]; then "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"; fi
ARMS="$(cfg "' '.join(c['arms'])")"; RA="$(cfg "c['rerun_arm']")"; RS="$(cfg "c['rerun_seed']")"

if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. R1 teachers pinned and present. Plan (seeds $SEEDS, output $OUT):"
  echo "  1 smoke: 4 pool images, every arm once for seed 0, 20 iterations, into a temp folder"
  echo "  2 G0 (R1 pseudo-labels reproduced) and pseudo-labels: $ARMS"
  echo "  3 per seed: students st-<arm> for $ARMS; plus st-$RA-rerun for seed $RS"
  echo "  4 each student inferred on IDRiD test and DDR test; R1's folder checked unchanged; pack"
  exit 0
fi

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s a t
  local lim=() its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; its=(--iters 20); }
  mkdir -p "$O"
  run "$PY" "$TPY" env "$O"
  log "G0 and pseudo-labels"
  run "$PY" "$H/r2s0_pseudo.py" "$R1_OUT" "$O" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  for s in $seeds; do
    local runs=()
    for a in $ARMS; do runs+=("st-$a:$O/dumps/pseudo/${a}_seed$s"); done
    [ "$s" = "$RS" ] && runs+=("st-$RA-rerun:$R1_OUT/dumps/pseudo/${RA}_seed$s")
    for r in "${runs[@]}"; do
      t="${r%%:*}"; p="${r#*:}"
      log "student $t seed $s"
      run "$PY" "$TPY" train "$R1_OUT" "$R1CFG" --mode student --seed "$s" --init-run "$R1_OUT/runs/teacher_seed$s" \
          --pseudo "$p" --run "$O/runs/${t}_seed$s" --ckpt "$O/dumps/ckpt/${t}_seed$s.pt" \
          ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for ds_sp in "idrid test" "ddr test"; do
        set -- $ds_sp
        run "$PY" "$TPY" infer "$R1_OUT" "$R1CFG" --run "$O/runs/${t}_seed$s" --ds "$1" --split "$2" --tag "$t" \
            --metrics "$O/metrics/${t}_seed${s}_$1_$2.csv" --labelled ${lim[@]+"${lim[@]}"}
      done
    done
  done
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r2s0_console.txt") 2>&1
log "start; package $H; R1 output $R1_OUT (read only); output $OUT; seeds $SEEDS"
MARK="$OUT/.r1_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r2s0_smoke.XXXXXX")"
  log "smoke phase in $SM"
  pipeline "$SM" 4 1 || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
pipeline "$OUT" 0 0 || stop "pipeline failed"
changed="$(find "$R1_OUT" -newer "$MARK" -type f | head -5)"
[ -z "$changed" ] || stop "files in $R1_OUT changed during stage 0: $changed"
log "R1 output unchanged"
[ -f "$OUT/r2s0_config_used.json" ] || cp "$CFG" "$OUT/r2s0_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r2s0_return_part*.zip >/dev/null 2>&1 && stop "r2s0_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r2s0_return" 18
echo "send back every r2s0_return_partNN.zip"
