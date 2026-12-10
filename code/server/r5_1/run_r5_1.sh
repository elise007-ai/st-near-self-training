#!/usr/bin/env bash
# run_r5_1.sh -- Chapter 3, R5 step F-1 (PREREG/PREREG_R5.md, locked 2026-11-17, sha256 daa7273c...5de3). GPU.
# (M) M&Ms with vendorA as the target (sources B, C, D): 3 new teachers; students st-none, st-posonly, st-near.
# (F) e-ophtha: st-near students from the pinned R1 teachers on stage 2's pool dumps, inferred on e-ophtha test and
#     DDR test. st-near uses f* from gate G-R5 (r5_1_config.json f_star).
# Reads, never writes: the M&Ms folder (checked against the pinned S3-0 manifest), r1_out and r2s2_out (pinned
# teachers, dumps and prep); all three are checked unchanged afterwards.
# Jobs, shared by one worker per GPU in this order, a student only after its own teacher:
#   mt_seed<s>  M&Ms teacher, its pool / test / source-test predictions, pseudo-labels none, posonly, near
#   en_seed<s>  e-ophtha st-near pseudo-labels and student, predictions on e-ophtha test and DDR test
#   ms-<arm>_seed<s>  M&Ms student of one arm, predictions on vendorA test and source test
# USE (in code_1, next to r1_out and r2s2_out):  MNMS=/path/to/mnms bash r5_1_pkg/run_r5_1.sh
#     GPUS=0 ... one GPU only;  DRY=1 ... checks inputs and prints the plan;  R1_OUT=, R2S2_OUT=, OUT= to point elsewhere
# Reruns skip finished jobs; a partial step stops the run. If one worker fails the other stops after its job.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; WORKERS="${WORKERS:-8}"
OUT="${OUT:-$(pwd)/r5_1_out}"; R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; R2S2_OUT="${R2S2_OUT:-$(pwd)/r2s2_out}"
CFG="$H/r5_1_config.json"; MCFG="$H/r2s3_torch_config.json"; ECFG="$H/r1_config.json"
TPY="$H/r1_torch_s3.py"; SEEDS="${SEEDS:-0 1 2}"; GPUS="${GPUS:-0 1}"; POLL="${POLL:-30}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r5_1] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R5_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R5_TEST needs TORCH_PY}"
  echo "[r5_1] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }

# ---------- check ----------
[ -n "${MNMS:-}" ] && [ -d "$MNMS" ] || stop "set MNMS to the M&Ms folder that holds vendorA..vendorD"
for v in vendorA vendorB vendorC vendorD; do [ -d "$MNMS/$v" ] || stop "$MNMS/$v missing"; done
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r4_core.py r5_core.py metric_family.py pack_s62h.py r1_torch_s3.py r2s3_torch_config.json r1_config.json mnms_roles_r5.csv mnms_data_manifest.csv; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
[ -f "$R2S2_OUT/prep_index.csv" ] || stop "$R2S2_OUT/prep_index.csv missing (set R2S2_OUT)"
for s in $SEEDS; do
  [ -f "$R1_OUT/runs/teacher_seed$s/done.json" ] || stop "$R1_OUT/runs/teacher_seed$s/done.json missing (set R1_OUT)"
  [ -d "$R2S2_OUT/dumps/prob/teacher_seed$s/eophtha_pool" ] || stop "stage 2 teacher dump seed $s missing"
done
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
if [ "${R5_TEST:-0}" != 1 ]; then
  "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"
  ng="$("$PY" -c "import torch; print(torch.cuda.device_count())" | tr -d '\r')"
  for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
fi
if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. f* = $(cfg "c['f_star']"). Plan (seeds $SEEDS, GPUs $GPUS, output $OUT):"
  echo "  1 smoke: 4 images per role, seed 0, every job type at 20 iterations, on the same GPUs"
  echo "  2 prep: M&Ms (vendorA target, 288 px) checked against the pinned manifest; e-ophtha linked from stage 2"
  echo "  3 jobs: M&Ms teachers; e-ophtha st-near students; M&Ms students st-none, st-posonly, st-near"
  echo "  4 score M&Ms (pinned metric_family); inputs checked unchanged; pack"
  echo "  about 3.6 GPU hours in all; about 2 hours of wall time on two GPUs"
  exit 0
fi

SRC_M=(env R1_SRC_DS=mnms R1_SRC_SPLIT=source_train R1_VAL_DS=mnms R1_VAL_SPLIT=source_val R1_VAL_LESIONS=MA,HE,EX
       R1_POOL_DS=mnms R1_POOL_SPLIT=pool)
SRC_E=(env R1_POOL_DS=eophtha R1_POOL_SPLIT=pool)

job(){ # $1 out, $2 job name; uses lim/its from the caller
  local O="$1" J="$2" OM="$1/mnms" OE="$1/eophtha" s a sp
  case "$J" in
    mt_seed*)
      s="${J#mt_seed}"; local t="$OM/runs/teacher_seed$s"
      run "${SRC_M[@]}" "$PY" "$TPY" train "$OM" "$MCFG" --mode teacher --seed "$s" --run "$t" \
          --ckpt "$OM/dumps/ckpt/teacher_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      run "$PY" "$TPY" infer "$OM" "$MCFG" --run "$t" --ds mnms --split pool --tag teacher \
          --metrics "$OM/metrics/teacher_seed${s}_pool.csv" --dump "$OM/dumps/prob/teacher_seed$s/pool" ${lim[@]+"${lim[@]}"}
      for sp in target_test source_test; do
        run "$PY" "$TPY" infer "$OM" "$MCFG" --run "$t" --ds mnms --split "$sp" --tag teacher --labelled \
            --metrics "$OM/metrics/teacher_seed${s}_$sp.csv" --dump "$OM/dumps/prob/teacher_seed$s/$sp" ${lim[@]+"${lim[@]}"}
      done
      run "$PY" "$H/r5_pseudo.py" "$OM" "$CFG" mnms pool "$OM/dumps/prob/teacher_seed$s/pool" "$s" \
          --arms none,posonly,near --nch 3 --side 288 ${lim[@]+"${lim[@]}"} ;;
    en_seed*)
      s="${J#en_seed}"
      run "$PY" "$H/r5_pseudo.py" "$OE" "$CFG" eophtha pool "$R2S2_OUT/dumps/prob/teacher_seed$s/eophtha_pool" "$s" \
          --arms near --nch 4 --side 1024 ${lim[@]+"${lim[@]}"}
      run "${SRC_E[@]}" "$PY" "$TPY" train "$OE" "$ECFG" --mode student --seed "$s" --init-run "$R1_OUT/runs/teacher_seed$s" \
          --pseudo "$OE/dumps/pseudo/near_seed$s" --run "$OE/runs/st-near_seed$s" --ckpt "$OE/dumps/ckpt/st-near_seed$s.pt" \
          ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for ds_sp in "eophtha test" "ddr test"; do
        set -- $ds_sp
        run "$PY" "$TPY" infer "$OE" "$ECFG" --run "$OE/runs/st-near_seed$s" --ds "$1" --split "$2" --tag st-near \
            --labelled --metrics "$OE/metrics/st-near_seed${s}_$1_$2.csv" ${lim[@]+"${lim[@]}"}
      done ;;
    ms-*_seed*)
      a="${J#ms-}"; a="${a%_seed*}"; s="${J##*_seed}"
      run "${SRC_M[@]}" "$PY" "$TPY" train "$OM" "$MCFG" --mode student --seed "$s" --init-run "$OM/runs/teacher_seed$s" \
          --pseudo "$OM/dumps/pseudo/${a}_seed$s" --run "$OM/runs/st-${a}_seed$s" --ckpt "$OM/dumps/ckpt/st-${a}_seed$s.pt" \
          ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for sp in target_test source_test; do
        run "$PY" "$TPY" infer "$OM" "$MCFG" --run "$OM/runs/st-${a}_seed$s" --ds mnms --split "$sp" --tag "st-$a" \
            --labelled --metrics "$OM/metrics/st-${a}_seed${s}_$sp.csv" --dump "$OM/dumps/prob/st-${a}_seed$s/$sp" \
            ${lim[@]+"${lim[@]}"}
      done ;;
    *) stop "unknown job $J" ;;
  esac
}

dep_of(){ case "$1" in ms-*_seed*) echo "mt_seed${1##*_seed}";; *) echo "";; esac; }

worker(){ # $1 out, $2 gpu, $3 claim dir, $4.. job list
  local O="$1" G="$2" CL="$3"; shift 3
  local J d t0 progressed left
  export CUDA_VISIBLE_DEVICES="$G"
  while :; do
    [ -e "$CL/FAILED" ] && { log "gpu $G: another worker failed; stopping"; return 1; }
    progressed=0; left=0
    for J in "$@"; do
      [ -f "$O/jobs/$J.json" ] && continue
      [ -d "$CL/$J" ] && continue
      left=1
      d="$(dep_of "$J")"
      [ -n "$d" ] && [ ! -f "$O/jobs/$d.json" ] && continue
      mkdir "$CL/$J" 2>/dev/null || continue
      log "gpu $G: start $J"; t0="$(date +%s)"
      ( job "$O" "$J" ) || { touch "$CL/FAILED"; log "gpu $G: $J FAILED"; return 1; }
      printf '{"job": "%s", "gpu": "%s", "start": %s, "end": %s}\n' "$J" "$G" "$t0" "$(date +%s)" > "$O/jobs/$J.json"
      log "gpu $G: done $J in $(( $(date +%s) - t0 )) s"
      progressed=1; break
    done
    [ "$left" = 0 ] && { log "gpu $G: no jobs left"; return 0; }
    [ "$progressed" = 0 ] && sleep "$POLL"
  done
}

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s a g CL
  lim=(); its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; its=(--iters 20); }
  mkdir -p "$O/jobs" "$O/mnms" "$O/eophtha"
  if [ "${R5_TEST:-0}" != 1 ]; then
    for g in $GPUS; do CUDA_VISIBLE_DEVICES="$g" run "$PY" "$TPY" env "$O/env_gpu$g"; done
  fi
  log "prep"
  run "$PY" "$H/r5_mnms_prep.py" "$O/mnms" "$MNMS" "$CFG" "$MCFG" ${lim[@]+"${lim[@]}"} --workers "$WORKERS"
  run "$PY" "$H/r5_eo_prep.py" "$O/eophtha" "$R2S2_OUT" "$R1_OUT" "$CFG" "$(echo $seeds | tr ' ' ',')"
  local jobs=()
  for s in $seeds; do jobs+=("mt_seed$s"); done
  for s in $seeds; do jobs+=("en_seed$s"); done
  for s in $seeds; do for a in none posonly near; do jobs+=("ms-${a}_seed$s"); done; done
  CL="$O/.claims_$(date +%s)_$$"; mkdir "$CL" || stop "cannot make $CL"
  local pids=()
  for g in $GPUS; do
    ( worker "$O" "$g" "$CL" "${jobs[@]}" ) 2>&1 | sed -u "s/^/[gpu$g] /" &
    pids+=($!)
  done
  local rc=0 p
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] && [ ! -e "$CL/FAILED" ] || stop "a GPU worker failed; see the [gpuN] lines above"
  for J in "${jobs[@]}"; do [ -f "$O/jobs/$J.json" ] || stop "job $J did not finish"; done
  log "score M&Ms"
  run "$PY" "$H/r5_mnms_score.py" "$O/mnms" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r5_1_console.txt") 2>&1
log "start; package $H; M&Ms $MNMS, R1 $R1_OUT, stage 2 $R2S2_OUT (all read only); output $OUT; seeds $SEEDS; GPUs $GPUS"
MARK="$OUT/.inputs_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r5_1_smoke.XXXXXX")"
  log "smoke phase in $SM"
  ( pipeline "$SM" 4 1 ) || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
( pipeline "$OUT" 0 0 ) || stop "pipeline failed"
for d in "$MNMS" "$R1_OUT" "$R2S2_OUT"; do
  c="$(find "$d" -newer "$MARK" -type f | head -3)"
  [ -z "$c" ] || stop "files in $d changed during F-1: $c"
done
log "M&Ms, R1 and stage 2 folders unchanged"
[ -f "$OUT/r5_1_config_used.json" ] || cp "$CFG" "$OUT/r5_1_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r5_1_return_part*.zip >/dev/null 2>&1 && stop "r5_1_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r5_1_return" 18
echo "send back every r5_1_return_partNN.zip"
