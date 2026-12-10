#!/usr/bin/env bash
# run_r2s3.sh -- Chapter 3, plan R2 stage 3, step S3-1 (PREREG/PREREG_R2S3.md, locked 2026-11-16, sha256 16310e6a...9ee4;
# amendment A1, locked 2026-11-17, sha256 41257ecb...2280). No-harm test of st-posonly on M&Ms, target vendorB.
# Self-contained: reads only the M&Ms data (checked against the pinned S3-0 manifest, never written).
# Steps: prep (CPU, once) -> 9 GPU jobs shared by one worker per GPU -> score (CPU) -> M&Ms checked unchanged -> pack.
#   teacher_seed<s>: teacher on source train (checkpoint by mean pooled AP of the 3 structures on source validation);
#                    predicts the vendorB pool (unlabelled, dump), vendorB test and source test; pseudo-labels none
#                    and posonly for that seed (CPU)
#   st-<arm>_seed<s>: student from teacher_seed<s> (waits for it); predicts vendorB test and source test
# Each worker takes the first job in the order T0 T1 T2 S0n S0p S1n S1p S2n S2p that nobody has taken and whose
# teacher is done; it waits if none is ready. Which GPU ran a job is recorded in jobs/<job>.json. The jobs are the
# same whichever GPU runs them; only the wall time changes.
# USE (in code_1):  MNMS=/path/to/mnms bash r2s3_pkg/run_r2s3.sh                 GPUs 0 and 1 (default GPUS="0 1")
#     GPUS=0 MNMS=... bash r2s3_pkg/run_r2s3.sh       one GPU only
#     DRY=1 MNMS=... bash r2s3_pkg/run_r2s3.sh        checks inputs and prints the plan; runs nothing
#     OUT=/path/to/r2s3_out ...
# Reruns skip finished jobs; a partial step stops the run (move it aside). If one worker fails the other stops after
# its current job.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; WORKERS="${WORKERS:-8}"
OUT="${OUT:-$(pwd)/r2s3_out}"; CFG="$H/r2s3_config.json"; TCFG="$H/r2s3_torch_config.json"
TPY="$H/r1_torch_s3.py"; SEEDS="${SEEDS:-0 1 2}"; GPUS="${GPUS:-0 1}"; POLL="${POLL:-30}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r2s3] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R2S3_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R2S3_TEST needs TORCH_PY}"
  echo "[r2s3] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }

# ---------- check ----------
[ -n "${MNMS:-}" ] && [ -d "$MNMS" ] || stop "set MNMS to the M&Ms folder that holds vendorA..vendorD"
for v in vendorA vendorB vendorC vendorD; do [ -d "$MNMS/$v" ] || stop "$MNMS/$v missing"; done
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r1_torch_s3.py r4_core.py metric_family.py pack_s62h.py r2s3_torch_config.json mnms_files_a1.csv mnms_data_manifest.csv; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
if [ "${R2S3_TEST:-0}" != 1 ]; then
  "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"
  ng="$("$PY" -c "import torch; print(torch.cuda.device_count())" | tr -d '\r')"
  for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
fi

if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. Plan (seeds $SEEDS, GPUs $GPUS, output $OUT):"
  echo "  1 smoke: 4 slices per role, seed 0, teacher and both students, 20 iterations each, on the same GPUs"
  echo "  2 prep: M&Ms files checked against the pinned manifest; frozen roles (A1); 288 px"
  echo "  3 one worker per GPU takes jobs in order: teachers 0 1 2 (20 000 iterations, then predictions and"
  echo "    pseudo-labels), then students st-none / st-posonly per seed (6 000 iterations) once their teacher is done"
  echo "  4 score (pinned metric_family); M&Ms folder checked unchanged; pack"
  echo "  about 6 to 7 GPU hours in all; with two GPUs about 4 hours of wall time"
  exit 0
fi

SRC=(env R1_SRC_DS=mnms R1_SRC_SPLIT=source_train R1_VAL_DS=mnms R1_VAL_SPLIT=source_val R1_VAL_LESIONS=MA,HE,EX
     R1_POOL_DS=mnms R1_POOL_SPLIT=pool)

job(){ # $1 out, $2 job name; uses lim/its from the caller
  local O="$1" J="$2" s a sp
  case "$J" in
    teacher_seed*)
      s="${J#teacher_seed}"; t="$O/runs/$J"
      run "${SRC[@]}" "$PY" "$TPY" train "$O" "$TCFG" --mode teacher --seed "$s" --run "$t" \
          --ckpt "$O/dumps/ckpt/$J.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      run "$PY" "$TPY" infer "$O" "$TCFG" --run "$t" --ds mnms --split pool --tag teacher \
          --metrics "$O/metrics/${J}_pool.csv" --dump "$O/dumps/prob/$J/pool" ${lim[@]+"${lim[@]}"}
      for sp in target_test source_test; do
        run "$PY" "$TPY" infer "$O" "$TCFG" --run "$t" --ds mnms --split "$sp" --tag teacher --labelled \
            --metrics "$O/metrics/${J}_$sp.csv" --dump "$O/dumps/prob/$J/$sp" ${lim[@]+"${lim[@]}"}
      done
      run "$PY" "$H/r2s3_pseudo.py" "$O" "$CFG" "$s" ${lim[@]+"${lim[@]}"} ;;
    st-*_seed*)
      a="${J#st-}"; a="${a%_seed*}"; s="${J##*_seed}"
      run "${SRC[@]}" "$PY" "$TPY" train "$O" "$TCFG" --mode student --seed "$s" --init-run "$O/runs/teacher_seed$s" \
          --pseudo "$O/dumps/pseudo/${a}_seed$s" --run "$O/runs/$J" --ckpt "$O/dumps/ckpt/$J.pt" \
          ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for sp in target_test source_test; do
        run "$PY" "$TPY" infer "$O" "$TCFG" --run "$O/runs/$J" --ds mnms --split "$sp" --tag "st-$a" --labelled \
            --metrics "$O/metrics/${J}_$sp.csv" --dump "$O/dumps/prob/$J/$sp" ${lim[@]+"${lim[@]}"}
      done ;;
    *) stop "unknown job $J" ;;
  esac
}

dep_of(){ case "$1" in st-*_seed*) echo "teacher_seed${1##*_seed}";; *) echo "";; esac; }

worker(){ # $1 out, $2 gpu, $3 claim dir, $4.. job list
  local O="$1" G="$2" CL="$3"; shift 3
  local J d t0 progressed
  export CUDA_VISIBLE_DEVICES="$G"
  while :; do
    [ -e "$CL/FAILED" ] && { log "gpu $G: another worker failed; stopping"; return 1; }
    progressed=0; local left=0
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
  mkdir -p "$O/jobs"
  if [ "${R2S3_TEST:-0}" != 1 ]; then
    for g in $GPUS; do CUDA_VISIBLE_DEVICES="$g" run "$PY" "$TPY" env "$O/env_gpu$g"; done
  fi
  log "prep"
  run "$PY" "$H/r2s3_prep.py" "$O" "$MNMS" "$CFG" "$TCFG" ${lim[@]+"${lim[@]}"} --workers "$WORKERS"
  local jobs=()
  for s in $seeds; do jobs+=("teacher_seed$s"); done
  for s in $seeds; do for a in none posonly; do jobs+=("st-${a}_seed$s"); done; done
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
  log "score"
  run "$PY" "$H/r2s3_score.py" "$O" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r2s3_console.txt") 2>&1
log "start; package $H; M&Ms $MNMS (read only); output $OUT; seeds $SEEDS; GPUs $GPUS"
MARK="$OUT/.mnms_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r2s3_smoke.XXXXXX")"
  log "smoke phase in $SM"
  ( pipeline "$SM" 4 1 ) || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
( pipeline "$OUT" 0 0 ) || stop "pipeline failed"
changed="$(find "$MNMS" -newer "$MARK" -type f | head -5)"
[ -z "$changed" ] || stop "files in $MNMS changed during stage 3: $changed"
log "M&Ms folder unchanged"
[ -f "$OUT/r2s3_config_used.json" ] || cp "$CFG" "$OUT/r2s3_config_used.json"
[ -f "$OUT/r2s3_torch_config_used.json" ] || cp "$TCFG" "$OUT/r2s3_torch_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r2s3_return_part*.zip >/dev/null 2>&1 && stop "r2s3_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r2s3_return" 18
echo "send back every r2s3_return_partNN.zip"
