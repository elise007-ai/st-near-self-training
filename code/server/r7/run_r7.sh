#!/usr/bin/env bash
# run_r7.sh -- Chapter 3, R7 (PREREG/PREREG_R7.md, locked 2026-11-19, sha256 21f66112...d7d0). GPU.
# 5a (seeds 0 to 2): st-rand, st-gt, st-mt, st-near at 1/64 and 1/32 on IDRiD, e-ophtha, HEI-MED (fundus) and M&Ms
#    vendorA, from the pinned R1 / R5 teachers; HEI-MED test dumps of the teacher and R6 st-none / st-near.
# 5b (seeds 3 and 4, prereg §4): new teachers with the earlier schedules (fundus R1 on DDR, M&Ms R5 on vendors B, C,
#    D), their validity record (§9), pool dumps and flip uncertainty, R6 labels (none near b2 b3), R7 labels (rand
#    near64 near32) and R4's posonly, then every arm on HEI-MED and vendorA: none posonly near b1 b2 b3 rand gt mt
#    near64 near32. IDRiD and e-ophtha stay at 3 seeds.
# Every fundus student is also inferred on DDR valid, every M&Ms student on source validation (fair thresholds).
# HEI-MED test probability dumps (teacher, st-none, st-near, st-rand) stay on the server for the mechanism analysis.
# Order: self-test (Mean Teacher torch vs numpy, §9) -> prep -> identity run (s6 vs s7, R7_MT unset) -> smoke -> jobs.
# Reads, never writes: r1_out, r2s2_out, r5_1_out, r6_1_out; all checked unchanged afterwards.
# Jobs, shared by PER_GPU workers per GPU (prereg §4: two jobs per GPU allowed); a job only after its dependencies:
#   gt_<ds>                     the pool's ground-truth labels for st-gt (seed-independent)
#   fq_<ds>_seed<s>, mq_seed<s> seeds 0 to 2: st-rand and radius labels from the pinned teacher's pool dump
#   ft_seed<s>, mtt_seed<s>     seeds 3 and 4: fundus / M&Ms teacher, validity record, dumps, all labels
#   fs_<ds>-<arm>_seed<s>       fundus student; infer its test + DDR valid
#   ms_<arm>_seed<s>            M&Ms student; infer target_test, source_test (dumped), source_val
#   hd_seed<s>                  seeds 0 to 2: HEI-MED test dumps of the R1 teacher and R6 st-none / st-near
# USE (in code_1, next to r1_out, r2s2_out, r5_1_out, r6_1_out):  bash r7_pkg/run_r7.sh
#     GPUS="0 1"; PER_GPU=2 (set 1 and rerun if a job runs out of memory); DRY=1 checks inputs and prints the plan;
#     R1_OUT=, R2S2_OUT=, R5_OUT=, R6_OUT=, OUT=
# Reruns skip finished jobs. A failing job stops every worker after its current job.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"
OUT="${OUT:-$(pwd)/r7_out}"; R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; R2S2_OUT="${R2S2_OUT:-$(pwd)/r2s2_out}"
R5_OUT="${R5_OUT:-$(pwd)/r5_1_out}"; R6_OUT="${R6_OUT:-$(pwd)/r6_1_out}"
CFG="$H/r7_config.json"; FCFG="$H/r1_config.json"; MCFG="$H/r2s3_torch_config.json"
TPY="$H/r1_torch_s7.py"; TPY6="$H/r1_torch_s6.py"; SEEDS="${SEEDS:-0 1 2}"; SEEDS_NEW="${SEEDS_NEW:-3 4}"
GPUS="${GPUS:-0 1}"; PER_GPU="${PER_GPU:-2}"; POLL="${POLL:-30}"
ARMS="rand gt mt near64 near32"; ARMS_ALL="none posonly near b1 b2 b3 rand gt mt near64 near32"
FDS="idrid eophtha heimed"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r7] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R7_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R7_TEST needs TORCH_PY}"; TPY6="$TPY"
  echo "[r7] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }
pri(){ "$PY" -c "import json,sys; print(','.join(repr(float(x)) for x in json.load(open(sys.argv[1]))['priors']))" "$1" | tr -d '\r'; }
new_seed(){ local x; for x in $SEEDS_NEW; do [ "$x" = "$1" ] && return 0; done; return 1; }

# ---------- check ----------
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r4_core.py r5_core.py r6_core.py r6_pseudo.py metric_family.py pack_s62h.py r1_torch_s6.py r1_config.json r2s3_torch_config.json; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
for d in "$R1_OUT" "$R2S2_OUT"; do [ -f "$d/prep_index.csv" ] || stop "$d/prep_index.csv missing (set R1_OUT / R2S2_OUT)"; done
[ -f "$R5_OUT/mnms/prep_index.csv" ] || stop "$R5_OUT/mnms/prep_index.csv missing (set R5_OUT)"
[ -f "$R6_OUT/fundus/prep_index.csv" ] && [ -f "$R6_OUT/mnms/prep_index.csv" ] || stop "$R6_OUT prep missing (set R6_OUT)"
for s in $SEEDS; do
  new_seed "$s" && stop "seed $s is in both SEEDS and SEEDS_NEW"
  for r in "$R1_OUT/runs/teacher_seed$s" "$R5_OUT/mnms/runs/teacher_seed$s" \
           "$R6_OUT/fundus/runs/heimed_st-none_seed$s" "$R6_OUT/fundus/runs/heimed_st-near_seed$s"; do
    [ -f "$r/done.json" ] || stop "$r/done.json missing"
  done
done
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
case "$PER_GPU" in 1|2) ;; *) stop "PER_GPU must be 1 or 2, got '$PER_GPU'";; esac
if [ "${R7_TEST:-0}" != 1 ]; then
  "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"
  ng="$("$PY" -c "import torch; print(torch.cuda.device_count())" | tr -d '\r')"
  for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
fi
SIDE_F="$(cfg "c['fundus_side']")"; SIDE_M="$(cfg "c['mnms_side']")"
if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. f* = $(cfg "c['f_star']"). Plan (seeds $SEEDS + new $SEEDS_NEW, GPUs $GPUS x $PER_GPU, output $OUT):"
  echo "  0 self-test: Mean Teacher torch against the numpy reference (stops on failure)"
  echo "  1 prep: r6_1_out prep linked read-only; teachers and pool dumps of seeds $SEEDS pinned"
  echo "  2 identity: s6 and s7 (R7_MT unset), IDRiD st-gt labels, 4 images, 20 iterations; losses must agree"
  echo "  3 smoke: 4 images per split, seeds 0 and 3, every job type at 20 iterations"
  echo "  4 jobs 5a: labels, 15 fundus and 5 M&Ms students per seed, HEI-MED test dumps"
  echo "  5 jobs 5b: per new seed a fundus and an M&Ms teacher (validity recorded), 11 HEI-MED and 11 vendorA students"
  echo "  6 score M&Ms; mechanism histograms (HEI-MED test); inputs unchanged; pack"
  exit 0
fi

SRC_M=(env R1_SRC_DS=mnms R1_SRC_SPLIT=source_train R1_VAL_DS=mnms R1_VAL_SPLIT=source_val R1_VAL_LESIONS=MA,HE,EX
       R1_POOL_DS=mnms R1_POOL_SPLIT=pool)
fsplit(){ [ "$1" = idrid ] && echo train || echo pool; }
tdump(){ # $1 out, $2 ds, $3 seed: the teacher's pool dump
  if new_seed "$3"; then
    case "$2" in heimed) echo "$1/fundus/dumps/prob/teacher_seed$3/heimed_pool" ;;
                 mnms) echo "$1/mnms/dumps/prob/teacher_seed$3/pool" ;; esac
  else case "$2" in
    idrid) echo "$R1_OUT/dumps/prob/teacher_seed$3/idrid_train" ;;
    eophtha) echo "$R2S2_OUT/dumps/prob/teacher_seed$3/eophtha_pool" ;;
    heimed) echo "$R6_OUT/fundus/dumps/prob/teacher_seed$3/heimed_pool" ;;
    mnms) echo "$R5_OUT/mnms/dumps/prob/teacher_seed$3/pool" ;; esac
  fi; }
tinit(){ # $1 out, $2 fundus|mnms, $3 seed: the student's own-seed teacher run
  if new_seed "$3"; then echo "$1/$2/runs/teacher_seed$3"
  elif [ "$2" = fundus ]; then echo "$R1_OUT/runs/teacher_seed$3"; else echo "$R5_OUT/mnms/runs/teacher_seed$3"; fi; }
pdir(){ # $1 sub dir, $2 ds, $3 arm, $4 seed  (b1 trains on st-none's labels with nnPU)
  case "$3" in gt) echo "$1/dumps/pseudo/${2}_gt" ;; b1) echo "$1/dumps/pseudo/${2}_none_seed$4" ;;
               *) echo "$1/dumps/pseudo/${2}_${3}_seed$4" ;; esac; }

student(){ # $1 out sub dir (fundus|mnms), $2 out, $3 ds, $4 arm, $5 seed
  local W="$2/$1" ds="$3" arm="$4" s="$5" mt="" P="" run_dir sp split dd
  local pa=(--pseudo "$(pdir "$W" "$ds" "$arm" "$s")")
  [ "$arm" = mt ] && { mt=1; pa=(); }
  [ "$arm" = b1 ] && P="$(pri "$W/pseudo_done_${ds}_seed$s.json")"
  if [ "$1" = fundus ]; then
    split="$(fsplit "$ds")"; run_dir="$W/runs/${ds}_st-${arm}_seed$s"
    R7_MT="$mt" R6_NNPU_PRIORS="$P" R1_POOL_DS="$ds" R1_POOL_SPLIT="$split" run "$PY" "$TPY" train "$W" "$FCFG" \
        --mode student --seed "$s" --init-run "$(tinit "$2" fundus "$s")" ${pa[@]+"${pa[@]}"} --run "$run_dir" \
        --ckpt "$W/dumps/ckpt/${ds}_st-${arm}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
    for sp in "$ds test" "ddr valid"; do
      set -- $sp
      dd=()
      if [ "$1 $2" = "heimed test" ]; then case "$arm" in none|near|rand)
        dd=(--dump "$W/dumps/prob/heimed_st-${arm}_seed$s/heimed_test") ;; esac; fi
      run "$PY" "$TPY" infer "$W" "$FCFG" --run "$run_dir" --ds "$1" --split "$2" --tag "st-$arm" --labelled \
          --metrics "$W/metrics/${ds}_st-${arm}_seed${s}_$1_$2.csv" ${dd[@]+"${dd[@]}"} ${lim[@]+"${lim[@]}"}
    done
  else
    run_dir="$W/runs/st-${arm}_seed$s"
    R7_MT="$mt" R6_NNPU_PRIORS="$P" run "${SRC_M[@]}" "$PY" "$TPY" train "$W" "$MCFG" --mode student --seed "$s" \
        --init-run "$(tinit "$2" mnms "$s")" ${pa[@]+"${pa[@]}"} --run "$run_dir" \
        --ckpt "$W/dumps/ckpt/st-${arm}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
    for sp in target_test source_test source_val; do
      dd=(); [ "$sp" != source_val ] && dd=(--dump "$W/dumps/prob/st-${arm}_seed$s/$sp")
      run "$PY" "$TPY" infer "$W" "$MCFG" --run "$run_dir" --ds mnms --split "$sp" --tag "st-$arm" \
          --labelled --metrics "$W/metrics/st-${arm}_seed${s}_$sp.csv" ${dd[@]+"${dd[@]}"} ${lim[@]+"${lim[@]}"}
    done
  fi
}

job(){ # $1 out, $2 job name; uses lim/its from the caller
  local O="$1" J="$2" F="$1/fundus" M="$1/mnms" s ds arm x t sp
  s="${J##*_seed}"
  case "$J" in
    gt_mnms) run "$PY" "$H/r7_gt.py" "$M" "$CFG" mnms mnms pool ${lim[@]+"${lim[@]}"} ;;
    gt_*) ds="${J#gt_}"; run "$PY" "$H/r7_gt.py" "$F" "$CFG" "$ds" "$ds" "$(fsplit "$ds")" ${lim[@]+"${lim[@]}"} ;;
    fq_*)
      ds="${J#fq_}"; ds="${ds%_seed*}"
      run "$PY" "$H/r7_pseudo.py" "$F" "$CFG" "$ds" "$ds" "$(fsplit "$ds")" "$(tdump "$O" "$ds" "$s")" "$s" \
          --arms rand,near64,near32 --nch 4 --side "$SIDE_F" ${lim[@]+"${lim[@]}"} ;;
    mq_*)
      run "$PY" "$H/r7_pseudo.py" "$M" "$CFG" mnms mnms pool "$(tdump "$O" mnms "$s")" "$s" \
          --arms rand,near64,near32 --nch 3 --side "$SIDE_M" ${lim[@]+"${lim[@]}"} ;;
    ft_*)
      t="$F/runs/teacher_seed$s"
      run "$PY" "$TPY" train "$F" "$FCFG" --mode teacher --seed "$s" --run "$t" \
          --ckpt "$F/dumps/ckpt/teacher_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      run "$PY" "$TPY" infer "$F" "$FCFG" --run "$t" --ds ddr --split valid --tag teacher --labelled \
          --metrics "$F/metrics/teacher_seed${s}_ddr_valid.csv" ${lim[@]+"${lim[@]}"}
      run "$PY" "$H/r7_teacher_gate.py" "$F/teacher_gate_seed$s.json" "$CFG" fundus \
          "$F/metrics/teacher_seed${s}_ddr_valid.json" "$s"
      R6_UNC_DUMP="$F/dumps/unc/teacher_seed$s/heimed_pool" run "$PY" "$TPY" infer "$F" "$FCFG" --run "$t" \
          --ds heimed --split pool --tag teacher --metrics "$F/metrics/teacher_seed${s}_heimed_pool.csv" \
          --dump "$(tdump "$O" heimed "$s")" ${lim[@]+"${lim[@]}"}
      run "$PY" "$TPY" infer "$F" "$FCFG" --run "$t" --ds heimed --split test --tag teacher --labelled \
          --metrics "$F/metrics/teacher_seed${s}_heimed_test.csv" --dump "$F/dumps/prob/teacher_seed$s/heimed_test" \
          ${lim[@]+"${lim[@]}"}
      run "$PY" "$H/r6_pseudo.py" "$F" "$CFG" heimed heimed pool "$(tdump "$O" heimed "$s")" "$s" \
          --arms none,near,b2,b3 --nch 4 --side "$SIDE_F" --udir "$F/dumps/unc/teacher_seed$s/heimed_pool" ${lim[@]+"${lim[@]}"}
      run "$PY" "$H/r7_pseudo.py" "$F" "$CFG" heimed heimed pool "$(tdump "$O" heimed "$s")" "$s" \
          --arms rand,near64,near32,posonly --nch 4 --side "$SIDE_F" ${lim[@]+"${lim[@]}"} ;;
    mtt_*)
      t="$M/runs/teacher_seed$s"
      run "${SRC_M[@]}" "$PY" "$TPY" train "$M" "$MCFG" --mode teacher --seed "$s" --run "$t" \
          --ckpt "$M/dumps/ckpt/teacher_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      run "$PY" "$H/r7_teacher_gate.py" "$M/teacher_gate_seed$s.json" "$CFG" mnms "$t/done.json" "$s"
      R6_UNC_DUMP="$M/dumps/unc/teacher_seed$s/pool" run "$PY" "$TPY" infer "$M" "$MCFG" --run "$t" --ds mnms \
          --split pool --tag teacher --metrics "$M/metrics/teacher_seed${s}_pool.csv" --dump "$(tdump "$O" mnms "$s")" \
          ${lim[@]+"${lim[@]}"}
      for sp in target_test source_test source_val; do
        local dd=(); [ "$sp" != source_val ] && dd=(--dump "$M/dumps/prob/teacher_seed$s/$sp")
        run "$PY" "$TPY" infer "$M" "$MCFG" --run "$t" --ds mnms --split "$sp" --tag teacher --labelled \
            --metrics "$M/metrics/teacher_seed${s}_$sp.csv" ${dd[@]+"${dd[@]}"} ${lim[@]+"${lim[@]}"}
      done
      run "$PY" "$H/r6_pseudo.py" "$M" "$CFG" mnms mnms pool "$(tdump "$O" mnms "$s")" "$s" \
          --arms none,near,b2,b3 --nch 3 --side "$SIDE_M" --udir "$M/dumps/unc/teacher_seed$s/pool" ${lim[@]+"${lim[@]}"}
      run "$PY" "$H/r7_pseudo.py" "$M" "$CFG" mnms mnms pool "$(tdump "$O" mnms "$s")" "$s" \
          --arms rand,near64,near32,posonly --nch 3 --side "$SIDE_M" ${lim[@]+"${lim[@]}"} ;;
    fs_*) x="${J#fs_}"; arm="${x#*-}"; student fundus "$O" "${x%%-*}" "${arm%_seed*}" "$s" ;;
    ms_*) arm="${J#ms_}"; student mnms "$O" mnms "${arm%_seed*}" "$s" ;;
    hd_*)
      for x in "$R1_OUT/runs/teacher_seed$s teacher" "$R6_OUT/fundus/runs/heimed_st-none_seed$s st-none" \
               "$R6_OUT/fundus/runs/heimed_st-near_seed$s st-near"; do
        set -- $x
        run "$PY" "$TPY" infer "$F" "$FCFG" --run "$1" --ds heimed --split test --tag "hd_$2" --labelled \
            --metrics "$F/metrics/hd_${2}_seed${s}_heimed_test.csv" --dump "$F/dumps/prob/hd_${2}_seed$s/heimed_test" \
            ${lim[@]+"${lim[@]}"}
      done ;;
    *) stop "unknown job $J" ;;
  esac
}

deps_of(){ # space-separated dependencies of a job
  local x a ds s="${1##*_seed}"
  case "$1" in
    fs_*) x="${1#fs_}"; ds="${x%%-*}"; a="${x#*-}"; a="${a%_seed*}"
          if new_seed "$s"; then [ "$a" = gt ] && echo "ft_seed$s gt_$ds" || echo "ft_seed$s"
          else case "$a" in gt) echo "gt_$ds" ;; mt) echo "" ;; *) echo "fq_${ds}_seed$s" ;; esac; fi ;;
    ms_*) a="${1#ms_}"; a="${a%_seed*}"
          if new_seed "$s"; then [ "$a" = gt ] && echo "mtt_seed$s gt_mnms" || echo "mtt_seed$s"
          else case "$a" in gt) echo "gt_mnms" ;; mt) echo "" ;; *) echo "mq_seed$s" ;; esac; fi ;;
    *) echo "" ;; esac; }
state(){ local O="$1" J="$2"
  if [ -f "$O/jobs/$J.json" ]; then echo done; elif [ -f "$O/jobs/$J.fail.json" ]; then echo fail; else echo todo; fi; }

worker(){ # $1 out, $2 gpu, $3 lane, $4 claim dir, $5.. job list
  local O="$1" G="$2" LN="$3" CL="$4"; shift 4
  local J d st t0 progressed left ready
  export CUDA_VISIBLE_DEVICES="$G"
  while :; do
    [ -e "$CL/FAILED" ] && { log "gpu $G.$LN: another worker failed; stopping"; return 1; }
    progressed=0; left=0
    for J in "$@"; do
      [ "$(state "$O" "$J")" = todo ] || continue
      [ -d "$CL/$J" ] && continue
      left=1; ready=1
      for d in $(deps_of "$J"); do
        st="$(state "$O" "$d")"
        [ "$st" = fail ] && { touch "$CL/FAILED"; log "gpu $G.$LN: $J blocked by failed $d"; return 1; }
        [ "$st" = done ] || ready=0
      done
      [ "$ready" = 1 ] || continue
      mkdir "$CL/$J" 2>/dev/null || continue
      log "gpu $G.$LN: start $J"; t0="$(date +%s)"
      if ( job "$O" "$J" ); then
        printf '{"job": "%s", "gpu": "%s", "lane": "%s", "start": %s, "end": %s}\n' "$J" "$G" "$LN" "$t0" "$(date +%s)" > "$O/jobs/$J.json"
        log "gpu $G.$LN: done $J in $(( $(date +%s) - t0 )) s"
      else
        printf '{"job": "%s", "gpu": "%s", "time": %s}\n' "$J" "$G" "$(date +%s)" > "$O/jobs/$J.fail.json"
        touch "$CL/FAILED"; log "gpu $G.$LN: $J FAILED (if out of memory: rerun with PER_GPU=1)"; return 1
      fi
      progressed=1; break
    done
    [ "$left" = 0 ] && { log "gpu $G.$LN: no jobs left"; return 0; }
    [ "$progressed" = 0 ] && sleep "$POLL"
  done
}

identity(){ # $1 out; s6 and s7 (R7_MT unset) on the IDRiD st-gt labels, 4 images, 20 iterations, seed 0
  local O="$1" I="$1/identity" F="$1/fundus" v T
  [ -f "$I/identity.json" ] && { run "$PY" "$H/r7_identity.py" "$I/identity.json" "$CFG" "$I/s6" "$I/s7"; return 0; }
  # full IDRiD st-gt labels (seconds; the gt_idrid job later skips them as done); never with --limit, which would
  # leave a 4-image label set marked done
  [ -f "$F/gt_done_r7_idrid.json" ] || run "$PY" "$H/r7_gt.py" "$F" "$CFG" idrid idrid train
  mkdir -p "$I"
  for v in s6 s7; do
    T="$TPY"; [ "$v" = s6 ] && T="$TPY6"
    R7_MT="" R1_POOL_DS=idrid R1_POOL_SPLIT=train CUDA_VISIBLE_DEVICES="${GPUS%% *}" run "$PY" "$T" train "$F" "$FCFG" \
        --mode student --seed 0 --init-run "$R1_OUT/runs/teacher_seed0" --pseudo "$F/dumps/pseudo/idrid_gt" \
        --run "$I/$v" --ckpt "$O/dumps/ckpt/identity_$v.pt" --limit 4 --iters 20
  done
  run "$PY" "$H/r7_identity.py" "$I/identity.json" "$CFG" "$I/s6" "$I/s7"
}

csv_seeds(){ echo $1 | tr ' ' ','; }
tags(){ local a out=""; for a in $1; do out="$out,st-$a"; done; echo "${out#,}"; }

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" news="$SEEDS_NEW" s a g ln x CL
  lim=(); its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; news=3; its=(--iters 20); }
  SEEDS_NEW="$news"
  mkdir -p "$O/jobs"
  if [ "${R7_TEST:-0}" != 1 ]; then
    for g in $GPUS; do CUDA_VISIBLE_DEVICES="$g" run "$PY" "$TPY" env "$O/env_gpu$g"; done
  fi
  log "prep"
  run "$PY" "$H/r7_prep.py" "$O" "$CFG" "$R1_OUT" "$R2S2_OUT" "$R5_OUT" "$R6_OUT" "$(csv_seeds "$seeds")"
  local jobs=(gt_idrid gt_eophtha gt_heimed gt_mnms)
  for s in $news; do jobs+=("ft_seed$s" "mtt_seed$s"); done
  for s in $seeds; do for x in $FDS; do jobs+=("fq_${x}_seed$s"); done; jobs+=("mq_seed$s"); done
  for s in $seeds; do
    for x in $FDS; do for a in $ARMS; do jobs+=("fs_${x}-${a}_seed$s"); done; done
    for a in $ARMS; do jobs+=("ms_${a}_seed$s"); done
    jobs+=("hd_seed$s")
  done
  for s in $news; do
    for a in $ARMS_ALL; do jobs+=("fs_heimed-${a}_seed$s" "ms_${a}_seed$s"); done
  done
  CL="$O/.claims_$(date +%s)_$$"; mkdir "$CL" || stop "cannot make $CL"
  local pids=()
  for g in $GPUS; do
    for ln in $(seq 1 "$PER_GPU"); do
      ( worker "$O" "$g" "$ln" "$CL" "${jobs[@]}" ) 2>&1 | sed -u "s/^/[gpu$g.$ln] /" &
      pids+=($!)
    done
  done
  local rc=0 p J
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] && [ ! -e "$CL/FAILED" ] || stop "a GPU worker failed; see the [gpuN.L] lines above"
  for J in "${jobs[@]}"; do [ "$(state "$O" "$J")" = done ] || stop "job $J did not finish"; done
  log "score the M&Ms arms"
  R7_SCORE_TAGS="$(tags "$ARMS")" R7_SCORE_NAME=_r7_5a \
      run "$PY" "$H/r7_mnms_score.py" "$O/mnms" "$CFG" "$(csv_seeds "$seeds")" ${lim[@]+"${lim[@]}"}
  R7_SCORE_TAGS="teacher,$(tags "$ARMS_ALL")" R7_SCORE_NAME=_r7_5b \
      run "$PY" "$H/r7_mnms_score.py" "$O/mnms" "$CFG" "$(csv_seeds "$news")" ${lim[@]+"${lim[@]}"}
  log "mechanism statistics (HEI-MED test, per-region histograms; the maps stay here)"
  run "$PY" "$H/r7_mech.py" "$O/fundus" "$CFG" "$(csv_seeds "$seeds")" "$(csv_seeds "$news")" ${lim[@]+"${lim[@]}"}
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r7_console.txt") 2>&1
log "start; package $H; R1 $R1_OUT, stage 2 $R2S2_OUT, R5 $R5_OUT, R6 $R6_OUT (all read only); output $OUT; seeds $SEEDS + new $SEEDS_NEW; GPUs $GPUS x $PER_GPU"
MARK="$OUT/.inputs_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ "${R7_TEST:-0}" = 1 ]; then
  [ -f "$OUT/selftest.json" ] || printf '{"all_ok": true, "note": "SYNTHETIC test mode"}\n' > "$OUT/selftest.json"
else
  run "$PY" "$H/r7_selftest.py" "$OUT"
fi
run "$PY" "$H/r7_prep.py" "$OUT" "$CFG" "$R1_OUT" "$R2S2_OUT" "$R5_OUT" "$R6_OUT" "$(csv_seeds "$SEEDS")"
( identity "$OUT" ) || stop "identity run failed: the R7 trainer copy does not behave as the original"
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r7_smoke.XXXXXX")"
  log "smoke phase in $SM"
  ( pipeline "$SM" 4 1 ) || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
( pipeline "$OUT" 0 0 ) || stop "pipeline failed"
for d in "$R1_OUT" "$R2S2_OUT" "$R5_OUT" "$R6_OUT"; do
  c="$(find "$d" -newer "$MARK" -type f | head -3)"
  [ -z "$c" ] || stop "files in $d changed during R7: $c"
done
log "R1, stage 2, R5 and R6-1 folders unchanged"
[ -f "$OUT/r7_config_used.json" ] || cp "$CFG" "$OUT/r7_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r7_return_part*.zip >/dev/null 2>&1 && stop "r7_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r7_return" 18
echo "send back every r7_return_partNN.zip"
