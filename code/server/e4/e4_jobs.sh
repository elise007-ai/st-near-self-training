#!/usr/bin/env bash
# e4_jobs.sh -- sourced by run_e4.sh. Uses H PY TPY CFG MCFG ISIC GPUS SEEDS POLL WORKERS from the caller.
# The pinned trainer names its lesion channels MA, HE, EX, SE; E4 has one lesion in channel 0 (MA), so MA is validated.
SRC=(env R1_SRC_DS=isic R1_SRC_SPLIT=source_train R1_VAL_DS=isic R1_VAL_SPLIT=source_val R1_VAL_LESIONS=MA R1_POOL_DS=isic R1_POOL_SPLIT=pool)

job(){ # $1 out, $2 job name; uses lim and its from the caller
  local O="$1" J="$2" s a sp t
  case "$J" in
    t_seed*)
      s="${J#t_seed}"; t="$O/runs/teacher_seed$s"
      run "${SRC[@]}" "$PY" "$TPY" train "$O" "$MCFG" --mode teacher --seed "$s" --run "$t" --ckpt "$O/dumps/ckpt/teacher_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      run "$PY" "$TPY" infer "$O" "$MCFG" --run "$t" --ds isic --split pool --tag teacher --metrics "$O/metrics/teacher_seed${s}_pool.csv" --dump "$O/dumps/prob/teacher_seed$s/pool" ${lim[@]+"${lim[@]}"}
      for sp in target_test source_test; do
        run "$PY" "$TPY" infer "$O" "$MCFG" --run "$t" --ds isic --split "$sp" --tag teacher --labelled --metrics "$O/metrics/teacher_seed${s}_$sp.csv" --dump "$O/dumps/prob/teacher_seed$s/$sp" ${lim[@]+"${lim[@]}"}
      done
      run "$PY" "$H/e4_pseudo.py" "$O" "$CFG" isic pool "$O/dumps/prob/teacher_seed$s/pool" "$s" --arms none,posonly,near --nch 1 --side 256 ${lim[@]+"${lim[@]}"} ;;
    st-*_seed*)
      a="${J#st-}"; a="${a%_seed*}"; s="${J##*_seed}"
      run "${SRC[@]}" "$PY" "$TPY" train "$O" "$MCFG" --mode student --seed "$s" --init-run "$O/runs/teacher_seed$s" --pseudo "$O/dumps/pseudo/${a}_seed$s" --run "$O/runs/st-${a}_seed$s" --ckpt "$O/dumps/ckpt/st-${a}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for sp in target_test source_test; do
        run "$PY" "$TPY" infer "$O" "$MCFG" --run "$O/runs/st-${a}_seed$s" --ds isic --split "$sp" --tag "st-$a" --labelled --metrics "$O/metrics/st-${a}_seed${s}_$sp.csv" --dump "$O/dumps/prob/st-${a}_seed$s/$sp" ${lim[@]+"${lim[@]}"}
      done ;;
    *) stop "unknown job $J" ;;
  esac
}

dep_of(){ case "$1" in st-*_seed*) echo "t_seed${1##*_seed}";; *) echo "";; esac; }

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
      printf '{"job": "%s", "gpu": "%s", "start": %s, "end": %s}' "$J" "$G" "$t0" "$(date +%s)" > "$O/jobs/$J.json"
      log "gpu $G: done $J in $(( $(date +%s) - t0 )) s"
      progressed=1; break
    done
    [ "$left" = 0 ] && { log "gpu $G: no jobs left"; return 0; }
    [ "$progressed" = 0 ] && sleep "$POLL"
  done
}

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke (1 = seed 0 only, 20 iterations)
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s a g CL p rc=0
  lim=(); its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; its=(--iters 20); }
  mkdir -p "$O/jobs"
  for g in $GPUS; do CUDA_VISIBLE_DEVICES="$g" run "$PY" "$TPY" env "$O/env_gpu$g"; done
  log "prep"
  run "$PY" "$H/e4_isic_prep.py" "$O" "$ISIC" "$CFG" "$MCFG" ${lim[@]+"${lim[@]}"} --workers "$WORKERS"
  local jobs=() pids=()
  for s in $seeds; do jobs+=("t_seed$s"); done
  for s in $seeds; do for a in none near posonly; do jobs+=("st-${a}_seed$s"); done; done
  CL="$O/.claims_$(date +%s)_$$"; mkdir "$CL" || stop "cannot make $CL"
  for g in $GPUS; do
    ( worker "$O" "$g" "$CL" "${jobs[@]}" ) 2>&1 | sed -u "s/^/[gpu$g] /" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] && [ ! -e "$CL/FAILED" ] || stop "a GPU worker failed; see the [gpuN] lines above"
  for J in "${jobs[@]}"; do [ -f "$O/jobs/$J.json" ] || stop "job $J did not finish"; done
  log "score"
  run "$PY" "$H/e4_isic_score.py" "$O" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
}
