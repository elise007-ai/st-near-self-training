#!/usr/bin/env bash
# run_r6_1.sh -- Chapter 3, R6 step R6-1 (PREREG/PREREG_R6.md, locked 2026-11-18, sha256 ee831f8f...7918; amendment
# PREREG/PREREG_R6_A1.md, sha256 a06879f5...6b0d). GPU. Baselines B1 nnPU, B2 CBST-style, B3 UPL-style; st-near and
# st-none on HEI-MED; st-near on IDRiD (A1.1); fair-threshold inference on DDR valid / M&Ms source validation; second
# backbone (DeepLabV3-ResNet50) last and non-fatal (A1.7).
# Reads, never writes: r1_out, r2s2_out, r5_1_out, the HEI-MED DMED folder; all checked unchanged afterwards.
# Jobs, shared by one worker per GPU, a student only after its own teacher-side job:
#   ftq_<idrid|eophtha|heimed>_seed<s>  pinned R1 teacher: flip-uncertainty inference on the pool (HEI-MED: also the
#                                       pool dump and the test), then the pseudo-labels of that pool
#   fs_<ds>-<arm>_seed<s>               fundus student (b1 b2 b3 near / none) on that pool; infer its test + DDR valid
#   mtq_seed<s>, ms_<arm>_seed<s>       the same on M&Ms vendorA from R5's teachers (b1 b2 b3)
#   cmp_seed<s>                         DDR-valid / source-validation inference of the existing comparator runs
#   dlt_seed<s>, dls_<arm>_seed<s>      DeepLabV3 teacher on DDR, its IDRiD pseudo-labels, students none / near
# USE (in code_1, next to r1_out, r2s2_out, r5_1_out):  HEIMED=/path/HEI-MED/DMED bash r6_1_pkg/run_r6_1.sh
#     GPUS=0 ... one GPU;  DRY=1 ... checks inputs and prints the plan;  R1_OUT=, R2S2_OUT=, R5_OUT=, OUT=
# Reruns skip finished jobs. A failing required job stops both workers after their current job.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; WORKERS="${WORKERS:-8}"
OUT="${OUT:-$(pwd)/r6_1_out}"; R1_OUT="${R1_OUT:-$(pwd)/r1_out}"; R2S2_OUT="${R2S2_OUT:-$(pwd)/r2s2_out}"
R5_OUT="${R5_OUT:-$(pwd)/r5_1_out}"; CFG="$H/r6_1_config.json"; FCFG="$H/r1_config.json"; MCFG="$H/r2s3_torch_config.json"
TPY="$H/r1_torch_s6.py"; SEEDS="${SEEDS:-0 1 2}"; GPUS="${GPUS:-0 1}"; POLL="${POLL:-30}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r6_1] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
if [ "${R6_TEST:-0}" = 1 ]; then
  TPY="${TORCH_PY:?R6_TEST needs TORCH_PY}"
  echo "[r6_1] TEST MODE: model replaced by $TPY. Outputs are SYNTHETIC."
fi
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }
pri(){ "$PY" -c "import json,sys; print(','.join(repr(float(x)) for x in json.load(open(sys.argv[1]))['priors']))" "$1" | tr -d '\r'; }

# ---------- check ----------
[ -n "${HEIMED:-}" ] && [ -d "$HEIMED" ] || stop "set HEIMED to the HEI-MED DMED folder"
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r5_core.py r6_core.py heimed_core.py metric_family.py pack_s62h.py r1_torch_s6.py r6_mnms_score.py r1_config.json r2s3_torch_config.json heimed_split.csv heimed_data_manifest.csv; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
for d in "$R1_OUT" "$R2S2_OUT"; do [ -f "$d/prep_index.csv" ] || stop "$d/prep_index.csv missing (set R1_OUT / R2S2_OUT)"; done
[ -f "$R5_OUT/mnms/prep_index.csv" ] || stop "$R5_OUT/mnms/prep_index.csv missing (set R5_OUT)"
for s in $SEEDS; do
  for r in "$R1_OUT/runs/teacher_seed$s" "$R1_OUT/runs/st-none_seed$s" "$R2S2_OUT/runs/st-none_seed$s" \
           "$R2S2_OUT/runs/st-posonly_seed$s" "$R5_OUT/eophtha/runs/st-near_seed$s" "$R5_OUT/mnms/runs/teacher_seed$s" \
           "$R5_OUT/mnms/runs/st-none_seed$s" "$R5_OUT/mnms/runs/st-posonly_seed$s" "$R5_OUT/mnms/runs/st-near_seed$s"; do
    [ -f "$r/done.json" ] || stop "$r/done.json missing"
  done
done
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
if [ "${R6_TEST:-0}" != 1 ]; then
  "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"
  ng="$("$PY" -c "import torch; print(torch.cuda.device_count())" | tr -d '\r')"
  for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
fi
SIDE_F="$(cfg "c['fundus_side']")"; SIDE_M="$(cfg "c['mnms_side']")"
if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. f* = $(cfg "c['f_star']"). Plan (seeds $SEEDS, GPUs $GPUS, output $OUT):"
  echo "  0 self-test: torch nnPU against the numpy reference; DeepLabV3 availability"
  echo "  1 smoke: 4 images per split, seed 0, every job type at 20 iterations"
  echo "  2 prep: R1 / stage 2 prep linked; HEI-MED checked against its manifest and preprocessed; R5 M&Ms linked"
  echo "  3 jobs: teacher-side (flip uncertainty, pseudo-labels), 36 fundus and 9 M&Ms students, comparator"
  echo "    validation inference, then the DeepLabV3 teachers and students (non-fatal)"
  echo "  4 score the M&Ms baselines; inputs checked unchanged; pack"
  echo "  about 25 GPU hours in all; about 12 to 13 hours of wall time on two GPUs"
  exit 0
fi

SRC_M=(env R1_SRC_DS=mnms R1_SRC_SPLIT=source_train R1_VAL_DS=mnms R1_VAL_SPLIT=source_val R1_VAL_LESIONS=MA,HE,EX
       R1_POOL_DS=mnms R1_POOL_SPLIT=pool)
fsplit(){ [ "$1" = idrid ] && echo train || echo pool; }

job(){ # $1 out, $2 job name; uses lim/its from the caller
  local O="$1" J="$2" F="$1/fundus" M="$1/mnms" s ds arm lab sp split tdir udir arms pd P x
  s="${J##*_seed}"
  case "$J" in
    ftq_*)
      ds="${J#ftq_}"; ds="${ds%_seed*}"; split="$(fsplit "$ds")"; udir="$F/dumps/unc/teacher_seed$s/${ds}_$split"
      local t="$R1_OUT/runs/teacher_seed$s"
      case "$ds" in
        idrid) tdir="$R1_OUT/dumps/prob/teacher_seed$s/idrid_train"; arms=none,near,b2,b3 ;;
        eophtha) tdir="$R2S2_OUT/dumps/prob/teacher_seed$s/eophtha_pool"; arms=none,b2,b3 ;;
        heimed) tdir="$F/dumps/prob/teacher_seed$s/heimed_pool"; arms=none,near,b2,b3 ;;
      esac
      if [ "$ds" = heimed ]; then
        R6_UNC_DUMP="$udir" run "$PY" "$TPY" infer "$F" "$FCFG" --run "$t" --ds heimed --split pool --tag teacher \
            --metrics "$F/metrics/teacher_seed${s}_heimed_pool.csv" --dump "$tdir" ${lim[@]+"${lim[@]}"}
        run "$PY" "$TPY" infer "$F" "$FCFG" --run "$t" --ds heimed --split test --tag teacher --labelled \
            --metrics "$F/metrics/teacher_seed${s}_heimed_test.csv" ${lim[@]+"${lim[@]}"}
      else
        R6_UNC_DUMP="$udir" run "$PY" "$TPY" infer "$F" "$FCFG" --run "$t" --ds "$ds" --split "$split" --tag teacher \
            --metrics "$F/metrics/teacher_seed${s}_${ds}_${split}_unc.csv" ${lim[@]+"${lim[@]}"}
      fi
      run "$PY" "$H/r6_pseudo.py" "$F" "$CFG" "$ds" "$ds" "$split" "$tdir" "$s" --arms "$arms" --nch 4 \
          --side "$SIDE_F" --udir "$udir" ${lim[@]+"${lim[@]}"} ;;
    fs_*)
      x="${J#fs_}"; ds="${x%%-*}"; arm="${x#*-}"; arm="${arm%_seed*}"; split="$(fsplit "$ds")"
      lab="$arm"; [ "$arm" = b1 ] && lab=none
      pd="$F/dumps/pseudo/${ds}_${lab}_seed$s"; P=""; [ "$arm" = b1 ] && P="$(pri "$F/pseudo_done_${ds}_seed$s.json")"
      R6_NNPU_PRIORS="$P" R1_POOL_DS="$ds" R1_POOL_SPLIT="$split" run "$PY" "$TPY" train "$F" "$FCFG" --mode student \
          --seed "$s" --init-run "$R1_OUT/runs/teacher_seed$s" --pseudo "$pd" --run "$F/runs/${ds}_st-${arm}_seed$s" \
          --ckpt "$F/dumps/ckpt/${ds}_st-${arm}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for sp in "$ds test" "ddr valid"; do
        set -- $sp
        run "$PY" "$TPY" infer "$F" "$FCFG" --run "$F/runs/${ds}_st-${arm}_seed$s" --ds "$1" --split "$2" \
            --tag "st-$arm" --labelled --metrics "$F/metrics/${ds}_st-${arm}_seed${s}_$1_$2.csv" ${lim[@]+"${lim[@]}"}
      done ;;
    mtq_*)
      udir="$M/dumps/unc/teacher_seed$s/pool"
      R6_UNC_DUMP="$udir" run "$PY" "$TPY" infer "$M" "$MCFG" --run "$R5_OUT/mnms/runs/teacher_seed$s" --ds mnms \
          --split pool --tag teacher --metrics "$M/metrics/teacher_seed${s}_pool_unc.csv" ${lim[@]+"${lim[@]}"}
      run "$PY" "$H/r6_pseudo.py" "$M" "$CFG" mnms mnms pool "$R5_OUT/mnms/dumps/prob/teacher_seed$s/pool" "$s" \
          --arms none,b2,b3 --nch 3 --side "$SIDE_M" --udir "$udir" ${lim[@]+"${lim[@]}"} ;;
    ms_*)
      arm="${J#ms_}"; arm="${arm%_seed*}"; lab="$arm"; [ "$arm" = b1 ] && lab=none
      P=""; [ "$arm" = b1 ] && P="$(pri "$M/pseudo_done_mnms_seed$s.json")"
      R6_NNPU_PRIORS="$P" run "${SRC_M[@]}" "$PY" "$TPY" train "$M" "$MCFG" --mode student --seed "$s" \
          --init-run "$R5_OUT/mnms/runs/teacher_seed$s" --pseudo "$M/dumps/pseudo/mnms_${lab}_seed$s" \
          --run "$M/runs/st-${arm}_seed$s" --ckpt "$M/dumps/ckpt/st-${arm}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      for sp in target_test source_test source_val; do
        local dd=(); [ "$sp" != source_val ] && dd=(--dump "$M/dumps/prob/st-${arm}_seed$s/$sp")
        run "$PY" "$TPY" infer "$M" "$MCFG" --run "$M/runs/st-${arm}_seed$s" --ds mnms --split "$sp" --tag "st-$arm" \
            --labelled --metrics "$M/metrics/st-${arm}_seed${s}_$sp.csv" ${dd[@]+"${dd[@]}"} ${lim[@]+"${lim[@]}"}
      done ;;
    cmp_*)
      for x in "$R1_OUT/runs/st-none_seed$s r1_st-none" "$R2S2_OUT/runs/st-none_seed$s s2_st-none" \
               "$R2S2_OUT/runs/st-posonly_seed$s s2_st-posonly" "$R5_OUT/eophtha/runs/st-near_seed$s r5_st-near"; do
        set -- $x
        run "$PY" "$TPY" infer "$F" "$FCFG" --run "$1" --ds ddr --split valid --tag "$2" --labelled \
            --metrics "$F/metrics/cmp_${2}_seed${s}_ddr_valid.csv" ${lim[@]+"${lim[@]}"}
      done
      for x in teacher st-none st-posonly st-near; do
        run "$PY" "$TPY" infer "$M" "$MCFG" --run "$R5_OUT/mnms/runs/${x}_seed$s" --ds mnms --split source_val \
            --tag "r5_$x" --labelled --metrics "$M/metrics/cmp_r5_${x}_seed${s}_source_val.csv" ${lim[@]+"${lim[@]}"}
      done ;;
    dlt_*)
      tdir="$F/dumps/prob/dl_teacher_seed$s/idrid_train"
      R6_ARCH=deeplab run "$PY" "$TPY" train "$F" "$FCFG" --mode teacher --seed "$s" --run "$F/runs/dl_teacher_seed$s" \
          --ckpt "$F/dumps/ckpt/dl_teacher_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      R6_ARCH=deeplab run "$PY" "$TPY" infer "$F" "$FCFG" --run "$F/runs/dl_teacher_seed$s" --ds idrid --split train \
          --tag dl-teacher --metrics "$F/metrics/dl_teacher_seed${s}_idrid_train.csv" --dump "$tdir" ${lim[@]+"${lim[@]}"}
      R6_ARCH=deeplab run "$PY" "$TPY" infer "$F" "$FCFG" --run "$F/runs/dl_teacher_seed$s" --ds idrid --split test \
          --tag dl-teacher --labelled --metrics "$F/metrics/dl_teacher_seed${s}_idrid_test.csv" ${lim[@]+"${lim[@]}"}
      run "$PY" "$H/r6_pseudo.py" "$F" "$CFG" dl_idrid idrid train "$tdir" "$s" --arms none,near --nch 4 \
          --side "$SIDE_F" ${lim[@]+"${lim[@]}"} ;;
    dls_*)
      arm="${J#dls_}"; arm="${arm%_seed*}"
      R6_ARCH=deeplab R1_POOL_DS=idrid R1_POOL_SPLIT=train run "$PY" "$TPY" train "$F" "$FCFG" --mode student \
          --seed "$s" --init-run "$F/runs/dl_teacher_seed$s" --pseudo "$F/dumps/pseudo/dl_idrid_${arm}_seed$s" \
          --run "$F/runs/dl_st-${arm}_seed$s" --ckpt "$F/dumps/ckpt/dl_st-${arm}_seed$s.pt" ${lim[@]+"${lim[@]}"} ${its[@]+"${its[@]}"}
      R6_ARCH=deeplab run "$PY" "$TPY" infer "$F" "$FCFG" --run "$F/runs/dl_st-${arm}_seed$s" --ds idrid --split test \
          --tag "dl-st-$arm" --labelled --metrics "$F/metrics/dl_st-${arm}_seed${s}_idrid_test.csv" ${lim[@]+"${lim[@]}"} ;;
    *) stop "unknown job $J" ;;
  esac
}

dep_of(){ case "$1" in
  fs_*) local x="${1#fs_}"; echo "ftq_${x%%-*}_seed${1##*_seed}" ;;
  ms_*) echo "mtq_seed${1##*_seed}" ;;
  dls_*) echo "dlt_seed${1##*_seed}" ;;
  *) echo "" ;; esac; }
is_opt(){ case "$1" in dlt_*|dls_*) return 0;; *) return 1;; esac; }
state(){ local O="$1" J="$2"
  if [ -f "$O/jobs/$J.json" ]; then echo done; elif [ -f "$O/jobs/$J.fail.json" ]; then echo fail
  elif [ -f "$O/jobs/$J.skip.json" ]; then echo skip; else echo todo; fi; }
note(){ printf '{"job": "%s", "gpu": "%s", "time": %s, "why": "%s"}\n' "$2" "$3" "$(date +%s)" "$5" > "$1/jobs/$2.$4.json"; }

worker(){ # $1 out, $2 gpu, $3 claim dir, $4 deeplab ok (1/0), $5.. job list
  local O="$1" G="$2" CL="$3" DL="$4"; shift 4
  local J d st t0 progressed left
  export CUDA_VISIBLE_DEVICES="$G"
  while :; do
    [ -e "$CL/FAILED" ] && { log "gpu $G: another worker failed; stopping"; return 1; }
    progressed=0; left=0
    for J in "$@"; do
      [ "$(state "$O" "$J")" = todo ] || continue
      [ -d "$CL/$J" ] && continue
      left=1
      if is_opt "$J" && [ "$DL" != 1 ]; then
        mkdir "$CL/$J" 2>/dev/null || continue
        note "$O" "$J" "$G" skip "DeepLabV3 not available (self-test)"; log "gpu $G: skip $J (DeepLabV3 not available)"
        progressed=1; break
      fi
      d="$(dep_of "$J")"
      if [ -n "$d" ]; then
        st="$(state "$O" "$d")"
        if [ "$st" = fail ] || [ "$st" = skip ]; then
          mkdir "$CL/$J" 2>/dev/null || continue
          note "$O" "$J" "$G" skip "dependency $d $st"; log "gpu $G: skip $J (dependency $d $st)"
          progressed=1; break
        fi
        [ "$st" = done ] || continue
      fi
      mkdir "$CL/$J" 2>/dev/null || continue
      log "gpu $G: start $J"; t0="$(date +%s)"
      if ( job "$O" "$J" ); then
        printf '{"job": "%s", "gpu": "%s", "start": %s, "end": %s}\n' "$J" "$G" "$t0" "$(date +%s)" > "$O/jobs/$J.json"
        log "gpu $G: done $J in $(( $(date +%s) - t0 )) s"
      elif is_opt "$J"; then
        note "$O" "$J" "$G" fail "job failed (second backbone, non-fatal)"; log "gpu $G: $J FAILED (non-fatal)"
      else
        touch "$CL/FAILED"; log "gpu $G: $J FAILED"; return 1
      fi
      progressed=1; break
    done
    [ "$left" = 0 ] && { log "gpu $G: no jobs left"; return 0; }
    [ "$progressed" = 0 ] && sleep "$POLL"
  done
}

pipeline(){ # $1 out, $2 limit (0 = all), $3 smoke
  local O="$1" L="$2" S="$3" seeds="$SEEDS" s a g CL DL
  lim=(); its=()
  [ "$L" != 0 ] && lim=(--limit "$L")
  [ "$S" = 1 ] && { seeds=0; its=(--iters 20); }
  mkdir -p "$O/jobs" "$O/fundus" "$O/mnms"
  if [ "${R6_TEST:-0}" != 1 ]; then
    for g in $GPUS; do CUDA_VISIBLE_DEVICES="$g" run "$PY" "$TPY" env "$O/env_gpu$g"; done
  fi
  DL="$("$PY" -c "import json,sys; print(int(json.load(open(sys.argv[1]))['deeplab_ok']))" "$OUT/selftest.json" | tr -d '\r')"
  log "prep (DeepLabV3 available: $DL)"
  run "$PY" "$H/r6_fundus_prep.py" "$O/fundus" "$R1_OUT" "$R2S2_OUT" "$HEIMED" "$CFG" "$FCFG" \
      "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"} --workers "$WORKERS"
  run "$PY" "$H/r6_mnms_prep.py" "$O/mnms" "$R5_OUT" "$CFG" "$(echo $seeds | tr ' ' ',')"
  local jobs=()
  for s in $seeds; do jobs+=("ftq_idrid_seed$s" "ftq_eophtha_seed$s" "ftq_heimed_seed$s" "mtq_seed$s"); done
  for s in $seeds; do
    for a in b1 b2 b3 near; do jobs+=("fs_idrid-${a}_seed$s"); done
    for a in b1 b2 b3; do jobs+=("fs_eophtha-${a}_seed$s"); done
    for a in none near b1 b2 b3; do jobs+=("fs_heimed-${a}_seed$s"); done
    for a in b1 b2 b3; do jobs+=("ms_${a}_seed$s"); done
    jobs+=("cmp_seed$s")
  done
  for s in $seeds; do jobs+=("dlt_seed$s"); done
  for s in $seeds; do for a in none near; do jobs+=("dls_${a}_seed$s"); done; done
  CL="$O/.claims_$(date +%s)_$$"; mkdir "$CL" || stop "cannot make $CL"
  local pids=()
  for g in $GPUS; do
    ( worker "$O" "$g" "$CL" "$DL" "${jobs[@]}" ) 2>&1 | sed -u "s/^/[gpu$g] /" &
    pids+=($!)
  done
  local rc=0 p J
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ "$rc" = 0 ] && [ ! -e "$CL/FAILED" ] || stop "a GPU worker failed; see the [gpuN] lines above"
  for J in "${jobs[@]}"; do
    if is_opt "$J"; then [ "$(state "$O" "$J")" != todo ] || stop "job $J left unrun"
    else [ "$(state "$O" "$J")" = done ] || stop "job $J did not finish"; fi
  done
  log "score the M&Ms baselines"
  run "$PY" "$H/r6_mnms_score.py" "$O/mnms" "$CFG" "$(echo $seeds | tr ' ' ',')" ${lim[@]+"${lim[@]}"}
  return 0
}

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r6_1_console.txt") 2>&1
log "start; package $H; R1 $R1_OUT, stage 2 $R2S2_OUT, R5 $R5_OUT, HEI-MED $HEIMED (all read only); output $OUT; seeds $SEEDS; GPUs $GPUS"
MARK="$OUT/.inputs_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ "${R6_TEST:-0}" = 1 ]; then
  [ -f "$OUT/selftest.json" ] || printf '{"nnpu_ok": true, "deeplab_ok": true, "deeplab_note": "SYNTHETIC test mode", "nnpu": []}\n' > "$OUT/selftest.json"
else
  run "$PY" "$H/r6_selftest.py" "$OUT"
fi
if [ ! -f "$OUT/smoke_ok.json" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/r6_1_smoke.XXXXXX")"
  log "smoke phase in $SM"
  ( pipeline "$SM" 4 1 ) || stop "smoke phase failed; see the lines above"
  printf '{"smoke_dir": "%s", "time": "%s"}\n' "$SM" "$(date -Is)" > "$OUT/smoke_ok.json"
  log "smoke phase OK"
fi
( pipeline "$OUT" 0 0 ) || stop "pipeline failed"
for d in "$R1_OUT" "$R2S2_OUT" "$R5_OUT" "$HEIMED"; do
  c="$(find "$d" -newer "$MARK" -type f | head -3)"
  [ -z "$c" ] || stop "files in $d changed during R6-1: $c"
done
log "R1, stage 2, R5 and HEI-MED folders unchanged"
[ -f "$OUT/r6_1_config_used.json" ] || cp "$CFG" "$OUT/r6_1_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r6_1_return_part*.zip >/dev/null 2>&1 && stop "r6_1_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r6_1_return" 18
echo "send back every r6_1_return_partNN.zip"
