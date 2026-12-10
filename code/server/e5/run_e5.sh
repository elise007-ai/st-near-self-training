#!/usr/bin/env bash
# run_e5.sh -- E5 (PREREG/PREREG_E5.md). GPU, well under one hour. Re-runs HEI-MED test inference of the 40 pinned
# runs (8 arms x 5 seeds) in FULL PRECISION and returns the exact inputs of the per-image AP, so the R6 and R7 AP
# endpoints can be recomputed off the server under float32 and compared with the fp16 values already in the ledger.
# No training. Reads, never writes: r1_out, r6_1_out, r7_out (checked unchanged afterwards).
# USE (in code_1, next to r1_out, r6_1_out, r7_out):  bash e5_pkg/run_e5.sh
#     GPUS="0 1"; PER_GPU=2 (1 if a job runs out of memory, then rerun); DRY=1 checks inputs and prints the plan
# Reruns skip finished runs. A failing run stops every worker after its current run.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; CODE1="${CODE1:-$(pwd)}"
OUT="${OUT:-$CODE1/e5_out}"; CFG="$H/e5_config.json"; FCFG="$H/r1_config.json"
GPUS="${GPUS:-0 1}"; PER_GPU="${PER_GPU:-2}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[e5] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }
[ "${E5_TEST:-0}" = 1 ] && echo "[e5] TEST MODE: SYNTHETIC model, no torch. Outputs are SYNTHETIC."

# ---------- check ----------
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r5_core.py r6_core.py r1_torch_s6.py r1_config.json pack_s62h.py; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
"$PY" "$H/e5_imports.py" "$H" || stop "package import closure check failed"
PREP="$CODE1/$(cfg "c['prep_out']")"
[ -f "$PREP/prep_index.csv" ] || stop "$PREP/prep_index.csv missing (run from code_1, or set CODE1)"
N="$(cfg "len(c['runs'])")"
for i in $(seq 0 $((N - 1))); do
  r="$CODE1/$(cfg "c['runs'][$i]['run']")"
  [ -f "$r/done.json" ] || stop "$r/done.json missing"
done
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
case "$PER_GPU" in 1|2) ;; *) stop "PER_GPU must be 1 or 2";; esac
if [ "${E5_TEST:-0}" != 1 ]; then
  "$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"
  "$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import r1_torch_s6, e5_fine" "$H" \
      || stop "the pinned trainer or e5_fine.py does not import"
  ng="$("$PY" -c "import torch; print(torch.cuda.device_count())" | tr -d '\r')"
  for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
fi
if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. $N runs (8 arms x 5 seeds), HEI-MED test from $PREP; GPUs $GPUS x $PER_GPU; output $OUT"
  echo "  each run: checkpoint checked against done.json and the pin; every model parameter checked float32"
  echo "            (PREREG_E5 gate 2); inference with amp OFF; exact AP inputs per image holding EX"
  echo "  then: inputs checked unchanged; pack e5_return_partNN.zip"
  exit 0
fi

mkdir -p "$OUT"
exec > >(tee -a "$OUT/e5_console.txt") 2>&1
log "start; package $H; code_1 $CODE1 (inputs read only); output $OUT; GPUs $GPUS x $PER_GPU; FULL PRECISION (amp off)"
MARK="$OUT/.inputs_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
CL="$OUT/.claims_$(date +%s)_$$"; mkdir "$CL" || stop "cannot make $CL"

worker(){ # $1 gpu, $2 lane
  local G="$1" LN="$2" i tag seed r pin
  export CUDA_VISIBLE_DEVICES="$G"
  for i in $(seq 0 $((N - 1))); do
    [ -e "$CL/FAILED" ] && { log "gpu $G.$LN: another worker failed; stopping"; return 1; }
    mkdir "$CL/$i" 2>/dev/null || continue
    tag="$(cfg "c['runs'][$i]['tag']")"; seed="$(cfg "c['runs'][$i]['seed']")"
    r="$CODE1/$(cfg "c['runs'][$i]['run']")"; pin="$(cfg "c['runs'][$i]['ckpt_sha256']")"
    if ! "$PY" "$H/e5_fine.py" "$OUT" "$FCFG" "$PREP" "$r" "$tag" "$seed" "$pin"; then
      touch "$CL/FAILED"; log "gpu $G.$LN: $tag seed $seed FAILED (if out of memory: rerun with PER_GPU=1)"; return 1
    fi
  done
}
pids=()
for g in $GPUS; do for ln in $(seq 1 "$PER_GPU"); do
  ( worker "$g" "$ln" ) 2>&1 | sed -u "s/^/[gpu$g.$ln] /" & pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ "$rc" = 0 ] && [ ! -e "$CL/FAILED" ] || stop "a worker failed; see the [gpuN.L] lines above"
for i in $(seq 0 $((N - 1))); do
  f="$OUT/fine/$(cfg "c['runs'][$i]['tag']")_seed$(cfg "c['runs'][$i]['seed']").json"
  [ -f "$f" ] || stop "$f missing"
done
for d in $(cfg "' '.join(c['input_roots'])"); do
  c="$(find "$CODE1/$d" -newer "$MARK" -type f 2>/dev/null | head -3)"
  [ -z "$c" ] || stop "files in $CODE1/$d changed during E5: $c"
done
log "r1_out, r6_1_out and r7_out unchanged"
[ -f "$OUT/e5_config_used.json" ] || cp "$CFG" "$OUT/e5_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls e5_return_part*.zip >/dev/null 2>&1 && stop "e5_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/e5_return" 18
echo "send back every e5_return_partNN.zip"
