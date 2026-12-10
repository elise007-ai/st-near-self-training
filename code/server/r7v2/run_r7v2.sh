#!/usr/bin/env bash
# run_r7v2.sh -- Chapter 3, R7-V2 (PREREG/PREREG_R7V2.md). GPU, inference only. Re-runs the IDRiD-test and e-ophtha-test
# inference of the 115 pinned runs behind the returned AP tables and returns the exact inputs of the per-image AP
# (EX and HE), so the AP endpoints of R1, stage 0, stage 1, R4, stage 2 and R5 can be recomputed off the server.
# Reads, never writes: r1_out, r2s0_out, r2s1_out, r2s2_out, r4_out, r5_1_out, r6_1_out, r7_out (checked unchanged).
# USE (in code_1, next to those folders):  bash r7v2_pkg/run_r7v2.sh
#     GPUS="0 1"; PER_GPU=2 (1 if a job runs out of memory, then rerun); DRY=1 checks inputs and prints the plan
# Reruns skip finished runs. A failing run stops every worker after its current run.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; CODE1="${CODE1:-$(pwd)}"
OUT="${OUT:-$CODE1/r7v2_out}"; CFG="$H/r7v2_config.json"; FCFG="$H/r1_config.json"
GPUS="${GPUS:-0 1}"; PER_GPU="${PER_GPU:-2}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[r7v2] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1" | tr -d '\r'; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1" | tr -d '\r'; }
[ "${R7V_TEST:-0}" = 1 ] && echo "[r7v2] TEST MODE: SYNTHETIC model, no torch. Outputs are SYNTHETIC."

# ---------- check ----------
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r5_core.py r6_core.py r1_torch_s6.py r1_config.json pack_s62h.py; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
"$PY" "$H/r7v_imports.py" "$H" || stop "package import closure check failed"
PREP="$CODE1/$(cfg "c['prep_out']")"
[ -f "$PREP/prep_index.csv" ] || stop "$PREP/prep_index.csv missing (run from code_1, or set CODE1)"
"$PY" - "$CFG" "$CODE1" <<'EOF' || stop "a run folder or its done.json is missing (see above)"
import json, os, sys
c = json.load(open(sys.argv[1]))
miss = [r['run'] for r in c['runs'] if not os.path.isfile(os.path.join(sys.argv[2], r['run'], 'done.json'))]
for m in miss[:10]:
    print('  missing:', m)
sys.exit(1 if miss else 0)
EOF
N="$(cfg "len(c['runs'])")"
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
case "$PER_GPU" in 1|2) ;; *) stop "PER_GPU must be 1 or 2";; esac
if [ "${R7V_TEST:-0}" != 1 ]; then
  "$PY" -c "import torch, torchvision" || stop "torch and torchvision are needed (conda env s2bc)"
  "$PY" -c "import sys; sys.path.insert(0, sys.argv[1]); import r1_torch_s6, r7v2_fine" "$H" \
      || stop "the pinned trainer or r7v2_fine.py does not import"
  ng="$("$PY" -c "import torch; print(torch.cuda.device_count())" | tr -d '\r')"
  for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
fi
if [ "$DRY" = 1 ]; then
  echo "[dry] inputs and package OK. $N runs ($(cfg "sum(r['arch'] == 'deeplab' for r in c['runs'])") DeepLabV3), IDRiD test and e-ophtha test from $PREP; GPUs $GPUS x $PER_GPU; output $OUT"
  echo "  each run: checkpoint checked against done.json and the pin, arch checked; inference; exact AP inputs (EX, HE)"
  echo "  then: inputs checked unchanged; pack r7v2_return_partNN.zip"
  exit 0
fi

mkdir -p "$OUT"
exec > >(tee -a "$OUT/r7v2_console.txt") 2>&1
log "start; package $H; code_1 $CODE1 (inputs read only); output $OUT; $N runs; GPUs $GPUS x $PER_GPU"
MARK="$OUT/.inputs_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
CL="$OUT/.claims_$(date +%s)_$$"; mkdir "$CL" || stop "cannot make $CL"
"$PY" -c "
import json, sys
c = json.load(open(sys.argv[1]))
for r in c['runs']:
    print(r['id'], r['ds'], r['seed'], r['run'], r['ckpt_sha256'], r['arch'])" "$CFG" | tr -d '\r' > "$OUT/.runlist.txt"

worker(){ # $1 gpu, $2 lane
  local G="$1" LN="$2" i rid ds seed rel pin arch
  export CUDA_VISIBLE_DEVICES="$G"
  i=0
  while read -r rid ds seed rel pin arch; do
    i=$((i + 1))
    [ -e "$CL/FAILED" ] && { log "gpu $G.$LN: another worker failed; stopping"; return 1; }
    mkdir "$CL/$i" 2>/dev/null || continue
    if ! "$PY" "$H/r7v2_fine.py" "$OUT" "$FCFG" "$PREP" "$CODE1/$rel" "$rid" "$ds" "$seed" "$pin" "$arch"; then
      touch "$CL/FAILED"; log "gpu $G.$LN: $rid FAILED (if out of memory: rerun with PER_GPU=1)"; return 1
    fi
  done < "$OUT/.runlist.txt"
}
pids=()
for g in $GPUS; do for ln in $(seq 1 "$PER_GPU"); do
  ( worker "$g" "$ln" ) 2>&1 | sed -u "s/^/[gpu$g.$ln] /" & pids+=($!)
done; done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ "$rc" = 0 ] && [ ! -e "$CL/FAILED" ] || stop "a worker failed; see the [gpuN.L] lines above"
while read -r rid _; do [ -f "$OUT/fine/$rid.json" ] || stop "$OUT/fine/$rid.json missing"; done < "$OUT/.runlist.txt"
for d in $(cfg "' '.join(c['input_roots'])"); do
  [ -d "$CODE1/$d" ] || continue
  c="$(find "$CODE1/$d" -newer "$MARK" -type f 2>/dev/null | head -3)"
  [ -z "$c" ] || stop "files in $CODE1/$d changed during R7-V2: $c"
done
log "input folders unchanged"
[ -f "$OUT/r7v2_config_used.json" ] || cp "$CFG" "$OUT/r7v2_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls r7v2_return_part*.zip >/dev/null 2>&1 && stop "r7v2_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/r7v2_return" 18
echo "send back every r7v2_return_partNN.zip"
