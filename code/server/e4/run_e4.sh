#!/usr/bin/env bash
# run_e4.sh -- E4 of the thesis (PREREG_E4 and amendment A1): st-near against st-none on ISIC 2017, 3 seeds.
# USE (python env s2bc, in the folder that should hold e4_out):  ISIC=/path/to/ISIC2017 bash e4_pkg/run_e4.sh
#   DRY=1 checks the inputs, counts the roles, checks the gates, prints the plan and starts nothing (writes nothing);
#   GPUS="0 1" (default); SEEDS="0 1 2"; OUT=... moves the output.
# Reads, never writes, the ISIC folder (checked unchanged afterwards). Reruns skip finished jobs; a partial step stops.
set -uo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; PY="${PY:-python3}"; DRY="${DRY:-0}"; WORKERS="${WORKERS:-8}"
OUT="${OUT:-$(pwd)/e4_out}"; CFG="$H/e4_config.json"; MCFG="$H/e4_torch_config.json"
TPY="$H/r1_torch_s3.py"; SEEDS="${SEEDS:-0 1 2}"; GPUS="${GPUS:-0 1}"; POLL="${POLL:-30}"
stop(){ echo "STOP: $*"; exit 1; }
log(){ echo "[e4] $(date -Is) $*"; }
run(){ "$@" || stop "failed: $*"; }
cfg(){ "$PY" -c "import json,sys; c=json.load(open(sys.argv[1])); print(eval(sys.argv[2], {}, {'c': c}))" "$CFG" "$1"; }
filesha(){ "$PY" -c "import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb'); [h.update(b) for b in iter(lambda: f.read(1<<20), b'')]; print(h.hexdigest())" "$1"; }

[ -n "${ISIC:-}" ] && [ -d "$ISIC" ] || stop "set ISIC to the ISIC2017 folder that holds melanoma, seborrheic_keratosis and nevus"
for d in melanoma seborrheic_keratosis nevus; do [ -d "$ISIC/$d" ] || stop "$ISIC/$d missing"; done
[ -f "$H/MANIFEST.sha256" ] || stop "missing $H/MANIFEST.sha256 (unpack the whole zip)"
( cd "$H" && sha256sum -c --quiet MANIFEST.sha256 ) || stop "package files changed (MANIFEST.sha256)"
"$PY" -c "import numpy, scipy, PIL, pandas" || stop "numpy, scipy, Pillow and pandas are needed"
for f in r1_core.py r4_core.py r5_core.py metric_family.py pack_s62h.py r1_torch_s3.py; do
  [ "$(filesha "$H/$f")" = "$(cfg "c['pins']['$f']")" ] || stop "$f does not match its pin"
done
for g in $GPUS; do case "$g" in ''|*[!0-9]*) stop "GPUS must be GPU numbers, got '$GPUS'";; esac; done
"$PY" -c "import torch" || stop "torch is needed (conda env s2bc)"
ng="$("$PY" -c "import torch; print(torch.cuda.device_count())")"
for g in $GPUS; do [ "$g" -lt "$ng" ] || stop "GPU $g requested, only $ng visible"; done
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv || true

if [ "$DRY" = 1 ]; then
  run "$PY" "$H/e4_isic_prep.py" "$OUT" "$ISIC" "$CFG" "$MCFG" --plan
  echo "[dry] inputs, roles, gates and package OK. f* = $(cfg "c['f_star']"). Plan (seeds $SEEDS, GPUs $GPUS, output $OUT):"
  echo "  1 smoke: 4 images per role, seed 0, every job type at 20 iterations (temp folder)"
  echo "  2 prep: ISIC roles by the rule of PREREG_E4 section 3; the gates stop the run before any training"
  echo "  3 jobs: 3 teachers on nevus, then st-none, st-near and st-posonly students per seed"
  echo "  4 score with the pinned metric_family; ISIC folder checked unchanged; pack"
  echo "  about 2.5 GPU hours in all; about 2 hours of wall time on two GPUs"
  exit 0
fi

. "$H/e4_jobs.sh"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/e4_console.txt") 2>&1
log "start; package $H; ISIC $ISIC (read only); output $OUT; seeds $SEEDS; GPUs $GPUS"
MARK="$OUT/.inputs_unchanged_since"; [ -f "$MARK" ] || touch "$MARK"
if [ ! -f "$OUT/smoke_ok.txt" ]; then
  SM="$(mktemp -d "${TMPDIR:-/tmp}/e4_smoke.XXXXXX")"
  log "smoke phase in $SM"
  ( pipeline "$SM" 4 1 ) || stop "smoke phase failed; see the lines above"
  echo "smoke ok $SM $(date -Is)" > "$OUT/smoke_ok.txt"
  log "smoke phase OK"
fi
( pipeline "$OUT" 0 0 ) || stop "pipeline failed"
c="$(find "$ISIC" -newer "$MARK" -type f | head -3)"
[ -z "$c" ] || stop "files in $ISIC changed during E4: $c"
log "ISIC folder unchanged"
[ -f "$OUT/e4_config_used.json" ] || cp "$CFG" "$OUT/e4_config_used.json"
[ -f "$OUT/package_MANIFEST.sha256" ] || cp "$H/MANIFEST.sha256" "$OUT/package_MANIFEST.sha256"
ls e4_return_part*.zip > /dev/null 2>&1 && stop "e4_return_part*.zip exist in $(pwd); move them aside to pack again"
log "pack"
run "$PY" "$H/pack_s62h.py" "$OUT" "$(pwd)/e4_return" 18
echo "send back every e4_return_partNN.zip"
