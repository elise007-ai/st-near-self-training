#!/usr/bin/env python3
"""r7_teacher_gate.py -- Chapter 3, R7 (PREREG/PREREG_R7.md §9). CPU. Records whether a new seed-3 or seed-4 teacher
counts as valid: it must reach the existing teachers' range minus 0.05:
  fundus  pooled EX AP on DDR valid (the infer record <metrics>.json, field pooled_ap.EX) >= fundus_teacher_min_ex_ap
  mnms    best_val_score in the teacher's done.json (mean pooled AP over the 3 structures on source validation)
          >= mnms_teacher_min_score
The result never stops the run: §9 says a failed teacher's runs are reported but excluded from the 5-seed analysis.
Writes <out json> (never overwriting) with valid, value, threshold and the checkpoint sha256.
USAGE: python3 r7_teacher_gate.py <out json> <config> fundus|mnms <infer json or done.json> <seed>"""
import json
import math
import os
import sys

p, cfgp, kind, src, seed = sys.argv[1:6]
if os.path.exists(p):
    print(f'  skip teacher gate {kind} seed {seed} (done)')
    sys.exit(0)
cfg = json.load(open(cfgp))
d = json.load(open(src))
if kind == 'fundus':
    v, thr = float(d['pooled_ap']['EX']), float(cfg['fundus_teacher_min_ex_ap'])
    if d.get('ds') != 'ddr' or d.get('split') != 'valid':
        sys.exit(f'STOP: {src} is not a DDR-valid record')
elif kind == 'mnms':
    v, thr = float(d['best_val_score']), float(cfg['mnms_teacher_min_score'])
else:
    sys.exit(f'STOP: unknown kind {kind}')
ok = bool(math.isfinite(v) and v >= thr)
with open(p, 'x') as f:
    json.dump(dict(kind=kind, seed=int(seed), value=v, threshold=thr, valid=ok, source=os.path.abspath(src),
                   ckpt_sha256=d.get('ckpt_sha256')), f, indent=1)
print(f'[teacher gate] {kind} seed {seed}: {v:.4f} vs {thr} -> {"VALID" if ok else "NOT VALID (runs kept, excluded from 5-seed analysis)"}')
