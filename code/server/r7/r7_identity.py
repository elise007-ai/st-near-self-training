#!/usr/bin/env python3
"""r7_identity.py -- Chapter 3, R7 identity run (CLAUDE.md: a patched copy must be shown to behave as the original).
Compares the train logs of two short student runs on the same inputs and seed: the pinned original trainer
(r1_torch_s6.py) and the R7 copy (r1_torch_s7.py) with R7_MT unset. Passes if both logged the same iterations and
every logged loss agrees within the relative tolerance (config identity_rel_tol; a small tolerance because cuDNN
kernels are not bitwise deterministic across runs). Writes identity.json (never overwriting); exits non-zero on
failure, which stops the run before any R7 training.
USAGE: python3 r7_identity.py <out json> <config> <run dir s6> <run dir s7>"""
import json
import os
import sys

import pandas as pd

p, cfgp, r6, r7 = sys.argv[1:5]
if os.path.exists(p):
    print('  skip identity (done)')
    sys.exit(0 if json.load(open(p))['ok'] else 1)
tol = float(json.load(open(cfgp))['identity_rel_tol'])
a = pd.read_csv(os.path.join(r6, 'train_log.csv'))
b = pd.read_csv(os.path.join(r7, 'train_log.csv'))
d6, d7 = (json.load(open(os.path.join(r, 'done.json'))) for r in (r6, r7))
same_it = list(a['it']) == list(b['it'])
rel = [abs(x - y) / max(1e-8, abs(x)) for x, y in zip(a['loss'], b['loss'])] if same_it else []
ok = bool(same_it and rel and max(rel) <= tol and d7.get('mt') is False and d6['iters'] == d7['iters']
          and d6['n_pseudo_per_batch'] == d7['n_pseudo_per_batch'] and d6['torch_seed'] == d7['torch_seed'])
res = dict(ok=ok, tol=tol, iterations=list(map(int, a['it'])), loss_s6=list(map(float, a['loss'])),
           loss_s7=list(map(float, b['loss'])) if same_it else None, max_rel_diff=max(rel) if rel else None,
           s7_mt=d7.get('mt'), iters=[d6['iters'], d7['iters']], n_pseudo_per_batch=[d6['n_pseudo_per_batch'],
                                                                                   d7['n_pseudo_per_batch']])
with open(p, 'x') as f:
    json.dump(res, f, indent=1)
print(f'[identity] s6 vs s7 (R7_MT unset): {"OK" if ok else "FAIL"}; max relative loss difference {res["max_rel_diff"]}')
sys.exit(0 if ok else 1)
