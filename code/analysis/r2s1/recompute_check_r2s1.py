#!/usr/bin/env python3
"""recompute_check_r2s1.py -- the check-pseudo-label recomputation of analyse_r2s1.py §3, for ONE check image, in its
own process (the full analysis does not fit in this machine's free memory). Uses the shipped r1_core and r2s1_pseudo
unchanged: prob = C.dequant(dump), mine = P.build(prob, arm, ops from the return's ops_s1.json, band_lo from the
return's config), compared byte for byte with the returned check pseudo-label. Writes <res dir>/seed<s>_<stem>.json,
never overwriting.
USAGE: python -I recompute_check_r2s1.py <r2s1_out> <shipped package dir> <seed> <stem> <res dir>"""
import json
import os
import sys

src, pkg, seed, stem, res = sys.argv[1:6]
sys.path.insert(0, pkg)
import numpy as np  # noqa: E402
import r1_core as C  # noqa: E402
import r2s1_pseudo as P  # noqa: E402

os.makedirs(res, exist_ok=True)
outp = os.path.join(res, f'seed{seed}_{stem}.json')
if os.path.exists(outp):
    sys.exit(f'STOP: {outp} exists')
ops = json.load(open(os.path.join(src, 'ops_s1.json')))['ops']
lo = json.load(open(os.path.join(src, 'r2s1_config_used.json')))['band_lo']
ck = os.path.join(src, 'check', f'seed{seed}')
prob = C.dequant(C.read_png(os.path.join(ck, 'prob', stem + '.png')))
r = dict(seed=int(seed), stem=stem)
for arm in ('band', 'acp'):
    got = C.read_png(os.path.join(ck, arm, stem + '.png'))
    mine, _ = P.build(prob, arm, ops, lo[arm])
    r[arm] = bool(np.array_equal(got, mine))
with open(outp, 'x') as f:
    json.dump(r, f)
print(f'seed {seed} {stem}: band {r["band"]}, acp {r["acp"]}')
