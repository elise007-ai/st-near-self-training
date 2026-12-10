#!/usr/bin/env python3
"""recompute_check_r4.py -- for ONE check image of an R4 return, in its own process (this machine has little free
memory): recompute the fundus mask, the residuals and both candidate masks from the returned image with the shipped
r4_core and the returned thresholds; recompute both arms' pseudo-labels for every seed from the returned teacher
dumps; compare everything byte for byte with the returned files; recompute the coverage / cost counts per (arm,
seed, lesion). Writes <res dir>/<stem>.json, never overwriting. No pandas.
USAGE: python -I recompute_check_r4.py <r4_out> <shipped package dir> <stem> <res dir>"""
import json
import os
import sys

src, pkg, stem, res = sys.argv[1:5]
sys.path.insert(0, pkg)
import numpy as np  # noqa: E402
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402

os.makedirs(res, exist_ok=True)
outp = os.path.join(res, f'{stem}.json')
if os.path.exists(outp):
    sys.exit(f'STOP: {outp} exists')
th = json.load(open(os.path.join(src, 'thresholds_r4.json')))
seeds = [int(s) for s in json.load(open(os.path.join(src, 'r4_config_used.json')))['seeds']]
d = os.path.join(src, 'check', stem)
img = C.read_png(os.path.join(d, 'img.png'))
lab = C.read_png(os.path.join(d, 'lab.png'))
fundus = R.fundus_mask(img)
rb, rd = R.residuals(img, fundus)
bright, dark = R.masks(rb, rd, th['t_bright'], th['t_dark'])
r = dict(stem=stem, masks_equal={}, pseudo_equal={}, counts={})
for nm, m in (('fundus', fundus), ('bright', bright), ('dark', dark)):
    r['masks_equal'][nm] = bool(np.array_equal(C.read_png(os.path.join(d, nm + '.png')) > 0, m))
any_les = (lab & 0x0F) > 0
for s in seeds:
    q = C.read_png(os.path.join(d, f'teacher_seed{s}.png'))
    for arm in R.ARMS:
        mine = R.build(q, arm, bright, dark)
        got = C.read_png(os.path.join(d, f'{arm}_seed{s}.png'))
        r['pseudo_equal'][f'{arm}_seed{s}'] = bool(np.array_equal(mine, got))
        for i, l in enumerate(R.LESIONS):
            ign = R.ignore_set(q[..., i], arm, R.mask_for(i, bright, dark))
            r['counts'][f'{arm}|{s}|{l}'] = R.counts(q[..., i], C.bit(lab, i), ign, fundus, any_les)
with open(outp, 'x') as f:
    json.dump(r, f)
print(f'{stem}: masks {r["masks_equal"]}, pseudo all equal {all(r["pseudo_equal"].values())}')
