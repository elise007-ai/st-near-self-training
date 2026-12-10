#!/usr/bin/env python3
"""sens_r7_hist_ap.py -- SENSITIVITY, not a pre-registered analysis. The locked endpoint is per-image EX AP computed
on the raw probabilities (r1_core.ap_exact, in the inference tables); it cannot be recomputed from the returned
files. This script recomputes the HEI-MED comparisons at the resolution the return allows (1001-bin histograms,
r1_core.ap_hist, each bin one tie group), and reports where the EX pixels sit (p < 0.001 = bin 0, p < 0.01).
Same statistics as the confirmatory analysis (one-sided Wilcoxon, zero values dropped; image bootstrap, 2000
resamples, seed 12345). No Holm; nothing here is decided.
USAGE: python -I -B sens_r7_hist_ap.py <r7_out> <r6_1_out> <package dir> <out csv>"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, r6, pkg, outp = sys.argv[1:5]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402

J = os.path.join
EXI = 2


def pfx(arm, s):
    if s <= 2:
        if arm == 'teacher':
            return J(r6, 'fundus', 'metrics', f'teacher_seed{s}_heimed_test')
        if arm in ('st-near', 'st-none', 'st-b1', 'st-b2', 'st-b3'):
            return J(r6, 'fundus', 'metrics', f'heimed_{arm}_seed{s}_heimed_test')
        return J(src, 'fundus', 'metrics', f'heimed_{arm}_seed{s}_heimed_test')
    if arm == 'teacher':
        return J(src, 'fundus', 'metrics', f'teacher_seed{s}_heimed_test')
    return J(src, 'fundus', 'metrics', f'heimed_{arm}_seed{s}_heimed_test')


ARMS = ('teacher', 'st-none', 'st-near', 'st-rand', 'st-mt', 'st-b1', 'st-b2', 'st-b3')
APX, APH, LOW = {}, {}, []
for arm in ARMS:
    cx, ch = [], []
    for s in range(5):
        z = np.load(pfx(arm, s) + '.npz')
        stems = [str(x) for x in z['stems']]
        t = pd.read_csv(pfx(arm, s) + '.csv', dtype={'stem': str})
        t = t[t.lesion == 'EX'].set_index('stem')['ap']
        h = []
        for i, st in enumerate(stems):
            p, n = z['pos'][i, EXI].astype(float), z['neg'][i, EXI].astype(float)
            h.append(C.ap_hist(p, n))
            if p.sum() > 0:
                LOW.append(dict(arm=arm, seed=s, stem=st, pos_lt_0001=p[0] / p.sum(), pos_lt_001=p[:10].sum() / p.sum(),
                                neg_lt_0001=n[0] / n.sum()))
        ch.append(pd.Series(h, index=stems, name=s))
        cx.append(t.rename(s))
    APX[arm] = pd.concat(cx, axis=1).mean(1).dropna()
    APH[arm] = pd.concat(ch, axis=1).mean(1).dropna()


def paired(a, b):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(12345).integers(0, len(d), (2000, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return len(d), float(d.mean()), float(lo), float(hi), p


rows = []
for nm, b in (('H-R7a', 'st-rand'), ('H-R7b', 'st-mt'), ('H-R6a', 'teacher'), ('H-R6b', 'st-none'),
              ('H-R6c', 'st-b1'), ('H-R6d', 'st-b2'), ('H-R6e', 'st-b3')):
    for res, D in (('exact (locked endpoint, server tables)', APX), ('1001-bin histogram (returned files)', APH)):
        n, m, lo, hi, p = paired(D['st-near'], D[b])
        rows.append(dict(test=nm, b=b, resolution=res, n=n, near=float(D['st-near'].mean()), other=float(D[b].mean()),
                         diff=m, ci_lo=lo, ci_hi=hi, p_one_sided=p))
T = pd.DataFrame(rows)
T.to_csv(outp, index=False)
pd.set_option('display.width', 220)
print('SENSITIVITY (five seeds, HEI-MED test, 28 images holding EX; no Holm, nothing decided)')
print(T.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
L = pd.DataFrame(LOW)
print('\nshare of EX pixels below p 0.001 and 0.01 (mean over images holding EX and seeds)')
print(L.groupby('arm')[['pos_lt_0001', 'pos_lt_001', 'neg_lt_0001']].mean().to_string(float_format=lambda v: f'{v:.4f}'))
