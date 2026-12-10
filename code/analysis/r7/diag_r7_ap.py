#!/usr/bin/env python3
"""diag_r7_ap.py -- diagnostic only (not an analysis). Per HEI-MED test image holding EX, compares the per-image AP
in the inference table with AP recomputed from the returned 1001-bin histogram, and shows where each image's EX
positives and negatives sit (share in the top bin p >= 0.999, and in bins >= 0.99).
USAGE: python -I -B diag_r7_ap.py <r7_out> <r6_1_out> <package dir>"""
import os
import sys

import numpy as np
import pandas as pd

src, r6, pkg = sys.argv[1:4]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402

J = os.path.join
EXI = 2


def pfx(arm, s):
    if arm == 'st-near' and s <= 2:
        return J(r6, 'fundus', 'metrics', f'heimed_st-near_seed{s}_heimed_test')
    return J(src, 'fundus', 'metrics', f'heimed_{arm}_seed{s}_heimed_test')


rows = []
for arm in ('st-near', 'st-rand', 'st-mt'):
    for s in range(5):
        z = np.load(pfx(arm, s) + '.npz')
        t = pd.read_csv(pfx(arm, s) + '.csv', dtype={'stem': str})
        t = t[t.lesion == 'EX'].set_index('stem')
        for i, st in enumerate(str(x) for x in z['stems']):
            p, n = z['pos'][i, EXI].astype(float), z['neg'][i, EXI].astype(float)
            if p.sum() == 0:
                continue
            rows.append(dict(arm=arm, seed=s, stem=st, ap_table=float(t.loc[st, 'ap']), ap_hist=C.ap_hist(p, n),
                             n_pos=int(p.sum()), pos_top=p[1000] / p.sum(), neg_top=n[1000],
                             pos_99=p[990:].sum() / p.sum(), neg_99=int(n[990:].sum()), pmax=float(t.loc[st, 'pmax'])))
D = pd.DataFrame(rows)
D['diff'] = D.ap_table - D.ap_hist
pd.set_option('display.width', 200)
print('rows', len(D), '| |diff| > 0.01:', int((D['diff'].abs() > 0.01).sum()), '| > 0.1:', int((D['diff'].abs() > 0.1).sum()))
print('\nby arm and seed: mean diff, max |diff|')
print(D.groupby(['arm', 'seed'])['diff'].agg(['mean', lambda x: x.abs().max()]).to_string(float_format=lambda v: f'{v:.4f}'))
print('\nlargest 12 |diff|:')
print(D.reindex(D['diff'].abs().sort_values(ascending=False).index).head(12).to_string(index=False,
      float_format=lambda v: f'{v:.4f}'))
print('\ncorrelation of |diff| with pos share in the top bin:', round(float(np.corrcoef(D['diff'].abs(), D.pos_top)[0, 1]), 3))
