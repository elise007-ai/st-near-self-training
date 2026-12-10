#!/usr/bin/env python3
"""explore_r1.py -- EXPLORATORY comparisons on the R1 return, NOT pre-registered (PREREG_R1 §6 holds the only
confirmatory tests). Per-image AP on IDRiD test and DDR test, seed mean per image, paired one-sided Wilcoxon
(unadjusted) and case bootstrap (2000, seed 12345) for every student arm against teacher and against ft-src.
Also the DDR-test mean of every arm. USAGE: python -I explore_r1.py <r1_out> <out dir>"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, out = sys.argv[1:3]
p_out = os.path.join(out, 'r1_exploratory.csv')
if os.path.exists(p_out):
    sys.exit(f'STOP: {p_out} exists')
TAGS = ['teacher', 'ft-src', 'st-none', 'st-size', 'st-sel', 'st-oracle']


def ap(tag, ds):
    D = pd.concat([pd.read_csv(os.path.join(src, 'metrics', f'{tag}_seed{s}_{ds}_test.csv'), dtype={'stem': str})
                   for s in (0, 1, 2)])
    return D.groupby(['lesion', 'stem']).ap.mean()


rows = []
for ds in ('idrid', 'ddr'):
    A = {t: ap(t, ds) for t in TAGS}
    for l in ('EX', 'HE', 'MA'):
        for a in TAGS[1:]:
            for b in ('teacher', 'ft-src'):
                if a == b:
                    continue
                j = pd.concat([A[a].loc[l], A[b].loc[l]], axis=1, keys=['a', 'b']).dropna()
                d = (j.a - j.b).to_numpy()
                nz = d[d != 0]
                p = float(wilcoxon(nz, alternative='greater').pvalue) if len(nz) else 1.0
                bs = d[np.random.default_rng(12345).integers(0, len(d), (2000, len(d)))].mean(1)
                rows.append(dict(ds=ds, lesion=l, a=a, b=b, n=len(d), mean_a=j.a.mean(), mean_b=j.b.mean(),
                                 mean_diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                                 p_greater_unadjusted=p))
R = pd.DataFrame(rows)
R.to_csv(p_out, index=False)
pd.set_option('display.width', 200)
print('EXPLORATORY, not pre-registered')
print(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
