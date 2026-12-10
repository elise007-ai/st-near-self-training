#!/usr/bin/env python3
"""describe_r2s3_consistency.py -- DESCRIPTIVE, written after the S3-1 result was read (not pre-registered). From the
returned score tables: per seed, the vendorB test mean of st-posonly - st-none (per-case score as the confirmatory
analysis: mean over 3 structures per slice, mean over the case's slices); the number of the 25 cases where the
seed-mean difference is below 0 and below -0.01; the vendorB test background share of the image per slice (how much
of each image st-posonly's pseudo-labels leave unsupervised). Writes nothing but its own CSV.
USAGE: python -I describe_r2s3_consistency.py <r2s3_out> <out csv>"""
import os
import sys

import pandas as pd

src, outcsv = sys.argv[1:3]
if os.path.exists(outcsv):
    sys.exit(f'STOP: {outcsv} exists')
seeds = (0, 1, 2)


def per_case(t, s, col):
    x = pd.read_csv(os.path.join(src, 'scores', f'{t}_seed{s}_target_test.csv'), dtype={'stem': str, 'case': str})
    return x.groupby(['case', 'stem'])[col].mean().groupby('case').mean()


rows = []
for col in ('dice', 'nsd5'):
    ds = {s: per_case('st-posonly', s, col) - per_case('st-none', s, col) for s in seeds}
    for s in seeds:
        rows.append(dict(metric=col, seed=s, mean_diff=float(ds[s].mean()), cases_below_0=int((ds[s] < 0).sum()),
                         cases_below_minus_delta=int((ds[s] < -0.01).sum()), n_cases=len(ds[s])))
    m = pd.concat(ds, axis=1).mean(1)
    rows.append(dict(metric=col, seed='mean', mean_diff=float(m.mean()), cases_below_0=int((m < 0).sum()),
                     cases_below_minus_delta=int((m < -0.01).sum()), n_cases=len(m)))
R = pd.DataFrame(rows)
x = pd.read_csv(os.path.join(src, 'scores', 'teacher_seed0_target_test.csv'), dtype={'stem': str})
fg = x.groupby('stem').gt_area.sum()
side = 288 * 288
print(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print(f'\nvendorB test: foreground (3 structures) share of the 288 x 288 image per slice: median {fg.median() / side:.4f}, '
      f'max {fg.max() / side:.4f}')
R.to_csv(outcsv, index=False)
