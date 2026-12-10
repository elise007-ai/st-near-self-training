#!/usr/bin/env python3
"""threshold_curve_posthoc.py -- DESCRIPTIVE, POST-HOC (written after the S3-1 result was read; never a basis for a
claim, only for designing a fix to be tested on fresh data). From the returned per-slice pooled-AP histograms
(metrics/<tag>_seed<s>_<split>.npz: pos / neg counts per bin floor(1000 p), channels 0..2 = structures 1..3):
  Dice at threshold t for t in 0.30..0.95 is exact from the bins (p >= t <=> bin >= 1000 t for t on the 0.001 grid);
  per slice the mean over 3 structures (empty in both = 1), per case the mean over its slices, then the seed mean;
  predicted / true foreground area over all slices.
Self-check: at t = 0.5 the Dice must equal the returned score tables (pinned metric_family) for every slice.
USAGE: python -I threshold_curve_posthoc.py <r2s3_out> <out csv>"""
import os
import sys

import numpy as np
import pandas as pd

src, outcsv = sys.argv[1:3]
if os.path.exists(outcsv):
    sys.exit(f'STOP: {outcsv} exists')
SEEDS, TAGS = (0, 1, 2), ('teacher', 'st-none', 'st-posonly')
TS = [round(t, 3) for t in np.arange(0.30, 0.951, 0.05)]


def dice_at(pos, neg, t):
    b = int(round(t * 1000))
    tp = pos[..., b:].sum(-1)
    fp = neg[..., b:].sum(-1)
    fn = pos[..., :b].sum(-1)
    den = 2 * tp + fp + fn
    return np.where(den == 0, 1.0, 2 * tp / np.maximum(den, 1)), (tp + fp), (tp + fn)


rows, worst = [], 0.0
for sp in ('target_test', 'source_test'):
    for t_ in TAGS:
        per = {t: [] for t in TS}
        area = {t: [0, 0] for t in TS}
        for s in SEEDS:
            z = np.load(os.path.join(src, 'metrics', f'{t_}_seed{s}_{sp}.npz'))
            stems = [str(x) for x in z['stems']]
            pos, neg = z['pos'][:, :3].astype(np.int64), z['neg'][:, :3].astype(np.int64)
            sc = pd.read_csv(os.path.join(src, 'scores', f'{t_}_seed{s}_{sp}.csv'), dtype={'stem': str, 'case': str})
            case = sc.drop_duplicates('stem').set_index('stem').case
            for t in TS:
                d, pa, ga = dice_at(pos, neg, t)
                if t == 0.5:
                    ref = sc.pivot(index='stem', columns='structure', values='dice').loc[stems].to_numpy()
                    worst = max(worst, float(np.abs(ref - d).max()))
                sl = pd.Series(d.mean(1), index=stems)
                per[t].append(sl.groupby(case.loc[stems].to_numpy()).mean())
                area[t][0] += int(pa.sum())
                area[t][1] += int(ga.sum())
        for t in TS:
            rows.append(dict(split=sp, arm=t_, t=t, dice=float(pd.concat(per[t], axis=1).mean(1).mean()),
                             area_ratio=area[t][0] / area[t][1]))
R = pd.DataFrame(rows)
print(f'self-check at t = 0.5: max |Dice from bins - Dice from metric_family| = {worst:.2e}')
if worst > 1e-9:
    sys.exit('STOP: bin Dice does not reproduce the returned scores')
for sp in ('target_test', 'source_test'):
    print(f'\n{sp}: case-mean Dice (3 structures) and area ratio by threshold')
    print(R[R.split == sp].pivot(index='t', columns='arm', values='dice').round(4).join(
        R[R.split == sp].pivot(index='t', columns='arm', values='area_ratio').round(3), rsuffix='_area').to_string())
R.to_csv(outcsv, index=False)
