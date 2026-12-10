#!/usr/bin/env python3
"""ch_selftraining_band_ap.py -- thesis check for section N.10 (not a pre-registered analysis; decides nothing).

Reads the R7-V return: per HEI-MED test image holding EX, the distinct EX probability values in descending order with
exudate (pos) and other (neg) pixel counts at each; 8 arms x 5 seeds. In that return, consecutive values without
exudate pixels were merged into one row whose value is the run's largest (r7v_fine.compact). Exact AP is unchanged
by the merge, but a coarsened AP is not always: a merged run may straddle a coarsening boundary.

Variants (each re-ties the values by a key, then AP over tie groups):
  exact   : no change (equals the server's ap_exact; R7-V V1).
  band    : all p < 0.001 one tie group, exact above.   Exact from the return (see below).
  band01  : all p < 0.01 one tie group, exact above.    Exact from the return.
  tie_top : all p >= 0.999 one tie group, exact below.  Bounded.
  hist    : every value floored to its 1001-bin bin floor(1000 p) (the returned histograms). Bounded.
Bounds: a merged run (pos = 0) holds values in (v_next, v_run]. Moving other pixels down the ranking never lowers AP,
so keying the run at v_run gives a lower bound and keying it at v_next an upper bound. For band and band01 the two
agree exactly: a run straddling the boundary ends before the next exudate group, and the low tie group's
cumulative precision counts it either way (checked: lo == hi).
Paired st-near comparisons: seed mean per image; one-sided Wilcoxon, zeros dropped; image bootstrap of the mean,
2000 resamples, seed 12345. Also per arm: EX share with p >= 0.999 and with p < 0.001 (exact: exudate rows are
never merged).
USAGE: python -I -B ch_selftraining_band_ap.py <r7v_out dir> <out csv>   (out csv must not exist)"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

src, outp = sys.argv[1:3]
if os.path.exists(outp):
    sys.exit(f'STOP: {outp} exists')
J = os.path.join
cfg = json.load(open(J(src, 'r7v_config_used.json')))
ARMS = ('teacher', 'st-none', 'st-near', 'st-rand', 'st-mt', 'st-b1', 'st-b2', 'st-b3')
KEYS = {
    'band': lambda x: np.where(x < 0.001, -1.0, x),
    'band01': lambda x: np.where(x < 0.01, -1.0, x),
    'tie_top': lambda x: np.where(x >= 0.999, 2.0, x),
    'hist': lambda x: np.minimum(np.floor(x * 1000), 1000),
}


def ap_tied(pos, neg):
    P = pos.sum()
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    return float(np.sum(np.diff(np.r_[0.0, tp / P]) * (tp / (tp + fp))))


def ap_key(k, pos, neg):
    if np.any(np.diff(k) > 0):
        sys.exit('STOP: key not monotone')
    starts = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    return ap_tied(np.add.reduceat(pos, starts), np.add.reduceat(neg, starts))


AP, SH = {}, {}
for r in cfg['runs']:
    tag, seed = r['tag'], r['seed']
    if tag not in ARMS:
        continue
    z = np.load(J(src, 'fine', f'{tag}_seed{seed}.npz'), allow_pickle=False)
    for i, st in enumerate(str(x) for x in z['stems']):
        a, b = int(z['start'][i]), int(z['start'][i + 1])
        v = z['value'][a:b].astype(np.float64)
        po, ne = z['pos'][a:b].astype(np.float64), z['neg'][a:b].astype(np.float64)
        if np.any(np.diff(v) >= 0):
            sys.exit(f'STOP: values not strictly descending ({tag} {seed} {st})')
        if abs(ap_tied(po, ne) - float(z['ap_server'][i])) > 1e-12:
            sys.exit(f'STOP: exact AP differs from ap_server ({tag} {seed} {st})')
        v_lo = v.copy()
        run = po == 0
        v_lo[:-1][run[:-1]] = v[1:][run[:-1]]
        if run[-1]:
            v_lo[-1] = 0.0
        AP.setdefault(('exact', tag, st), []).append(ap_tied(po, ne))
        for name, key in KEYS.items():
            AP.setdefault((name + '_lo', tag, st), []).append(ap_key(key(v), po, ne))
            AP.setdefault((name + '_hi', tag, st), []).append(ap_key(key(v_lo), po, ne))
        # other pixels at p >= 0.999 per exudate pixel: merged runs make this a range (v_lo lower, v upper)
        SH.setdefault(tag, []).append((po[v >= 0.999].sum() / po.sum(), po[v < 0.001].sum() / po.sum(),
                                       ne[v_lo >= 0.999].sum() / po.sum(), ne[v >= 0.999].sum() / po.sum()))

stems = sorted({k[2] for k in AP})
METRICS = ['exact'] + [n + s for n in KEYS for s in ('_lo', '_hi')]
M = {m: {a: np.array([np.mean(AP[(m, a, s)]) for s in stems]) for a in ARMS} for m in METRICS}
nseeds = {a: len(AP[('exact', a, stems[0])]) for a in ARMS}
for n in ('band', 'band01'):
    gap = max(float(np.max(np.abs(M[n + '_lo'][a] - M[n + '_hi'][a]))) for a in ARMS)
    if gap > 1e-12:
        sys.exit(f'STOP: {n} bounds differ by {gap}')


def paired(x, y):
    d = x - y
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(12345).integers(0, len(d), (2000, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), p


rows = ['kind,arm,metric,n,seeds,value,ci_lo,ci_hi,p_one_sided']
print(f'images holding EX: {len(stems)}; seeds per arm: {nseeds}; band and band01 bounds equal (exact)')
print('\nmean per-image AP (lo / hi bounds where they differ)')
for a in ARMS:
    for m in METRICS:
        rows.append(f'mean,{a},{m},{len(stems)},{nseeds[a]},{M[m][a].mean():.6f},,,')
    print(f'{a:8s} exact {M["exact"][a].mean():.4f}  band {M["band_lo"][a].mean():.4f}  '
          f'band01 {M["band01_lo"][a].mean():.4f}  tie_top {M["tie_top_lo"][a].mean():.4f}-{M["tie_top_hi"][a].mean():.4f}  '
          f'hist {M["hist_lo"][a].mean():.4f}-{M["hist_hi"][a].mean():.4f}')
print('\nst-near minus arm: mean [95 % CI]; for tie_top and hist the lower-bound and upper-bound versions')
for b in ARMS:
    if b == 'st-near':
        continue
    out = []
    for m in METRICS:
        if m.endswith('_hi') and m[:-3] in ('band', 'band01'):
            continue
        d, lo, hi, p = paired(M[m]['st-near'], M[m][b])
        rows.append(f'diff,{b},{m},{len(stems)},{nseeds[b]},{d:.6f},{lo:.6f},{hi:.6f},{p:.6g}')
        out.append(f'{m.replace("_lo", "") if m[:-3] in ("band", "band01") else m} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    print(f'{b:8s} ' + ' | '.join(out))
print('\nper arm, mean over images and seeds: EX share with p >= 0.999 | EX share with p < 0.001 | '
      'other pixels with p >= 0.999 per EX pixel (lower-upper)')
for a in ARMS:
    s = np.array(SH[a]).mean(0)
    rows.append(f'share,{a},ex_top_0999,,,{s[0]:.6f},,,')
    rows.append(f'share,{a},ex_below_0001,,,{s[1]:.6f},,,')
    rows.append(f'share,{a},other_top_per_ex,,,{s[2]:.6f},{s[2]:.6f},{s[3]:.6f},')
    print(f'{a:8s} {s[0]:.4f} | {s[1]:.4f} | {s[2]:.4f}-{s[3]:.4f}')
with open(outp, 'w', encoding='utf-8') as f:
    f.write('\n'.join(rows) + '\n')
print(f'\nwritten {outp}')
