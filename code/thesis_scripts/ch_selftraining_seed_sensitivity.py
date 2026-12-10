#!/usr/bin/env python3
"""ch_selftraining_seed_sensitivity.py -- thesis check for section N.10 (not pre-registered; decides nothing).

The confirmatory HEI-MED tests take the seed mean of each image as the unit, so the variation between teachers is
averaged away and the p-values are conditional on the teachers that were trained. This script reads the same R7-V
return and asks how the st-near comparisons look when the seed is not averaged away:

  per_seed   : the locked test repeated inside each seed separately (unit = image, one teacher per test).
  seed_unit  : unit = seed, on each seed's mean over images (n = 5; the comparison a reader gets if the teacher
               is treated as the sampled object rather than as a fixed effect).
  variance   : the share of the variance of the per-image difference that sits between seeds rather than between
               images, from a one-way decomposition.

The tests are the locked ones: one-sided Wilcoxon on the paired differences with zeros dropped, and a bootstrap of
the mean (2 000 resamples, seed 12345) over whichever unit the variant uses. Exact AP only, as the server computed
it; every value is checked against ap_server first.

USAGE: python -I -B ch_selftraining_seed_sensitivity.py <r7v_out dir> <out csv>   (out csv must not exist)"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'CODE', '_lib'))
import numpy as np
from scipy.stats import wilcoxon

src, outp = sys.argv[1:3]
if os.path.exists(outp):
    sys.exit('STOP: %s exists' % outp)
J = os.path.join
cfg = json.load(open(J(src, 'r7v_config_used.json')))
ARMS = ('teacher', 'st-none', 'st-rand', 'st-mt', 'st-b1', 'st-b2', 'st-b3')
TARGET = 'st-near'
RNG = 12345
NBOOT = 2000


def ap_tied(pos, neg):
    P = pos.sum()
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    return float(np.sum(np.diff(np.r_[0.0, tp / P]) * (tp / (tp + fp))))


# AP[(arm, seed, stem)] = exact per-image AP
AP = {}
for r in cfg['runs']:
    tag, seed = r['tag'], int(r['seed'])
    if tag not in ARMS and tag != TARGET:
        continue
    z = np.load(J(src, 'fine', '%s_seed%d.npz' % (tag, seed)), allow_pickle=False)
    for i, st in enumerate(str(x) for x in z['stems']):
        a, b = int(z['start'][i]), int(z['start'][i + 1])
        po, ne = z['pos'][a:b].astype(np.float64), z['neg'][a:b].astype(np.float64)
        ap = ap_tied(po, ne)
        if abs(ap - float(z['ap_server'][i])) > 1e-12:
            sys.exit('STOP: exact AP differs from ap_server (%s %d %s)' % (tag, seed, st))
        AP[(tag, seed, st)] = ap

stems = sorted({k[2] for k in AP})
seeds = {a: sorted({k[1] for k in AP if k[0] == a}) for a in (TARGET,) + ARMS}
print('images holding EX: %d; seeds per arm: %s' % (len(stems), {a: len(s) for a, s in seeds.items()}))


def test(d):
    """The locked test on a vector of paired differences: one-sided Wilcoxon, zeros dropped, bootstrap of the mean."""
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(RNG).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), p, len(d), len(nz)


rows = ['variant,comparator,n_unit,n_nonzero,seed,mean_diff,ci_lo,ci_hi,p_one_sided,supported']
print('\n1. the locked test, repeated inside each seed separately (unit = image, one teacher per test)')
for b in ARMS:
    shared = [s for s in seeds[TARGET] if s in seeds[b]]
    signs = []
    for s in shared:
        d = np.array([AP[(TARGET, s, st)] - AP[(b, s, st)] for st in stems])
        m, lo, hi, p, n, nz = test(d)
        ok = p < 0.05 and lo > 0
        signs.append(ok)
        rows.append('per_seed,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.6g,%d' % (b, n, nz, s, m, lo, hi, p, ok))
    print('  %-8s %d of %d seeds meet the locked rule on their own (p < 0.05 and the interval above 0)'
          % (b, sum(signs), len(shared)))

print('\n2. unit = seed: each seed contributes its mean over images (n = %d)' % len(seeds[TARGET]))
for b in ARMS:
    shared = [s for s in seeds[TARGET] if s in seeds[b]]
    d = np.array([np.mean([AP[(TARGET, s, st)] - AP[(b, s, st)] for st in stems]) for s in shared])
    m, lo, hi, p, n, nz = test(d)
    ok = p < 0.05 and lo > 0
    rows.append('seed_unit,%s,%d,%d,,%.6f,%.6f,%.6f,%.6g,%d' % (b, n, nz, m, lo, hi, p, ok))
    print('  %-8s %+.4f [%+.4f, %+.4f] p %.4f  %s  (per-seed means %s)'
          % (b, m, lo, hi, p, 'meets the rule' if ok else 'does not', np.round(d, 4).tolist()))

print('\n3. where the variance of the per-image difference sits')
for b in ARMS:
    shared = [s for s in seeds[TARGET] if s in seeds[b]]
    D = np.array([[AP[(TARGET, s, st)] - AP[(b, s, st)] for st in stems] for s in shared])  # seeds x images
    seed_m, img_m = D.mean(1), D.mean(0)
    between = float(np.var(seed_m, ddof=1)) if len(shared) > 1 else float('nan')
    within = float(np.mean(np.var(D, axis=0, ddof=1))) if len(shared) > 1 else float('nan')
    share = between / (between + np.var(img_m, ddof=1)) if len(shared) > 1 else float('nan')
    rows.append('variance,%s,%d,,,%.8f,%.8f,%.8f,,' % (b, len(shared), between, within, share))
    print('  %-8s variance between seed means %.6f; mean variance over seeds within an image %.6f; '
          'between-seed share of the two %.3f' % (b, between, within, share))

with open(outp, 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(rows) + '\n')
print('\nwritten %s' % outp)
