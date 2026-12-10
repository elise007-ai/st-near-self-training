#!/usr/bin/env python3
"""analyse_r7.py -- Chapter 3, R7 (PREREG/PREREG_R7.md, locked 2026-11-19, sha256 21f66112...d7d0). Part 1:
integrity and the confirmatory family (§5, Holm over 3). Written and tested on SYNTHETIC data before the return.
  integrity  return MANIFEST; self-test all_ok; identity ok; every job done; teacher validity records (§9)
  seeds      old seeds (config 'seeds') and new seeds ('seeds_new'); a new seed whose teacher is not valid is
             dropped for that target (fundus gate -> HEI-MED; M&Ms gate -> vendorA)
  H-R7a      st-near > st-rand, HEI-MED per-image EX AP (images holding EX), seed mean per image
  H-R7b      st-near > st-mt, same endpoint
  H-R7c      st-near not worse than st-mt by more than delta = 0.01 on vendorA per-case Dice (mean over 3 structures
             and the case's slices, seed mean per case); Wilcoxon on d + delta > 0
  One-sided Wilcoxon signed-rank (zero values dropped); case bootstrap of the mean (2000 resamples, seed 12345);
  Holm over the three p values. Supported: p_Holm < 0.05 and CI above 0 (a, b) or CI lower bound above -delta (c).
Sources of st-near for the old seeds: HEI-MED from R6-1 (heimed_st-near), vendorA from R5 (st-near scores).
USAGE: python -I -B analyse_r7.py <r7_out> <out dir> <r6_1_out> <r5_1_out>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

J = os.path.join
src, out, r6, r5 = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
NBOOT, BSEED, DELTA = 2000, 12345, 0.01
LOG, FAILS = [], []


def say(s=''):
    print(s)
    LOG.append(s)


def check(ok, msg):
    say(f'{"PASS" if ok else "FAIL"}  {msg}')
    if not ok:
        FAILS.append(msg)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


cfg = json.load(open(J(src, 'r7_config_used.json')))
F, M = J(src, 'fundus'), J(src, 'mnms')

# ---------- integrity ----------
say('== integrity')
man = J(src, 'MANIFEST.sha256')
if os.path.exists(man):
    rows = [l.split('  ', 1) for l in open(man).read().splitlines() if l.strip()]
    bad = [p for h, p in rows if not os.path.exists(J(src, p)) or sha(J(src, p)) != h]
    check(not bad, f'return MANIFEST: {len(rows) - len(bad)}/{len(rows)} files match')
else:
    check(False, 'return MANIFEST present')
check(json.load(open(J(src, 'selftest.json'))).get('all_ok') is True, 'server self-test all_ok')
idn = json.load(open(J(src, 'identity', 'identity.json')))
check(idn['ok'] is True, f'identity run ok (max relative loss difference {idn["max_rel_diff"]})')
jobs = os.listdir(J(src, 'jobs'))
check(not [j for j in jobs if 'fail' in j], f'no failed job ({len(jobs)} job records)')
old, new = list(cfg['seeds']), list(cfg['seeds_new'])
valid = {'heimed': list(old), 'vendorA': list(old)}
for s in new:
    for tgt, sub in (('heimed', F), ('vendorA', M)):
        g = json.load(open(J(sub, f'teacher_gate_seed{s}.json')))
        say(f'teacher gate {sub.rsplit(os.sep, 1)[-1]} seed {s}: {g["value"]:.4f} vs {g["threshold"]} -> '
            f'{"valid" if g["valid"] else "NOT valid, seed excluded for " + tgt}')
        if g['valid']:
            valid[tgt].append(s)
say(f'seeds used: HEI-MED {valid["heimed"]}, vendorA {valid["vendorA"]}')


# ---------- endpoints ----------
def heimed_csv(arm, s):
    if arm == 'st-near' and s in old:
        return J(r6, 'fundus', 'metrics', f'heimed_st-near_seed{s}_heimed_test.csv')
    return J(F, 'metrics', f'heimed_{arm}_seed{s}_heimed_test.csv')


def per_image(arm):
    fr = []
    for s in valid['heimed']:
        x = pd.read_csv(heimed_csv(arm, s), dtype={'stem': str})
        fr.append(x[x.lesion == 'EX'].set_index('stem')['ap'].rename(s))
    return pd.concat(fr, axis=1).mean(1)  # images without EX have AP NaN and drop out below


def vendor_csv(arm, s):
    if arm == 'st-near' and s in old:
        return J(r5, 'mnms', 'scores', f'st-near_seed{s}_target_test.csv')
    return J(M, 'scores', f'{arm}_seed{s}_target_test.csv')


def per_case(arm):
    fr = []
    for s in valid['vendorA']:
        x = pd.read_csv(vendor_csv(arm, s), dtype={'stem': str, 'case': str})
        fr.append(x.groupby(['case', 'stem'])['dice'].mean().groupby('case').mean().rename(s))
    return pd.concat(fr, axis=1).mean(1)


def boot_ci(d):
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    return [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def paired(a, b, shift=0.0):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    x = d + shift
    nz = x[x != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    lo, hi = boot_ci(d)
    return dict(n=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), ci_lo=lo, ci_hi=hi, p=p)


say('\n== confirmatory (Holm over 3)')
AP = {a: per_image(a) for a in ('st-near', 'st-rand', 'st-mt')}
n_ex = int(AP['st-near'].notna().sum())
check(not cfg.get('expected_heimed_test_ex') or n_ex == cfg['expected_heimed_test_ex'],
      f'HEI-MED test images holding EX: {n_ex}')
DC = {a: per_case(a) for a in ('st-near', 'st-mt')}
rows = [dict(test='H-R7a', endpoint='HEI-MED per-image EX AP', a='st-near', b='st-rand', margin=0.0,
             **paired(AP['st-near'], AP['st-rand'])),
        dict(test='H-R7b', endpoint='HEI-MED per-image EX AP', a='st-near', b='st-mt', margin=0.0,
             **paired(AP['st-near'], AP['st-mt'])),
        dict(test='H-R7c', endpoint='vendorA per-case Dice (non-inferiority)', a='st-near', b='st-mt', margin=DELTA,
             **paired(DC['st-near'], DC['st-mt'], shift=DELTA))]
R = pd.DataFrame(rows)
m = len(R)
o = np.argsort(R.p.to_numpy())
R['p_holm'] = np.nan
R.loc[R.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * R.p.to_numpy()[o]))
R['supported'] = (R.p_holm < 0.05) & (R.ci_lo > -R.margin)
R.to_csv(J(out, 'r7_confirmatory.csv'), index=False)
say(R[['test', 'a', 'b', 'n', 'mean_a', 'mean_b', 'mean_diff', 'ci_lo', 'ci_hi', 'p', 'p_holm', 'supported']]
    .to_string(index=False, float_format=lambda v: f'{v:.4f}'))
with open(J(out, 'r7_analysis_log.txt'), 'w') as f:
    f.write('\n'.join(LOG) + '\n')
say(f'\nRESULT: {"PASS" if not FAILS else "FAIL: " + "; ".join(FAILS)}')
sys.exit(1 if FAILS else 0)
