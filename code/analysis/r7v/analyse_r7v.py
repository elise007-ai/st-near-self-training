#!/usr/bin/env python3
"""analyse_r7v.py -- Chapter 3, R7-V (PREREG/PREREG_R7V.md §3). CPU. Written and tested on SYNTHETIC data before the
return. Decides whether the HEI-MED per-image AP endpoints of R6 and R7 are independently reproduced.
  integrity  return MANIFEST; package MANIFEST and config used equal the shipped ones; every run present with its pin
  V1         AP from the returned counts (computed here, own code) equals the server's ap_exact within 1e-12; counts sum
             to the image's pixels; values strictly descending; exudate count equals the reported table's gt_pixels
  V2         |AP_new - AP_table| <= 0.001 for every run and image holding EX
  V3         with AP_new: R6 (seeds 0 to 2) H-R6a..e, Holm over 6 with H-R6f's p from the R6 table; R7 (seeds 0 to 4)
             H-R7a, b, Holm over 3 with H-R7c's p from the R7 table; verdict equal and mean difference within 0.001
USAGE: python -I -B analyse_r7v.py <r7v_out> <out dir> <r6_1_out> <r7_out> <shipped package dir>
       <R6 confirmatory csv> <R7 confirmatory csv>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

J = os.path.join
src, out, r6, r7, pkg, c6, c7 = sys.argv[1:8]
os.makedirs(out, exist_ok=True)
NBOOT, BSEED, TOL_V1, TOL_V2 = 2000, 12345, 1e-12, 0.001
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


def ap_counts(pos, neg):
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    m = pos > 0
    return float(np.sum(pos[m] / tp[-1] * tp[m] / (tp[m] + fp[m])))


# ---------- integrity ----------
say('== integrity')
rows = [l.split('  ', 1) for l in open(J(src, 'MANIFEST.sha256')).read().splitlines() if l.strip()]
bad = [p for h, p in rows if not os.path.exists(J(src, p)) or sha(J(src, p)) != h]
check(not bad, f'return MANIFEST: {len(rows) - len(bad)}/{len(rows)} files match')
check(sha(J(src, 'package_MANIFEST.sha256')) == sha(J(pkg, 'MANIFEST.sha256')), 'package MANIFEST equals the shipped one')
check(sha(J(src, 'r7v_config_used.json')) == sha(J(pkg, 'r7v_config.json')), 'config used equals the shipped one')
cfg = json.load(open(J(src, 'r7v_config_used.json')))
RET = {'r6': r6, 'r7': r7}

# ---------- V1, V2 ----------
say('\n== V1 (tool) and V2 (reported tables)')
APN, APT = {}, {}
v1_bad, v2_rows = [], []
for r in cfg['runs']:
    key = (r['tag'], r['seed'])
    base = J(src, 'fine', f'{r["tag"]}_seed{r["seed"]}')
    info = json.load(open(base + '.json'))
    if info['ckpt_sha256'] != r['ckpt_sha256'] or sha(base + '.npz') != info['npz_sha256']:
        check(False, f'{r["tag"]} seed {r["seed"]}: checkpoint pin or npz hash differs')
    z = np.load(base + '.npz')
    t = pd.read_csv(J(RET[r['table_return']], r['table']), dtype={'stem': str})
    t = t[t.lesion == 'EX'].set_index('stem')
    new = {}
    for i, st in enumerate(str(x) for x in z['stems']):
        a, b = z['start'][i], z['start'][i + 1]
        v, po, ne = z['value'][a:b], z['pos'][a:b], z['neg'][a:b]
        ap = ap_counts(po, ne)
        ok = (abs(ap - z['ap_server'][i]) <= TOL_V1 and int(po.sum() + ne.sum()) == int(z['n_px'][i])
              and bool(np.all(np.diff(v) < 0)) and int(po.sum()) == int(t.loc[st, 'gt_pixels']))
        if not ok:
            v1_bad.append(f'{r["tag"]} s{r["seed"]} {st}')
        new[st] = ap
        v2_rows.append(dict(tag=r['tag'], seed=r['seed'], stem=st, ap_new=ap, ap_table=float(t.loc[st, 'ap']),
                            diff=ap - float(t.loc[st, 'ap'])))
    ex_stems = set(t.index[t.gt_pixels > 0])
    if set(new) != ex_stems:
        v1_bad.append(f'{r["tag"]} s{r["seed"]}: images holding EX differ from the table')
    APN[key] = pd.Series(new)
    APT[key] = t.loc[t.gt_pixels > 0, 'ap']
check(not v1_bad, f'V1: AP from returned counts equals server ap_exact, counts and order consistent '
      f'({len(v2_rows)} run x image rows; failures {len(v1_bad)}{": " + ", ".join(v1_bad[:5]) if v1_bad else ""})')
V2 = pd.DataFrame(v2_rows)
V2.to_csv(J(out, 'r7v_per_image.csv'), index=False)
mx = float(V2['diff'].abs().max())
check(mx <= TOL_V2, f'V2: |AP_new - AP_table| <= {TOL_V2} for all rows (max {mx:.2e}; rows over: '
      f'{int((V2["diff"].abs() > TOL_V2).sum())})')


# ---------- V3 ----------
def per_image(arm, seeds):
    return pd.concat([APN[(arm, s)].rename(s) for s in seeds], axis=1).mean(1)


def paired(a, b, shift=0.0):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    x = d + shift
    nz = x[x != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(d), mean_diff=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi), p=p)


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    q = np.empty(m)
    q[o] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return q


say('\n== V3 (verdicts recomputed with AP_new)')
res = []
for fam, seeds, tests, other, rep_p in (
        ('R6', [0, 1, 2], (('H-R6a', 'teacher'), ('H-R6b', 'st-none'), ('H-R6c', 'st-b1'), ('H-R6d', 'st-b2'),
                           ('H-R6e', 'st-b3')), 'H-R6f', c6),
        ('R7', [0, 1, 2, 3, 4], (('H-R7a', 'st-rand'), ('H-R7b', 'st-mt')), 'H-R7c', c7)):
    rep = pd.read_csv(rep_p).set_index('test')
    near = per_image('st-near', seeds)
    rr = [dict(family=fam, test=t, b=b, **paired(near, per_image(b, seeds))) for t, b in tests]
    ps = [x['p'] for x in rr] + [float(rep.loc[other, 'p'])]
    q = holm(ps)
    for k, x in enumerate(rr):
        x['p_holm'] = float(q[k])
        x['supported'] = bool(q[k] < 0.05 and x['ci_lo'] > 0)
        x['reported_mean_diff'] = float(rep.loc[x['test'], 'mean_diff'])
        x['reported_supported'] = bool(rep.loc[x['test'], 'supported'])
        ok = x['supported'] == x['reported_supported'] and abs(x['mean_diff'] - x['reported_mean_diff']) <= TOL_V2
        check(ok, f'{x["test"]}: mean diff {x["mean_diff"]:+.4f} (reported {x["reported_mean_diff"]:+.4f}), '
                  f'p_Holm {x["p_holm"]:.4f}, supported {x["supported"]} (reported {x["reported_supported"]})')
        res.append(x)
R = pd.DataFrame(res)
R.to_csv(J(out, 'r7v_verdicts.csv'), index=False)
say('\n' + R[['family', 'test', 'b', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'p', 'p_holm', 'supported',
              'reported_supported']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
say(f'\nRESULT: {"REPRODUCED (V1, V2, V3 hold)" if not FAILS else "NOT REPRODUCED: " + "; ".join(FAILS)}')
with open(J(out, 'r7v_analysis_log.txt'), 'w') as f:
    f.write('\n'.join(LOG) + '\n')
sys.exit(1 if FAILS else 0)
