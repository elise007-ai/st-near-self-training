#!/usr/bin/env python3
"""verify_r7_return.py -- independent CPU reproduction checks of the R7 return (PREREG_R7 §8; CLAUDE.md evidence
standard). Reads only returned files and the shipped package code.
  1  check pseudo-labels: every map in check_r7/ (rand, near64, near32, posonly) and, for seeds 3 and 4, check/
     (none, near, b2, b3) recomputed from the returned teacher.png (and unc.png) with the package code; numpy version
     of the server against this machine's
  2  per-image EX AP of HEI-MED test recomputed from the inference histograms (npz) for st-near, st-rand, st-mt,
     all five seeds; compared with the per-image tables; then H-R7a and H-R7b mean differences recomputed from them
  3  vendorA target_test Dice per slice and structure at p >= 0.5 recomputed from the npz histograms of every R7
     M&Ms student, compared with the scorer's tables (score_pair on q >= 128; the two thresholds are the same)
  4  st-mt runs: done.json mt true, no pseudo-labels, Mean Teacher settings as locked; training loss finite
USAGE: python -I -B verify_r7_return.py <r7_out> <r6_1_out> <package dir> <RESULTS/r7/confirmatory/r7_confirmatory.csv>"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

src, r6, pkg, conf = sys.argv[1:5]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r4_core as R4  # noqa: E402
import r5_core as N  # noqa: E402
import r6_core as K  # noqa: E402
import r7_core as R  # noqa: E402

J = os.path.join
FAILS = []
EXI = 2


def check(ok, msg):
    print(f'{"PASS" if ok else "FAIL"}  {msg}')
    if not ok:
        FAILS.append(msg)


# ---------- 1 ----------
print('== 1. check pseudo-labels recomputed from the returned teacher maps')
n_ok = n_all = 0
vers = set()
for sub in ('fundus', 'mnms'):
    for dj in sorted(glob.glob(J(src, sub, 'pseudo_done_r7_*_seed*.json'))):
        d = json.load(open(dj))
        vers.add(d['numpy_version'])
        for st in d['check_stems']:
            cdir = J(src, sub, 'check_r7', d['name'], f'seed{d["seed"]}', st)
            q = C.read_png(J(cdir, 'teacher.png'))
            for arm in d['arms']:
                if arm == 'rand':
                    want = R.build_rand(q, d['r_star'], d['name'], d['seed'], st)[0]
                elif arm == 'posonly':
                    want = R4.build(q, 'posonly', None, None)
                else:
                    want = N.build_near(q, d['r_radius_arms'][arm])
                got = C.read_png(J(cdir, f'{arm}.png'))
                n_all += 1
                n_ok += bool(np.array_equal(want, got))
    for s in (3, 4):
        for dj in glob.glob(J(src, sub, f'pseudo_done_*_seed{s}.json')):
            if '_r7_' in dj:
                continue
            d = json.load(open(dj))
            for st in d['check_stems']:
                cdir = J(src, sub, 'check', d['name'], f'seed{s}', st)
                q = C.read_png(J(cdir, 'teacher.png'))
                u = C.read_png(J(cdir, 'unc.png'))
                for arm in d['arms']:
                    want = K.build(q, arm, r_px=d['r_px'], thr=d['b2_thresholds'], u=u, med=d['b3_medians'])
                    n_all += 1
                    n_ok += bool(np.array_equal(want, C.read_png(J(cdir, f'{arm}.png'))))
check(n_all > 0 and n_ok == n_all, f'check pseudo-labels equal: {n_ok}/{n_all}')
check(vers == {np.__version__}, f'numpy on server {sorted(vers)}, here {np.__version__} (st-rand placement depends '
      f'on Generator.choice; equality above is what matters)')


# ---------- 2 ----------
print('\n== 2. HEI-MED per-image EX AP from the histograms')


def pfx(arm, s):
    if arm == 'st-near' and s <= 2:
        return J(r6, 'fundus', 'metrics', f'heimed_st-near_seed{s}_heimed_test')
    return J(src, 'fundus', 'metrics', f'heimed_{arm}_seed{s}_heimed_test')


APH = {}
maxdiff, nimg = 0.0, 0
for arm in ('st-near', 'st-rand', 'st-mt'):
    cols = []
    for s in range(5):
        z = np.load(pfx(arm, s) + '.npz')
        stems = [str(x) for x in z['stems']]
        ap = pd.Series([C.ap_hist(z['pos'][i, EXI], z['neg'][i, EXI]) for i in range(len(stems))], index=stems,
                       name=s)
        t = pd.read_csv(pfx(arm, s) + '.csv', dtype={'stem': str})
        t = t[t.lesion == 'EX'].set_index('stem')['ap']
        j = pd.concat([ap, t], axis=1, keys=['h', 'c']).dropna()
        if len(j):
            maxdiff = max(maxdiff, float((j.h - j.c).abs().max()))
        nimg += len(j)
        cols.append(ap)
    APH[arm] = pd.concat(cols, axis=1).mean(1).dropna()
check(maxdiff < 1e-9, f'per-image AP from histograms equals the tables ({nimg} image x seed rows, max |diff| '
      f'{maxdiff:.2e})')
cf = pd.read_csv(conf).set_index('test')
for t, b in (('H-R7a', 'st-rand'), ('H-R7b', 'st-mt')):
    j = pd.concat([APH['st-near'], APH[b]], axis=1, keys=['a', 'b']).dropna()
    d = float((j.a - j.b).mean())
    check(len(j) == cf.loc[t, 'n'] and abs(d - cf.loc[t, 'mean_diff']) < 1e-12,
          f'{t} recomputed: n {len(j)}, mean diff {d:.6f} (analysis {cf.loc[t, "mean_diff"]:.6f})')

# ---------- 3 ----------
print('\n== 3. vendorA target_test Dice at 0.5 from the histograms vs the scorer')
rows_ok = rows_all = 0
for npz in sorted(glob.glob(J(src, 'mnms', 'metrics', 'st-*_seed*_target_test.npz'))):
    tag = os.path.basename(npz).split('_seed')[0]
    s = int(os.path.basename(npz).split('_seed')[1].split('_')[0])
    sc = J(src, 'mnms', 'scores', f'{tag}_seed{s}_target_test.csv')
    if not os.path.exists(sc):
        continue
    z = np.load(npz)
    stems = [str(x) for x in z['stems']]
    dh = K.dice_at(z['pos'][:, :3], z['neg'][:, :3], 0.5)
    t = pd.read_csv(sc, dtype={'stem': str}).set_index(['stem', 'structure'])['dice']
    for i, st in enumerate(stems):
        for k in range(3):
            rows_all += 1
            rows_ok += abs(float(dh[i, k]) - float(t.loc[(st, k + 1)])) < 1e-9
check(rows_all > 0 and rows_ok == rows_all, f'Dice from histograms equals the scorer: {rows_ok}/{rows_all} '
      f'slice x structure rows')

# ---------- 4 ----------
print('\n== 4. st-mt runs')
n = 0
for dj in sorted(glob.glob(J(src, '*', 'runs', '*st-mt_seed*', 'done.json'))):
    d = json.load(open(dj))
    lg = pd.read_csv(J(os.path.dirname(dj), 'train_log.csv'))
    ms = d.get('mt_settings') or {}
    ok = (d.get('mt') is True and d.get('pseudo') is None and ms.get('ema_decay') == 0.99 and ms.get('weight') == 0.1
          and ms.get('ramp_len') == 40.0 and ms.get('ramp_div') == 150 and ms.get('noise_std') == 0.1
          and ms.get('noise_clip') == 0.2 and d.get('iters') == 6000 and bool(np.isfinite(lg.loss).all()))
    n += 1
    if not ok:
        check(False, f'{dj}: mt {d.get("mt")}, pseudo {d.get("pseudo")}, settings {ms}, iters {d.get("iters")}')
check(n == 3 * 4 + 2 * 2, f'st-mt runs with Mean Teacher on, no pseudo-labels, locked settings, finite loss: {n} '
      f'(expected 16: 3 fundus pools x 3 seeds + vendorA x 3, + HEI-MED and vendorA x seeds 3, 4)')

print(f'\nVERIFY: {"ALL PASS" if not FAILS else "FAIL: " + "; ".join(FAILS)}')
sys.exit(1 if FAILS else 0)
