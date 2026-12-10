#!/usr/bin/env python3
"""analyse_r7_desc.py -- Chapter 3, R7 (PREREG/PREREG_R7.md §6, §7). Part 2: descriptive, not in the Holm family.
Written and tested on SYNTHETIC data before the return. Every table is per dataset; nothing is pooled into one
headline except the explicitly labelled cross-dataset pooling (§6, fixed and random effects).
  A  per-image EX AP and lesion F1 (f1, f1_gran at 0.5) per dataset and arm, seed mean per image
  B  ceiling: gap closed = (arm - teacher) / (st-gt - teacher), image bootstrap CI; only where st-gt - teacher has a
     CI above 0
  C  radius: st-near at 1/128, 1/64, 1/32 vs teacher (HEI-MED, CI above 0) and vs st-none (vendorA Dice, CI lower
     bound above -0.01) -> "robust to the radius" as pre-stated
  D  five seeds: H-R6a..e (HEI-MED EX AP) and H-R5a, H-R5b (vendorA Dice, NSD@5, margin 0.01) at all valid seeds,
     with the per-seed mean differences (spread); R5 and R6 verdicts are not re-decided
  E  fuller metrics from the inference histograms: pooled AP, IDRiD-style AUPR (33 thresholds k/32, pixels pooled,
     trapezoid over recall), ECE (15 equal-width bins, EX channel); HEI-MED fair-threshold Dice on the extended grid
     {0.01..0.04} + {0.05..0.95} (ties: closest to 0.5, then smaller)
  F  pooling across the fundus sets: fixed effect and random effects (DerSimonian-Laird tau^2, Hartung-Knapp-Sidik-
     Jonkman CI with k - 1 degrees of freedom), per comparison
  G  mechanism (§7): per region mean probability and recall at the arm's own fair threshold (HEI-MED, images holding
     EX), st-near minus teacher, st-none, st-rand
A comparison whose files are missing is skipped and listed, never imputed.
USAGE: python -I -B analyse_r7_desc.py <r7_out> <out dir> <r1_out> <r2s2_out> <r5_1_out> <r6_1_out>"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r7_stats import ap_hist, aupr33, ece15, dice_at, fair_t, pool  # noqa: E402

J = os.path.join
src, out, r1, s2, r5, r6 = sys.argv[1:7]
os.makedirs(out, exist_ok=True)
NB, NBOOT, BSEED, DELTA = 1001, 2000, 12345, 0.01
EXI = 2
cfg = json.load(open(J(src, 'r7_config_used.json')))
F7, M7, F6 = J(src, 'fundus'), J(src, 'mnms'), J(r6, 'fundus')
old, new = list(cfg['seeds']), list(cfg['seeds_new'])
LOG, SKIP = [], []
ff = lambda v: f'{v:.4f}'


def say(s=''):
    print(s)
    LOG.append(s)


def gate_ok(sub, s):
    return bool(json.load(open(J(sub, f'teacher_gate_seed{s}.json')))['valid'])


SEEDS = {'idrid': old, 'eophtha': old, 'heimed': old + [s for s in new if gate_ok(F7, s)],
         'vendorA': old + [s for s in new if gate_ok(M7, s)]}
R7ARMS = ('rand', 'gt', 'mt', 'near64', 'near32')


def fpath(ds, arm, s, split):
    """Metrics prefix (no extension) of arm on ds for seed s; split 'test' or 'ddr_valid'. None if no source."""
    t = f'{ds}_test' if split == 'test' else 'ddr_valid'
    if s in new:
        if ds != 'heimed':
            return None
        return J(F7, 'metrics', f'teacher_seed{s}_{t}') if arm == 'teacher' else J(F7, 'metrics', f'heimed_st-{arm}_seed{s}_{t}')
    if arm in R7ARMS:
        return J(F7, 'metrics', f'{ds}_st-{arm}_seed{s}_{t}')
    if arm in ('b1', 'b2', 'b3'):
        return J(F6, 'metrics', f'{ds}_st-{arm}_seed{s}_{t}')
    if split == 'ddr_valid':
        if arm == 'teacher':
            return J(r1, 'metrics', f'teacher_seed{s}_ddr_valid')
        if ds == 'heimed' and arm in ('none', 'near'):
            return J(F6, 'metrics', f'heimed_st-{arm}_seed{s}_ddr_valid')
        if ds == 'idrid' and arm == 'near':
            return J(F6, 'metrics', f'idrid_st-near_seed{s}_ddr_valid')
        key = {('idrid', 'none'): 'r1_st-none', ('eophtha', 'none'): 's2_st-none', ('eophtha', 'posonly'): 's2_st-posonly',
               ('eophtha', 'near'): 'r5_st-near'}.get((ds, arm))
        return J(F6, 'metrics', f'cmp_{key}_seed{s}_ddr_valid') if key else None
    table = {('idrid', 'teacher'): J(r1, 'metrics', f'teacher_seed{s}_idrid_test'),
             ('idrid', 'none'): J(r1, 'metrics', f'st-none_seed{s}_idrid_test'),
             ('idrid', 'near'): J(F6, 'metrics', f'idrid_st-near_seed{s}_idrid_test'),
             ('eophtha', 'teacher'): J(s2, 'metrics', f'teacher_seed{s}_eophtha_test'),
             ('eophtha', 'none'): J(s2, 'metrics', f'st-none_seed{s}_eophtha_test'),
             ('eophtha', 'posonly'): J(s2, 'metrics', f'st-posonly_seed{s}_eophtha_test'),
             ('eophtha', 'near'): J(r5, 'eophtha', 'metrics', f'st-near_seed{s}_eophtha_test'),
             ('heimed', 'teacher'): J(F6, 'metrics', f'teacher_seed{s}_heimed_test'),
             ('heimed', 'none'): J(F6, 'metrics', f'heimed_st-none_seed{s}_heimed_test'),
             ('heimed', 'near'): J(F6, 'metrics', f'heimed_st-near_seed{s}_heimed_test')}
    return table.get((ds, arm))


def have(ds, arm, split, ext):
    ps = [fpath(ds, arm, s, split) for s in SEEDS[ds]]
    return all(p is not None and os.path.exists(p + ext) for p in ps)


def per_image(ds, arm, col='ap'):
    if not have(ds, arm, 'test', '.csv'):
        SKIP.append(f'{ds} {arm} {col}: per-image table missing for some seed')
        return None
    fr = []
    for s in SEEDS[ds]:
        x = pd.read_csv(fpath(ds, arm, s, 'test') + '.csv', dtype={'stem': str})
        x = x[x.lesion == 'EX']
        if col != 'ap':
            x = x[x.gt_pixels > 0]  # lesion F1 over images holding EX, as the AP endpoint
        fr.append(x.set_index('stem')[col].rename(s))
    return pd.concat(fr, axis=1).mean(1).dropna()


def boot(d, fn=np.mean):
    idx = np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))
    return [float(v) for v in np.percentile([fn(d[i]) for i in idx], [2.5, 97.5])]


def diff(a, b):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    lo, hi = boot(d)
    return dict(n=len(d), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()), diff=float(d.mean()), ci_lo=lo,
                ci_hi=hi, se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan)


FUNDUS = ('idrid', 'eophtha', 'heimed')
ARMS = ('teacher', 'none', 'posonly', 'near', 'b1', 'b2', 'b3') + R7ARMS

# ---------- A ----------
say('== A. per-image EX AP and lesion F1 (images holding EX; seed mean per image)')
AP = {ds: {a: per_image(ds, a) for a in ARMS} for ds in FUNDUS}
rows = []
for ds in FUNDUS:
    for a in ARMS:
        if AP[ds][a] is None:
            continue
        f1 = per_image(ds, a, 'f1')
        f1g = per_image(ds, a, 'f1_gran')
        r = dict(ds=ds, arm=a, seeds=str(SEEDS[ds]), n=len(AP[ds][a]), ap=float(AP[ds][a].mean()),
                 f1=float(f1.mean()) if f1 is not None else np.nan, f1_gran=float(f1g.mean()) if f1g is not None else np.nan)
        if a != 'teacher' and AP[ds]['teacher'] is not None:
            dd = diff(AP[ds][a], AP[ds]['teacher'])
            r.update(ap_minus_teacher=dd['diff'], ci_lo=dd['ci_lo'], ci_hi=dd['ci_hi'])
        rows.append(r)
TA = pd.DataFrame(rows)
TA.to_csv(J(out, 'r7_A_ap_f1.csv'), index=False)
say(TA.to_string(index=False, float_format=ff))

# ---------- B ----------
say('\n== B. ceiling: gap closed = (arm - teacher) / (st-gt - teacher)')
rows = []
for ds in FUNDUS:
    t, g = AP[ds]['teacher'], AP[ds]['gt']
    if t is None or g is None:
        continue
    dg = diff(g, t)
    ok = dg['ci_lo'] > 0
    for a in ARMS:
        if a in ('teacher', 'gt') or AP[ds][a] is None:
            continue
        j = pd.concat([AP[ds][a], t, g], axis=1, keys=['a', 't', 'g']).dropna().to_numpy()
        ratio = lambda m: (m[:, 0].mean() - m[:, 1].mean()) / (m[:, 2].mean() - m[:, 1].mean())
        idx = np.random.default_rng(BSEED).integers(0, len(j), (NBOOT, len(j)))
        bs = np.array([ratio(j[i]) for i in idx])
        rows.append(dict(ds=ds, arm=a, gt_minus_teacher=dg['diff'], gt_ci_lo=dg['ci_lo'], reported=bool(ok),
                         gap_closed=float(ratio(j)) if ok else np.nan,
                         ci_lo=float(np.percentile(bs, 2.5)) if ok else np.nan,
                         ci_hi=float(np.percentile(bs, 97.5)) if ok else np.nan))
TB = pd.DataFrame(rows)
TB.to_csv(J(out, 'r7_B_ceiling.csv'), index=False)
say(TB.to_string(index=False, float_format=ff) if len(TB) else '(no dataset with st-gt and teacher)')


# ---------- vendorA helpers ----------
def vscore(arm, s):
    if arm == 'teacher' and s in old:
        return J(r5, 'mnms', 'scores', f'teacher_seed{s}_target_test.csv')
    if arm in ('st-none', 'st-posonly', 'st-near') and s in old:
        return J(r5, 'mnms', 'scores', f'{arm}_seed{s}_target_test.csv')
    if arm in ('st-b1', 'st-b2', 'st-b3') and s in old:
        return J(r6, 'mnms', 'scores', f'{arm}_seed{s}_target_test.csv')
    return J(M7, 'scores', f'{arm}_seed{s}_target_test.csv')


def per_case(arm, col):
    ps = [vscore(arm, s) for s in SEEDS['vendorA']]
    if not all(os.path.exists(p) for p in ps):
        SKIP.append(f'vendorA {arm} {col}: score table missing for some seed')
        return None
    fr = [pd.read_csv(p, dtype={'stem': str, 'case': str}).groupby(['case', 'stem'])[col].mean().groupby('case').mean()
          .rename(s) for p, s in zip(ps, SEEDS['vendorA'])]
    return pd.concat(fr, axis=1).mean(1)


# ---------- C ----------
say('\n== C. radius: st-near at 1/128, 1/64, 1/32')
rows = []
VD = {a: per_case(a, 'dice') for a in ('teacher', 'st-none', 'st-near', 'st-near64', 'st-near32', 'st-mt', 'st-rand', 'st-gt')}
for a, nm in (('near', '1/128'), ('near64', '1/64'), ('near32', '1/32')):
    h = diff(AP['heimed'][a], AP['heimed']['teacher']) if AP['heimed'][a] is not None else None
    v = diff(VD[f'st-{a}'], VD['st-none']) if VD[f'st-{a}'] is not None and VD['st-none'] is not None else None
    rows.append(dict(f=nm, heimed_minus_teacher=h['diff'] if h else np.nan, heimed_ci_lo=h['ci_lo'] if h else np.nan,
                     vendorA_minus_none=v['diff'] if v else np.nan, vendorA_ci_lo=v['ci_lo'] if v else np.nan,
                     ok=bool(h and v and h['ci_lo'] > 0 and v['ci_lo'] > -DELTA)))
TC = pd.DataFrame(rows)
TC.to_csv(J(out, 'r7_C_radius.csv'), index=False)
say(TC.to_string(index=False, float_format=ff))
say(f'robust to the radius (pre-stated criterion): {bool(TC.ok.all())}')

# ---------- D ----------
say('\n== D. five seeds (descriptive; R5 and R6 verdicts are not re-decided)')
rows = []
for nm, b in (('H-R6a', 'teacher'), ('H-R6b', 'none'), ('H-R6c', 'b1'), ('H-R6d', 'b2'), ('H-R6e', 'b3')):
    if AP['heimed'][b] is None or AP['heimed']['near'] is None:
        continue
    dd = diff(AP['heimed']['near'], AP['heimed'][b])
    per_seed = []
    for s in SEEDS['heimed']:
        a_ = pd.read_csv(fpath('heimed', 'near', s, 'test') + '.csv', dtype={'stem': str})
        b_ = pd.read_csv(fpath('heimed', b, s, 'test') + '.csv', dtype={'stem': str})
        per_seed.append(float(a_[a_.lesion == 'EX'].ap.mean() - b_[b_.lesion == 'EX'].ap.mean()))
    rows.append(dict(test=nm, endpoint='HEI-MED EX AP', b=b, seeds=str(SEEDS['heimed']), **{k: dd[k] for k in
                ('n', 'diff', 'ci_lo', 'ci_hi')}, per_seed=str([round(x, 4) for x in per_seed])))
for nm, col in (('H-R5a', 'dice'), ('H-R5b', 'nsd5')):
    a_, b_ = per_case('st-near', col), per_case('st-none', col)
    if a_ is None or b_ is None:
        continue
    dd = diff(a_, b_)
    rows.append(dict(test=nm, endpoint=f'vendorA {col} (margin {DELTA})', b='st-none', seeds=str(SEEDS['vendorA']),
                     **{k: dd[k] for k in ('n', 'diff', 'ci_lo', 'ci_hi')}, per_seed=''))
TD = pd.DataFrame(rows)
TD.to_csv(J(out, 'r7_D_five_seeds.csv'), index=False)
say(TD.to_string(index=False, float_format=ff))


# ---------- E ----------
def npz(p):
    z = np.load(p)
    return [str(x) for x in z['stems']], z['pos'].astype(np.int64), z['neg'].astype(np.int64)


GRID_EXT = tuple(round(0.01 * k, 2) for k in range(1, 5)) + tuple(round(0.05 * k, 2) for k in range(1, 20))


say('\n== E. fuller metrics (EX channel; histograms summed over the test images per seed, seed mean)')
rows = []
for ds in FUNDUS:
    for a in ARMS:
        if not have(ds, a, 'test', '.npz'):
            continue
        v = []
        for s in SEEDS[ds]:
            _, p, n = npz(fpath(ds, a, s, 'test') + '.npz')
            ps, ns = p[:, EXI].sum(0), n[:, EXI].sum(0)
            v.append((ap_hist(ps, ns), aupr33(ps, ns), ece15(ps, ns)))
        v = np.array(v)
        rows.append(dict(ds=ds, arm=a, pooled_ap=v[:, 0].mean(), aupr_idrid_style=v[:, 1].mean(), ece15=v[:, 2].mean()))
TE = pd.DataFrame(rows)
TE.to_csv(J(out, 'r7_E_fuller_metrics.csv'), index=False)
say(TE.to_string(index=False, float_format=ff))
rows = []
for a in ARMS:
    if not (have('heimed', a, 'test', '.npz') and have('heimed', a, 'ddr_valid', '.npz')):
        continue
    ts, dc = [], []
    for s in SEEDS['heimed']:
        _, pv, nv = npz(fpath('heimed', a, s, 'ddr_valid') + '.npz')
        kv = pv[:, EXI].sum(1) > 0
        t = fair_t(pv[kv, EXI], nv[kv, EXI], GRID_EXT)
        st, pt, nt = npz(fpath('heimed', a, s, 'test') + '.npz')
        kt = pt[:, EXI].sum(1) > 0
        ts.append(t)
        dc.append(float(np.mean(dice_at(pt[kt, EXI], nt[kt, EXI], t))))
    rows.append(dict(arm=a, fair_t_per_seed=str(ts), at_floor_001=sum(t == 0.01 for t in ts), dice=float(np.mean(dc))))
TE2 = pd.DataFrame(rows)
TE2.to_csv(J(out, 'r7_E_fair_extended_heimed.csv'), index=False)
say('HEI-MED fair-threshold Dice on the extended grid (fair t chosen on DDR valid per seed):')
say(TE2.to_string(index=False, float_format=ff))

# ---------- F ----------
say('\n== F. pooling across IDRiD, e-ophtha, HEI-MED (descriptive; IDRiD and e-ophtha informed the design)')
rows = []
for a, b in (('near', 'teacher'), ('near', 'none'), ('near', 'rand'), ('near', 'mt'), ('near', 'b1'), ('near', 'b2'),
             ('near', 'b3')):
    est = [diff(AP[ds][a], AP[ds][b]) for ds in FUNDUS if AP[ds][a] is not None and AP[ds][b] is not None]
    est = [e for e in est if np.isfinite(e['se']) and e['se'] > 0]
    k = len(est)
    if k < 2:
        continue
    rows.append(dict(a=a, b=b, **pool([e['diff'] for e in est], [e['se'] ** 2 for e in est])))
TF = pd.DataFrame(rows)
TF.to_csv(J(out, 'r7_F_pooling.csv'), index=False)
say(TF.to_string(index=False, float_format=ff))

# ---------- G ----------
say('\n== G. mechanism (HEI-MED test, images holding EX; recall at each arm\'s own fair threshold, standard grid)')
mh = pd.read_csv(J(F7, 'mech_hist_r7.csv'), dtype={'stem': str})
mh = mh[(mh.has_ex == 1) & mh.seed.isin(SEEDS['heimed'])]
hc = [f'h{i}' for i in range(256)]
T_STD = tuple(round(0.05 * k, 2) for k in range(1, 20))
ARMMAP = {'teacher': 'teacher', 'st-none': 'none', 'st-near': 'near', 'st-rand': 'rand'}
ft = {}
for a, key in ARMMAP.items():
    for s in SEEDS['heimed']:
        p = fpath('heimed', key, s, 'ddr_valid')
        if p is None or not os.path.exists(p + '.npz'):
            SKIP.append(f'mechanism: no DDR-valid histogram for {a} seed {s}')
            continue
        _, pv, nv = npz(p + '.npz')
        kv = pv[:, EXI].sum(1) > 0
        ft[(a, s)] = fair_t(pv[kv, EXI], nv[kv, EXI], T_STD)
q = np.arange(256) / 255.0
mh['mean_p'] = (mh[hc].to_numpy() * q).sum(1) / np.maximum(mh.n_px, 1)
mh['t'] = [ft.get((a, s), np.nan) for a, s in zip(mh.arm, mh.seed)]
H = mh[hc].to_numpy()
mh['recall'] = [H[i, int(np.ceil(t * 255 - 1e-9)):].sum() / max(n, 1) if np.isfinite(t) else np.nan
                for i, (t, n) in enumerate(zip(mh.t, mh.n_px))]
mh = mh[mh.n_px > 0]
G = mh.groupby(['arm', 'region', 'stem'])[['mean_p', 'recall']].mean().reset_index()
rows = []
for reg in ('ex_small', 'ex_large', 'bg_near', 'bg_far'):
    g = G[G.region == reg].set_index(['arm', 'stem'])
    for b in ('teacher', 'st-none', 'st-rand'):
        for col in ('mean_p', 'recall'):
            try:
                a_, b_ = g.loc['st-near'][col], g.loc[b][col]
            except KeyError:
                continue
            dd = diff(a_, b_)
            rows.append(dict(region=reg, measure=col, b=b, n=dd['n'], near=dd['mean_a'], other=dd['mean_b'],
                             diff=dd['diff'], ci_lo=dd['ci_lo'], ci_hi=dd['ci_hi']))
TG = pd.DataFrame(rows)
TG.to_csv(J(out, 'r7_G_mechanism.csv'), index=False)
say(TG.to_string(index=False, float_format=ff))
say('Note: bg_far includes the area outside the fundus disc (prereg §7 does not exclude it).')

say('\nSkipped (files missing, nothing imputed):')
for s in sorted(set(SKIP)):
    say(f'  {s}')
with open(J(out, 'r7_desc_log.txt'), 'w') as f:
    f.write('\n'.join(LOG) + '\n')
