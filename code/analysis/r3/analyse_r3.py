#!/usr/bin/env python3
"""analyse_r3.py -- adjudicates an R3-0 return (PREREG/PREREG_R3.md, locked 2026-11-15, sha256 3f96d6ff...cbad).
CPU, uint8 maps only (this machine has little free memory).
1. MANIFEST of the return; package MANIFEST equals the shipped package's; config used equals the shipped config.
2. Integrity (§5), from signal_seed<s>.json: teacher pin, adabn checks (BN layers, num_batches_tracked = 54, weights
   identical, statistics finite, variances >= 0, reproduction within tolerance, statistics changed), tta identity
   view within tolerance, plain teacher reproduces R1's stored dumps, image counts, probabilities in [0, 1], no
   --limit; measure_done.json without --limit; no IDRiD test file in the return.
3. Recomputation: the counts of the check images from the returned dumps and labels with r3_core.counts; the ensemble
   map of the check images from the three returned teacher dumps; pooled AP from hist_r3.npz against ap_r3.csv;
   the gate from counts_r3.csv with r3_core.gate against gates_r3.json.
4. Gate G-R3 (§3), read as written: per signal and lesion, seed-mean recovery and label precision on the IDRiD pool;
   the decision and the selected signal.
5. Descriptive: the same quantities on DDR valid, pooled AP of every signal against the teacher on both splits.
USAGE: python -I analyse_r3.py <r3_out> <out dir> <shipped package dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

src, out, pkg = sys.argv[1:4]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r3_core as R  # noqa: E402

fails, lines = [], []
pd.set_option('display.width', 250)


def say(s=''):
    print(s)
    lines.append(str(s))


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def check(ok, msg):
    say(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        fails.append(msg)


def manifest(d):
    return {r.replace('\\', '/'): h for h, r in (l.split('  ', 1) for l in open(os.path.join(d, 'MANIFEST.sha256'),
                                                                               encoding='utf-8').read().splitlines() if l)}


def finish():
    with open(os.path.join(out, 'adjudication_r3.txt'), 'x', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nRESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
    sys.exit(1 if fails else 0)


os.makedirs(out, exist_ok=True)
if os.listdir(out):
    sys.exit(f'STOP: {out} is not empty; nothing overwritten')

# ---------- 1. manifests ----------
say('== 1. manifests')
man = manifest(src)
bad = [r for r, h in man.items() if not os.path.exists(os.path.join(src, r)) or sha(os.path.join(src, r)) != h]
check(not bad, f'return MANIFEST {len(man) - len(bad)}/{len(man)}')
check(open(os.path.join(src, 'package_MANIFEST.sha256'), encoding='utf-8').read() ==
      open(os.path.join(pkg, 'MANIFEST.sha256'), encoding='utf-8').read(), 'package MANIFEST equals the shipped one')
cu = os.path.join(src, 'r3_config_used.json')
check(sha(cu) == sha(os.path.join(pkg, 'r3_config.json')), 'config used equals the shipped r3_config.json')
cfg = json.load(open(cu))
seeds = [int(s) for s in cfg['seeds']]
check(not [r for r in man if 'idrid_test' in r or 'idrid test' in r], 'no IDRiD test file in the return')

# ---------- 2. integrity ----------
say('\n== 2. integrity')
sigs = {}
for s in seeds:
    p = os.path.join(src, f'signal_seed{s}.json')
    if not os.path.exists(p):
        check(False, f'signal_seed{s}.json present')
        continue
    j = json.load(open(p))
    sigs[s] = j
    ad = j['adabn']
    check(j['limit'] == 0 and j['teacher_ckpt_sha256'] == cfg['teacher_sha256'][str(s)],
          f'seed {s}: no --limit, teacher sha256 equals the pin')
    check(ad['n_bn'] > 0 and ad['num_batches_tracked'] == [cfg['expected_images']['idrid_train']] and
          ad['n_pool'] == cfg['expected_images']['idrid_train'],
          f'seed {s}: adabn on {ad["n_pool"]} pool images, {ad["n_bn"]} BN layers, num_batches_tracked '
          f'{ad["num_batches_tracked"]}')
    check(ad['weights_identical'] and ad['finite'] and ad['var_nonneg'],
          f'seed {s}: adabn weights identical to the teacher, statistics finite, variances >= 0')
    check(ad['reproduce_max_rel_diff'] <= cfg['adabn']['reproduce_rel_tol'] and ad['max_abs_change_vs_teacher'] > 0,
          f'seed {s}: adabn reproduced (max rel diff {ad["reproduce_max_rel_diff"]:.2e}), statistics changed '
          f'(max {ad["max_abs_change_vs_teacher"]:.3g})')
    for key, sp in j['splits'].items():
        rng_ok = all(0.0 <= lo <= hi <= 1.0 for lo, hi in sp['prob_range'].values())
        check(sp['n_images'] == cfg['expected_images'][key] and sp['tta_identity_max_abs_diff'] <= cfg['tta_identity_tol']
              and sp['r1_dump_max_level_diff'] <= cfg['r1_dump_max_level_diff'] and rng_ok,
              f'seed {s} {key}: {sp["n_images"]} images, tta identity {sp["tta_identity_max_abs_diff"]:.2e}, '
              f'R1 dump max level diff {sp["r1_dump_max_level_diff"]} '
              f'({sp["r1_dump_share_pixels_diff"]:.2e} of pixels), probabilities in [0, 1]')
md = json.load(open(os.path.join(src, 'measure_done.json')))
check(md['limit'] == 0 and sorted(md['seeds']) == seeds and sorted(md['ens_seeds']) == seeds,
      f'measure: seeds {md["seeds"]}, ensemble of teachers {md["ens_seeds"]}, no --limit')

# ---------- 3. recomputation ----------
say('\n== 3. recomputation')
CT = pd.read_csv(os.path.join(src, 'counts_r3.csv'), dtype={'stem': str})
nchk, nbad, nens = 0, 0, 0
for stem in md['check_stems']:
    d = os.path.join(src, 'check', stem)
    lab = C.read_png(os.path.join(d, 'lab.png'))
    tq = {s: C.read_png(os.path.join(d, f'teacher_seed{s}.png')) for s in seeds}
    eq = C.read_png(os.path.join(d, 'ens.png'))
    acc = sum(tq[s].astype(np.float64) for s in seeds)
    mine_ens = np.rint(acc / len(seeds) / 255.0 * 255.0).astype(np.uint8)
    nens += int(np.array_equal(mine_ens, eq))
    for s in seeds:
        sq = {sig: C.read_png(os.path.join(d, f'{sig}_seed{s}.png')) for sig in R.GPU_SIGS}
        sq['ens'] = eq
        for i, l in enumerate(R.LESIONS):
            gt = C.bit(lab, i)
            for sig in R.ALL_SIGS:
                mine = R.counts(tq[s][..., i], sq[sig][..., i], gt)
                row = CT[(CT.signal == sig) & (CT.seed == s) & (CT.ds == 'idrid_train') & (CT.stem == stem) &
                         (CT.lesion == l)]
                nchk += 1
                nbad += int(len(row) != 1 or any(int(row[k].iloc[0]) != v for k, v in mine.items()))
check(nchk > 0 and nbad == 0, f'counts of the check images recomputed: {nchk - nbad}/{nchk}')
check(nens == len(md['check_stems']), f'ensemble map of the check images recomputed: {nens}/{len(md["check_stems"])}')
APt = pd.read_csv(os.path.join(src, 'ap_r3.csv'))
Hz = np.load(os.path.join(src, 'hist_r3.npz'))
maxd = 0.0
for _, r in APt.iterrows():
    k = f'{r.signal}|{r.seed}|{r.ds}|{r.lesion}'
    v = R.ap_hist(Hz[k + '|pos'], Hz[k + '|neg'])
    if not (np.isnan(v) and np.isnan(r.ap_pooled)):
        maxd = max(maxd, abs(v - r.ap_pooled))
check(maxd < 1e-12, f'pooled AP recomputed from the histograms: {len(APt)} rows, max diff {maxd:.2e}')
gs = json.load(open(os.path.join(src, 'gates_r3.json')))
gl = R.gate(CT, cfg)
same = gl['decision'] == gs['decision'] and gl['selected'] == gs['selected'] and all(
    a['passes'] == b['passes'] and (abs(a['recovery'] - b['recovery']) < 1e-12 or
                                    (np.isnan(a['recovery']) and np.isnan(b['recovery'])))
    for a, b in zip(gl['table'], gs['table']))
check(same, f'gate recomputed from counts_r3.csv: decision {gl["decision"]}, selected {gl["selected"]}')
if fails:
    say('\nIntegrity failed: the gate is not read.')
    finish()

# ---------- 4. gate ----------
say('\n== 4. gate G-R3 (IDRiD pool, EX and HE, seed mean of pooled-pixel ratios)')
G = pd.DataFrame(gl['table'])
G['precision_drop'] = G.teacher_precision - G.precision
say(G.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
G.to_csv(os.path.join(out, 'r3_gate.csv'), index=False)
say(f'\nDecision: {gl["decision"]}. Passing signals: {gl["passing"] or "none"}. Selected for R3-1: '
    f'{gl["selected"] or "none (R3 stops at R3-0)"}')


# ---------- 5. descriptive ----------
def ratios(ds):
    rows = []
    P = CT[CT.ds == ds]
    for (sig, l, s), d in P.groupby(['signal', 'lesion', 'seed']):
        t = d[R.CNT].sum()
        rows.append(dict(signal=sig, lesion=l, seed=s, miss_share=t.miss / t.gt_pixels if t.gt_pixels else np.nan,
                         recovery=t.recovered / t.miss if t.miss else np.nan,
                         precision=t.sig_pos_true / t.sig_pos if t.sig_pos else np.nan,
                         teacher_precision=t.t_pos_true / t.t_pos if t.t_pos else np.nan,
                         recall=t.sig_pos_true / t.gt_pixels if t.gt_pixels else np.nan,
                         teacher_recall=t.t_pos_true / t.gt_pixels if t.gt_pixels else np.nan))
    return pd.DataFrame(rows).groupby(['signal', 'lesion']).mean(numeric_only=True).drop(columns='seed').reset_index()


say('\n== 5. descriptive')
for ds in ('idrid_train', 'ddr_valid'):
    D = ratios(ds)
    D.to_csv(os.path.join(out, f'r3_ratios_{ds}.csv'), index=False)
    say(f'\n{ds}: seed means of pooled-pixel ratios (miss = true pixels with teacher p < 0.1)')
    say(D.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
A = APt.groupby(['ds', 'lesion', 'signal']).ap_pooled.mean().unstack('signal')
A = A[['teacher'] + list(R.ALL_SIGS)]
A.to_csv(os.path.join(out, 'r3_pooled_ap.csv'))
say('\npooled pixel AP, seed mean (ens is one map; its value repeats over seeds)')
say(A.to_string(float_format=lambda v: f'{v:.4f}'))
finish()
