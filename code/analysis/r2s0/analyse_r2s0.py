#!/usr/bin/env python3
"""analyse_r2s0.py -- adjudicates a plan R2 stage 0 return (PREREG/PREREG_R2S0.md, locked 2026-11-15, sha256
39bdd844...1311). CPU.
1. MANIFEST of the return; package MANIFEST equals the shipped package's; config used equals the shipped config.
2. Integrity (§7): G0 PASS without --limit; every student initialised from its pinned own-seed R1 teacher, mode
   student, no --limit; every inference on its run's checkpoint, probabilities in [0, 1], 27 / 225 images; all
   expected runs present.
3. R1 comparators (teacher, st-none on IDRiD test and DDR test) read from the adjudicated R1 return, each file
   checked against that return's MANIFEST.
4. H-S0a (st-recall_oracle > R1 st-none) and H-S0b (st-recall_oracle > teacher), EX and HE, per-image AP over IDRiD
   test images holding the lesion, seed mean per image; one-sided Wilcoxon signed-rank, zero differences dropped,
   Holm over 4; case bootstrap of the mean difference (2000, seed 12345, a fresh generator per comparison). Gate to
   stage 1 (§5).
5. Descriptive (§6): every arm on IDRiD and DDR test, MA, run-to-run noise from st-none-rerun seed 0, pseudo-label
   quality on the pool.
USAGE: python -I analyse_r2s0.py <r2s0_out> <R1 return r1_out> <out dir> <shipped package dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, r1, out, pkg = sys.argv[1:5]
NBOOT, BSEED = 2000, 12345
NEW = ['st-recall_oracle', 'st-both_oracle', 'st-truelabel']
TESTS = [('H-S0a', 'st-recall_oracle', 'st-none'), ('H-S0b', 'st-recall_oracle', 'teacher')]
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
    """MANIFEST as {relative path with '/' separators: sha256}. pack_s62h writes os.path.relpath, so a return packed
    on Windows (the SYNTHETIC test) has backslashes and one packed on the server has slashes."""
    return {r.replace('\\', '/'): h for h, r in (l.split('  ', 1) for l in open(os.path.join(d, 'MANIFEST.sha256'),
                                                                               encoding='utf-8').read().splitlines() if l)}


def finish():
    with open(os.path.join(out, 'adjudication_r2s0.txt'), 'x', encoding='utf-8') as f:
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
cu = os.path.join(src, 'r2s0_config_used.json')
check(sha(cu) == sha(os.path.join(pkg, 'r2s0_config.json')), 'config used equals the shipped r2s0_config.json')
cfg = json.load(open(cu))
seeds = [int(s) for s in cfg['seeds']]
pins = {int(k): v for k, v in cfg['teacher_sha256'].items()}

# ---------- 2. integrity ----------
say('\n== 2. integrity')
g0 = json.load(open(os.path.join(src, 'g0.json')))
check(g0['result'] == 'PASS' and g0['limit'] == 0 and sorted(g0['seeds']) == seeds,
      f'G0: R1 none and oracle pseudo-labels reproduced for seeds {g0["seeds"]} (limit {g0["limit"]})')
done = {d: json.load(open(os.path.join(src, 'runs', d, 'done.json'))) for d in sorted(os.listdir(os.path.join(src, 'runs')))}
want = {f'{t}_seed{s}' for t in NEW for s in seeds} | {f'st-{cfg["rerun_arm"]}-rerun_seed{cfg["rerun_seed"]}'}
check(want == set(done), f'runs present: {len(done)} of {len(want)} expected, extra {sorted(set(done) - want)}')
bad_init = [k for k, v in done.items() if v['init_ckpt_sha256'] != pins[v['seed']] or v['mode'] != 'student']
check(not bad_init, f'all {len(done)} students initialised from their pinned own-seed R1 teacher {bad_init[:3]}')
check({v['limit'] for v in done.values()} == {0}, 'no run used --limit')
infos = {f[:-5]: json.load(open(os.path.join(src, 'metrics', f))) for f in sorted(os.listdir(os.path.join(src, 'metrics')))
         if f.endswith('.json')}
check(len(infos) == 2 * len(want), f'{len(infos)} inference outputs (expected {2 * len(want)})')
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in infos.values()), 'probabilities in [0, 1] in every inference')
mism = [k for k, j in infos.items() if done[os.path.basename(j['run'])]['ckpt_sha256'] != j['ckpt_sha256']]
check(not mism, f'every inference used its run\'s checkpoint {mism[:3]}')
exp = cfg['expected_test_images']
check(all(j['n_images'] == exp[j['ds']] for j in infos.values()), 'image counts 27 (IDRiD test) and 225 (DDR test)')

# ---------- 3. R1 comparators ----------
say('\n== 3. R1 comparators from the adjudicated R1 return')
m1 = manifest(r1)
need = [f'metrics/{t}_seed{s}_{ds}_test.{e}' for t in ('teacher', 'st-none') for s in seeds for ds in ('idrid', 'ddr')
        for e in ('csv', 'json')]
bad1 = [r for r in need if r not in m1 or sha(os.path.join(r1, r)) != m1[r]]
check(not bad1, f'{len(need) - len(bad1)}/{len(need)} R1 comparator files match the R1 MANIFEST {bad1[:3]}')
r1_teacher_ok = all(json.load(open(os.path.join(r1, 'runs', f'teacher_seed{s}', 'done.json')))['ckpt_sha256'] == pins[s]
                    for s in seeds)
check(r1_teacher_ok, 'pinned teacher sha256 equal the R1 return records')
if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()


# ---------- 4. hypotheses ----------
def per_image(tag, ds, root, seed_list=None, col='ap'):
    fr = [pd.read_csv(os.path.join(root, 'metrics', f'{tag}_seed{s}_{ds}_test.csv'), dtype={'stem': str})
          for s in (seed_list or seeds)]
    return pd.concat(fr, ignore_index=True).groupby(['lesion', 'stem'])[col].mean()


def paired(a, b, lesion):
    j = pd.concat([a.loc[lesion], b.loc[lesion]], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=float(lo), ci_hi=float(hi), p=p)


AP = {}
for ds in ('idrid', 'ddr'):
    AP[ds] = {t: per_image(t, ds, src) for t in NEW}
    AP[ds].update({t: per_image(t, ds, r1) for t in ('teacher', 'st-none')})
say('\n== 4. confirmatory (per-image AP, IDRiD test, images holding the lesion, seed mean per image)')
R = []
for name, a, b in TESTS:
    for l in ('EX', 'HE'):
        r = dict(test=name, lesion=l, a=a, b=b)
        r.update(paired(AP['idrid'][a], AP['idrid'][b], l))
        R.append(r)
R = pd.DataFrame(R)
o = np.argsort(R.p.to_numpy())
m = len(R)
R.loc[R.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * R.p.to_numpy()[o]))
R['supported'] = (R.p_holm < 0.05) & (R.ci_lo > 0)
say(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for _, r in R.iterrows():
    say(f'{r.test} {r.lesion}: {"SUPPORTED" if r.supported else "NOT supported"}')
R.to_csv(os.path.join(out, 'r2s0_confirmatory.csv'), index=False)
ha = R[R.test == 'H-S0a']
hb = R[R.test == 'H-S0b']
if ha.supported.any():
    say(f'\nGate (§5): H-S0a holds for {", ".join(ha[ha.supported].lesion)} -> stage 1 may be built.')
    if not hb.supported.any():
        say('H-S0b holds for neither lesion: even a perfect recall-side method is not shown to beat the teacher on '
            'IDRiD; stage 1 is read with that limit.')
else:
    say('\nGate (§5): H-S0a holds for neither EX nor HE -> plan R2 stops; missed lesions taught as background are '
        'not shown to cause the harm.')

# ---------- 5. descriptive ----------
say('\n== 5. descriptive')
rows = []
for ds in ('idrid', 'ddr'):
    for t, s in AP[ds].items():
        for l in ('MA', 'HE', 'EX'):
            rows.append(dict(ds=ds, arm=t, lesion=l, n_img=int(s.loc[l].notna().sum()), ap_per_image=s.loc[l].mean()))
D = pd.DataFrame(rows).pivot_table(index=['ds', 'lesion'], columns='arm', values='ap_per_image')
D = D[['teacher', 'st-none'] + NEW]
D.to_csv(os.path.join(out, 'r2s0_arms.csv'))
say('mean per-image AP per arm (teacher and st-none from R1)')
say(D.to_string(float_format=lambda v: f'{v:.4f}'))
X = []
for ds in ('idrid', 'ddr'):
    for a in NEW:
        for b in ('teacher', 'st-none'):
            for l in ('MA', 'HE', 'EX'):
                r = dict(ds=ds, a=a, b=b, lesion=l)
                r.update(paired(AP[ds][a], AP[ds][b], l))
                X.append(r)
X = pd.DataFrame(X).rename(columns={'p': 'p_greater_unadjusted'})
X.to_csv(os.path.join(out, 'r2s0_descriptive_pairs.csv'), index=False)
say('\npaired differences, descriptive, unadjusted')
say(X[['ds', 'a', 'b', 'lesion', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'p_greater_unadjusted']].to_string(
    index=False, float_format=lambda v: f'{v:.4f}'))
rs = cfg['rerun_seed']
N = []
for ds in ('idrid', 'ddr'):
    a = per_image(f'st-{cfg["rerun_arm"]}-rerun', ds, src, [rs])
    b = per_image('st-none', ds, r1, [rs])
    for l in ('MA', 'HE', 'EX'):
        j = pd.concat([a.loc[l], b.loc[l]], axis=1, keys=['a', 'b']).dropna()
        N.append(dict(ds=ds, lesion=l, n=len(j), mean_abs_diff=float((j.a - j.b).abs().mean()),
                      mean_diff=float((j.a - j.b).mean())))
N = pd.DataFrame(N)
N.to_csv(os.path.join(out, 'r2s0_noise.csv'), index=False)
say(f'\nrun-to-run noise: st-none rerun vs R1 st-none, seed {rs}, per-image AP')
say(N.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for _, r in ha.iterrows():
    nz = N[(N.ds == 'idrid') & (N.lesion == r.lesion)].mean_abs_diff.iloc[0]
    say(f'H-S0a {r.lesion}: mean effect {r.mean_diff:+.4f} vs single-seed noise {nz:.4f}'
        + (' -> within run-to-run variation (§6)' if abs(r.mean_diff) < nz else ''))
Q = pd.read_csv(os.path.join(src, 'pseudo_quality_pool.csv'), dtype={'stem': str})
q = Q.groupby(['lesion', 'arm'])[['gt_pixels', 'true_label', 'true_ignore', 'true_background', 'false_label',
                                  'false_ignore']].sum()
for c in ('true_label', 'true_ignore', 'true_background'):
    q[c + '_share'] = q[c] / q.gt_pixels.where(q.gt_pixels > 0)
q = q.reset_index()
q.to_csv(os.path.join(out, 'r2s0_pseudo_quality.csv'), index=False)
say('\npseudo-label quality on the IDRiD pool, seeds pooled: shares of true lesion pixels, false pixels as counts')
say(q[['lesion', 'arm', 'true_label_share', 'true_ignore_share', 'true_background_share', 'false_label',
       'false_ignore']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
finish()
