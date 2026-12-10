#!/usr/bin/env python3
"""analyse_r2s1.py -- adjudicates a plan R2 stage 1 return (PREREG/PREREG_R2S1.md, locked 2026-11-15, sha256
fc47f9f8...ad275). CPU.
1. MANIFEST of the return; package MANIFEST equals the shipped package's; config used equals the shipped config.
2. Integrity (§7): G0 PASS without --limit; 9 students from their pinned own-seed R1 teacher, no --limit; every
   inference on its run's checkpoint, probabilities in [0, 1], 27 / 225 images.
3. Refit (§7): selector and tau refitted here from cand_ddr_valid.csv / conf_ddr_valid.csv with the shipped
   r2s1_pseudo.fit_promote (tau equal, coefficients within 1e-6, fitted flag equal); band and acp pseudo-labels of the
   check images recomputed from the returned probability dumps with the shipped build() and compared byte for byte.
4. Comparators: teacher and st-none from the R1 return, st-recall_oracle from the stage 0 return, each file checked
   against its return's MANIFEST.
5. H-S1a (band > st-none), H-S1b (acp > band), H-S1c (acp > teacher), EX and HE, per-image AP over IDRiD test images
   holding the lesion, seed mean per image; one-sided Wilcoxon signed-rank, zero differences dropped, Holm over 6; case
   bootstrap of the mean difference (2000, seed 12345, fresh generator per comparison). An A2-S1 lesion makes its
   H-S1b and H-S1c not testable (excluded from Holm). Carry-forward rule (§5).
6. Descriptive (§6): gap closed against st-recall_oracle, band25, MA, DDR test, pseudo-label quality, promoted
   candidates' precision on the pool against DDR valid.
USAGE: python -I analyse_r2s1_lowmem.py <r2s1_out> <R1 r1_out> <stage 0 r2s0_out> <out dir> <shipped package dir> <recompute result dir>
LOWMEM COPY of analyse_r2s1.py (sha256 b8a25ed1...5557), made by patch_analyse_lowmem.py."""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, r1, s0, out, pkg = sys.argv[1:6]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r2s1_pseudo as P  # noqa: E402

NBOOT, BSEED, COEF_TOL = 2000, 12345, 1e-6
NEW = ['st-band', 'st-acp', 'st-band25']
TESTS = [('H-S1a', 'st-band', 'st-none'), ('H-S1b', 'st-acp', 'st-band'), ('H-S1c', 'st-acp', 'teacher')]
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
    with open(os.path.join(out, 'adjudication_r2s1.txt'), 'x', encoding='utf-8') as f:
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
cu = os.path.join(src, 'r2s1_config_used.json')
check(sha(cu) == sha(os.path.join(pkg, 'r2s1_config.json')), 'config used equals the shipped r2s1_config.json')
cfg = json.load(open(cu))
seeds = [int(s) for s in cfg['seeds']]
pins = {int(k): v for k, v in cfg['teacher_sha256'].items()}

# ---------- 2. integrity ----------
say('\n== 2. integrity')
fin = json.load(open(os.path.join(src, 'stage1_pseudo_done.json')))
check(fin['result'] == 'PASS' and fin['limit'] == 0 and sorted(fin['seeds']) == seeds and
      all(v['n_mismatch'] == 0 for v in fin['g0'].values()),
      f'G0: R1 none pseudo-labels reproduced for seeds {fin["seeds"]} on {fin["n_pool"]} pool images')
done = {d: json.load(open(os.path.join(src, 'runs', d, 'done.json'))) for d in sorted(os.listdir(os.path.join(src, 'runs')))}
want = {f'{t}_seed{s}' for t in NEW for s in seeds}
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

# ---------- 3. refit and recomputation ----------
say('\n== 3. refit of the promotion selector and recomputation of the check pseudo-labels')
srv = json.load(open(os.path.join(src, 'ops_s1.json')))
ops_srv = srv['ops']
CT = pd.read_csv(os.path.join(src, 'cand_ddr_valid.csv'), dtype={'stem': str})
KT = pd.read_csv(os.path.join(src, 'conf_ddr_valid.csv'), dtype={'stem': str})
maxd = 0.0
for l in C.LESIONS:
    k = KT[KT.lesion == l]
    cp = k.n_conf_true.sum() / k.n_conf.sum() if k.n_conf.sum() else float('nan')
    loc = P.fit_promote(CT[CT.lesion == l].reset_index(drop=True), cp, cfg['min_n'])
    s = ops_srv[l]
    ok = loc['fitted'] == s['fitted'] and loc['n_cand'] == s['n_cand'] and loc['n_true'] == s['n_true']
    if loc['fitted'] and s['fitted']:
        d = max(abs(loc['intercept'] - s['intercept']), float(np.max(np.abs(np.array(loc['coef']) - np.array(s['coef'])))))
        maxd = max(maxd, d)
        ok = ok and d <= COEF_TOL and loc['tau'] == s['tau']
    check(ok, f'{l}: {loc["n_cand"]} candidates ({loc["n_true"]} true), confident precision {cp:.3f}, '
          + (f'tau {loc["tau"]}, promoted {loc["n_promoted_ddr_valid"]} at precision '
             f'{loc["promoted_precision_ddr_valid"]:.3f}' if loc['fitted'] else loc.get('reason', 'not fitted')))
say(f'max |coef diff| {maxd:.3g}')
nchk, nbad = 0, 0
for s in seeds:
    ck = os.path.join(src, 'check', f'seed{s}')
    for f in sorted(glob.glob(os.path.join(ck, 'prob', '*.png'))):
        # LOWMEM COPY: result of recompute_check_r2s1.py for this image (same build() and comparison, own process)
        j = json.load(open(os.path.join(sys.argv[6], f'seed{s}_{os.path.splitext(os.path.basename(f))[0]}.json')))
        for arm in ('band', 'acp'):
            nchk += 1
            nbad += int(not j[arm])
check(nchk == 2 * len(seeds) * P.N_CHECK and nbad == 0,
      f'check pseudo-labels recomputed byte for byte: {nchk - nbad}/{nchk}')
not_fit = [l for l in ('EX', 'HE') if not ops_srv[l]['fitted']]
if not_fit:
    say(f'A2-S1: selector not fitted for {not_fit}; st-acp equals st-band there, its hypotheses are not testable')

# ---------- 4. comparators ----------
say('\n== 4. comparators')
for root, tags, name in ((r1, ('teacher', 'st-none'), 'R1'), (s0, ('st-recall_oracle',), 'stage 0')):
    m1 = manifest(root)
    need = [f'metrics/{t}_seed{s}_{ds}_test.{e}' for t in tags for s in seeds for ds in ('idrid', 'ddr')
            for e in ('csv', 'json')]
    b1 = [r for r in need if r not in m1 or sha(os.path.join(root, r)) != m1[r]]
    check(not b1, f'{len(need) - len(b1)}/{len(need)} {name} comparator files match the {name} MANIFEST {b1[:3]}')
if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()


# ---------- 5. hypotheses ----------
def per_image(tag, ds, root):
    fr = [pd.read_csv(os.path.join(root, 'metrics', f'{tag}_seed{s}_{ds}_test.csv'), dtype={'stem': str}) for s in seeds]
    return pd.concat(fr, ignore_index=True).groupby(['lesion', 'stem']).ap.mean()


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
    AP[ds]['st-recall_oracle'] = per_image('st-recall_oracle', ds, s0)
say('\n== 5. confirmatory (per-image AP, IDRiD test, images holding the lesion, seed mean per image)')
R = []
for name, a, b in TESTS:
    for l in ('EX', 'HE'):
        r = dict(test=name, lesion=l, a=a, b=b, testable=not (name != 'H-S1a' and l in not_fit))
        r.update(paired(AP['idrid'][a], AP['idrid'][b], l))
        R.append(r)
R = pd.DataFrame(R)
R['p_holm'] = np.nan
T_ = R[R.testable]
o = np.argsort(T_.p.to_numpy())
m = len(T_)
R.loc[T_.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * T_.p.to_numpy()[o]))
R['supported'] = R.testable & (R.p_holm < 0.05) & (R.ci_lo > 0)
say(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for _, r in R.iterrows():
    say(f'{r.test} {r.lesion}: ' + ('not testable (A2-S1)' if not r.testable else
                                    'SUPPORTED' if r.supported else 'NOT supported'))
R.to_csv(os.path.join(out, 'r2s1_confirmatory.csv'), index=False)
sup = lambda t: list(R[(R.test == t) & R.supported].lesion)
if sup('H-S1b'):
    carry = 'st-acp'
elif sup('H-S1a'):
    carry = 'st-band'
else:
    carry = None
say(f'\nCarry-forward (§5): ' + (f'{carry} goes to stages 2 and 3 (H-S1b for {sup("H-S1b")}, H-S1a for '
                                   f'{sup("H-S1a")}).' if carry else
                                   'neither H-S1b nor H-S1a holds -> plan R2 stops; no label-free method captured the '
                                   'stage 0 gain.'))
say(f'H-S1c (beats the teacher): {sup("H-S1c") or "no lesion type"}')

# ---------- 6. descriptive ----------
say('\n== 6. descriptive')
rows = []
for ds in ('idrid', 'ddr'):
    for t, s in AP[ds].items():
        for l in ('MA', 'HE', 'EX'):
            rows.append(dict(ds=ds, arm=t, lesion=l, ap_per_image=s.loc[l].mean()))
D = pd.DataFrame(rows).pivot_table(index=['ds', 'lesion'], columns='arm', values='ap_per_image')
D = D[['teacher', 'st-none', 'st-band', 'st-band25', 'st-acp', 'st-recall_oracle']]
D.to_csv(os.path.join(out, 'r2s1_arms.csv'))
say('mean per-image AP per arm (teacher and st-none from R1, st-recall_oracle from stage 0)')
say(D.to_string(float_format=lambda v: f'{v:.4f}'))
X = []
for ds in ('idrid', 'ddr'):
    for a in NEW:
        for b in ('teacher', 'st-none', 'st-band', 'st-recall_oracle'):
            if a == b:
                continue
            for l in ('MA', 'HE', 'EX'):
                r = dict(ds=ds, a=a, b=b, lesion=l)
                r.update(paired(AP[ds][a], AP[ds][b], l))
                X.append(r)
X = pd.DataFrame(X).rename(columns={'p': 'p_greater_unadjusted'})
X.to_csv(os.path.join(out, 'r2s1_descriptive_pairs.csv'), index=False)
say('\npaired differences, descriptive, unadjusted')
say(X[['ds', 'a', 'b', 'lesion', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'p_greater_unadjusted']].to_string(
    index=False, float_format=lambda v: f'{v:.4f}'))
say('\ngap closed on IDRiD test: (arm - st-none) / (st-recall_oracle - st-none), case bootstrap')
G = []
for a in NEW:
    for l in ('EX', 'HE', 'MA'):
        j = pd.concat([AP['idrid'][t].loc[l] for t in (a, 'st-none', 'st-recall_oracle')], axis=1,
                      keys=['a', 'n', 'o']).dropna().to_numpy()
        f = lambda w: (w[:, 0].mean() - w[:, 1].mean()) / (w[:, 2].mean() - w[:, 1].mean())
        bs = [f(j[ix]) for ix in np.random.default_rng(BSEED).integers(0, len(j), (NBOOT, len(j)))]
        G.append(dict(arm=a, lesion=l, gap_closed=f(j), ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5),
                      oracle_minus_none=float(j[:, 2].mean() - j[:, 1].mean())))
G = pd.DataFrame(G)
G.to_csv(os.path.join(out, 'r2s1_gap_closed.csv'), index=False)
say(G.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Q = pd.read_csv(os.path.join(src, 'pseudo_quality_pool.csv'), dtype={'stem': str})
q = Q.groupby(['lesion', 'arm'])[['gt_pixels', 'true_label', 'true_ignore', 'true_background', 'false_label',
                                  'false_ignore']].sum()
for c in ('true_label', 'true_ignore', 'true_background'):
    q[c + '_share'] = q[c] / q.gt_pixels.where(q.gt_pixels > 0)
q['label_pixel_precision'] = q.true_label / (q.true_label + q.false_label).where((q.true_label + q.false_label) > 0)
q = q.reset_index()
q.to_csv(os.path.join(out, 'r2s1_pseudo_quality.csv'), index=False)
say('\npseudo-label quality on the IDRiD pool, seeds pooled')
say(q[['lesion', 'arm', 'true_label_share', 'true_ignore_share', 'true_background_share', 'label_pixel_precision',
       'false_label', 'false_ignore']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
CP = pd.read_csv(os.path.join(src, 'cand_pool.csv'), dtype={'stem': str})
pr = []
for l in C.LESIONS:
    c = CP[CP.lesion == l]
    o_ = ops_srv[l]
    pr.append(dict(lesion=l, fitted=o_['fitted'], tau=o_.get('tau'), pool_candidates=len(c),
                   pool_true=int(c.label.sum()) if len(c) else 0, pool_promoted=int(c.promoted.sum()) if len(c) else 0,
                   pool_promoted_precision=float(c[c.promoted == 1].label.mean()) if len(c) and c.promoted.sum() else np.nan,
                   ddr_valid_promoted_precision=o_.get('promoted_precision_ddr_valid'),
                   ddr_valid_confident_precision=o_['conf_precision']))
PRm = pd.DataFrame(pr)
PRm.to_csv(os.path.join(out, 'r2s1_promotion.csv'), index=False)
say('\npromoted sub-threshold candidates: precision on the IDRiD pool (labels read here only) against DDR valid')
say(PRm.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
finish()
