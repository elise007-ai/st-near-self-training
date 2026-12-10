#!/usr/bin/env python3
"""analyse_r1.py -- adjudicates an R1 return (PREREG/PREREG_R1.md, locked, sha256 c89a1adb...018e). CPU.
1. MANIFEST of the return; package MANIFEST equals the shipped package's; config used equals the shipped config.
2. Integrity (prereg §8): every inference json has probabilities in [0, 1]; every inference used the checkpoint
   recorded in its run's done.json; every student was initialised from its own-seed teacher; image counts.
3. Refit (prereg §8): operator fitting rerun here from comp/units/edges_ddr_valid.csv with the same r1_core; size A
   and keep threshold must be equal, selector coefficients within 1e-6; A1 and G recomputed from the returned files.
4. If the decision is go: H-R1 and H-R2 (prereg §6) on per-image AP over IDRiD test images holding the lesion,
   seed-averaged per image; one-sided Wilcoxon signed-rank, zero differences dropped, Holm over 4; case bootstrap of
   the mean difference (2000, seed 12345, a fresh generator per comparison). Positive control C-R, then descriptive
   tables (pooled AP with case bootstrap, Dice, lesion F1, granularity-controlled F1, DDR test, MA, mask filtering,
   pseudo-label quality, gap closed).
Operationalisation fixed before any R1 output exists: C-R uses the same test as §6, unadjusted, one-sided, and needs
p < 0.05 and a CI above 0 for st-none > teacher or ft-src > teacher.
USAGE: python -I analyse_r1.py <r1_out dir> <out dir> <shipped package dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src, out, pkg = sys.argv[1:4]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402

TAGS = ['teacher', 'ft-src', 'st-none', 'st-size', 'st-sel', 'st-oracle']
TESTS = [('H-R1', 'st-sel', 'st-none'), ('H-R2', 'st-sel', 'st-size')]
CONTROLS = [('C-R a', 'st-none', 'teacher'), ('C-R b', 'ft-src', 'teacher')]
NBOOT, BSEED, COEF_TOL = 2000, 12345, 1e-6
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


os.makedirs(out, exist_ok=True)
if os.listdir(out):
    sys.exit(f'STOP: {out} is not empty; nothing overwritten')

# ---------- 1. manifests ----------
say('== 1. manifests')
man = [l.split('  ', 1) for l in open(os.path.join(src, 'MANIFEST.sha256'), encoding='utf-8').read().splitlines() if l]
bad = [r for h, r in man if not os.path.exists(os.path.join(src, r)) or sha(os.path.join(src, r)) != h]
check(not bad, f'return MANIFEST {len(man) - len(bad)}/{len(man)}')
pm = open(os.path.join(src, 'package_MANIFEST.sha256'), encoding='utf-8').read()
check(pm == open(os.path.join(pkg, 'MANIFEST.sha256'), encoding='utf-8').read(), 'package MANIFEST equals the shipped one')
cfg_used = os.path.join(src, 'r1_config_used.json')
cfg = json.load(open(cfg_used))
check(sha(cfg_used) == sha(os.path.join(pkg, 'r1_config.json')), 'config used equals the shipped r1_config.json')
gates = json.load(open(os.path.join(src, 'gates.json')))
seeds = sorted(int(s) for s in json.load(open(os.path.join(src, 'ops', 'ops.json')))['seeds'])
say(f'seeds {seeds}; decision {gates["decision"]}')

# ---------- 2. integrity ----------
say('\n== 2. integrity')
done = {}
for d in sorted(os.listdir(os.path.join(src, 'runs'))):
    done[d] = json.load(open(os.path.join(src, 'runs', d, 'done.json')))
infos = {}
for f in sorted(os.listdir(os.path.join(src, 'metrics'))):
    if f.endswith('.json'):
        infos[f[:-5]] = json.load(open(os.path.join(src, 'metrics', f)))
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in infos.values()),
      f'probabilities in [0, 1] in all {len(infos)} inference outputs '
      f'(min {min(j["pmin"] for j in infos.values()):.3g}, max {max(j["pmax"] for j in infos.values()):.3g})')
mism = [k for k, j in infos.items() if done[os.path.basename(j['run'])]['ckpt_sha256'] != j['ckpt_sha256']]
check(not mism, f'every inference used its run\'s checkpoint ({len(infos)} checked) {mism[:3]}')
st = {k: v for k, v in done.items() if v['mode'] == 'student'}
bad_init = [k for k, v in st.items() if v['init_ckpt_sha256'] != done[f'teacher_seed{v["seed"]}']['ckpt_sha256']]
check(not bad_init, f'all {len(st)} students initialised from their own-seed teacher {bad_init[:3]}')
lim = {v['limit'] for v in done.values()}
check(lim == {0}, f'no run used --limit (limits {sorted(lim)})')
exp = cfg['expected_images']
cnt_bad = [k for k, j in infos.items() if j['n_images'] != exp[j['ds']][j['split']]]
check(not cnt_bad, f'image counts equal the expected split sizes {cnt_bad[:3]}')
want = {f'{t}_seed{s}' for s in seeds for t in ['teacher'] + TAGS[1:]} if gates['decision'] == 'go' else \
    {f'teacher_seed{s}' for s in seeds}
check(want <= set(done), f'all expected runs present ({len(want)})')

# ---------- 3. refit ----------
say('\n== 3. refit of the operators from the returned DDR-valid tables')
ops_srv = json.load(open(os.path.join(src, 'ops', 'ops.json')))['ops']
T = {nm: pd.read_csv(os.path.join(src, 'ops', f'{nm}_ddr_valid.csv'), dtype={'stem': str}) for nm in
     ('units', 'comp', 'edges')}
maxd = 0.0
for l in C.LESIONS:
    U, Cl, El = (T[nm][T[nm].lesion == l].drop(columns='lesion').reset_index(drop=True)
                 for nm in ('units', 'comp', 'edges'))
    loc = C.fit_lesion(U, Cl, El, cfg['A2_min_false'])
    s, ls = ops_srv[l], loc
    ok = ls['size_A'] == s['size_A'] and abs(ls['headroom'] - s['headroom']) < 1e-9 and \
        ls['sel']['fitted'] == s['sel']['fitted']
    if ls['sel']['fitted'] and s['sel']['fitted']:
        d = max(abs(ls['sel']['intercept'] - s['sel']['intercept']),
                float(np.max(np.abs(np.array(ls['sel']['coef']) - np.array(s['sel']['coef'])))))
        maxd = max(maxd, d)
        ok = ok and d <= COEF_TOL and ls['sel']['threshold'] == s['sel']['threshold']
    check(ok, f'{l}: size A {ls["size_A"]}, sel '
          + (f'threshold {ls["sel"]["threshold"]}' if ls['sel']['fitted'] else 'not fitted (A2)')
          + f', headroom {ls["headroom"]:.4f}')
say(f'max |coef diff| {maxd:.3g}')
a1 = {l: float(np.mean([infos[f'teacher_seed{s}_ddr_valid']['pooled_ap'][l] for s in seeds])) for l in C.LESIONS}
a1_fail = [l for l, t in cfg['A1_min_ap'].items() if not a1[l] >= t]
head = {l: ops_srv[l]['headroom'] for l in cfg['confirmatory']}
dec = 'stop_A1' if a1_fail else ('stop_G' if all(h < cfg['G_min_headroom'] for h in head.values()) else 'go')
check(dec == gates['decision'], f'decision recomputed: {dec}')
say('A1 seed-mean pooled AP, DDR valid: ' + ', '.join(f'{l} {v:.3f}' for l, v in a1.items()))
say('G headroom (oracle minus none, lesion F1, DDR valid): ' + ', '.join(f'{l} {v:.3f}' for l, v in head.items()))
say('operators: ' + json.dumps({l: dict(size_A=ops_srv[l]['size_A'], f1_none=round(ops_srv[l]['f1_none'], 4),
                                        f1_size=round(ops_srv[l]['f1_size'], 4),
                                        f1_sel=round(ops_srv[l]['sel'].get('f1_sel', np.nan), 4),
                                        f1_oracle=round(ops_srv[l]['f1_oracle'], 4)) for l in C.LESIONS}))


def finish():
    with open(os.path.join(out, 'adjudication_r1.txt'), 'x', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nRESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
    sys.exit(1 if fails else 0)


if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()
if gates['decision'] != 'go':
    say(f'\nDecision {gates["decision"]}: the prereg stops before any IDRiD prediction; no hypothesis is read.')
    finish()


# ---------- 4. hypotheses ----------
def per_image(tag, ds, col='ap'):
    fr = [pd.read_csv(os.path.join(src, 'metrics', f'{tag}_seed{s}_{ds}_test.csv'), dtype={'stem': str})
          for s in seeds]
    D = pd.concat(fr, ignore_index=True)
    return D.groupby(['lesion', 'stem'])[col].mean(), D.groupby(['lesion', 'stem']).seed.nunique()


def boot_mean(d, rng):
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def paired(a, b, lesion):
    x, y = a.loc[lesion], b.loc[lesion]
    j = pd.concat([x, y], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    lo, hi = boot_mean(d, np.random.default_rng(BSEED))
    return dict(n=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=float(lo), ci_hi=float(hi), p=p)


say('\n== 4. confirmatory (per-image AP, IDRiD test, images holding the lesion, seed mean per image)')
AP = {t: per_image(t, 'idrid') for t in TAGS}
nseed_bad = [t for t in TAGS if (AP[t][1] != len(seeds)).any()]
check(not nseed_bad, f'every image scored for every seed {nseed_bad}')
R = []
for name, a, b in TESTS:
    for l in cfg['confirmatory']:
        r = dict(test=name, lesion=l, a=a, b=b)
        r.update(paired(AP[a][0], AP[b][0], l))
        R.append(r)
R = pd.DataFrame(R)
o = np.argsort(R.p.to_numpy())
m = len(R)
adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * R.p.to_numpy()[o]))
R.loc[R.index[o], 'p_holm'] = adj
R['supported'] = (R.p_holm < 0.05) & (R.ci_lo > 0)
Cc = []
for name, a, b in CONTROLS:
    for l in cfg['confirmatory']:
        r = dict(test=name, lesion=l, a=a, b=b)
        r.update(paired(AP[a][0], AP[b][0], l))
        r['pass'] = r['p'] < 0.05 and r['ci_lo'] > 0
        Cc.append(r)
Cc = pd.DataFrame(Cc)
cr = Cc.groupby('lesion')['pass'].any().to_dict()
R['C-R_pass'] = R.lesion.map(cr)
R['read_as_evidence'] = R['C-R_pass']
say(Cc.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
say('')
say(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for _, r in R.iterrows():
    v = 'SUPPORTED' if r.supported else 'NOT supported'
    if not r['C-R_pass']:
        v += ' (C-R failed for this lesion: reported, not interpreted as evidence about filtering)'
    say(f'{r.test} {r.lesion}: {v}')
R.to_csv(os.path.join(out, 'r1_confirmatory.csv'), index=False)
Cc.to_csv(os.path.join(out, 'r1_positive_control.csv'), index=False)


# ---------- 5. descriptive ----------
def hist(tag, ds):
    H = {}
    for s in seeds:
        z = np.load(os.path.join(src, 'metrics', f'{tag}_seed{s}_{ds}_test.npz'))
        H[s] = (list(z['stems']), z['pos'], z['neg'])
    return H


def pooled(H, li):
    return float(np.mean([C.ap_hist(P[:, li].sum(0), N[:, li].sum(0)) for st, P, N in H.values()]))


def ap_rows(pos, neg):
    """Row-wise ap_hist: pos, neg (B, NB). Bins without pixels add nothing, as in r1_core.ap_hist."""
    pr, nr = pos[:, ::-1], neg[:, ::-1]
    tp, fp = np.cumsum(pr, 1), np.cumsum(nr, 1)
    P = pos.sum(1)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (pr * prec).sum(1) / P


def pooled_boot(H, li, W):
    """Seed-mean pooled AP under each bootstrap resample; W (NBOOT, n) holds case multiplicities."""
    return np.mean([ap_rows(W @ P[:, li].astype(np.float64), W @ N[:, li].astype(np.float64))
                    for st, P, N in H.values()], 0)


say('\n== 5. descriptive')
rows = []
for ds in ('idrid', 'ddr'):
    Hs = {t: hist(t, ds) for t in TAGS}
    stems0 = Hs['teacher'][seeds[0]][0]
    if any(Hs[t][s][0] != stems0 for t in TAGS for s in seeds):
        fails.append(f'{ds}: image order differs between histogram files')
    for t in TAGS:
        fr = pd.concat([pd.read_csv(os.path.join(src, 'metrics', f'{t}_seed{s}_{ds}_test.csv'), dtype={'stem': str})
                        for s in seeds])
        g = fr.groupby(['lesion', 'stem'])[['ap', 'dice', 'f1', 'f1_gran']].mean()
        for li, l in enumerate(C.LESIONS):
            gl = g.loc[l]
            rows.append(dict(ds=ds, arm=t, lesion=l, n_img_with_lesion=int(gl.ap.notna().sum()),
                             ap_per_image=gl.ap.mean(), ap_pooled=pooled(Hs[t], li), dice=gl.dice.mean(),
                             lesion_f1=gl.f1.mean(), lesion_f1_gran=gl.f1_gran.mean()))
    # pooled-AP differences with a case bootstrap (same resamples for both arms)
    n = len(stems0)
    ix = np.random.default_rng(BSEED).integers(0, n, (NBOOT, n))
    W = np.zeros((NBOOT, n))
    np.add.at(W, (np.repeat(np.arange(NBOOT), n), ix.ravel()), 1.0)
    for name, a, b in TESTS + CONTROLS:
        for li, l in enumerate(C.LESIONS):
            obs = pooled(Hs[a], li) - pooled(Hs[b], li)
            bs = pooled_boot(Hs[a], li, W) - pooled_boot(Hs[b], li, W)
            rows.append(dict(ds=ds, arm=f'{a} - {b}', lesion=l, ap_pooled=obs, ap_pooled_ci_lo=np.nanpercentile(bs, 2.5),
                             ap_pooled_ci_hi=np.nanpercentile(bs, 97.5)))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(out, 'r1_descriptive.csv'), index=False)
say(D.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

say('\ngap closed on per-image AP, IDRiD test: (st-sel - st-none) / (st-oracle - st-none), case bootstrap')
G = []
for l in C.LESIONS:
    j = pd.concat([AP[t][0].loc[l] for t in ('st-sel', 'st-none', 'st-oracle')], axis=1,
                  keys=['sel', 'none', 'orc']).dropna()
    if not len(j):
        continue
    v = j.to_numpy()
    f = lambda w: (w[:, 0].mean() - w[:, 1].mean()) / (w[:, 2].mean() - w[:, 1].mean())
    rng = np.random.default_rng(BSEED)
    bs = [f(v[ix]) for ix in rng.integers(0, len(v), (NBOOT, len(v)))]
    G.append(dict(lesion=l, gap_closed=f(v), ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5),
                  oracle_minus_none=float(v[:, 2].mean() - v[:, 1].mean())))
G = pd.DataFrame(G)
G.to_csv(os.path.join(out, 'r1_gap_closed.csv'), index=False)
say(G.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

MF = pd.read_csv(os.path.join(src, 'ops', 'maskfilter_idrid_test.csv'), dtype={'stem': str})
mf = MF.groupby(['lesion', 'op', 'stem'])[['f1', 'f1_gran', 'dice', 'ap_removed0']].mean().groupby(
    ['lesion', 'op']).mean().reset_index()
mf.to_csv(os.path.join(out, 'r1_maskfilter_idrid_test.csv'), index=False)
say('\nmask-level filtering of the teacher, IDRiD test (seed mean per image, then mean)')
say(mf.to_string(index=False, float_format=lambda v: f'{v:.4f}'))

Q = pd.read_csv(os.path.join(src, 'ops', 'pseudo_quality_idrid_train.csv'), dtype={'stem': str})
q = Q.groupby(['lesion', 'arm'])[['n_kept', 'tp_pred', 'det', 'n_gt', 'pix_kept', 'pix_kept_true', 'pix_ignore',
                                  'pix_ignore_true', 'pix_gt']].sum()
q['lesion_precision'] = q.tp_pred / q.n_kept.where(q.n_kept > 0)
q['lesion_recall'] = q.det / q.n_gt.where(q.n_gt > 0)
q['pixel_precision'] = q.pix_kept_true / q.pix_kept.where(q.pix_kept > 0)
q['true_pixels_ignored'] = q.pix_ignore_true / q.pix_gt.where(q.pix_gt > 0)
q = q.reset_index()
q.to_csv(os.path.join(out, 'r1_pseudo_quality.csv'), index=False)
say('\npseudo-label quality on IDRiD train (labels read only here), seeds pooled')
say(q[['lesion', 'arm', 'lesion_precision', 'lesion_recall', 'pixel_precision', 'true_pixels_ignored']].to_string(
    index=False, float_format=lambda v: f'{v:.4f}'))
finish()
