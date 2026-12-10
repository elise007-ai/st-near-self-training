#!/usr/bin/env python3
"""analyse_r2s2.py -- adjudicates a stage 2 (S2-1) return (PREREG/PREREG_R2S2.md, locked 2026-11-16, sha256
ed32e67e...164e). CPU, uint8 maps only.
1. MANIFEST of the return; package MANIFEST equals the shipped package's; config used equals the shipped config.
2. Integrity (§7): prep matched the pinned data manifest without --limit; e-ophtha pool 42 / test 40 with 23 / 24 EX
   images; students st-none and st-posonly x seeds from their pinned own-seed teacher, no --limit; teacher
   inferences on the pinned checkpoints; every inference on its run's checkpoint; probabilities in [0, 1]; image
   counts.
3. Recomputation: the check pseudo-labels of both arms from the returned teacher dumps (byte for byte).
4. Confirmatory (§5, EX only): H-S2a st-posonly > teacher, H-S2b st-posonly > st-none; per-image AP over the e-ophtha
   test images holding EX, seed mean per image; one-sided Wilcoxon signed-rank, zero differences dropped, Holm over
   2; case bootstrap of the mean difference (2000, seed 12345). Pre-stated reading. Destabilisation rule (e-ophtha
   test and DDR test, EX, more than 0.05 below the teacher).
5. Descriptive (§6): pooled AP with healthy images and case bootstrap; lesion F1 and granularity-controlled F1;
   pseudo-label quality on the pool; share of true EX pool pixels the teacher scores below 0.1, beside IDRiD's.
USAGE: python -I analyse_r2s2.py <r2s2_out> <R1 r1_out> <out dir> <shipped package dir>"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, r1, out, pkg = sys.argv[1:5]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402

NBOOT, BSEED = 2000, 12345
TESTS = [('H-S2a', 'st-posonly', 'teacher'), ('H-S2b', 'st-posonly', 'st-none')]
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
    with open(os.path.join(out, 'adjudication_r2s2.txt'), 'x', encoding='utf-8') as f:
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
cu = os.path.join(src, 'r2s2_config_used.json')
check(sha(cu) == sha(os.path.join(pkg, 'r2s2_config.json')), 'config used equals the shipped r2s2_config.json')
cfg = json.load(open(cu))
seeds = [int(s) for s in cfg['seeds']]
pins = {int(k): v for k, v in cfg['teacher_sha256'].items()}

# ---------- 2. integrity ----------
say('\n== 2. integrity')
pr = json.load(open(os.path.join(src, 'prep_done.json')))
e = pr['eophtha']
n_man = sum(1 for l in open(os.path.join(pkg, 'eophtha_data_manifest.csv'), encoding='utf-8').read().splitlines()[1:] if l)
check(pr['limit'] == 0 and pr['n_manifest'] == n_man and e['pool']['n_images'] == cfg['expected_images']['eophtha_pool']
      and e['test']['n_images'] == cfg['expected_images']['eophtha_test']
      and e['pool']['n_with_ex'] == cfg['expected_ex']['eophtha_pool'] and e['test']['n_with_ex'] == cfg['expected_ex']['eophtha_test'],
      f'prep: {pr["n_manifest"]} files matched the pinned manifest; pool {e["pool"]}, test {e["test"]}; DDR {pr["ddr_link"]}')
ps = json.load(open(os.path.join(src, 'pseudo_done.json')))
check(ps['limit'] == 0 and sorted(ps['seeds']) == seeds and ps['n_pool'] == cfg['expected_images']['eophtha_pool'],
      f'pseudo-labels: seeds {ps["seeds"]}, {ps["n_pool"]} pool images, no --limit')
done = {d: json.load(open(os.path.join(src, 'runs', d, 'done.json'))) for d in sorted(os.listdir(os.path.join(src, 'runs')))}
want = {f'st-{a}_seed{s}' for a in cfg['arms'] for s in seeds}
check(want == set(done), f'runs present: {sorted(done)}')
bad_init = [k for k, v in done.items() if v['init_ckpt_sha256'] != pins[v['seed']] or v['mode'] != 'student'
            or os.path.basename(str(v.get('pseudo', '')).replace('\\', '/').rstrip('/')) != k[len('st-'):]]
check(not bad_init, f'all {len(done)} students initialised from their pinned own-seed teacher, on their own arm\'s '
      f'pseudo-labels {bad_init[:3]}')
check({v['limit'] for v in done.values()} == {0}, 'no run used --limit')
check(all(v['n_idrid'] == cfg['expected_images']['eophtha_pool'] for v in done.values()),
      f'every student read the {cfg["expected_images"]["eophtha_pool"]} e-ophtha pool images as its target half')
infos = {f[:-5]: json.load(open(os.path.join(src, 'metrics', f))) for f in sorted(os.listdir(os.path.join(src, 'metrics')))
         if f.endswith('.json')}
check(len(infos) == 2 * len(seeds) + 2 * len(want), f'{len(infos)} inference outputs (expected {2 * len(seeds) + 2 * len(want)})')
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in infos.values()), 'probabilities in [0, 1] in every inference')
tch = {k: j for k, j in infos.items() if k.startswith('teacher_')}
check(all(j['ckpt_sha256'] == pins[int(k.split('_seed')[1].split('_')[0])] for k, j in tch.items()),
      f'all {len(tch)} teacher inferences used the pinned checkpoints')
mism = [k for k, j in infos.items() if not k.startswith('teacher_') and done[os.path.basename(j['run'])]['ckpt_sha256'] != j['ckpt_sha256']]
check(not mism, f'every student inference used its run\'s checkpoint {mism[:3]}')
expn = dict(cfg['expected_test_images'], eophtha_pool=cfg['expected_images']['eophtha_pool'])
check(all(j['n_images'] == (expn['eophtha_pool'] if j['split'] == 'pool' else expn[j['ds']]) for j in infos.values()),
      f'image counts: e-ophtha pool {expn["eophtha_pool"]}, test {expn["eophtha"]}, DDR test {expn["ddr"]}')

# ---------- 3. recomputation ----------
say('\n== 3. recomputation of the check pseudo-labels')
n = nbad = 0
for st in ps['check_stems']:
    d = os.path.join(src, 'check', st)
    for s in seeds:
        q = C.read_png(os.path.join(d, f'teacher_seed{s}.png'))
        kept = [q[..., i] >= R.HI_Q for i in range(4)]
        mine = {'none': C.encode_pseudo(kept, [np.zeros_like(k) for k in kept]), 'posonly': R.build(q, 'posonly', None, None)}
        for arm, m_ in mine.items():
            n += 1
            nbad += int(not np.array_equal(m_, C.read_png(os.path.join(d, f'{arm}_seed{s}.png'))))
check(n == len(ps['check_stems']) * len(seeds) * 2 and nbad == 0, f'check pseudo-labels byte-identical: {n - nbad}/{n}')
m1 = manifest(r1)
need = [f'metrics/teacher_seed{s}_ddr_test.{e_}' for s in seeds for e_ in ('csv', 'json')]
b1 = [r for r in need if r not in m1 or sha(os.path.join(r1, r)) != m1[r]]
check(not b1, f'{len(need) - len(b1)}/{len(need)} R1 teacher DDR-test files match the R1 MANIFEST')
if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()


# ---------- 4. confirmatory ----------
def per_image(tag, ds, root, col='ap'):
    fr = [pd.read_csv(os.path.join(root, 'metrics', f'{tag}_seed{s}_{ds}_test.csv'), dtype={'stem': str}) for s in seeds]
    return pd.concat(fr, ignore_index=True).groupby(['lesion', 'stem'])[col].mean()


def paired(a, b, lesion='EX'):
    j = pd.concat([a.loc[lesion], b.loc[lesion]], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=float(lo), ci_hi=float(hi), p=p)


say('\n== 4. confirmatory (EX, per-image AP, e-ophtha test images holding EX, seed mean per image)')
TAGS = ['teacher', 'st-none', 'st-posonly']
AP = {'eophtha': {t: per_image(t, 'eophtha', src) for t in TAGS}}
AP['ddr'] = {t: per_image(t, 'ddr', src) for t in TAGS[1:]}
AP['ddr']['teacher'] = per_image('teacher', 'ddr', r1)
Rt = pd.DataFrame([dict(test=nm, a=a, b=b, **paired(AP['eophtha'][a], AP['eophtha'][b])) for nm, a, b in TESTS])
o = np.argsort(Rt.p.to_numpy())
m = len(Rt)
Rt.loc[Rt.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * Rt.p.to_numpy()[o]))
Rt['supported'] = (Rt.p_holm < 0.05) & (Rt.ci_lo > 0)
say(Rt.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Rt.to_csv(os.path.join(out, 'r2s2_confirmatory.csv'), index=False)
sa, sb = bool(Rt.supported.iloc[0]), bool(Rt.supported.iloc[1])
for _, r in Rt.iterrows():
    say(f'{r.test} {r.a} > {r.b}: {"SUPPORTED" if r.supported else "NOT supported"}')
say('\nPre-stated reading (§5): ' + (
    'the R4 exudate result REPLICATES on an independent domain.' if sa else
    'abstention beats self-training, but the gain over the teacher does not transfer (domain-specific gain).' if sb else
    'the R4 gain does not transfer; R4 is IDRiD-specific.'))
say('\nDestabilisation rule (EX, seed-mean per-image AP, teacher minus arm > 0.05):')
for ds in ('eophtha', 'ddr'):
    t = float(AP[ds]['teacher'].loc['EX'].mean())
    for arm in ('st-none', 'st-posonly'):
        v = float(AP[ds][arm].loc['EX'].mean())
        say(f'  {ds:7} {arm}: {v:.4f} vs teacher {t:.4f} (diff {v - t:+.4f}) -> '
            f'{"DESTABILISED" if t - v > cfg["destab_margin"] else "ok"}')

# ---------- 5. descriptive ----------
say('\n== 5. descriptive')


def pooled_boot(tag):
    """Seed-mean pooled EX AP over all 40 test images (healthy ones included), case bootstrap on images."""
    zs = [np.load(os.path.join(src, 'metrics', f'{tag}_seed{s}_eophtha_test.npz')) for s in seeds]
    stems = list(zs[0]['stems'])
    assert all(list(z['stems']) == stems for z in zs)
    P = np.stack([z['pos'][:, 2] for z in zs]).astype(np.float64)
    N = np.stack([z['neg'][:, 2] for z in zs]).astype(np.float64)
    obs = float(np.mean([C.ap_hist(P[k].sum(0), N[k].sum(0)) for k in range(len(seeds))]))
    ix = np.random.default_rng(BSEED).integers(0, len(stems), (NBOOT, len(stems)))
    return obs, P, N, ix


pb = {t: pooled_boot(t) for t in TAGS}
ix = pb['teacher'][3]
rows = []
for t in TAGS:
    obs, P, N, _ = pb[t]
    rows.append(dict(arm=t, pooled_ap_all40=obs))
for a, b in (('st-posonly', 'teacher'), ('st-posonly', 'st-none'), ('st-none', 'teacher')):
    bs = []
    for k in range(NBOOT):
        va = np.mean([C.ap_hist(pb[a][1][s][ix[k]].sum(0), pb[a][2][s][ix[k]].sum(0)) for s in range(len(seeds))])
        vb = np.mean([C.ap_hist(pb[b][1][s][ix[k]].sum(0), pb[b][2][s][ix[k]].sum(0)) for s in range(len(seeds))])
        bs.append(va - vb)
    rows.append(dict(arm=f'{a} - {b}', pooled_ap_all40=pb[a][0] - pb[b][0], ci_lo=np.nanpercentile(bs, 2.5),
                     ci_hi=np.nanpercentile(bs, 97.5)))
PA = pd.DataFrame(rows)
PA.to_csv(os.path.join(out, 'r2s2_pooled_ap.csv'), index=False)
say('pooled EX AP over all 40 e-ophtha test images (healthy included, false positives count), seed mean')
say(PA.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
D = []
for t in TAGS:
    for col in ('ap', 'f1', 'f1_gran', 'dice'):
        s_ = per_image(t, 'eophtha', src, col).loc['EX']
        D.append(dict(arm=t, metric=col, mean=float(s_.mean()), n=int(s_.notna().sum())))
D = pd.DataFrame(D).pivot_table(index='arm', columns='metric', values='mean')
D.to_csv(os.path.join(out, 'r2s2_arms.csv'))
say('\nEX on e-ophtha test, per-image means (AP over EX images; F1 and Dice over all 40, healthy images count)')
say(D.to_string(float_format=lambda v: f'{v:.4f}'))
Q = pd.read_csv(os.path.join(src, 'pseudo_quality_pool.csv'), dtype={'stem': str})
q = Q[Q.lesion == 'EX'].groupby('arm')[['gt_pixels', 'miss', 'true_label', 'true_ignore', 'true_background',
                                        'false_label', 'false_ignore']].sum()
for c in ('miss', 'true_label', 'true_ignore', 'true_background'):
    q[c + '_share'] = q[c] / q.gt_pixels
q.reset_index().to_csv(os.path.join(out, 'r2s2_pseudo_quality.csv'), index=False)
say('\npseudo-label quality on the e-ophtha pool, EX, seeds pooled (miss = true pixels with teacher p < 0.1; IDRiD: 0.42)')
say(q[['miss_share', 'true_label_share', 'true_ignore_share', 'true_background_share', 'false_label', 'false_ignore']]
    .to_string(float_format=lambda v: f'{v:.4f}'))
finish()
