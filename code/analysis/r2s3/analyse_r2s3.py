#!/usr/bin/env python3
"""analyse_r2s3.py -- adjudicates a stage 3 (S3-1) return (PREREG/PREREG_R2S3.md, locked 2026-11-16, sha256
16310e6a...9ee4; amendment A1, locked 2026-11-17, sha256 41257ecb...2280). CPU, uint8 maps only. Written and tested on
SYNTHETIC data before the return exists.
1. MANIFEST of the return; package MANIFEST equals the shipped package's; both configs used equal the shipped ones.
2. Integrity (§6): prep matched the pinned data manifest without --limit and holds the frozen counts; 3 teachers on
   source train; 6 students from their own-seed teacher on their own arm's pseudo-labels, pool = vendorB pool; no
   --limit; every inference on its run's checkpoint; probabilities in [0, 1]; slice counts.
3. Recomputation: the check pseudo-labels of both arms from the returned teacher dumps, and the check scores from the
   returned dumps and labels with the pinned metric_family (both must match exactly).
4. Confirmatory (§5): per-case score = per slice the mean over the 3 structures, then the mean over the case's
   slices, then the seed mean. d = st-posonly - st-none per vendorB test case. H-S3D (Dice), H-S3N (NSD@5):
   one-sided Wilcoxon signed-rank on d + delta > 0, delta = 0.01, values of d + delta equal to 0 dropped; Holm over
   2; case bootstrap of the mean d (2000, seed 12345); supported when p_Holm < 0.05 AND CI lower bound > -delta.
5. Descriptive (§5): each arm against the teacher (same test, no correction); per structure; predicted foreground
   area over ground-truth area; source test; pseudo-label quality on the pool.
USAGE: python -I analyse_r2s3.py <r2s3_out> <out dir> <shipped package dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, out, pkg = sys.argv[1:4]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402
import metric_family as MF  # noqa: E402

NBOOT, BSEED = 2000, 12345
TAGS = ('teacher', 'st-none', 'st-posonly')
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
    with open(os.path.join(out, 'adjudication_r2s3.txt'), 'x', encoding='utf-8') as f:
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
for used, shipped in (('r2s3_config_used.json', 'r2s3_config.json'),
                      ('r2s3_torch_config_used.json', 'r2s3_torch_config.json')):
    check(sha(os.path.join(src, used)) == sha(os.path.join(pkg, shipped)), f'{used} equals the shipped {shipped}')
cfg = json.load(open(os.path.join(src, 'r2s3_config_used.json')))
seeds = [int(s) for s in cfg['seeds']]
delta = float(cfg['delta'])
es, ec = cfg['expected_slices'], cfg['expected_cases']

# ---------- 2. integrity ----------
say('\n== 2. integrity')
pr = json.load(open(os.path.join(src, 'prep_done.json')))
n_man = sum(1 for l in open(os.path.join(pkg, 'mnms_data_manifest.csv'), encoding='utf-8').read().splitlines()[1:] if l)
check(pr['limit'] == 0 and pr['n_manifest'] == n_man and
      all(pr['prepared'][k] == dict(slices=es[k], cases=ec[k]) for k in cfg['roles']),
      f'prep: {pr["n_manifest"]} files matched the pinned manifest; prepared {pr["prepared"]}')
ps = {s: json.load(open(os.path.join(src, f'pseudo_done_seed{s}.json'))) for s in seeds}
check(all(p['limit'] == 0 and p['seed'] == s and p['n_pool'] == es['pool'] for s, p in ps.items()),
      f'pseudo-labels: seeds {sorted(ps)}, {es["pool"]} pool slices each, no --limit')
jobs = {f[:-5]: json.load(open(os.path.join(src, 'jobs', f))) for f in sorted(os.listdir(os.path.join(src, 'jobs')))
        if f.endswith('.json')}
say('jobs by GPU: ' + ', '.join(f'{k} gpu {v["gpu"]} {(v["end"] - v["start"]) / 3600:.2f} h' for k, v in jobs.items()))
done = {d: json.load(open(os.path.join(src, 'runs', d, 'done.json'))) for d in sorted(os.listdir(os.path.join(src, 'runs')))}
want = {f'teacher_seed{s}' for s in seeds} | {f'st-{a}_seed{s}' for a in cfg['arms'] for s in seeds}
check(want == set(done), f'runs present: {sorted(done)}')
check(want == set(jobs), f'every job recorded as finished in jobs/ ({len(jobs)})')
for s in seeds:
    for a_ in cfg['arms']:
        k = f'st-{a_}_seed{s}'
        if k in jobs and f'teacher_seed{s}' in jobs:
            check(jobs[k]['start'] >= jobs[f'teacher_seed{s}']['end'], f'{k} started after its teacher finished')
check({v['limit'] for v in done.values()} == {0}, 'no run used --limit')
check(all(v['n_ddr'] == es['source_train'] for v in done.values()),
      f'every run read the {es["source_train"]} source train slices as its labelled set')
tch = {s: done[f'teacher_seed{s}'] for s in seeds}
check(all(v['mode'] == 'teacher' and v['init_ckpt_sha256'] is None for v in tch.values()), 'teachers trained from scratch')
st = {k: v for k, v in done.items() if k.startswith('st-')}
bad_init = [k for k, v in st.items() if v['mode'] != 'student' or v['init_ckpt_sha256'] != tch[v['seed']]['ckpt_sha256']
            or os.path.basename(str(v.get('pseudo', '')).replace('\\', '/').rstrip('/')) != k[len('st-'):]]
check(not bad_init, f'all {len(st)} students initialised from their own-seed teacher, on their own arm\'s pseudo-labels '
      f'{bad_init[:3]}')
check(all(v['n_idrid'] == es['pool'] for v in st.values()), f'every student read the {es["pool"]} vendorB pool slices')
infos = {f[:-5]: json.load(open(os.path.join(src, 'metrics', f))) for f in sorted(os.listdir(os.path.join(src, 'metrics')))
         if f.endswith('.json')}
check(len(infos) == 3 * len(seeds) + 2 * len(st), f'{len(infos)} inference outputs (expected {3 * len(seeds) + 2 * len(st)})')
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in infos.values()), 'probabilities in [0, 1] in every inference')
mism = [k for k, j in infos.items() if done[os.path.basename(j['run'].replace('\\', '/'))]['ckpt_sha256'] != j['ckpt_sha256']]
check(not mism, f'every inference used its run\'s checkpoint {mism[:3]}')
check(all(j['n_images'] == es[j['split']] for j in infos.values()), 'slice counts of every inference equal the frozen roles')
sd = json.load(open(os.path.join(src, 'score_done.json')))
check(sd['limit'] == 0 and sd['metric_family_sha256'] == cfg['pins']['metric_family.py'],
      f'scores: pinned metric_family {sd["metric_family_version"]}, no --limit')

# ---------- 3. recomputation ----------
say('\n== 3. recomputation')
n = nbad = want_n = 0
for s in seeds:
    want_n += 2 * len(ps[s]['check_stems'])
    for s_ in ps[s]['check_stems']:
        d = os.path.join(src, 'check', f'seed{s}', s_)
        q = C.read_png(os.path.join(d, 'teacher.png'))
        kept = [q[..., i] >= R.HI_Q for i in range(4)]
        mine = {'none': C.encode_pseudo(kept, [np.zeros_like(k) for k in kept]), 'posonly': R.build(q, 'posonly', None, None)}
        for arm, m_ in mine.items():
            n += 1
            nbad += int(not np.array_equal(m_, C.read_png(os.path.join(d, f'{arm}.png'))))
check(n == want_n and n > 0 and nbad == 0, f'check pseudo-labels byte-identical: {n - nbad}/{n}')
S = {(t, s, sp): pd.read_csv(os.path.join(src, 'scores', f'{t}_seed{s}_{sp}.csv'), dtype={'stem': str, 'case': str})
     for t in TAGS for s in seeds for sp in ('target_test', 'source_test')}
n = nbad = 0
for s_ in sd['check_stems']:
    d = os.path.join(src, 'check_score', s_)
    lab = C.read_png(os.path.join(d, 'lab.png'))
    for t in TAGS:
        for s in seeds:
            q = C.read_png(os.path.join(d, f'{t}_seed{s}.png'))
            got = S[(t, s, 'target_test')].set_index(['stem', 'structure'])
            for i in range(3):
                r = MF.score_pair(q[..., i] >= 128, C.bit(lab, i))
                n += 1
                g = got.loc[(s_, i + 1)]
                nbad += int(not (np.isclose(r['dice'], g.dice, rtol=0, atol=1e-12) and
                                 np.isclose(r['nsd5'], g.nsd5, rtol=0, atol=1e-12)))
check(n > 0 and nbad == 0, f'check scores recomputed with the pinned metric_family: {n - nbad}/{n}')
check(all(len(v) == 3 * es[k[2]] and v[['dice', 'nsd5']].notna().all().all() for k, v in S.items()),
      'every score table has 3 structures per slice and no missing Dice or NSD@5')
if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()


# ---------- 4. confirmatory ----------
def per_case(t, sp, col, structure=None):
    """Per slice: mean over structures (or one structure); per case: mean over its slices; then the seed mean."""
    fr = []
    for s in seeds:
        x = S[(t, s, sp)]
        if structure:
            x = x[x.structure == structure]
        fr.append(x.groupby(['case', 'stem'])[col].mean().groupby('case').mean().rename(s))
    return pd.concat(fr, axis=1).mean(1)


def boot_ci(d):
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    return [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def noninf(a, b):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    x = d + delta
    nz = x[x != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    lo, hi = boot_ci(d)
    return dict(n_cases=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p=p)


say(f'\n== 4. confirmatory (vendorB test, {ec["target_test"]} cases; non-inferiority, delta = {delta})')
TESTS = [('H-S3D', 'dice'), ('H-S3N', 'nsd5')]
Rt = pd.DataFrame([dict(test=nm, metric=col, a='st-posonly', b='st-none',
                        **noninf(per_case('st-posonly', 'target_test', col), per_case('st-none', 'target_test', col)))
                   for nm, col in TESTS])
o = np.argsort(Rt.p.to_numpy())
m = len(Rt)
Rt.loc[Rt.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * Rt.p.to_numpy()[o]))
Rt['supported'] = (Rt.p_holm < 0.05) & (Rt.ci_lo > -delta)
check(int(Rt.n_cases.min()) == ec['target_test'], f'every vendorB test case scored ({int(Rt.n_cases.min())})')
say(Rt.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Rt.to_csv(os.path.join(out, 'r2s3_confirmatory.csv'), index=False)
for _, r in Rt.iterrows():
    say(f'{r.test} st-posonly not worse than st-none by more than {delta} ({r.metric}): '
        f'{"SUPPORTED" if r.supported else "NOT supported"}')
say('\nPre-stated reading (§5): ' + (
    'the method does no harm in the one-object regime.' if Rt.supported.all() else
    'the method carries a cost when the target background matters; the chapter states its scope as many-lesion '
    'images.'))

# ---------- 5. descriptive ----------
say('\n== 5. descriptive (no correction; not confirmatory)')
rows = []
for sp in ('target_test', 'source_test'):
    for col in ('dice', 'nsd5'):
        for a, b in (('st-posonly', 'teacher'), ('st-none', 'teacher'), ('st-posonly', 'st-none')):
            r = noninf(per_case(a, sp, col), per_case(b, sp, col))
            rows.append(dict(split=sp, metric=col, a=a, b=b, n_cases=r['n_cases'], mean_a=r['mean_a'],
                             mean_b=r['mean_b'], mean_diff=r['mean_diff'], ci_lo=r['ci_lo'], ci_hi=r['ci_hi']))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(out, 'r2s3_pairs.csv'), index=False)
say(D.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
rows = []
for t in TAGS:
    for k in (1, 2, 3):
        x = pd.concat([S[(t, s, 'target_test')] for s in seeds])
        x = x[x.structure == k]
        rows.append(dict(arm=t, structure=k, dice=float(per_case(t, 'target_test', 'dice', k).mean()),
                         nsd5=float(per_case(t, 'target_test', 'nsd5', k).mean()),
                         area_ratio=float(x.pred_area.sum() / max(1, x.gt_area.sum())),
                         pred_empty_gt_present=int(((x.pred_empty == 1) & (x.gt_empty == 0)).sum()),
                         pred_present_gt_empty=int(((x.pred_empty == 0) & (x.gt_empty == 1)).sum())))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(out, 'r2s3_structures.csv'), index=False)
say('\nvendorB test per structure (1 = LV, 2 = MYO, 3 = RV as SynFoC labels them); area ratio = predicted over true '
    'foreground pixels, seeds pooled (over-segmentation check); empty counts are slice x seed')
say(P.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Q = pd.concat([pd.read_csv(os.path.join(src, f'pseudo_quality_pool_seed{s}.csv'), dtype={'stem': str}) for s in seeds],
              ignore_index=True)
q = Q.groupby('arm')[['gt_pixels', 'miss', 'true_label', 'true_ignore', 'true_background', 'false_label',
                      'false_ignore', 'background_px']].sum()
for c in ('miss', 'true_label', 'true_ignore', 'true_background'):
    q[c + '_share'] = q[c] / q.gt_pixels
q['false_ignore_share_of_background'] = q.false_ignore / q.background_px
q.reset_index().to_csv(os.path.join(out, 'r2s3_pseudo_quality.csv'), index=False)
say('\npseudo-label quality on the vendorB pool, 3 structures and seeds pooled (miss = true pixels with teacher '
    'p < 0.1; IDRiD EX 0.42, e-ophtha EX 0.51)')
say(q[['miss_share', 'true_label_share', 'true_ignore_share', 'true_background_share',
       'false_ignore_share_of_background']].to_string(float_format=lambda v: f'{v:.4f}'))
finish()
