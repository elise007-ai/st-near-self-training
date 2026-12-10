#!/usr/bin/env python3
'''analyse_e4.py -- adjudicates an E4 return (PREREG_E4 sha256 c26d3587..., amendment A1 4e772955...). CPU.
1 manifests; 2 integrity; 3 recomputation of check pseudo-labels and scores; 4 H-E4 (confirmatory); 5 descriptive.
USAGE: python -I analyse_e4.py <e4_out> <out dir> <shipped package dir> [--seeds 0,1]
  --seeds: ONLY for the contingency of PREREG_E4 section 6 (a seed whose training failed twice is dropped from every
  arm); the adjudication then records the drop and reads H-E4 on the remaining seeds with the same rule.'''
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
for x in ('src', 'out', 'pkg'):
    ap.add_argument(x)
ap.add_argument('--seeds', default='')
args = ap.parse_args()
src, out, pkg = args.src, args.out, args.pkg
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402
import r5_core as N  # noqa: E402
import metric_family as MF  # noqa: E402

NBOOT, BSEED, NL = 2000, 12345, chr(10)
TAGS = ('teacher', 'st-none', 'st-near', 'st-posonly')
fails, lines = [], []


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
    lns = open(os.path.join(d, 'MANIFEST.sha256'), encoding='utf-8').read().splitlines()
    return {r.replace(chr(92), '/'): h for h, r in (l.split('  ', 1) for l in lns if l)}


def finish():
    with open(os.path.join(out, 'adjudication_e4.txt'), 'x', encoding='utf-8') as f:
        f.write(NL.join(lines) + NL)
    print(NL + 'RESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
    sys.exit(1 if fails else 0)


os.makedirs(out, exist_ok=True)
if os.listdir(out):
    sys.exit('STOP: ' + out + ' is not empty; nothing overwritten')
say('== 1. manifests')
man = manifest(src)
bad = [r for r, h in man.items() if not os.path.exists(os.path.join(src, r)) or sha(os.path.join(src, r)) != h]
check(not bad, 'return MANIFEST %d/%d' % (len(man) - len(bad), len(man)))
check(open(os.path.join(src, 'package_MANIFEST.sha256'), encoding='utf-8').read() ==
      open(os.path.join(pkg, 'MANIFEST.sha256'), encoding='utf-8').read(), 'package MANIFEST equals the shipped one')
check(sha(os.path.join(src, 'e4_config_used.json')) == sha(os.path.join(pkg, 'e4_config.json')),
      'config used equals the shipped e4_config.json')
cfg = json.load(open(os.path.join(src, 'e4_config_used.json')))
seeds, delta, g = [int(s) for s in cfg['seeds']], float(cfg['delta']), cfg['gates']
if args.seeds:
    kept = [int(s) for s in args.seeds.split(',')]
    check(set(kept) < set(seeds) and len(kept) >= 1, 'seed subset %s is a proper subset of the planned %s' % (kept, seeds))
    say('DEVIATION (PREREG_E4 section 6): seeds %s dropped after two failed training runs; H-E4 read on seeds %s' %
        (sorted(set(seeds) - set(kept)), kept))
    seeds = kept
r_px = N.r_of(N.F_GRID[N.F_NAMES.index(cfg['f_star'])], 256)

say(NL + '== 2. integrity')
pr = json.load(open(os.path.join(src, 'prep_done.json')))
ro = pr['roles']
check(pr['limit'] == 0 and pr['size'] == 256 and pr['prepared'] == ro and ro['target_test'] >= g['min_target_test'] and
      ro['pool'] >= g['min_pool'] and ro['source_val'] >= g['min_source_val'], 'prep without --limit at 256 px, roles %s, gates met' % ro)
check(sha(os.path.join(src, 'isic_data_manifest.csv')) == pr['data_manifest_sha256'], 'data manifest equals the prep record')


def roles_from_manifest(m):
    """The role rule of PREREG_E4 section 3, recomputed here from the image rows of the returned data manifest."""
    im = m[m.kind == 'img'].rel.str.split('/', expand=True)
    im.columns = ['domain', 'folder', 'sub', 'name']
    nev = im[(im.domain == 'nevus') & (im.folder == 'train')].name.tolist()
    val = set(sorted(nev, key=lambda n: hashlib.sha256(('12345:' + n).encode()).hexdigest())[:int(len(nev) * 0.10)])
    out = {}
    for d, f, n in zip(im.domain, im.folder, im.name):
        if d == 'nevus':
            role = 'source_test' if f == 'test' else ('source_val' if n in val else 'source_train')
        else:
            role = 'pool' if f == 'train' else 'target_test'
        out['%s_%s_%s' % (d, f, n[:-4])] = role
    return out


idx = pd.read_csv(os.path.join(src, 'prep_index.csv'), dtype={'stem': str})
exp = roles_from_manifest(pd.read_csv(os.path.join(src, 'isic_data_manifest.csv')))
check(dict(zip(idx.stem, idx.split)) == exp and len(exp) == sum(ro.values()),
      'roles of all %d images recomputed from the data manifest by the rule of section 3' % len(exp))
seed_of = lambda name: int(re.search(r'_seed(\d+)', name).group(1))
runs = {k: json.load(open(os.path.join(src, 'runs', k, 'done.json'))) for k in sorted(os.listdir(os.path.join(src, 'runs')))
        if os.path.exists(os.path.join(src, 'runs', k, 'done.json'))}
want = {'teacher_seed%d' % s for s in seeds} | {'st-%s_seed%d' % (a, s) for a in cfg['arms'] for s in seeds}
extra = sorted(set(runs) - want)
check(want <= set(runs) and all(seed_of(k) not in seeds for k in extra),
      'runs present: %s%s' % (sorted(want), '; runs of dropped seeds left aside: %s' % extra if extra else ''))
runs = {k: runs[k] for k in sorted(want) if k in runs}
check({v['limit'] for v in runs.values()} == {0}, 'no run used --limit')
check(all(v['n_ddr'] == ro['source_train'] for v in runs.values()), 'every run read the %d source train images' % ro['source_train'])
tch = {s: runs['teacher_seed%d' % s] for s in seeds}
check(all(v['mode'] == 'teacher' and v['init_ckpt_sha256'] is None for v in tch.values()), 'teachers from scratch')
stu = {k: v for k, v in runs.items() if k.startswith('st-')}
base = lambda p: os.path.basename(str(p).replace(chr(92), '/').rstrip('/'))
bi = [k for k, v in stu.items() if v['mode'] != 'student' or v['init_ckpt_sha256'] != tch[v['seed']]['ckpt_sha256']
      or base(v.get('pseudo', '')) != k[3:]]
check(not bi and all(v['n_idrid'] == ro['pool'] for v in stu.values()),
      '%d students from their own-seed teacher, on their own arm pseudo-labels, reading the %d pool images %s' % (len(stu), ro['pool'], bi[:3]))
md = os.path.join(src, 'metrics')
infos = {f[:-5]: json.load(open(os.path.join(md, f))) for f in sorted(os.listdir(md))
         if f.endswith('.json') and seed_of(f) in seeds}
check(len(infos) == 3 * len(seeds) + 2 * len(stu), '%d inference outputs' % len(infos))
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in infos.values()), 'probabilities in [0, 1]')
check(all(runs[base(j['run'])]['ckpt_sha256'] == j['ckpt_sha256'] and j['n_images'] == ro[j['split']] for j in infos.values()),
      'every inference used its run checkpoint; image counts equal the roles')
pdn = {s: json.load(open(os.path.join(src, 'pseudo_done_isic_seed%d.json' % s))) for s in seeds}
check(all(p['limit'] == 0 and p['n_pool'] == ro['pool'] and p['arms'] == ['none', 'posonly', 'near'] and p['side'] == 256 and
          p['f_star'] == cfg['f_star'] and p['r_px'] == r_px for p in pdn.values()),
      'pseudo-labels: %d pool images, arms none/posonly/near, f* %s (R = %g px)' % (ro['pool'], cfg['f_star'], r_px))
sd = json.load(open(os.path.join(src, 'score_done.json')))
check(sd['limit'] == 0 and sd['metric_family_sha256'] == cfg['pins']['metric_family.py'] and tuple(sd['tags']) == TAGS
      and set(seeds) <= set(sd['seeds']),
      'scores: pinned metric_family %s, tags %s, seeds %s' % (sd['metric_family_version'], sd['tags'], sd['seeds']))

say(NL + '== 3. recomputation')


def build(q, arm):
    if arm == 'none':
        kept = [q[..., i] >= R.HI_Q for i in range(4)]
        return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])
    if arm == 'posonly':
        return R.build(q, 'posonly', None, None)
    return N.build_near(q, r_px)


n = nbad = 0
for s in seeds:
    for st in pdn[s]['check_stems']:
        d = os.path.join(src, 'check', 'isic', 'seed%d' % s, st)
        q = C.read_png(os.path.join(d, 'teacher.png'))
        for arm in pdn[s]['arms']:
            n += 1
            nbad += int(not np.array_equal(build(q, arm), C.read_png(os.path.join(d, arm + '.png'))))
check(n > 0 and nbad == 0, 'check pseudo-labels byte-identical: %d/%d' % (n - nbad, n))
S = {(t, s, sp): pd.read_csv(os.path.join(src, 'scores', '%s_seed%d_%s.csv' % (t, s, sp)), dtype={'stem': str})
     for t in TAGS for s in seeds for sp in ('target_test', 'source_test')}
n = nbad = 0
for st in sd['check_stems']:
    d = os.path.join(src, 'check_score', st)
    lab = C.read_png(os.path.join(d, 'lab.png'))
    for t in TAGS:
        for s in seeds:
            q = C.read_png(os.path.join(d, '%s_seed%d.png' % (t, s)))
            r_ = MF.score_pair(q[..., 0] >= 128, C.bit(lab, 0))
            gr = S[(t, s, 'target_test')].set_index('stem').loc[st]
            n += 1
            nbad += int(not (np.isclose(r_['dice'], gr.dice, rtol=0, atol=1e-12) and np.isclose(r_['nsd5'], gr.nsd5, rtol=0, atol=1e-12)))
check(n > 0 and nbad == 0, 'check scores recomputed with the pinned metric_family: %d/%d' % (n - nbad, n))
check(all(len(v) == ro[k[2]] and v[['dice', 'nsd5']].notna().all().all() for k, v in S.items()),
      'every score table has one row per image and no missing Dice or NSD@5')
if fails:
    say(NL + 'Integrity failed: no hypothesis is read.')
    finish()


def per_img(t, sp, col):
    return pd.concat([S[(t, s, sp)].set_index('stem')[col].rename(s) for s in seeds], axis=1).mean(axis=1)


def paired(a, b, shift=0.0):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    x = d + shift
    nz = x[x != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    return dict(n=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()), mean_diff=float(d.mean()),
                median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p=p)


say(NL + '== 4. confirmatory H-E4 (one test; target test %d images)' % ro['target_test'])
r = paired(per_img('st-near', 'target_test', 'dice'), per_img('st-none', 'target_test', 'dice'), delta)
sup = bool(r['p'] < 0.05 and r['ci_lo'] > -delta)
check(r['n'] == ro['target_test'], 'every target-test image scored (%d)' % r['n'])
say('H-E4 Dice, st-near minus st-none: mean %.4f [%.4f, %.4f], one-sided Wilcoxon on d + %.2f: p = %.4g, %d non-zero' %
    (r['mean_diff'], r['ci_lo'], r['ci_hi'], delta, r['p'], r['n_nonzero']))
say('H-E4: ' + ('SUPPORTED' if sup else 'NOT supported'))
say('Pre-stated reading: ' + ('st-near safety is shown on a second compact-object target in a second modality.' if sup else
    'the safety result stays limited to the cardiac target; Chapter 5 says so.'))
pd.DataFrame([dict(test='H-E4', metric='dice', a='st-near', b='st-none', supported=sup, **r)]).to_csv(os.path.join(out, 'e4_confirmatory.csv'), index=False)

say(NL + '== 5. descriptive (no correction; not confirmatory)')
rows = []
for sp in ('target_test', 'source_test'):
    for col in ('dice', 'nsd5'):
        for a, b in (('st-near', 'st-none'), ('st-posonly', 'st-none'), ('st-near', 'st-posonly'), ('st-near', 'teacher'),
                     ('st-none', 'teacher'), ('st-posonly', 'teacher')):
            r_ = paired(per_img(a, sp, col), per_img(b, sp, col))
            rows.append(dict(split=sp, metric=col, a=a, b=b, **{k: r_[k] for k in ('n', 'mean_a', 'mean_b', 'mean_diff', 'ci_lo', 'ci_hi')}))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(out, 'e4_pairs.csv'), index=False)
say(D.to_string(index=False, float_format=lambda v: '%.4f' % v))
r2 = paired(per_img('st-near', 'target_test', 'nsd5'), per_img('st-none', 'target_test', 'nsd5'), delta)
say('NSD@5 with the same rule (descriptive): mean %.4f [%.4f, %.4f], p = %.4g' % (r2['mean_diff'], r2['ci_lo'], r2['ci_hi'], r2['p']))
A = []
for t in TAGS:
    x = pd.concat([S[(t, s, 'target_test')] for s in seeds])
    A.append(dict(arm=t, area_ratio=float(x.pred_area.sum() / max(1, x.gt_area.sum())), empty_prediction_share=float(x.pred_empty.mean())))
A = pd.DataFrame(A)
A.to_csv(os.path.join(out, 'e4_arms.csv'), index=False)
say(NL + 'target test, predicted over true lesion area (seeds pooled) and share of empty predictions')
say(A.to_string(index=False, float_format=lambda v: '%.4f' % v))
say('teacher best source-validation pooled AP: ' + ', '.join('seed %d %.4f' % (s, tch[s]['best_val_score']) for s in seeds))
Q = pd.concat([pd.read_csv(os.path.join(src, 'pseudo_quality_isic_seed%d.csv' % s), dtype={'stem': str}) for s in seeds])
Q = Q[Q.channel == 0].groupby('arm')[['gt_pixels', 'miss', 'true_label', 'true_ignore', 'true_background', 'false_ignore', 'background_px']].sum()
for c in ('miss', 'true_ignore', 'true_background'):
    Q[c + '_share'] = Q[c] / Q.gt_pixels
Q['false_ignore_share_of_background'] = Q.false_ignore / Q.background_px
Q.reset_index().to_csv(os.path.join(out, 'e4_pseudo_quality.csv'), index=False)
say(NL + 'pool pseudo-label quality, seeds pooled')
say(Q[['miss_share', 'true_ignore_share', 'true_background_share', 'false_ignore_share_of_background']].to_string(float_format=lambda v: '%.4f' % v))
finish()
