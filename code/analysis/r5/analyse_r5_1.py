#!/usr/bin/env python3
"""analyse_r5_1.py -- adjudicates an R5 F-1 return (PREREG/PREREG_R5.md, locked 2026-11-17, sha256 daa7273c...5de3).
CPU, uint8 maps only. Written and tested on SYNTHETIC data before the return exists.
1. Manifests: return MANIFEST; package MANIFEST and config used equal the shipped ones; the stage 2 and R1 return
   files used as comparators match their own MANIFESTs and pins.
2. Integrity (§7): M&Ms prep without --limit and with the frozen vendorA counts (abort below min_test_cases); 3
   teachers from scratch; 9 students from their own-seed teacher on their own arm's pseudo-labels; e-ophtha st-near
   students from the pinned R1 teachers on stage 2's pool; pseudo-labels at f* with the right R; no --limit; every
   inference on its run's checkpoint; probabilities in [0, 1]; counts; job order.
3. Recomputation: check pseudo-labels of every arm from the returned teacher dumps (byte for byte); check scores with
   the pinned metric_family (exact).
4. Confirmatory (§5, Holm over 3):
   H-R5a / H-R5b: st-near not worse than st-none by more than delta on vendorA test, Dice / NSD@5, exactly as stage 3
     (per-case score; one-sided Wilcoxon on d + delta > 0, zeros dropped; case bootstrap 2000, seed 12345;
     supported when p_Holm < 0.05 and CI lower bound > -delta).
   H-R5c: st-near beats the teacher on e-ophtha EX, exactly as stage 2's H-S2a (per-image AP over the test images
     holding EX, seed mean per image; one-sided Wilcoxon, zeros dropped; supported when p_Holm < 0.05 and the case
     bootstrap CI lies above 0). Teacher scores from the stage 2 return.
5. Descriptive (§5): st-posonly vs st-none on vendorA; st-near vs st-posonly and st-none on M&Ms and e-ophtha; area
   ratios; per structure; source test; destabilisation on e-ophtha test and DDR test; pseudo-label quality.
USAGE: python -I analyse_r5_1.py <r5_1_out> <out dir> <shipped package dir> <stage 2 return r2s2_out> <R1 return r1_out>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, out, pkg, s2, r1 = sys.argv[1:6]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402
import r5_core as N  # noqa: E402
import metric_family as MF  # noqa: E402

NBOOT, BSEED = 2000, 12345
MTAGS = ('teacher', 'st-none', 'st-posonly', 'st-near')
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
    with open(os.path.join(out, 'adjudication_r5_1.txt'), 'x', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nRESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
    sys.exit(1 if fails else 0)


def runs_of(d):
    return {k: json.load(open(os.path.join(d, 'runs', k, 'done.json'))) for k in sorted(os.listdir(os.path.join(d, 'runs')))}


def infos_of(d):
    return {f[:-5]: json.load(open(os.path.join(d, 'metrics', f))) for f in sorted(os.listdir(os.path.join(d, 'metrics')))
            if f.endswith('.json')}


base = lambda p: os.path.basename(str(p).replace('\\', '/').rstrip('/'))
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
check(sha(os.path.join(src, 'r5_1_config_used.json')) == sha(os.path.join(pkg, 'r5_1_config.json')),
      'config used equals the shipped r5_1_config.json')
cfg = json.load(open(os.path.join(src, 'r5_1_config_used.json')))
seeds, delta = [int(s) for s in cfg['seeds']], float(cfg['delta'])
es, ec, eo = cfg['expected_slices'], cfg['expected_cases'], cfg['expected_eo']
fstar = cfg['f_star']
fval = N.F_GRID[N.F_NAMES.index(fstar)]
OM, OE = os.path.join(src, 'mnms'), os.path.join(src, 'eophtha')
m2 = manifest(s2)
need2 = ['prep_index.csv'] + [f'metrics/{t}_seed{s}_eophtha_test.csv' for t in ('teacher', 'st-none', 'st-posonly')
                              for s in seeds]
b2 = [r for r in need2 if r not in m2 or sha(os.path.join(s2, r)) != m2[r]]
check(not b2, f'stage 2 comparator files match the stage 2 MANIFEST: {len(need2) - len(b2)}/{len(need2)}')
check(sha(os.path.join(s2, 'prep_index.csv')) == cfg['r2s2_prep_index_sha256'], 'stage 2 prep index equals its pin')
m1 = manifest(r1)
need1 = [f'metrics/teacher_seed{s}_ddr_test.csv' for s in seeds] + [f'runs/teacher_seed{s}/done.json' for s in seeds]
b1 = [r for r in need1 if r not in m1 or sha(os.path.join(r1, r)) != m1[r]]
check(not b1, f'R1 comparator files match the R1 MANIFEST: {len(need1) - len(b1)}/{len(need1)}')
check(all(json.load(open(os.path.join(r1, 'runs', f'teacher_seed{s}', 'done.json')))['ckpt_sha256'] ==
          cfg['r1_teacher_sha256'][str(s)] for s in seeds), 'R1 teachers equal their pins')

# ---------- 2. integrity ----------
say('\n== 2. integrity: M&Ms (vendorA target)')
pr = json.load(open(os.path.join(OM, 'prep_done.json')))
n_man = sum(1 for l in open(os.path.join(pkg, 'mnms_data_manifest.csv'), encoding='utf-8').read().splitlines()[1:] if l)
check(pr['limit'] == 0 and pr['n_manifest'] == n_man and
      all(pr['prepared'][k] == dict(slices=es[k], cases=ec[k]) for k in cfg['roles']),
      f'prep: {pr["n_manifest"]} files matched the pinned manifest; prepared {pr["prepared"]}')
check(ec['target_test'] >= cfg['min_test_cases'],
      f'vendorA test holds {ec["target_test"]} cases (abort below {cfg["min_test_cases"]})')
pm = {s: json.load(open(os.path.join(OM, f'pseudo_done_mnms_seed{s}.json'))) for s in seeds}
check(all(p['limit'] == 0 and p['n_pool'] == es['pool'] and p['arms'] == ['none', 'posonly', 'near'] and
          p['f_star'] == fstar and p['r_px'] == N.r_of(fval, 288) for p in pm.values()),
      f'M&Ms pseudo-labels: seeds {sorted(pm)}, {es["pool"]} pool slices, arms none/posonly/near, f* {fstar} '
      f'(R = {N.r_of(fval, 288):g} px)')
dm = runs_of(OM)
want = {f'teacher_seed{s}' for s in seeds} | {f'st-{a}_seed{s}' for a in cfg['arms'] for s in seeds}
check(want == set(dm), f'M&Ms runs present: {sorted(dm)}')
check({v['limit'] for v in dm.values()} == {0}, 'no M&Ms run used --limit')
check(all(v['n_ddr'] == es['source_train'] for v in dm.values()),
      f'every M&Ms run read the {es["source_train"]} source train slices as its labelled set')
tch = {s: dm[f'teacher_seed{s}'] for s in seeds}
check(all(v['mode'] == 'teacher' and v['init_ckpt_sha256'] is None for v in tch.values()), 'M&Ms teachers from scratch')
stu = {k: v for k, v in dm.items() if k.startswith('st-')}
bi = [k for k, v in stu.items() if v['mode'] != 'student' or v['init_ckpt_sha256'] != tch[v['seed']]['ckpt_sha256']
      or base(v.get('pseudo', '')) != k[len('st-'):]]
check(not bi, f'all {len(stu)} M&Ms students from their own-seed teacher, on their own arm\'s pseudo-labels {bi[:3]}')
check(all(v['n_idrid'] == es['pool'] for v in stu.values()), f'every M&Ms student read the {es["pool"]} pool slices')
im = infos_of(OM)
check(len(im) == 3 * len(seeds) + 2 * len(stu), f'{len(im)} M&Ms inference outputs (expected {3 * len(seeds) + 2 * len(stu)})')
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in im.values()), 'M&Ms probabilities in [0, 1]')
mm = [k for k, j in im.items() if dm[base(j['run'])]['ckpt_sha256'] != j['ckpt_sha256']]
check(not mm, f'every M&Ms inference used its run\'s checkpoint {mm[:3]}')
check(all(j['n_images'] == es[j['split']] for j in im.values()), 'M&Ms slice counts equal the frozen roles')
sd = json.load(open(os.path.join(OM, 'score_done.json')))
check(sd['limit'] == 0 and sd['metric_family_sha256'] == cfg['pins']['metric_family.py'] and
      tuple(sd['tags']) == MTAGS, f'M&Ms scores: pinned metric_family {sd["metric_family_version"]}, tags {sd["tags"]}')
say('\n== 2. integrity: e-ophtha')
ep = json.load(open(os.path.join(OE, 'eo_prep_done.json')))
check(ep['prep_index_sha256'] == cfg['r2s2_prep_index_sha256'] and ep['counts'] == eo and ep['seeds'] == seeds,
      f'e-ophtha prep: stage 2 index pinned, counts {ep["counts"]}, linked {ep["link"]}')
pe = {s: json.load(open(os.path.join(OE, f'pseudo_done_eophtha_seed{s}.json'))) for s in seeds}
check(all(p['limit'] == 0 and p['n_pool'] == eo['eophtha_pool'] and p['arms'] == ['near'] and p['f_star'] == fstar and
          p['r_px'] == N.r_of(fval, 1024) for p in pe.values()),
      f'e-ophtha pseudo-labels: {eo["eophtha_pool"]} pool images, st-near at R = {N.r_of(fval, 1024):g} px')
de = runs_of(OE)
check(set(de) == {f'st-near_seed{s}' for s in seeds}, f'e-ophtha runs present: {sorted(de)}')
check(all(v['mode'] == 'student' and v['init_ckpt_sha256'] == cfg['r1_teacher_sha256'][str(v['seed'])] and
          base(v.get('pseudo', '')) == f'near_seed{v["seed"]}' and v['limit'] == 0 and
          v['n_ddr'] == eo['ddr_train'] and v['n_idrid'] == eo['eophtha_pool'] for v in de.values()),
      f'e-ophtha students from the pinned R1 teachers, on st-near pseudo-labels, DDR train {eo["ddr_train"]} + '
      f'pool {eo["eophtha_pool"]}, no --limit')
ie = infos_of(OE)
check(len(ie) == 2 * len(seeds), f'{len(ie)} e-ophtha inference outputs (expected {2 * len(seeds)})')
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in ie.values()), 'e-ophtha probabilities in [0, 1]')
check(all(de[base(j['run'])]['ckpt_sha256'] == j['ckpt_sha256'] for j in ie.values()),
      'every e-ophtha inference used its run\'s checkpoint')
check(all(j['n_images'] == eo[f'{j["ds"]}_test'] for j in ie.values()),
      f'image counts: e-ophtha test {eo["eophtha_test"]}, DDR test {eo["ddr_test"]}')
jobs = {f[:-5]: json.load(open(os.path.join(src, 'jobs', f))) for f in sorted(os.listdir(os.path.join(src, 'jobs')))
        if f.endswith('.json')}
wj = {f'mt_seed{s}' for s in seeds} | {f'en_seed{s}' for s in seeds} | \
     {f'ms-{a}_seed{s}' for a in cfg['arms'] for s in seeds}
check(set(jobs) == wj, f'every job recorded as finished ({len(jobs)})')
check(all(jobs[f'ms-{a}_seed{s}']['start'] >= jobs[f'mt_seed{s}']['end'] for a in cfg['arms'] for s in seeds),
      'every M&Ms student started after its own teacher finished')
say('jobs by GPU: ' + ', '.join(f'{k} gpu {v["gpu"]} {(v["end"] - v["start"]) / 3600:.2f} h' for k, v in jobs.items()))

# ---------- 3. recomputation ----------
say('\n== 3. recomputation')


def build(q, arm, r_px):
    if arm == 'none':
        kept = [q[..., i] >= R.HI_Q for i in range(4)]
        return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])
    if arm == 'posonly':
        return R.build(q, 'posonly', None, None)
    return N.build_near(q, r_px)


n = nbad = want_n = 0
for ds, pdone, side in (('mnms', pm, 288), ('eophtha', pe, 1024)):
    for s in seeds:
        want_n += len(pdone[s]['arms']) * len(pdone[s]['check_stems'])
        for st in pdone[s]['check_stems']:
            d = os.path.join(src, ds, 'check', ds, f'seed{s}', st)
            q = C.read_png(os.path.join(d, 'teacher.png'))
            for arm in pdone[s]['arms']:
                n += 1
                nbad += int(not np.array_equal(build(q, arm, N.r_of(fval, side)), C.read_png(os.path.join(d, f'{arm}.png'))))
check(n == want_n and n > 0 and nbad == 0, f'check pseudo-labels byte-identical: {n - nbad}/{n}')
S = {(t, s, sp): pd.read_csv(os.path.join(OM, 'scores', f'{t}_seed{s}_{sp}.csv'), dtype={'stem': str, 'case': str})
     for t in MTAGS for s in seeds for sp in ('target_test', 'source_test')}
n = nbad = 0
for st in sd['check_stems']:
    d = os.path.join(OM, 'check_score', st)
    lab = C.read_png(os.path.join(d, 'lab.png'))
    for t in MTAGS:
        for s in seeds:
            q = C.read_png(os.path.join(d, f'{t}_seed{s}.png'))
            got = S[(t, s, 'target_test')].set_index(['stem', 'structure'])
            for i in range(3):
                r_ = MF.score_pair(q[..., i] >= 128, C.bit(lab, i))
                g = got.loc[(st, i + 1)]
                n += 1
                nbad += int(not (np.isclose(r_['dice'], g.dice, rtol=0, atol=1e-12) and
                                 np.isclose(r_['nsd5'], g.nsd5, rtol=0, atol=1e-12)))
check(n > 0 and nbad == 0, f'check scores recomputed with the pinned metric_family: {n - nbad}/{n}')
check(all(len(v) == 3 * es[k[2]] and v[['dice', 'nsd5']].notna().all().all() for k, v in S.items()),
      'every M&Ms score table has 3 structures per slice and no missing Dice or NSD@5')
if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()


# ---------- 4. confirmatory ----------
def per_case(t, sp, col, structure=None):
    fr = []
    for s in seeds:
        x = S[(t, s, sp)]
        if structure:
            x = x[x.structure == structure]
        fr.append(x.groupby(['case', 'stem'])[col].mean().groupby('case').mean().rename(s))
    return pd.concat(fr, axis=1).mean(1)


def per_image(path_fmt, col='ap'):
    fr = [pd.read_csv(path_fmt.format(s=s), dtype={'stem': str}) for s in seeds]
    return pd.concat(fr, ignore_index=True).groupby(['lesion', 'stem'])[col].mean()


def boot_ci(d):
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    return [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def paired(a, b, shift=0.0):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    x = d + shift
    nz = x[x != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    lo, hi = boot_ci(d)
    return dict(n=len(d), n_nonzero=len(nz), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p=p)


say(f'\n== 4. confirmatory (Holm over 3; vendorA test {ec["target_test"]} cases; e-ophtha test EX images)')
EO = {'st-near': per_image(os.path.join(OE, 'metrics', 'st-near_seed{s}_eophtha_test.csv'))}
for t in ('teacher', 'st-none', 'st-posonly'):
    EO[t] = per_image(os.path.join(s2, 'metrics', t + '_seed{s}_eophtha_test.csv'))
T = [dict(test='H-R5a', kind='non-inferiority', metric='dice', a='st-near', b='st-none',
          **paired(per_case('st-near', 'target_test', 'dice'), per_case('st-none', 'target_test', 'dice'), delta)),
     dict(test='H-R5b', kind='non-inferiority', metric='nsd5', a='st-near', b='st-none',
          **paired(per_case('st-near', 'target_test', 'nsd5'), per_case('st-none', 'target_test', 'nsd5'), delta)),
     dict(test='H-R5c', kind='superiority', metric='ap_EX', a='st-near', b='teacher',
          **paired(EO['st-near'].loc['EX'], EO['teacher'].loc['EX']))]
Rt = pd.DataFrame(T)
o = np.argsort(Rt.p.to_numpy())
m = len(Rt)
Rt.loc[Rt.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * Rt.p.to_numpy()[o]))
Rt['supported'] = (Rt.p_holm < 0.05) & np.where(Rt.kind == 'non-inferiority', Rt.ci_lo > -delta, Rt.ci_lo > 0)
check(int(Rt.n.iloc[0]) == ec['target_test'] and int(Rt.n.iloc[1]) == ec['target_test'],
      f'every vendorA test case scored ({int(Rt.n.iloc[0])})')
say(Rt.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Rt.to_csv(os.path.join(out, 'r5_1_confirmatory.csv'), index=False)
for _, r_ in Rt.iterrows():
    say(f'{r_.test} {r_.a} vs {r_.b} ({r_.kind}, {r_.metric}): {"SUPPORTED" if r_.supported else "NOT supported"}')
sa, sb, sc = (bool(v) for v in Rt.supported)
say('\nPre-stated reading (§5): ' + (
    'st-near removes the one-object harm and keeps the exudate gain.' if sa and sb and sc else
    'the harm is removed but the exudate gain is lost.' if sa and sb else
    'the gain is kept but the harm remains.' if sc and not (sa or sb) else
    'the fix fails; the stage 3 scope result stands unchanged.' if not (sa or sb or sc) else
    'mixed: not one of the four pre-stated outcomes (one non-inferiority endpoint only); reported as is.'))

# ---------- 5. descriptive ----------
say('\n== 5. descriptive (no correction; not confirmatory)')
rows = []
for sp in ('target_test', 'source_test'):
    for col in ('dice', 'nsd5'):
        for a, b in (('st-posonly', 'st-none'), ('st-near', 'st-posonly'), ('st-near', 'teacher'),
                     ('st-none', 'teacher'), ('st-posonly', 'teacher')):
            r_ = paired(per_case(a, sp, col), per_case(b, sp, col))
            rows.append(dict(split=sp, metric=col, a=a, b=b, n=r_['n'], mean_a=r_['mean_a'], mean_b=r_['mean_b'],
                             mean_diff=r_['mean_diff'], ci_lo=r_['ci_lo'], ci_hi=r_['ci_hi']))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(out, 'r5_1_mnms_pairs.csv'), index=False)
say('M&Ms (vendorA target) pairs, per-case scores, case bootstrap')
say(D.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
rows = []
for a, b in (('st-near', 'st-none'), ('st-near', 'st-posonly'), ('st-posonly', 'teacher'), ('st-none', 'teacher')):
    r_ = paired(EO[a].loc['EX'], EO[b].loc['EX'])
    rows.append(dict(a=a, b=b, n=r_['n'], mean_a=r_['mean_a'], mean_b=r_['mean_b'], mean_diff=r_['mean_diff'],
                     ci_lo=r_['ci_lo'], ci_hi=r_['ci_hi']))
E = pd.DataFrame(rows)
E.to_csv(os.path.join(out, 'r5_1_eophtha_pairs.csv'), index=False)
say('\ne-ophtha test EX per-image AP pairs (stage 2 arms from the stage 2 return)')
say(E.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
say(f'\nDestabilisation rule (EX, seed-mean per-image AP, teacher minus st-near > {cfg["destab_margin"]}):')
ddr_t = per_image(os.path.join(r1, 'metrics', 'teacher_seed{s}_ddr_test.csv')).loc['EX'].mean()
ddr_n = per_image(os.path.join(OE, 'metrics', 'st-near_seed{s}_ddr_test.csv')).loc['EX'].mean()
for ds, t, v in (('eophtha', EO['teacher'].loc['EX'].mean(), EO['st-near'].loc['EX'].mean()), ('ddr', ddr_t, ddr_n)):
    say(f'  {ds:7} st-near {v:.4f} vs teacher {t:.4f} (diff {v - t:+.4f}) -> '
        f'{"DESTABILISED" if t - v > cfg["destab_margin"] else "ok"}')
rows = []
for t in MTAGS:
    x = pd.concat([S[(t, s, 'target_test')] for s in seeds])
    for k in (1, 2, 3):
        y = x[x.structure == k]
        rows.append(dict(arm=t, structure=k, dice=float(per_case(t, 'target_test', 'dice', k).mean()),
                         nsd5=float(per_case(t, 'target_test', 'nsd5', k).mean()),
                         area_ratio=float(y.pred_area.sum() / max(1, y.gt_area.sum()))))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(out, 'r5_1_structures.csv'), index=False)
say('\nvendorA test per structure; area ratio = predicted over true foreground pixels, seeds pooled')
say(P.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Q = []
for ds in ('mnms', 'eophtha'):
    for s in seeds:
        q = pd.read_csv(os.path.join(src, ds, f'pseudo_quality_{ds}_seed{s}.csv'), dtype={'stem': str})
        q['ds'] = ds
        Q.append(q)
Q = pd.concat(Q, ignore_index=True)
Q = Q[(Q.ds == 'mnms') | (Q.channel == 2)]
q = Q.groupby(['ds', 'arm'])[['gt_pixels', 'miss', 'true_label', 'true_ignore', 'true_background', 'false_ignore',
                               'background_px']].sum()
for c in ('miss', 'true_ignore', 'true_background'):
    q[c + '_share'] = q[c] / q.gt_pixels
q['false_ignore_share_of_background'] = q.false_ignore / q.background_px
q.reset_index().to_csv(os.path.join(out, 'r5_1_pseudo_quality.csv'), index=False)
say('\npseudo-label quality (M&Ms: 3 structures; e-ophtha: EX), seeds pooled')
say(q[['miss_share', 'true_ignore_share', 'true_background_share', 'false_ignore_share_of_background']]
    .to_string(float_format=lambda v: f'{v:.4f}'))
finish()
