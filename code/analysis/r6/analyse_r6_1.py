#!/usr/bin/env python3
"""analyse_r6_1.py -- adjudicates an R6-1 return (PREREG/PREREG_R6.md, locked 2026-11-18, sha256 ee831f8f...7918;
amendment PREREG/PREREG_R6_A1.md, sha256 a06879f5...6b0d). CPU, uint8 maps and histograms only. Written and tested on
SYNTHETIC data before the return exists.
1. Manifests: return MANIFEST; package MANIFEST and config used equal the shipped ones; every comparator file read
   from the R1, stage 2 and R5 returns matches that return's MANIFEST; teacher and prep-index pins; the server
   self-test (nnPU torch = numpy; DeepLabV3 availability).
2. Integrity (§8): preps; pseudo-labels at f* and the right R; every student from its pinned teacher on its own
   arm's pseudo-labels, with the recorded nnPU priors for B1 only; no --limit; every inference on its run's
   checkpoint; probabilities in [0, 1]; counts; job order; M&Ms scores with the pinned metric_family.
3. Recomputation: check pseudo-labels of every arm and pool from the returned teacher dumps and uncertainty maps
   with the recorded thresholds and medians (byte for byte); check M&Ms scores; Dice from histograms at 0.5 equals
   inference's own Dice.
4. Confirmatory (§6, Holm over 6, HEI-MED test images holding EX, M = st-near): H-R6a..e per-image EX AP of M against
   the teacher, st-none, B1, B2, B3; H-R6f per-image EX Dice of M against the teacher, each at its own fair threshold
   (A1.5). One-sided Wilcoxon, zero differences dropped; case bootstrap of the mean (2000, seed 12345); supported
   when p_Holm < 0.05 AND the CI lies above 0.
5. Descriptive (§7, A1.5 to A1.7): per-dataset arms; pooled fundus estimate (inverse-variance fixed effect, I-squared,
   dataset-stratified bootstrap); fair-threshold tables (fundus and M&Ms); M&Ms baselines against st-none and st-near
   with the R5 margin; the second backbone; pseudo-label quality, CBST shares, UPL medians, nnPU priors.
USAGE: python -I -B analyse_r6_1.py <r6_1_out> <out dir> <shipped package dir> <R1 r1_out> <stage 2 r2s2_out>
       <R5 r5_1_out>"""
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, out, pkg, r1, s2, r5 = sys.argv[1:7]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r5_core as N  # noqa: E402
import r6_core as K  # noqa: E402
import metric_family as MF  # noqa: E402

J = os.path.join
NBOOT, BSEED, EXI = 2000, 12345, 2
BASE = ('b1', 'b2', 'b3')
F, MM = J(src, 'fundus'), J(src, 'mnms')
R5E, R5M = J(r5, 'eophtha'), J(r5, 'mnms')
fails, lines = [], []
pd.set_option('display.width', 250)
ff = lambda v: f'{v:.4f}'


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
    return {r.replace('\\', '/'): h for h, r in (l.split('  ', 1) for l in open(J(d, 'MANIFEST.sha256'),
                                                                               encoding='utf-8').read().splitlines() if l)}


def finish():
    with open(J(out, 'adjudication_r6_1.txt'), 'x', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\nRESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
    sys.exit(1 if fails else 0)


def base(p):
    return os.path.basename(str(p).replace('\\', '/').rstrip('/'))


def runs_of(d):
    rd = J(d, 'runs')
    return {k: json.load(open(J(rd, k, 'done.json'))) for k in sorted(os.listdir(rd))} if os.path.isdir(rd) else {}


def infos_of(d):
    md = J(d, 'metrics')
    return {f[:-5]: json.load(open(J(md, f))) for f in sorted(os.listdir(md)) if f.endswith('.json')}


def npz(path):
    z = np.load(path)
    return [str(x) for x in z['stems']], z['pos'].astype(np.int64), z['neg'].astype(np.int64)


os.makedirs(out, exist_ok=True)
if os.listdir(out):
    sys.exit(f'STOP: {out} is not empty; nothing overwritten')

# ---------- 1. manifests ----------
say('== 1. manifests and pins')
man = manifest(src)
bad = [r for r, h in man.items() if not os.path.exists(J(src, r)) or sha(J(src, r)) != h]
check(not bad, f'return MANIFEST {len(man) - len(bad)}/{len(man)}')
check(open(J(src, 'package_MANIFEST.sha256'), encoding='utf-8').read() ==
      open(J(pkg, 'MANIFEST.sha256'), encoding='utf-8').read(), 'package MANIFEST equals the shipped one')
check(sha(J(src, 'r6_1_config_used.json')) == sha(J(pkg, 'r6_1_config.json')), 'config used equals the shipped one')
cfg = json.load(open(J(src, 'r6_1_config_used.json')))
seeds = [int(s) for s in cfg['seeds']]
ef, em, epool = cfg['expected_fundus'], cfg['expected_mnms'], cfg['expected_pool']
fstar = cfg['f_star']
fval = N.F_GRID[N.F_NAMES.index(fstar)]
SIDE = dict(idrid=cfg['fundus_side'], eophtha=cfg['fundus_side'], heimed=cfg['fundus_side'],
            dl_idrid=cfg['fundus_side'], mnms=cfg['mnms_side'])
need = {r1: ['prep_index.csv'], s2: ['prep_index.csv'], r5: ['mnms/prep_index.csv']}
for s in seeds:
    need[r1] += [f'metrics/{t}_seed{s}_idrid_test.{e}' for t in ('teacher', 'st-none') for e in ('csv', 'npz')]
    need[r1] += [f'metrics/teacher_seed{s}_ddr_valid.npz', f'runs/teacher_seed{s}/done.json',
                 f'runs/st-none_seed{s}/done.json']
    need[s2] += [f'metrics/{t}_seed{s}_eophtha_test.{e}' for t in ('teacher', 'st-none', 'st-posonly')
                 for e in ('csv', 'npz')]
    need[s2] += [f'runs/{t}_seed{s}/done.json' for t in ('st-none', 'st-posonly')]
    need[r5] += [f'eophtha/metrics/st-near_seed{s}_eophtha_test.{e}' for e in ('csv', 'npz')]
    need[r5] += [f'eophtha/runs/st-near_seed{s}/done.json']
    for t in ('teacher', 'st-none', 'st-posonly', 'st-near'):
        need[r5] += [f'mnms/scores/{t}_seed{s}_target_test.csv', f'mnms/metrics/{t}_seed{s}_target_test.npz',
                     f'mnms/runs/{t}_seed{s}/done.json']
for root, rels in need.items():
    m = manifest(root)
    b = [r for r in rels if r not in m or sha(J(root, r)) != m[r]]
    nm = base(root)
    check(not b, f'{len(rels) - len(b)}/{len(rels)} comparator files match the MANIFEST of {nm} {b[:3]}')
check(sha(J(r1, 'prep_index.csv')) == cfg['pins']['r1_prep_index'] and
      sha(J(s2, 'prep_index.csv')) == cfg['pins']['r2s2_prep_index'] and
      sha(J(r5, 'mnms', 'prep_index.csv')) == cfg['pins']['r5_mnms_prep_index'], 'prep-index pins')
R1T = {s: json.load(open(J(r1, 'runs', f'teacher_seed{s}', 'done.json'))) for s in seeds}
R5T = {s: json.load(open(J(R5M, 'runs', f'teacher_seed{s}', 'done.json'))) for s in seeds}
check(all(R1T[s]['ckpt_sha256'] == cfg['r1_teacher_sha256'][str(s)] and
          R5T[s]['ckpt_sha256'] == cfg['r5_mnms_teacher_sha256'][str(s)] for s in seeds), 'R1 and R5 M&Ms teachers equal their pins')
st_ = json.load(open(J(src, 'selftest.json')))
check(bool(st_['nnpu_ok']), f'server self-test: nnPU torch equals the numpy reference {st_.get("nnpu", [])}')
say(f'  DeepLabV3 self-test: {"available" if st_["deeplab_ok"] else "not available"} ({st_.get("deeplab_note", "")})')

# ---------- 2. integrity ----------
say('\n== 2. integrity')
fpd = json.load(open(J(F, 'prep_done.json')))
n_hm = sum(1 for l in open(J(pkg, 'heimed_data_manifest.csv'), encoding='utf-8').read().splitlines()[1:] if l)
check(fpd['limit'] == 0 and fpd['n_heimed_manifest'] == n_hm and
      fpd['heimed']['pool']['n_images'] == ef['heimed_pool'] and fpd['heimed']['test']['n_images'] == ef['heimed_test'],
      f'fundus prep: {n_hm} HEI-MED files matched the manifest; HEI-MED {fpd["heimed"]}; linked {fpd["link"]}')
heimed_ex = int(fpd['heimed']['test']['n_with_ex'])
say(f'  HEI-MED test images holding EX at {cfg["fundus_side"]} px: {heimed_ex} (R6-0 at native size: '
    f'{cfg["expected_heimed_test_ex"]})')
mpd = json.load(open(J(MM, 'prep_done.json')))
check(mpd['counts'] == em and mpd['seeds'] == seeds, f'M&Ms prep: R5 teachers pinned; counts {mpd["counts"]}')
POOLS = [('idrid', F, ['none', 'near', 'b2', 'b3']), ('eophtha', F, ['none', 'b2', 'b3']),
         ('heimed', F, ['none', 'near', 'b2', 'b3']), ('mnms', MM, ['none', 'b2', 'b3'])]
JD = J(src, 'jobs')
jobs = {f[:-5]: json.load(open(J(JD, f))) for f in sorted(os.listdir(JD)) if f.endswith('.json') and f.count('.') == 1}
side_files = {f.rsplit('.', 2)[0]: f.rsplit('.', 2)[1] for f in os.listdir(JD) if f.count('.') == 2}
req = []
for s in seeds:
    req += [f'ftq_idrid_seed{s}', f'ftq_eophtha_seed{s}', f'ftq_heimed_seed{s}', f'mtq_seed{s}', f'cmp_seed{s}']
    req += [f'fs_idrid-{a}_seed{s}' for a in ('b1', 'b2', 'b3', 'near')]
    req += [f'fs_eophtha-{a}_seed{s}' for a in BASE]
    req += [f'fs_heimed-{a}_seed{s}' for a in ('none', 'near', 'b1', 'b2', 'b3')]
    req += [f'ms_{a}_seed{s}' for a in BASE]
dl_jobs = [f'dlt_seed{s}' for s in seeds] + [f'dls_{a}_seed{s}' for s in seeds for a in ('none', 'near')]
check(all(j in jobs for j in req), f'all {len(req)} required jobs finished {[j for j in req if j not in jobs][:3]}')
dl_status = {j: ('done' if j in jobs else side_files.get(j, 'missing')) for j in dl_jobs}
DL = all(v == 'done' for v in dl_status.values())
check(all(v != 'missing' for v in dl_status.values()), f'second-backbone jobs accounted for: {dl_status}')
if DL:
    POOLS.append(('dl_idrid', F, ['none', 'near']))


def dep(j):
    if j.startswith('fs_'):
        return 'ftq_' + j[3:].split('-')[0] + '_seed' + j.rsplit('_seed', 1)[1]
    if j.startswith('ms_'):
        return 'mtq_seed' + j.rsplit('_seed', 1)[1]
    if j.startswith('dls_'):
        return 'dlt_seed' + j.rsplit('_seed', 1)[1]
    return None


order = [j for j in jobs if dep(j) and dep(j) in jobs and jobs[j]['start'] < jobs[dep(j)]['end']]
check(not order, f'every student started after its teacher-side job ended {order[:3]}')
PD = {}
for name, root, arms in POOLS:
    for s in seeds:
        PD[(name, s)] = json.load(open(J(root, f'pseudo_done_{name}_seed{s}.json')))
badp = [k for k, p in PD.items() if p['limit'] != 0 or p['arms'] != dict((n, a) for n, _, a in POOLS)[k[0]]
        or p['n_pool'] == 0 or p['n_pool'] != epool[k[0]] or p['f_star'] != fstar
        or p['r_px'] != N.r_of(fval, SIDE[k[0]])]
check(not badp, f'pseudo-labels of {len(PD)} pool x seed: arms, pool sizes, f* {fstar} '
      f'(R = {N.r_of(fval, cfg["fundus_side"]):g} px fundus, {N.r_of(fval, cfg["mnms_side"]):g} px M&Ms), no --limit {badp[:3]}')
fr, mr = runs_of(F), runs_of(MM)
pin_s6 = cfg['pins']['r1_torch_s6.py']
bad = []
for k, v in fr.items():
    m = re.match(r'^(idrid|eophtha|heimed)_st-(\w+)_seed(\d+)$', k)
    if m:
        ds, arm, s = m.group(1), m.group(2), int(m.group(3))
        lab = 'none' if arm == 'b1' else arm
        ok = (v['mode'] == 'student' and v['init_ckpt_sha256'] == cfg['r1_teacher_sha256'][str(s)] and v['limit'] == 0
              and base(v.get('pseudo', '')) == f'{ds}_{lab}_seed{s}' and v['n_idrid'] == epool[ds]
              and v['n_ddr'] == ef['ddr_train'] and v.get('arch', 'unet') == 'unet')
        pri = v.get('nnpu_priors')
        ok = ok and (np.allclose(pri, PD[(ds, s)]['priors'], rtol=0, atol=1e-12) if arm == 'b1' else pri is None)
    elif k.startswith('dl_teacher_seed'):
        ok = v['mode'] == 'teacher' and v['init_ckpt_sha256'] is None and v.get('arch') == 'deeplab' and v['limit'] == 0
    elif k.startswith('dl_st-'):
        a_, s = k[len('dl_st-'):].rsplit('_seed', 1)
        ok = (v['mode'] == 'student' and v['init_ckpt_sha256'] == fr[f'dl_teacher_seed{s}']['ckpt_sha256'] and
              v.get('arch') == 'deeplab' and base(v.get('pseudo', '')) == f'dl_idrid_{a_}_seed{s}' and v['limit'] == 0)
    else:
        ok = False
    if not ok or v.get('script_sha256', pin_s6) != pin_s6:
        bad.append(k)
want_f = {f'{j[3:].split("-")[0]}_st-{j.split("-")[1].rsplit("_seed", 1)[0]}_seed{j.rsplit("_seed", 1)[1]}'
          for j in req if j.startswith('fs_')}
check(want_f <= set(fr), f'fundus student runs present ({len(want_f)})')
check(not bad, f'fundus runs: pinned teachers, own pseudo-labels, priors for B1 only, no --limit ({len(fr)}) {bad[:3]}')
bad = []
for k, v in mr.items():
    m = re.match(r'^st-(b1|b2|b3)_seed(\d+)$', k)
    if not m:
        bad.append(k)
        continue
    arm, s = m.group(1), int(m.group(2))
    lab = 'none' if arm == 'b1' else arm
    ok = (v['mode'] == 'student' and v['init_ckpt_sha256'] == cfg['r5_mnms_teacher_sha256'][str(s)] and v['limit'] == 0
          and base(v.get('pseudo', '')) == f'mnms_{lab}_seed{s}' and v['n_idrid'] == em['pool']
          and v['n_ddr'] == em['source_train'] and v.get('script_sha256', pin_s6) == pin_s6)
    pri = v.get('nnpu_priors')
    ok = ok and (np.allclose(pri, PD[('mnms', s)]['priors'], rtol=0, atol=1e-12) if arm == 'b1' else pri is None)
    if not ok:
        bad.append(k)
check(set(mr) == {f'st-{a}_seed{s}' for a in BASE for s in seeds} and not bad,
      f'M&Ms runs: R5 teachers, own pseudo-labels, priors for B1 only ({len(mr)}) {bad[:3]}')
fi, mi = infos_of(F), infos_of(MM)


def run_done(side, info):
    b = base(info['run'])
    s = int(re.search(r'_seed(\d+)$', b).group(1))
    tag = info['tag']
    if side == 'F':
        if b in fr:
            return fr[b]
        path = {'teacher': J(r1, 'runs', f'teacher_seed{s}'), 'r1_st-none': J(r1, 'runs', f'st-none_seed{s}'),
                's2_st-none': J(s2, 'runs', f'st-none_seed{s}'), 's2_st-posonly': J(s2, 'runs', f'st-posonly_seed{s}'),
                'r5_st-near': J(R5E, 'runs', f'st-near_seed{s}')}[tag]
    else:
        if b in mr:
            return mr[b]
        path = J(R5M, 'runs', f'{tag[3:] if tag.startswith("r5_") else tag}_seed{s}')
    return json.load(open(J(path, 'done.json')))


mm_ = [k for k, j in fi.items() if run_done('F', j)['ckpt_sha256'] != j['ckpt_sha256']]
mm_ += [k for k, j in mi.items() if run_done('M', j)['ckpt_sha256'] != j['ckpt_sha256']]
check(not mm_, f'all {len(fi) + len(mi)} inferences used their run\'s checkpoint {mm_[:3]}')
check(all(0.0 <= j['pmin'] <= j['pmax'] <= 1.0 for j in list(fi.values()) + list(mi.values())), 'probabilities in [0, 1]')
cn = [k for k, j in fi.items() if j['n_images'] != ef[f'{j["ds"]}_{j["split"]}']]
cn += [k for k, j in mi.items() if j['n_images'] != em[j['split']]]
check(not cn, f'image and slice counts of every inference equal the prepared sets {cn[:3]}')
sd = json.load(open(J(MM, 'score_done.json')))
check(sd['limit'] == 0 and sd['metric_family_sha256'] == cfg['pins']['metric_family.py'] and
      sd['tags'] == ['st-b1', 'st-b2', 'st-b3'], f'M&Ms scores: pinned metric_family, tags {sd["tags"]}')

# ---------- 3. recomputation ----------
say('\n== 3. recomputation')
n = nbad = 0
for (name, s), p in PD.items():
    root = dict((nm, r) for nm, r, _ in POOLS)[name]
    thr = [tuple(x) for x in p['b2_thresholds']]
    for st in p['check_stems']:
        d = J(root, 'check', name, f'seed{s}', st)
        q = C.read_png(J(d, 'teacher.png'))
        u = C.read_png(J(d, 'unc.png')) if os.path.exists(J(d, 'unc.png')) else None
        for arm in p['arms']:
            n += 1
            mine = K.build(q, arm, r_px=p['r_px'], thr=thr, u=u, med=p['b3_medians'])
            nbad += int(not np.array_equal(mine, C.read_png(J(d, f'{arm}.png'))))
check(n > 0 and nbad == 0, f'check pseudo-labels byte-identical: {n - nbad}/{n}')
S6 = {(t, s, sp): pd.read_csv(J(MM, 'scores', f'{t}_seed{s}_{sp}.csv'), dtype={'stem': str, 'case': str})
      for t in ('st-b1', 'st-b2', 'st-b3') for s in seeds for sp in ('target_test', 'source_test')}
n = nbad = 0
for st in sd['check_stems']:
    d = J(MM, 'check_score', st)
    lab = C.read_png(J(d, 'lab.png'))
    for t in ('st-b1', 'st-b2', 'st-b3'):
        for s in seeds:
            q = C.read_png(J(d, f'{t}_seed{s}.png'))
            got = S6[(t, s, 'target_test')].set_index(['stem', 'structure'])
            for i in range(3):
                r_ = MF.score_pair(q[..., i] >= 128, C.bit(lab, i))
                g = got.loc[(st, i + 1)]
                n += 1
                nbad += int(not (np.isclose(r_['dice'], g.dice, rtol=0, atol=1e-12) and
                                 np.isclose(r_['nsd5'], g.nsd5, rtol=0, atol=1e-12)))
check(n > 0 and nbad == 0, f'check M&Ms scores recomputed with the pinned metric_family: {n - nbad}/{n}')
s0 = seeds[0]
stz, pz, nz = npz(J(F, 'metrics', f'heimed_st-near_seed{s0}_heimed_test.npz'))
dz = pd.Series(K.dice_at(pz[:, EXI], nz[:, EXI], 0.5), index=stz)
cz = pd.read_csv(J(F, 'metrics', f'heimed_st-near_seed{s0}_heimed_test.csv'), dtype={'stem': str})
cz = cz[cz.lesion == 'EX'].set_index('stem').dice
check(len(cz) == len(dz) and np.allclose(dz.loc[cz.index].to_numpy(), cz.to_numpy(), rtol=0, atol=1e-12),
      f'Dice from histograms at 0.5 equals inference\'s Dice on HEI-MED test ({len(cz)} images)')
if fails:
    say('\nIntegrity failed: no hypothesis is read.')
    finish()

# ---------- 4. confirmatory ----------
RF = lambda *p: J(r1, 'metrics', *p)
FF = lambda *p: J(F, 'metrics', *p)
SPEC = {
    'idrid': {'teacher': (RF('teacher_seed{s}_idrid_test'), RF('teacher_seed{s}_ddr_valid')),
              'st-none': (RF('st-none_seed{s}_idrid_test'), FF('cmp_r1_st-none_seed{s}_ddr_valid')),
              'M': (FF('idrid_st-near_seed{s}_idrid_test'), FF('idrid_st-near_seed{s}_ddr_valid'))},
    'eophtha': {'teacher': (J(s2, 'metrics', 'teacher_seed{s}_eophtha_test'), RF('teacher_seed{s}_ddr_valid')),
                'st-none': (J(s2, 'metrics', 'st-none_seed{s}_eophtha_test'), FF('cmp_s2_st-none_seed{s}_ddr_valid')),
                'st-posonly': (J(s2, 'metrics', 'st-posonly_seed{s}_eophtha_test'),
                               FF('cmp_s2_st-posonly_seed{s}_ddr_valid')),
                'M': (J(R5E, 'metrics', 'st-near_seed{s}_eophtha_test'), FF('cmp_r5_st-near_seed{s}_ddr_valid'))},
    'heimed': {'teacher': (FF('teacher_seed{s}_heimed_test'), RF('teacher_seed{s}_ddr_valid')),
               'st-none': (FF('heimed_st-none_seed{s}_heimed_test'), FF('heimed_st-none_seed{s}_ddr_valid')),
               'M': (FF('heimed_st-near_seed{s}_heimed_test'), FF('heimed_st-near_seed{s}_ddr_valid'))}}
for ds in SPEC:
    for k in BASE:
        SPEC[ds]['B' + k[1]] = (FF(f'{ds}_st-{k}_seed{{s}}_{ds}_test'), FF(f'{ds}_st-{k}_seed{{s}}_ddr_valid'))


def per_image(prefix, col='ap'):
    x = pd.concat([pd.read_csv(prefix.format(s=s) + '.csv', dtype={'stem': str}) for s in seeds], ignore_index=True)
    return x[x.lesion == 'EX'].groupby('stem')[col].mean()


def fair(ds, arm, t_fixed=None):
    test, valid = SPEC[ds][arm]
    fr_, ts = [], []
    for s in seeds:
        if t_fixed is None:
            _, pv, nv = npz(valid.format(s=s) + '.npz')
            kv = pv[:, EXI].sum(1) > 0
            t = K.fair_t(pv[kv, EXI], nv[kv, EXI])[0]
        else:
            t = t_fixed
        ts.append(t)
        st, pt, nt = npz(test.format(s=s) + '.npz')
        kt = pt[:, EXI].sum(1) > 0
        fr_.append(pd.Series(K.dice_at(pt[kt, EXI], nt[kt, EXI], t), index=np.array(st)[kt], name=s))
    return pd.concat(fr_, axis=1).mean(1), ts


def boot_ci(d):
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    return [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def paired(a, b, shift=0.0):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    x = d + shift
    nz_ = x[x != 0]
    p = float(wilcoxon(nz_, alternative='greater', zero_method='wilcox').pvalue) if len(nz_) else 1.0
    lo, hi = boot_ci(d)
    return dict(n=len(d), n_nonzero=len(nz_), mean_a=float(j.a.mean()), mean_b=float(j.b.mean()),
                mean_diff=float(d.mean()), median_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p=p, d=d)


AP = {ds: {arm: per_image(p[0]) for arm, p in d.items()} for ds, d in SPEC.items()}
say(f'\n== 4. confirmatory (Holm over 6; HEI-MED test, {heimed_ex} images holding EX; M = st-near, f* {fstar})')
rows = []
for nm, arm in (('H-R6a', 'teacher'), ('H-R6b', 'st-none'), ('H-R6c', 'B1'), ('H-R6d', 'B2'), ('H-R6e', 'B3')):
    r_ = paired(AP['heimed']['M'], AP['heimed'][arm])
    rows.append(dict(test=nm, endpoint='per-image EX AP', a='M (st-near)', b=arm, **r_))
fm, tm = fair('heimed', 'M')
ft, tt = fair('heimed', 'teacher')
r_ = paired(fm, ft)
rows.append(dict(test='H-R6f', endpoint='per-image EX Dice at own fair t', a='M (st-near)', b='teacher', **r_))
say(f'  fair thresholds (DDR valid, per seed): M {tm}, teacher {tt}')
Rt = pd.DataFrame(rows)
o = np.argsort(Rt.p.to_numpy())
m = len(Rt)
Rt.loc[Rt.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * Rt.p.to_numpy()[o]))
Rt['supported'] = (Rt.p_holm < 0.05) & (Rt.ci_lo > 0)
check(all(int(v) == heimed_ex for v in Rt.n), f'every HEI-MED test image holding EX scored in every test ({list(Rt.n)})')
show = Rt.drop(columns=['d'])
say(show.to_string(index=False, float_format=ff))
show.to_csv(J(out, 'r6_1_confirmatory.csv'), index=False)
sup = dict(zip(Rt.test, Rt.supported.astype(bool)))
for _, r_ in Rt.iterrows():
    say(f'{r_.test} M > {r_.b} ({r_.endpoint}): {"SUPPORTED" if r_.supported else "NOT supported"}')
lost = [b for t_, b in (('H-R6c', 'B1 nnPU'), ('H-R6d', 'B2 CBST-style'), ('H-R6e', 'B3 UPL-style')) if not sup[t_]]
say('\nPre-stated reading (§6):')
if sup['H-R6a'] and not lost:
    say('  M beats the teacher and the three baselines on fresh data.')
elif sup['H-R6a']:
    say(f'  M helps, but is not shown better than every standard baseline: not better than {", ".join(lost)}.')
else:
    say('  the fundus gain does not reach a third dataset; the chapter reports it as dataset-dependent.')
say('  ' + ('the gain survives a fair threshold (H-R6f).' if sup['H-R6f'] else
            'M improves ranking, not masks at a fixed operating point (H-R6f not supported).'))
say(f'  H-R6b (M > st-none): {"supported" if sup["H-R6b"] else "not supported"}.')

# ---------- 5. descriptive ----------
say('\n== 5. descriptive (no correction; not confirmatory)')
rows = []
for ds, d in AP.items():
    for arm, v in d.items():
        rows.append(dict(ds=ds, arm=arm, mean_ap=float(v.dropna().mean()), n=int(v.notna().sum())))
    for arm in d:
        if arm != 'M':
            r_ = paired(d['M'], d[arm])
            rows.append(dict(ds=ds, arm=f'M - {arm}', mean_ap=r_['mean_diff'], n=r_['n'], ci_lo=r_['ci_lo'],
                             ci_hi=r_['ci_hi']))
D = pd.DataFrame(rows)
D.to_csv(J(out, 'r6_1_datasets.csv'), index=False)
say('per-image EX AP per dataset (test images holding EX, seed mean per image); M = st-near')
say(D.to_string(index=False, float_format=ff))
rows = []
rng = np.random.default_rng(BSEED)
for arm in ('teacher', 'st-none', 'B1', 'B2', 'B3'):
    ds_ = ['idrid', 'eophtha', 'heimed']
    dd = [paired(AP[k]['M'], AP[k][arm])['d'] for k in ds_]
    means = np.array([x.mean() for x in dd])
    boots = [x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(1) for x in dd]
    w = 1.0 / np.array([max(float(b.var(ddof=1)), 1e-12) for b in boots])
    est = float((w * means).sum() / w.sum())
    Q = float((w * (means - est) ** 2).sum())
    I2 = max(0.0, (Q - (len(dd) - 1)) / Q) if Q > 0 else 0.0
    pb = (np.stack(boots, 1) * w).sum(1) / w.sum()
    lo, hi = np.percentile(pb, [2.5, 97.5])
    rows.append(dict(comparison=f'M - {arm}', pooled=est, ci_lo=float(lo), ci_hi=float(hi), I2=I2,
                     **{f'{k}_mean': float(v) for k, v in zip(ds_, means)}, **{f'{k}_n': len(x) for k, x in zip(ds_, dd)}))
P = pd.DataFrame(rows)
P.to_csv(J(out, 'r6_1_pooled.csv'), index=False)
say('\npooled fundus estimate over IDRiD, e-ophtha, HEI-MED (inverse-variance fixed effect; dataset-stratified case '
    'bootstrap; IDRiD and e-ophtha test sets read before for st-near)')
say(P.to_string(index=False, float_format=ff))
rows = []
for ds, d in SPEC.items():
    for arm in d:
        fd, ts = fair(ds, arm)
        h5, _ = fair(ds, arm, 0.5)
        rows.append(dict(ds=ds, arm=arm, t_per_seed=' '.join(f'{t:.2f}' for t in ts), fair_dice=float(fd.mean()),
                         dice_at_05=float(h5.mean()), n=len(fd)))
T6 = pd.DataFrame(rows)
T6.to_csv(J(out, 'r6_1_fair_fundus.csv'), index=False)
say('\nfundus EX Dice at each arm\'s own fair threshold (DDR valid, per seed) and at 0.5; test images holding EX')
say(T6.to_string(index=False, float_format=ff))
R5S = {(t, s): pd.read_csv(J(R5M, 'scores', f'{t}_seed{s}_target_test.csv'), dtype={'stem': str, 'case': str})
       for t in ('teacher', 'st-none', 'st-posonly', 'st-near') for s in seeds}


def per_case(get, col):
    fr_ = [get(s).groupby(['case', 'stem'])[col].mean().groupby('case').mean().rename(s) for s in seeds]
    return pd.concat(fr_, axis=1).mean(1)


rows = []
for col in ('dice', 'nsd5'):
    ref = {t: per_case(lambda s, t=t: R5S[(t, s)], col) for t in ('st-none', 'st-near')}
    for b in BASE:
        cur = per_case(lambda s, b=b: S6[(f'st-{b}', s, 'target_test')], col)
        for t, v in ref.items():
            r_ = paired(cur, v)
            rows.append(dict(metric=col, a=f'B{b[1]}', b=t, n=r_['n'], mean_a=r_['mean_a'], mean_b=r_['mean_b'],
                             mean_diff=r_['mean_diff'], ci_lo=r_['ci_lo'], ci_hi=r_['ci_hi'],
                             within_margin=bool(r_['ci_lo'] > -cfg['delta'])))
MMT = pd.DataFrame(rows)
MMT.to_csv(J(out, 'r6_1_mnms_baselines.csv'), index=False)
say(f'\nM&Ms vendorA test: baselines against R5 st-none and st-near (per-case score; within_margin = CI lower bound '
    f'above -{cfg["delta"]}, reported, not tested)')
say(MMT.to_string(index=False, float_format=ff))
pidx = pd.read_csv(J(MM, 'prep_index.csv'), dtype={'stem': str, 'case': str}).set_index('stem').case


def mm_fair(valid_fmt, test_fmt, t_fixed=None):
    per, ts = [], []
    for s in seeds:
        if t_fixed is None:
            _, pv, nv = npz(valid_fmt.format(s=s))
            t = K.fair_t(pv[:, :3], nv[:, :3])[0]
        else:
            t = t_fixed
        ts.append(t)
        st, pt, nt = npz(test_fmt.format(s=s))
        d = K.dice_at(pt[:, :3], nt[:, :3], t).mean(1)
        per.append(pd.Series(d, index=st).groupby(pidx.loc[st].to_numpy()).mean().rename(s))
    return pd.concat(per, axis=1).mean(1), ts


rows = []
MSPEC = {f'B{b[1]}': (J(MM, 'metrics', f'st-{b}_seed{{s}}_source_val.npz'), J(MM, 'metrics', f'st-{b}_seed{{s}}_target_test.npz'))
         for b in BASE}
for t in ('teacher', 'st-none', 'st-posonly', 'st-near'):
    MSPEC[t] = (J(MM, 'metrics', f'cmp_r5_{t}_seed{{s}}_source_val.npz'), J(R5M, 'metrics', f'{t}_seed{{s}}_target_test.npz'))
for arm, (v, t_) in MSPEC.items():
    fd, ts = mm_fair(v, t_)
    h5, _ = mm_fair(v, t_, 0.5)
    rows.append(dict(arm=arm, t_per_seed=' '.join(f'{x:.2f}' for x in ts), fair_dice=float(fd.mean()),
                     dice_at_05=float(h5.mean()), n_cases=len(fd)))
MF6 = pd.DataFrame(rows)
MF6.to_csv(J(out, 'r6_1_fair_mnms.csv'), index=False)
say('\nM&Ms vendorA test: per-case Dice (mean over 3 structures) at each arm\'s fair threshold (source validation) '
    'and at 0.5')
say(MF6.to_string(index=False, float_format=ff))
say('\nsecond backbone (DeepLabV3-ResNet50, IDRiD test, per-image EX AP)')
if DL:
    dla = {t: per_image(FF(f'dl_{t}_seed{{s}}_idrid_test')) for t in ('teacher', 'st-none', 'st-near')}
    rows = []
    for a, b in (('st-near', 'st-none'), ('st-near', 'teacher'), ('st-none', 'teacher')):
        r_ = paired(dla[a], dla[b])
        rows.append(dict(a=f'dl {a}', b=f'dl {b}', n=r_['n'], mean_a=r_['mean_a'], mean_b=r_['mean_b'],
                         mean_diff=r_['mean_diff'], ci_lo=r_['ci_lo'], ci_hi=r_['ci_hi']))
    DLT = pd.DataFrame(rows)
    DLT.to_csv(J(out, 'r6_1_deeplab.csv'), index=False)
    say(DLT.to_string(index=False, float_format=ff))
    un = paired(AP['idrid']['M'], AP['idrid']['st-none'])['mean_diff']
    say(f'  sign of st-near - st-none: U-Net {un:+.4f}, DeepLabV3 {rows[0]["mean_diff"]:+.4f} -> '
        f'{"same sign" if np.sign(un) == np.sign(rows[0]["mean_diff"]) else "different sign"}')
else:
    say(f'  not run: {dl_status}; self-test note: {st_.get("deeplab_note", "")}')
rows = []
for name, root, arms in POOLS:
    q = pd.concat([pd.read_csv(J(root, f'pseudo_quality_{name}_seed{s}.csv'), dtype={'stem': str}) for s in seeds])
    q = q[q.channel.isin([0, 1, 2])] if name == 'mnms' else q[q.channel == EXI]
    g = q.groupby('arm')[['gt_pixels', 'miss', 'true_label', 'true_ignore', 'true_background', 'false_ignore',
                          'background_px']].sum()
    for arm, v in g.iterrows():
        ch = [0, 1, 2] if name == 'mnms' else [EXI]
        rows.append(dict(pool=name, arm=arm, true_label=v.true_label / v.gt_pixels, true_ignore=v.true_ignore / v.gt_pixels,
                         true_background=v.true_background / v.gt_pixels,
                         false_ignore_of_background=v.false_ignore / v.background_px,
                         prior=np.mean([np.mean([PD[(name, s)]['priors'][c] for c in ch]) for s in seeds]),
                         b2_label_share=np.mean([np.mean([PD[(name, s)]['b2_shares'][c]['label_share'] or 0 for c in ch])
                                                 for s in seeds]) if arm == 'b2' else np.nan,
                         b2_bg_share=np.mean([np.mean([PD[(name, s)]['b2_shares'][c]['bg_share'] or 0 for c in ch])
                                              for s in seeds]) if arm == 'b2' else np.nan,
                         b3_median=' '.join(str([PD[(name, s)]['b3_medians'][c] for c in ch]) for s in seeds)
                         if arm == 'b3' else ''))
PQ = pd.DataFrame(rows)
PQ.to_csv(J(out, 'r6_1_pseudo_quality.csv'), index=False)
say('\npseudo-labels on the pools (fundus: EX channel; M&Ms: 3 structures), seeds pooled; shares of true pixels, and of '
    'background for false_ignore; prior = B1 nnPU class prior; b2 shares achieved (A1.3); b3 medians per seed (A1.4)')
say(PQ.to_string(index=False, float_format=ff))
finish()
