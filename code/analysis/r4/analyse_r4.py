#!/usr/bin/env python3
"""analyse_r4.py -- adjudicates an R4 return (PREREG/PREREG_R4.md, locked 2026-11-16, sha256 e33a2f76...9656). CPU.
1. MANIFEST of the return; package MANIFEST equals the shipped package's; config used equals the shipped config.
2. Integrity (§7): G0 without --limit; the expected students (st-posonly x seeds, plus st-cand x seeds if the gate
   passed) from their pinned own-seed R1 teacher, no --limit; every inference on its run's checkpoint, probabilities
   in [0, 1], 27 / 225 images.
3. Recomputation: thresholds refitted from the returned residual histograms (exact integers); for the check images,
   the results of recompute_check_r4.py (masks and pseudo-labels byte for byte, counts equal to counts_r4.csv); the
   gate recomputed from counts_r4.csv.
4. Gate G-R4 (§4) read as written; coverage and cost of both arms on the pool and on DDR valid.
5. Convention check (§4): fully missed against partly detected components, and DDR valid's labelled components,
   with the pre-stated descriptive reading.
6. Confirmatory (§5, EX only): H-R4a arm > st-none (R1), H-R4b arm > st-band (stage 1), H-R4c arm > teacher (R1);
   per-image AP over IDRiD test images holding EX, seed mean per image; one-sided Wilcoxon signed-rank, zero
   differences dropped, Holm over all tests of the arms that ran; case bootstrap of the mean difference (2000, seed
   12345). Destabilisation rule on DDR test. Carry-forward.
7. Descriptive (§6): HE and MA, DDR test, gap closed against stage 0's recall_oracle and truelabel, pseudo-label
   quality on the pool.
USAGE: python -I analyse_r4.py <r4_out> <R1 r1_out> <stage 0 r2s0_out> <stage 1 r2s1_out> <out dir>
       <shipped package dir> <recompute result dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

src, r1, s0, s1, out, pkg, rec = sys.argv[1:8]
sys.path.insert(0, pkg)
import r4_core as R  # noqa: E402

NBOOT, BSEED = 2000, 12345
TESTS = [('H-R4a', 'st-none'), ('H-R4b', 'st-band'), ('H-R4c', 'teacher')]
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
    with open(os.path.join(out, 'adjudication_r4.txt'), 'x', encoding='utf-8') as f:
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
cu = os.path.join(src, 'r4_config_used.json')
check(sha(cu) == sha(os.path.join(pkg, 'r4_config.json')), 'config used equals the shipped r4_config.json')
cfg = json.load(open(cu))
seeds = [int(s) for s in cfg['seeds']]
pins = {int(k): v for k, v in cfg['teacher_sha256'].items()}

# ---------- 2. integrity ----------
say('\n== 2. integrity')
fin = json.load(open(os.path.join(src, 'r4_pseudo_done.json')))
check(fin['limit'] == 0 and sorted(fin['seeds']) == seeds and all(v['n_mismatch'] == 0 for v in fin['g0'].values())
      and fin['n_pool'] == cfg['expected_images']['idrid_train'] and fin['n_ddr_valid'] == cfg['expected_images']['ddr_valid'],
      f'G0: R1 none pseudo-labels reproduced for seeds {fin["seeds"]}; {fin["n_pool"]} pool and {fin["n_ddr_valid"]} '
      f'DDR-valid images; no --limit')
gs = json.load(open(os.path.join(src, 'gates_r4.json')))
arms = ['st-posonly'] + (['st-cand'] if gs['cand_runs'] else [])
done = {d: json.load(open(os.path.join(src, 'runs', d, 'done.json'))) for d in sorted(os.listdir(os.path.join(src, 'runs')))}
want = {f'{t}_seed{s}' for t in arms for s in seeds}
check(want == set(done), f'runs present: {sorted(done)} (gate cand_runs={gs["cand_runs"]})')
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

# ---------- 3. recomputation ----------
say('\n== 3. recomputation')
Hh = pd.read_csv(os.path.join(src, 'residual_hist_ddr_valid.csv'))
th = json.load(open(os.path.join(src, 'thresholds_r4.json')))
hb = np.zeros(R.NBINS, np.int64)
hd = np.zeros(R.NBINS, np.int64)
hb[Hh.value.to_numpy() + 256] = Hh.bright_count.to_numpy()
hd[Hh.value.to_numpy() + 256] = Hh.dark_count.to_numpy()
tb, td = R.fit_threshold(hb), R.fit_threshold(hd)
check(tb == th['t_bright'] and td == th['t_dark'] and th['budget'] == R.BUDGET,
      f'thresholds refitted from the histograms: bright {tb}, dark {td} (budget {th["budget"]}, '
      f'{th["n_nonlesion_fundus_pixels"]} non-lesion fundus pixels)')
CT = pd.read_csv(os.path.join(src, 'counts_r4.csv'), dtype={'stem': str})
nmask = npseudo = ncnt = nbad = 0
for stem in fin['check_stems']:
    p = os.path.join(rec, f'{stem}.json')
    if not os.path.exists(p):
        check(False, f'recompute result for {stem} present (run recompute_check_r4.py)')
        continue
    j = json.load(open(p))
    nmask += sum(j['masks_equal'].values())
    nbad += sum(not v for v in j['masks_equal'].values())
    npseudo += sum(j['pseudo_equal'].values())
    nbad += sum(not v for v in j['pseudo_equal'].values())
    for key, c in j['counts'].items():
        arm, s, l = key.split('|')
        row = CT[(CT.arm == arm) & (CT.seed == int(s)) & (CT.ds == 'idrid_train') & (CT.stem == stem) & (CT.lesion == l)]
        ncnt += 1
        nbad += int(len(row) != 1 or any(int(row[k].iloc[0]) != v for k, v in c.items()))
check(nbad == 0 and nmask == 3 * len(fin['check_stems']) and npseudo == 2 * len(seeds) * len(fin['check_stems']),
      f'check images: {nmask} masks and {npseudo} pseudo-labels byte-identical, {ncnt} count rows equal')
gl = R.gate(CT, cfg)
check(gl['cand_runs'] == gs['cand_runs'] and abs(gl['coverage'] - gs['coverage']) < 1e-12 and
      abs(gl['cost'] - gs['cost']) < 1e-12, f'gate recomputed from counts_r4.csv: cand_runs {gl["cand_runs"]}')
if fails:
    say('\nIntegrity failed: no gate and no hypothesis is read.')
    finish()

# ---------- 4. gate ----------
say('\n== 4. gate G-R4 and the coverage / cost of both arms')
rat = R.ratios(CT)
rat.to_csv(os.path.join(out, 'r4_coverage_cost.csv'), index=False)
say(rat.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
say(f'\nG-R4 (cand, EX, pool): coverage {gl["coverage"]:.4f} (>= {gl["min_coverage"]}), cost {gl["cost"]:.4f} '
    f'(<= {gl["max_cost"]}) -> st-cand {"ran" if gl["cand_runs"] else "was dropped"}')

# ---------- 5. convention check ----------
say('\n== 5. convention check (descriptive)')
CO = pd.read_csv(os.path.join(src, 'components_r4.csv'), dtype={'stem': str})
rows = []
for ds in ('idrid_train', 'ddr_valid'):
    for l in ('EX', 'HE', 'MA'):
        c = CO[(CO.ds == ds) & (CO.lesion == l)]
        if not len(c):
            continue
        rows.append(dict(ds=ds, lesion=l, group='all labelled', n=len(c), median_area=c.area.median(),
                         q25_area=c.area.quantile(0.25), share_le16=(c.area <= 16).mean(), share_le64=(c.area <= 64).mean(),
                         mean_contrast=c.contrast.mean()))
        for grp, flag in (('fully missed', 1), ('partly detected', 0)):
            per = []
            for s in seeds:
                d = c[c[f'missed_seed{s}'] == flag]
                per.append((len(d), d.area.median(), (d.area <= 16).mean(), (d.area <= 64).mean(), d.contrast.mean()))
            a = np.array(per, np.float64)
            rows.append(dict(ds=ds, lesion=l, group=grp, n=a[:, 0].mean(), median_area=np.nanmean(a[:, 1]),
                             q25_area=np.nan, share_le16=np.nanmean(a[:, 2]), share_le64=np.nanmean(a[:, 3]),
                             mean_contrast=np.nanmean(a[:, 4])))
CV = pd.DataFrame(rows)
CV.to_csv(os.path.join(out, 'r4_convention.csv'), index=False)
say(CV.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
pm = CV[(CV.ds == 'idrid_train') & (CV.lesion == 'EX') & (CV.group == 'fully missed')].median_area
q25 = CV[(CV.ds == 'ddr_valid') & (CV.lesion == 'EX') & (CV.group == 'all labelled')].q25_area
if len(pm) and len(q25):
    say(f'\nPre-stated reading: pool fully-missed EX median area {pm.iloc[0]:.1f} px vs DDR-valid labelled EX 25th '
        f'percentile {q25.iloc[0]:.1f} px -> convention interpretation '
        f'{"supported descriptively" if pm.iloc[0] < q25.iloc[0] else "not supported"}')


# ---------- 6. confirmatory ----------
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


say('\n== 6. comparators and confirmatory tests (EX, per-image AP, IDRiD test, seed mean per image)')
for root, tags, name in ((r1, ('teacher', 'st-none'), 'R1'), (s1, ('st-band',), 'stage 1'),
                         (s0, ('st-recall_oracle', 'st-truelabel'), 'stage 0')):
    m1 = manifest(root)
    need = [f'metrics/{t}_seed{s}_{ds}_test.{e}' for t in tags for s in seeds for ds in ('idrid', 'ddr') for e in ('csv', 'json')]
    b1 = [r for r in need if r not in m1 or sha(os.path.join(root, r)) != m1[r]]
    check(not b1, f'{len(need) - len(b1)}/{len(need)} {name} comparator files match the {name} MANIFEST {b1[:3]}')
if fails:
    say('\nComparator check failed: no hypothesis is read.')
    finish()
AP = {}
for ds in ('idrid', 'ddr'):
    AP[ds] = {t: per_image(t, ds, src) for t in arms}
    AP[ds].update({t: per_image(t, ds, r1) for t in ('teacher', 'st-none')})
    AP[ds]['st-band'] = per_image('st-band', ds, s1)
    AP[ds].update({t: per_image(t, ds, s0) for t in ('st-recall_oracle', 'st-truelabel')})
Rw = []
for a in arms:
    for name, b in TESTS:
        r = dict(test=name, arm=a, b=b)
        r.update(paired(AP['idrid'][a], AP['idrid'][b], 'EX'))
        Rw.append(r)
Rt = pd.DataFrame(Rw)
o = np.argsort(Rt.p.to_numpy())
m = len(Rt)
Rt.loc[Rt.index[o], 'p_holm'] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * Rt.p.to_numpy()[o]))
Rt['supported'] = (Rt.p_holm < 0.05) & (Rt.ci_lo > 0)
say(Rt.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
for _, r in Rt.iterrows():
    say(f'{r.test} {r.arm} > {r.b}: {"SUPPORTED" if r.supported else "NOT supported"}')
Rt.to_csv(os.path.join(out, 'r4_confirmatory.csv'), index=False)
say('\nDestabilisation rule (DDR test, EX, seed-mean per-image AP, teacher minus arm > 0.05):')
destab = {}
t_ddr = float(AP['ddr']['teacher'].loc['EX'].mean())
for a in arms:
    v = float(AP['ddr'][a].loc['EX'].mean())
    destab[a] = (t_ddr - v) > 0.05
    say(f'  {a}: {v:.4f} vs teacher {t_ddr:.4f} (diff {v - t_ddr:+.4f}) -> {"DESTABILISED" if destab[a] else "ok"}')
cands = [(float(Rt[(Rt.arm == a) & (Rt.test == 'H-R4c')].mean_diff.iloc[0]), a) for a in arms
         if Rt[(Rt.arm == a) & (Rt.test == 'H-R4c')].supported.iloc[0] and not destab[a]]
say('\nCarry-forward (§5): ' + (f'{max(cands)[1]} (H-R4c holds, not destabilised)' if cands else
                                 'none; no arm beats the teacher on IDRiD test'))

# ---------- 7. descriptive ----------
say('\n== 7. descriptive')
rows = []
for ds in ('idrid', 'ddr'):
    for t, s in AP[ds].items():
        for l in ('MA', 'HE', 'EX'):
            rows.append(dict(ds=ds, arm=t, lesion=l, ap_per_image=s.loc[l].mean()))
D = pd.DataFrame(rows).pivot_table(index=['ds', 'lesion'], columns='arm', values='ap_per_image')
D = D[['teacher', 'st-none', 'st-band'] + arms + ['st-recall_oracle', 'st-truelabel']]
D.to_csv(os.path.join(out, 'r4_arms.csv'))
say('mean per-image AP per arm (teacher, st-none from R1; st-band from stage 1; oracles from stage 0)')
say(D.to_string(float_format=lambda v: f'{v:.4f}'))
X = []
for ds in ('idrid', 'ddr'):
    for a in arms:
        for b in ('teacher', 'st-none', 'st-band', 'st-recall_oracle'):
            for l in ('MA', 'HE', 'EX'):
                r = dict(ds=ds, a=a, b=b, lesion=l)
                r.update(paired(AP[ds][a], AP[ds][b], l))
                X.append(r)
X = pd.DataFrame(X).rename(columns={'p': 'p_greater_unadjusted'})
X.to_csv(os.path.join(out, 'r4_descriptive_pairs.csv'), index=False)
say('\npaired differences, descriptive, unadjusted')
say(X[['ds', 'a', 'b', 'lesion', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'p_greater_unadjusted']].to_string(
    index=False, float_format=lambda v: f'{v:.4f}'))
G = []
for a in arms:
    for orc in ('st-recall_oracle', 'st-truelabel'):
        for l in ('EX', 'HE', 'MA'):
            j = pd.concat([AP['idrid'][t].loc[l] for t in (a, 'st-none', orc)], axis=1, keys=['a', 'n', 'o']).dropna().to_numpy()
            f = lambda w: (w[:, 0].mean() - w[:, 1].mean()) / (w[:, 2].mean() - w[:, 1].mean())
            bs = [f(j[ix]) for ix in np.random.default_rng(BSEED).integers(0, len(j), (NBOOT, len(j)))]
            G.append(dict(arm=a, oracle=orc, lesion=l, gap_closed=f(j), ci_lo=np.nanpercentile(bs, 2.5),
                          ci_hi=np.nanpercentile(bs, 97.5), oracle_minus_none=float(j[:, 2].mean() - j[:, 1].mean())))
G = pd.DataFrame(G)
G.to_csv(os.path.join(out, 'r4_gap_closed.csv'), index=False)
say('\ngap closed on IDRiD test: (arm - st-none) / (oracle - st-none), case bootstrap')
say(G.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
Q = pd.read_csv(os.path.join(src, 'pseudo_quality_pool.csv'), dtype={'stem': str})
q = Q.groupby(['lesion', 'arm'])[['gt_pixels', 'true_label', 'true_ignore', 'true_background', 'false_label',
                                  'false_ignore', 'fundus_background_ignored', 'fundus_background']].sum()
for c in ('true_label', 'true_ignore', 'true_background'):
    q[c + '_share'] = q[c] / q.gt_pixels.where(q.gt_pixels > 0)
q['fundus_background_ignored_share'] = q.fundus_background_ignored / q.fundus_background.where(q.fundus_background > 0)
q = q.reset_index()
q.to_csv(os.path.join(out, 'r4_pseudo_quality.csv'), index=False)
say('\npseudo-label quality on the IDRiD pool, seeds pooled')
say(q[['lesion', 'arm', 'true_label_share', 'true_ignore_share', 'true_background_share', 'fundus_background_ignored_share',
       'false_label', 'false_ignore']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
finish()
