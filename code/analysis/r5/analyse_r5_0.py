#!/usr/bin/env python3
"""analyse_r5_0.py -- adjudicates the R5 F-0 return (PREREG/PREREG_R5.md, locked 2026-11-17, sha256 daa7273c...5de3).
CPU, uint8 maps only.
1. Return MANIFEST; package MANIFEST and config used equal the shipped ones; no --limit; image counts and seeds.
2. Recomputation: ratios from the returned per-image counts with r4_core.ratios (must equal ratios_r5_0.csv); gate
   G-R5 with r5_core.select_f (must equal gate_r5_0.json); per-image counts of every check image recomputed from the
   returned teacher dumps, labels and images (must equal the returned rows exactly).
3. The gate verdict and the descriptive coverage / cost of st-posonly and every f on the three pools.
USAGE: python -I analyse_r5_0.py <r5_0_out> <out dir> <shipped package dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

src, out, pkg = sys.argv[1:4]
sys.path.insert(0, pkg)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402
import r5_core as N  # noqa: E402

fails, lines = [], []


def say(s=''):
    print(s)
    lines.append(str(s))


def check(ok, msg):
    say(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        fails.append(msg)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


os.makedirs(out, exist_ok=True)
if os.listdir(out):
    sys.exit(f'STOP: {out} is not empty')
say('== 1. manifests and integrity')
man = {r: h for h, r in (l.split('  ', 1) for l in open(os.path.join(src, 'MANIFEST.sha256')).read().splitlines() if l)}
bad = [r for r, h in man.items() if sha(os.path.join(src, r)) != h]
check(not bad, f'return MANIFEST {len(man) - len(bad)}/{len(man)}')
check(open(os.path.join(src, 'package_MANIFEST.sha256')).read() == open(os.path.join(pkg, 'MANIFEST.sha256')).read(),
      'package MANIFEST equals the shipped one')
check(sha(os.path.join(src, 'r5_0_config_used.json')) == sha(os.path.join(pkg, 'r5_0_config.json')),
      'config used equals the shipped one')
cfg = json.load(open(os.path.join(pkg, 'r5_0_config.json')))
g = json.load(open(os.path.join(src, 'gate_r5_0.json')))
want_n = {D['name']: D['expected'] for D in cfg['datasets']}
check(g['limit'] == 0 and g['n_images'] == want_n and g['seeds'] == cfg['seeds'],
      f'no --limit; images {g["n_images"]}; seeds {g["seeds"]}')
check(g['core_sha256'] == sha(os.path.join(pkg, 'r5_core.py')) and g['script_sha256'] == sha(os.path.join(pkg, 'r5_gate.py')),
      'gate ran the shipped r5_core.py and r5_gate.py')
check('folders unchanged' in open(os.path.join(src, 'r5_0_console.txt')).read(),
      'server log: R1, stage 2 and stage 3 output folders unchanged')

say('\n== 2. recomputation')
cnt = pd.read_csv(os.path.join(src, 'counts_r5_0.csv'), dtype={'stem': str})
check(len(cnt) == sum(n * len(cfg['seeds']) * (4 if D['fundus'] else 3) * 6 for D in cfg['datasets'] for n in [D['expected']]),
      f'{len(cnt)} count rows (images x seeds x channels x 6 arms)')
mine = R.ratios(cnt)
theirs = pd.read_csv(os.path.join(src, 'ratios_r5_0.csv'))
k = ['arm', 'ds', 'lesion']
j = mine.merge(theirs, on=k, suffixes=('_m', '_t'))
same = len(j) == len(mine) == len(theirs) and all(np.allclose(j[c + '_m'], j[c + '_t'], rtol=0, atol=1e-12, equal_nan=True)
                                                  for c in ('coverage', 'cost', 'miss_share'))
check(same, f'ratios recomputed from the per-image counts: {len(j)} rows equal')
pick, rows = N.select_f(mine)
check(pick == g['f_star'] and rows == g['considered'], f'gate recomputed: f* = {pick} (returned {g["f_star"]})')
n_ok = n_all = 0
for D in cfg['datasets']:
    base = os.path.join(src, 'check', D['name'])
    names = list(C.LESIONS) if D['fundus'] else [f'S{i + 1}' for i in range(3)]
    rs = {nm: N.r_of(f, D['side']) for nm, f in zip(N.F_NAMES, N.F_GRID)}
    for st in sorted(os.listdir(base)):
        d = os.path.join(base, st)
        lab = C.read_png(os.path.join(d, 'lab.png'))
        fundus = R.fundus_mask(C.read_png(os.path.join(d, 'img.png'))) if D['fundus'] else np.ones(lab.shape, bool)
        any_les = (lab & 0x0F) > 0
        for s in cfg['seeds']:
            q = C.read_png(os.path.join(d, f'teacher_seed{s}.png'))
            for i, nm_l in enumerate(names):
                qi, gt = q[..., i], C.bit(lab, i)
                dd = N.dist_to_pos(qi)
                arms = {'posonly': qi < N.HI_Q}
                arms.update({nm: N.near_ignore(qi, r, dd) for nm, r in rs.items()})
                for arm, ign in arms.items():
                    c = R.counts(qi, gt, ign, fundus, any_les)
                    row = cnt[(cnt.ds == D['name']) & (cnt.seed == s) & (cnt.stem == st) & (cnt.lesion == nm_l) &
                              (cnt.arm == arm)]
                    n_all += 1
                    n_ok += int(len(row) == 1 and all(int(row[x].iloc[0]) == c[x] for x in R.CNT))
check(n_all > 0 and n_ok == n_all, f'check images: per-image counts recomputed from the returned dumps {n_ok}/{n_all}')
if fails:
    say('\nIntegrity failed: the gate is not read.')
else:
    say('\n== 3. gate G-R5 (IDRiD pool, EX; coverage >= 0.40 and cost <= 0.20; smallest f)')
    for r in rows:
        say(f'  f = {r["f"]:5}: coverage {r["coverage"]:.4f}, cost {r["cost"]:.4f} {"qualifies" if r["qualifies"] else ""}')
    say(f'  G-R5: ' + (f'f* = {pick}, R = {N.r_of(dict(zip(N.F_NAMES, N.F_GRID))[pick], 1024):g} px on fundus, '
                       f'{N.r_of(dict(zip(N.F_NAMES, N.F_GRID))[pick], 288):g} px on M&Ms -> F-1 may run' if pick
                       else 'no f qualifies -> R5 stops'))
    say('\n== descriptive: coverage and cost by pool, structure / lesion and arm (seed means)')
    T = mine[mine.lesion.isin(['EX', 'S1', 'S2', 'S3'])].copy()
    T['arm'] = pd.Categorical(T.arm, ['posonly'] + list(N.F_NAMES))
    say(T.sort_values(['ds', 'lesion', 'arm'])[['ds', 'lesion', 'arm', 'miss_share', 'coverage', 'cost']]
        .to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    mine.to_csv(os.path.join(out, 'r5_0_ratios_recomputed.csv'), index=False)
with open(os.path.join(out, 'adjudication_r5_0.txt'), 'x', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('\nRESULT:', 'PASS' if not fails else 'FAIL ' + '; '.join(fails))
sys.exit(1 if fails else 0)
