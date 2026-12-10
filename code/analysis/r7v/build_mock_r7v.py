#!/usr/bin/env python3
"""build_mock_r7v.py -- SYNTHETIC fixture for the R7-V dry run. NOT a finding.
Makes <dir>/code_1 (a mock of the server's flat layout: r7_out/fundus prep with 6 HEI-MED test images, 4 holding EX,
and the 40 run folders under r1_out, r6_1_out, r7_out with checkpoint files and done.json), <dir>/ret_r6 and
<dir>/ret_r7 (mock returned inference records and per-image tables whose AP is ap_exact of the same SYNTHETIC model
r7v_fine.synthetic_prob uses), mock reported confirmatory tables, the config (make_r7v_config.py) and the package
(build_r7v_pkg.py).
USAGE: python -I -B build_mock_r7v.py <server dir> <dir>"""
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
from scipy.stats import wilcoxon

srv, d = sys.argv[1:3]
if os.path.exists(d):
    sys.exit(f'STOP: {d} exists')
B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(srv, 'r6_1'))
import r1_core as C  # noqa: E402

spec = importlib.util.spec_from_file_location('r7v_fine', os.path.join(srv, 'r7v', 'r7v_fine.py'))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
J = os.path.join
SERVER_ROOT = '/opt/data/private/SynFoC/code_1'
code1 = J(d, 'code_1')
EXI = C.LESIONS.index('EX')
rng = np.random.default_rng(5)

# prep: 6 HEI-MED test images, 4 holding EX
pd_ = J(code1, 'r7_out', 'fundus', 'dumps', 'prep', 'heimed_test')
os.makedirs(J(pd_, 'img'))
os.makedirs(J(pd_, 'lab'))
stems = [f'm{i}' for i in range(6)]
labs = {}
for i, st in enumerate(stems):
    lab = np.zeros((40, 40), np.uint8)
    if i < 4:
        for _ in range(3):
            y, x = rng.integers(3, 37, 2)
            lab[y - 2:y + 2, x - 2:x + 2] |= 1 << EXI
    labs[st] = lab
    C.write_png_x(J(pd_, 'img', st + '.png'), rng.integers(0, 255, (40, 40, 3)).astype(np.uint8))
    C.write_png_x(J(pd_, 'lab', st + '.png'), lab)
with open(J(code1, 'r7_out', 'fundus', 'prep_index.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['ds', 'split', 'stem'])
    for st in stems:
        w.writerow(['heimed', 'test', st])

ARMS = ('teacher', 'st-none', 'st-near', 'st-b1', 'st-b2', 'st-b3', 'st-rand', 'st-mt')
APT = {}
for arm in ARMS:
    for s in range(5):
        if arm == 'teacher':
            rel, ret, mrel = ((f'r1_out/runs/teacher_seed{s}', 'ret_r6', f'teacher_seed{s}_heimed_test') if s <= 2 else
                              (f'r7_out/fundus/runs/teacher_seed{s}', 'ret_r7', f'teacher_seed{s}_heimed_test'))
        elif arm in ('st-rand', 'st-mt') or s >= 3:
            rel, ret, mrel = f'r7_out/fundus/runs/heimed_{arm}_seed{s}', 'ret_r7', f'heimed_{arm}_seed{s}_heimed_test'
        else:
            rel, ret, mrel = f'r6_1_out/fundus/runs/heimed_{arm}_seed{s}', 'ret_r6', f'heimed_{arm}_seed{s}_heimed_test'
        rd = J(code1, *rel.split('/'))
        os.makedirs(rd)
        ck = J(rd, 'ckpt.pt')
        with open(ck, 'wb') as f:
            f.write(os.urandom(64))
        h = hashlib.sha256(open(ck, 'rb').read()).hexdigest()
        json.dump(dict(ckpt=os.path.abspath(ck), ckpt_sha256=h, arch='unet'), open(J(rd, 'done.json'), 'w'))
        md = J(d, ret, 'fundus', 'metrics')
        os.makedirs(md, exist_ok=True)
        json.dump(dict(run=f'{SERVER_ROOT}/{rel}', ckpt_sha256=h, ds='heimed', split='test'),
                  open(J(md, mrel + '.json'), 'w'))
        rows = []
        for st in stems:
            g = C.bit(labs[st], EXI)
            p = F.synthetic_prob(labs[st], arm, s, st)
            ap = C.ap_exact(p[EXI], g) if g.any() else float('nan')
            rows.append(dict(arm=arm, seed=s, stem=st, lesion='EX', ap=ap, gt_pixels=int(g.sum())))
            if g.any():
                APT[(arm, s, st)] = ap
        with open(J(md, mrel + '.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def seedmean(arm, seeds):
    return {st: np.mean([APT[(arm, s, st)] for s in seeds]) for st in stems[:4]}


def holm(p):
    p = np.asarray(p, float)
    m, o = len(p), np.argsort(p)
    q = np.empty(m)
    q[o] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return q


for name, seeds, tests, other in (('r6', [0, 1, 2], (('H-R6a', 'teacher'), ('H-R6b', 'st-none'), ('H-R6c', 'st-b1'),
                                                       ('H-R6d', 'st-b2'), ('H-R6e', 'st-b3')), 'H-R6f'),
                                   ('r7', [0, 1, 2, 3, 4], (('H-R7a', 'st-rand'), ('H-R7b', 'st-mt')), 'H-R7c')):
    a = seedmean('st-near', seeds)
    rows, ps = [], []
    for t, b in tests:
        bb = seedmean(b, seeds)
        dd = np.array([a[k] - bb[k] for k in a])
        nz = dd[dd != 0]
        p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
        lo = float(np.percentile(dd[np.random.default_rng(12345).integers(0, len(dd), (2000, len(dd)))].mean(1), 2.5))
        rows.append(dict(test=t, mean_diff=float(dd.mean()), p=p, ci_lo=lo))
        ps.append(p)
    q = holm(ps + [0.5])
    with open(J(d, f'reported_{name}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['test', 'mean_diff', 'p', 'supported'])
        for k, r in enumerate(rows):
            w.writerow([r['test'], r['mean_diff'], r['p'], bool(q[k] < 0.05 and r['ci_lo'] > 0)])
        w.writerow([other, 0.0, 0.5, False])

cfgp = J(d, 'r7v_config_mock.json')
subprocess.run([sys.executable, '-I', '-B', J(B, 'make_r7v_config.py'), J(d, 'ret_r6'), J(d, 'ret_r7'), SERVER_ROOT,
                J(srv, 'r7', 'r7_config.json'), cfgp], check=True)
c = json.load(open(cfgp))
c['step'] = 'SYNTHETIC dry-run config (mock inputs). NOT for the server.'
c['expected_heimed_test'], c['expected_heimed_test_ex'] = 6, 4
json.dump(c, open(cfgp, 'w'), indent=1)
subprocess.run([sys.executable, '-I', '-B', J(B, 'build_r7v_pkg.py'), srv, cfgp, J(d, 'pkg')], check=True)
print(f'[mock] {d}: code_1 with 40 runs, 6 test images (4 with EX), mock returns and reported tables; SYNTHETIC')
