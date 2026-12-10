#!/usr/bin/env python3
"""build_mock_r7v2.py -- SYNTHETIC fixture for the R7-V2 dry run. NOT a finding.
Uses the REAL config's 115 runs (ids, returns, tags, datasets, seeds, run paths, table paths, architectures) and
makes, under <dir>:
  code_1/   mock server layout: r7_out/fundus prep (IDRiD test and e-ophtha test, 5 small images each, EX in 4 and
            HE in 3) and the 115 run folders with a random checkpoint file and done.json (arch as in the config)
  RETURNS/  mock per-image tables at the real relative paths; AP = r1_core.ap_exact of the same SYNTHETIC model
            r7v2_fine.synthetic_prob uses, so the server step reproduces them exactly
  RESULTS/  mock reported confirmatory tables of the six rounds, computed with r7v2_families from those tables
  r7v2_config_mock.json (the real config with the mock checkpoint pins) and pkg/ (build_r7v2_pkg.py)
USAGE: python -I -B build_mock_r7v2.py <server dir> <real r7v2 config> <dir>"""
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

srv, realcfg, d = sys.argv[1:4]
if os.path.exists(d):
    sys.exit(f'STOP: {d} exists')
B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(srv, 'r6_1'))
sys.path.insert(0, B)
import r1_core as C  # noqa: E402
import r7v2_families as FAM  # noqa: E402

spec = importlib.util.spec_from_file_location('r7v2_fine', os.path.join(srv, 'r7v2', 'r7v2_fine.py'))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
J = os.path.join
code1, rets, res = J(d, 'code_1'), J(d, 'RETURNS'), J(d, 'RESULTS')
EXI, HEI = C.LESIONS.index('EX'), C.LESIONS.index('HE')
rng = np.random.default_rng(11)

# prep
labs = {}
idx = []
for ds in ('idrid', 'eophtha'):
    pd_ = J(code1, 'r7_out', 'fundus', 'dumps', 'prep', f'{ds}_test')
    os.makedirs(J(pd_, 'img'))
    os.makedirs(J(pd_, 'lab'))
    for i in range(5):
        st = f'{ds}{i}'
        lab = np.zeros((32, 32), np.uint8)
        for bit, n_img in ((EXI, 4), (HEI, 3)):
            if i < n_img:
                for _ in range(2):
                    y, x = rng.integers(3, 29, 2)
                    lab[y - 2:y + 2, x - 2:x + 2] |= 1 << bit
        labs[(ds, st)] = lab
        C.write_png_x(J(pd_, 'img', st + '.png'), rng.integers(0, 255, (32, 32, 3)).astype(np.uint8))
        C.write_png_x(J(pd_, 'lab', st + '.png'), lab)
        idx.append(dict(ds=ds, split='test', stem=st))
pd.DataFrame(idx).to_csv(J(code1, 'r7_out', 'fundus', 'prep_index.csv'), index=False)

cfg = json.load(open(realcfg))
for r in cfg['runs']:
    rd = J(code1, *r['run'].split('/'))
    if os.path.isdir(rd):  # one run behind several tables (the R1 teachers: R1 IDRiD and stage 2 e-ophtha)
        h = json.load(open(J(rd, 'done.json')))['ckpt_sha256']
    else:
        os.makedirs(rd)
        ck = J(rd, 'ckpt.pt')
        with open(ck, 'wb') as f:
            f.write(os.urandom(64))
        h = hashlib.sha256(open(ck, 'rb').read()).hexdigest()
        json.dump(dict(ckpt=os.path.abspath(ck), ckpt_sha256=h, arch=r['arch']), open(J(rd, 'done.json'), 'w'))
    r['ckpt_sha256'] = h
    tp = J(rets, *r['table'].split('/'))
    os.makedirs(os.path.dirname(tp), exist_ok=True)
    rows = []
    for (ds, st), lab in labs.items():
        if ds != r['ds']:
            continue
        p = F.synthetic_prob(lab, r['id'], r['seed'], st)
        for l, i in (('EX', EXI), ('HE', HEI)):
            g = C.bit(lab, i)
            rows.append(dict(arm=r['tag'], seed=r['seed'], stem=st, lesion=l,
                             ap=C.ap_exact(p[i], g) if g.any() else float('nan'), gt_pixels=int(g.sum())))
    with open(tp, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
cfg['step'] = 'SYNTHETIC dry-run config (mock inputs). NOT for the server.'
cfgp = J(d, 'r7v2_config_mock.json')
json.dump(cfg, open(cfgp, 'w'), indent=1)

# reported tables from the mock tables, with the transcribed families
TAB = {}
for r in cfg['runs']:
    TAB.setdefault((r['ret'], r['tag'], r['ds']), []).append((r['seed'], r['table']))


def ap(ret, tag, ds):
    fr = [pd.read_csv(J(rets, *t.split('/')), dtype={'stem': str}) for s, t in sorted(TAB[(ret, tag, ds)]) if s <= 2]
    return pd.concat(fr, ignore_index=True).groupby(['lesion', 'stem']).ap.mean()


OTHER = [0.5, 0.5]
Fm = FAM.families(ap, OTHER)
OUT = {'R1': ('r1', 'r1_confirmatory.csv'), 'S0': ('r2s0', 'r2s0_confirmatory.csv'),
       'S1': ('r2s1', 'r2s1_confirmatory.csv'), 'R4': ('r4', 'r4_confirmatory.csv'),
       'S2': ('r2s2', 'r2s2_confirmatory.csv'), 'R5': ('r5_1', 'r5_1_confirmatory.csv')}
for rnd, (sub, fn) in OUT.items():
    t = Fm[Fm['round'] == rnd].copy()
    if rnd == 'R1':
        t['C-R_pass'] = t.note.fillna('') == ''
    if rnd == 'R5':
        t = pd.concat([pd.DataFrame([dict(test='H-R5a', lesion='EX', a='st-near', b='st-none', mean_diff=0.0, p=OTHER[0],
                                          p_holm=1.0, supported=False),
                                     dict(test='H-R5b', lesion='EX', a='st-near', b='st-none', mean_diff=0.0, p=OTHER[1],
                                          p_holm=1.0, supported=False)]), t], ignore_index=True)
    os.makedirs(J(res, sub), exist_ok=True)
    t.drop(columns=['round'], errors='ignore').to_csv(J(res, sub, fn), index=False)
subprocess.run([sys.executable, '-I', '-B', J(B, 'build_r7v2_pkg.py'), srv, cfgp, J(d, 'pkg')], check=True)
print(f'[mock] {d}: code_1 with {len(cfg["runs"])} runs, 10 test images, mock returns and reported tables; SYNTHETIC')
