#!/usr/bin/env python3
"""r2s2_pseudo.py -- Chapter 3, plan R2 stage 2, step S2-1 (PREREG/PREREG_R2S2.md, locked 2026-11-16, sha256
ed32e67e...164e). CPU. For each seed, from the teacher's e-ophtha pool dump (written by r1_torch_s2.py infer;
uint8, q = rint(255 p)):
  none     R1's rule: label q >= 128, no ignore (comparator st-none);
  posonly  R4's rule, r4_core.build(q, 'posonly'): label q >= 128, ignore q < 128 (the arm under test).
No label is read while the pseudo-labels are built. Then, for measurement only, the pool labels are read:
  pseudo_quality_pool.csv per arm, seed, image and lesion (true pixels as label / ignore / background, false pixels as
  label / ignore, true pixels the teacher scores below 0.1);
  check/<stem>/: the teacher dump of each seed and both arms' pseudo-labels for the first n_check pool images, for
  the local byte-for-byte recomputation.
Writes pseudo_done.json last. Never overwrites; a finished step is skipped, a partial one stops.
USAGE: python3 r2s2_pseudo.py <out> <r2s2_config> <seeds comma> [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402

ARMS = ('none', 'posonly')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def build(q, arm):
    if arm == 'none':
        kept = [q[..., i] >= R.HI_Q for i in range(4)]
        return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])
    return R.build(q, 'posonly', None, None)


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'seeds'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seeds = [int(s) for s in a.seeds.split(',')]
    fin = os.path.join(a.out, 'pseudo_done.json')
    if os.path.exists(fin):
        print('  skip pseudo (done)')
        return
    part = [p for p in ('pseudo_quality_pool.csv', 'check', os.path.join('dumps', 'pseudo'))
            if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial pseudo output, move aside: {part}')
    stems, _, _ = C.load_set(a.out, 'prep', 'eophtha', 'pool', labels=False, limit=a.limit, images=False)
    if not a.limit and len(stems) != cfg['expected_images']['eophtha_pool']:
        stop(f'pool has {len(stems)} images, expected {cfg["expected_images"]["eophtha_pool"]}')
    tdir = lambda s: os.path.join(a.out, 'dumps', 'prob', f'teacher_seed{s}', 'eophtha_pool')
    pdir = lambda arm, s: os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}')
    for s in seeds:
        for arm in ARMS:
            os.makedirs(pdir(arm, s))
            for st in stems:
                C.write_png_x(os.path.join(pdir(arm, s), st + '.png'),
                              build(C.read_png(os.path.join(tdir(s), st + '.png')), arm))
            print(f'[pseudo] {arm} seed {s}: {len(stems)} pool images')
    # measurement only from here on
    _, _, labs = C.load_set(a.out, 'prep', 'eophtha', 'pool', limit=a.limit, images=False)
    rows = []
    for s in seeds:
        for st, lab in zip(stems, labs):
            q = C.read_png(os.path.join(tdir(s), st + '.png'))
            for arm in ARMS:
                ps = C.read_png(os.path.join(pdir(arm, s), st + '.png'))
                for i, l in enumerate(C.LESIONS):
                    g, lb, ig = C.bit(lab, i), C.bit(ps, i), C.bit(ps, i + 4)
                    bg = ~lb & ~ig
                    rows.append(dict(arm=arm, seed=s, stem=st, lesion=l, gt_pixels=int(g.sum()),
                                     miss=int((g & (q[..., i] < R.LO_Q)).sum()), true_label=int((g & lb).sum()),
                                     true_ignore=int((g & ig).sum()), true_background=int((g & bg).sum()),
                                     false_label=int((~g & lb).sum()), false_ignore=int((~g & ig).sum())))
    with open(os.path.join(a.out, 'pseudo_quality_pool.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    chk = stems[:cfg['n_check']]
    for st in chk:
        d = os.path.join(a.out, 'check', st)
        os.makedirs(d)
        for s in seeds:
            shutil.copyfile(os.path.join(tdir(s), st + '.png'), os.path.join(d, f'teacher_seed{s}.png'))
            for arm in ARMS:
                shutil.copyfile(os.path.join(pdir(arm, s), st + '.png'), os.path.join(d, f'{arm}_seed{s}.png'))
    ex = [r for r in rows if r['lesion'] == 'EX' and r['arm'] == 'none']
    for s in seeds:
        g = sum(r['gt_pixels'] for r in ex if r['seed'] == s)
        m = sum(r['miss'] for r in ex if r['seed'] == s)
        print(f'[pseudo] seed {s}: share of true EX pool pixels with teacher p < 0.1: {m / g if g else float("nan"):.3f}')
    with open(fin, 'x') as f:
        json.dump(dict(seeds=seeds, limit=a.limit, n_pool=len(stems), check_stems=chk, arms=list(ARMS),
                       core_sha256=sha(R.__file__), script_sha256=sha(os.path.abspath(__file__))), f, indent=1)


if __name__ == '__main__':
    main()
