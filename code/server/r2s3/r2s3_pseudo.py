#!/usr/bin/env python3
"""r2s3_pseudo.py -- Chapter 3, plan R2 stage 3, step S3-1 (PREREG/PREREG_R2S3.md §4, amendment A1). CPU. ONE seed per
call, so a seed's students can start as soon as its own teacher is done (the runner spreads jobs over two GPUs).
From this stage's teacher dump of the vendorB pool for that seed (written by r1_torch_s3.py infer; uint8,
q = rint(255 p)):
  none     R1's rule: label q >= 128, no ignore (comparator st-none);
  posonly  R4's rule, r4_core.build(q, 'posonly'): label q >= 128, ignore q < 128 (the arm under test).
No label is read while the pseudo-labels are built. Then, for measurement only, the pool labels are read:
  pseudo_quality_pool_seed<s>.csv per arm, slice and structure (true pixels as label / ignore / background, false
  pixels as label / ignore, true pixels the teacher scores below 0.1);
  check/seed<s>/<key>/: the teacher dump and both arms' pseudo-labels for the first n_check pool slices, for the
  local byte-for-byte recomputation.
Writes pseudo_done_seed<s>.json last. Never overwrites; a finished seed is skipped, a partial one stops.
USAGE: python3 r2s3_pseudo.py <out> <r2s3_config> <seed> [--limit N]"""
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
    for x in ('out', 'config'):
        ap.add_argument(x)
    ap.add_argument('seed', type=int)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    s = a.seed
    fin = os.path.join(a.out, f'pseudo_done_seed{s}.json')
    if os.path.exists(fin):
        print(f'  skip pseudo seed {s} (done)')
        return
    qcsv = os.path.join(a.out, f'pseudo_quality_pool_seed{s}.csv')
    cdir = os.path.join(a.out, 'check', f'seed{s}')
    pdir = lambda arm: os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}')
    part = [p for p in (qcsv, cdir, pdir('none'), pdir('posonly')) if os.path.exists(p)]
    if part:
        stop(f'partial pseudo output for seed {s}, move aside: {part}')
    stems, _, _ = C.load_set(a.out, 'prep', 'mnms', 'pool', labels=False, limit=a.limit, images=False)
    if not a.limit and len(stems) != cfg['expected_slices']['pool']:
        stop(f'pool has {len(stems)} slices, expected {cfg["expected_slices"]["pool"]}')
    tdir = os.path.join(a.out, 'dumps', 'prob', f'teacher_seed{s}', 'pool')
    for arm in ARMS:
        os.makedirs(pdir(arm))
        for st in stems:
            C.write_png_x(os.path.join(pdir(arm), st + '.png'), build(C.read_png(os.path.join(tdir, st + '.png')), arm))
        print(f'[pseudo] {arm} seed {s}: {len(stems)} pool slices')
    # measurement only from here on
    _, _, labs = C.load_set(a.out, 'prep', 'mnms', 'pool', limit=a.limit, images=False)
    rows = []
    for st, lab in zip(stems, labs):
        q = C.read_png(os.path.join(tdir, st + '.png'))
        for arm in ARMS:
            ps = C.read_png(os.path.join(pdir(arm), st + '.png'))
            for i in range(3):
                g, lb, ig = C.bit(lab, i), C.bit(ps, i), C.bit(ps, i + 4)
                bg = ~lb & ~ig
                rows.append(dict(arm=arm, seed=s, stem=st, structure=i + 1, gt_pixels=int(g.sum()),
                                 miss=int((g & (q[..., i] < R.LO_Q)).sum()), true_label=int((g & lb).sum()),
                                 true_ignore=int((g & ig).sum()), true_background=int((g & bg).sum()),
                                 false_label=int((~g & lb).sum()), false_ignore=int((~g & ig).sum()),
                                 background_px=int((~g).sum())))
    with open(qcsv, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    chk = stems[:cfg['n_check']]
    for st in chk:
        d = os.path.join(cdir, st)
        os.makedirs(d)
        shutil.copyfile(os.path.join(tdir, st + '.png'), os.path.join(d, 'teacher.png'))
        for arm in ARMS:
            shutil.copyfile(os.path.join(pdir(arm), st + '.png'), os.path.join(d, f'{arm}.png'))
    r_ = [r for r in rows if r['arm'] == 'none']
    g, m = sum(r['gt_pixels'] for r in r_), sum(r['miss'] for r in r_)
    print(f'[pseudo] seed {s}: share of true pool pixels (3 structures) with teacher p < 0.1: '
          f'{m / g if g else float("nan"):.3f}')
    with open(fin, 'x') as f:
        json.dump(dict(seed=s, limit=a.limit, n_pool=len(stems), check_stems=chk, arms=list(ARMS),
                       core_sha256=sha(R.__file__), script_sha256=sha(os.path.abspath(__file__))), f, indent=1)


if __name__ == '__main__':
    main()
