#!/usr/bin/env python3
# E4 COPY of Chapter 5 r5_pseudo.py (R5, locked sha256 daa7273c...): the expected pool count is read from the E4 prep
# (prep_done.json) because PREREG_E4 fixes the role rule, not the counts. The arm definitions are R5's, unchanged.
"""e4_pseudo.py -- E4 (thesis PREREG_E4 section 4). CPU. One dataset split and ONE seed per call. From a teacher dump of
the unlabelled pool (uint8, q = rint(255 p)) builds the requested arms:
  none     label q >= 128, no ignore (comparator st-none);
  posonly  r4_core.build(q, 'posonly'): label q >= 128, ignore q < 128 (descriptive arm);
  near     st-near, r5_core.build_near: label q >= 128; ignore q < 128 within R = f* x side of a q >= 128 pixel of the
           same channel; background elsewhere (f* = 1/128, fixed by Chapter 5's gate G-R5).
No label is read while the pseudo-labels are built. Then, for measurement only, the pool labels are read:
pseudo_quality_<ds>_seed<s>.csv per arm, image and channel; check/<ds>/seed<s>/<stem>/ holds the teacher dump and the
arms' pseudo-labels for the first n_check images. Writes pseudo_done_<ds>_seed<s>.json last. Never overwrites.
USAGE: python3 e4_pseudo.py <out> <config> <ds> <split> <teacher dump dir> <seed> --arms a,b --nch N --side S
       [--limit N]"""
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
import r5_core as N  # noqa: E402

ARMS = ('none', 'posonly', 'near')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def build(q, arm, r_px):
    if arm == 'none':
        kept = [q[..., i] >= R.HI_Q for i in range(4)]
        return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])
    if arm == 'posonly':
        return R.build(q, 'posonly', None, None)
    if arm == 'near':
        return N.build_near(q, r_px)
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'ds', 'split', 'tdir'):
        ap.add_argument(x)
    ap.add_argument('seed', type=int)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--nch', type=int, required=True)
    ap.add_argument('--side', type=int, required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    s, arms = a.seed, a.arms.split(',')
    if not set(arms) <= set(ARMS):
        stop(f'unknown arm in {arms}')
    f = cfg['f_star']
    r_px = N.r_of(N.F_GRID[N.F_NAMES.index(f)], a.side)
    fin = os.path.join(a.out, f'pseudo_done_{a.ds}_seed{s}.json')
    if os.path.exists(fin):
        print(f'  skip pseudo {a.ds} seed {s} (done)')
        return
    qcsv = os.path.join(a.out, f'pseudo_quality_{a.ds}_seed{s}.csv')
    cdir = os.path.join(a.out, 'check', a.ds, f'seed{s}')
    pdir = lambda arm: os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}')
    part = [p for p in [qcsv, cdir] + [pdir(x) for x in arms] if os.path.exists(p)]
    if part:
        stop(f'partial pseudo output for {a.ds} seed {s}, move aside: {part}')
    prep = json.load(open(os.path.join(a.out, 'prep_done.json')))
    stems, _, _ = C.load_set(a.out, 'prep', a.ds, a.split, labels=False, limit=a.limit, images=False)
    if len(stems) != prep['prepared'][a.split]:
        stop(f'{a.ds} {a.split} has {len(stems)} images, the prep wrote {prep["prepared"][a.split]}')
    for st in stems:
        if not os.path.isfile(os.path.join(a.tdir, st + '.png')):
            stop(f'teacher dump {a.tdir}/{st}.png missing')
    for arm in arms:
        os.makedirs(pdir(arm))
        for st in stems:
            C.write_png_x(os.path.join(pdir(arm), st + '.png'),
                          build(C.read_png(os.path.join(a.tdir, st + '.png')), arm, r_px))
        print(f'[pseudo] {a.ds} {arm} seed {s}: {len(stems)} images (R = {r_px:g} px)')
    # measurement only from here on
    _, _, labs = C.load_set(a.out, 'prep', a.ds, a.split, limit=a.limit, images=False)
    rows = []
    for st, lab in zip(stems, labs):
        q = C.read_png(os.path.join(a.tdir, st + '.png'))
        for arm in arms:
            ps = C.read_png(os.path.join(pdir(arm), st + '.png'))
            for i in range(a.nch):
                g, lb, ig = C.bit(lab, i), C.bit(ps, i), C.bit(ps, i + 4)
                rows.append(dict(arm=arm, seed=s, stem=st, channel=i, gt_pixels=int(g.sum()),
                                 miss=int((g & (q[..., i] < R.LO_Q)).sum()), true_label=int((g & lb).sum()),
                                 true_ignore=int((g & ig).sum()), true_background=int((g & ~lb & ~ig).sum()),
                                 false_label=int((~g & lb).sum()), false_ignore=int((~g & ig).sum()),
                                 background_px=int((~g).sum())))
    with open(qcsv, 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    chk = stems[:cfg['n_check']]
    for st in chk:
        d = os.path.join(cdir, st)
        os.makedirs(d)
        shutil.copyfile(os.path.join(a.tdir, st + '.png'), os.path.join(d, 'teacher.png'))
        for arm in arms:
            shutil.copyfile(os.path.join(pdir(arm), st + '.png'), os.path.join(d, f'{arm}.png'))
    with open(fin, 'x') as fh:
        json.dump(dict(ds=a.ds, split=a.split, seed=s, arms=arms, f_star=f, r_px=r_px, side=a.side, limit=a.limit,
                       n_pool=len(stems), check_stems=chk, teacher_dump=os.path.abspath(a.tdir),
                       core_sha256=sha(N.__file__), script_sha256=sha(os.path.abspath(__file__))), fh, indent=1)


if __name__ == '__main__':
    main()
