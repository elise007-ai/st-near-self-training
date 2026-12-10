#!/usr/bin/env python3
"""r6_pseudo.py -- Chapter 3, R6 step R6-1 (PREREG/PREREG_R6.md §3, amendment A1.2 to A1.4). CPU. One pool and ONE
seed per call. From a uint8 teacher dump of an unlabelled pool (q = rint(255 p)) and, for b3, the uint8 flip
uncertainty (rint(510 u)), builds the requested arms with r6_core:
  none (labels of st-none and of B1 nnPU), near (R5's st-near at R = f* x side), b2 (CBST-style), b3 (UPL-style).
Pass 1 reads only the dumps: q and u histograms over all pool pixels, the sum of q per channel. From them: the B1
priors (A1.2), the b2 thresholds and achieved shares (A1.3), the b3 medians (A1.4). Pass 2 builds and writes the
pseudo-labels. No label is read while they are built. Then, for measurement only, the pool labels are read:
pseudo_quality_<name>_seed<s>.csv per arm, image and channel; check/<name>/seed<s>/<stem>/ holds teacher.png, unc.png
(if any) and every arm's pseudo-label for the first n_check images. pseudo_done_<name>_seed<s>.json is written last
(priors, thresholds, shares, medians, R). Never overwrites; a finished call is skipped, a partial one stops.
USAGE: python3 r6_pseudo.py <out> <config> <name> <ds> <split> <teacher dump dir> <seed> --arms a,b --nch N
       --side S [--udir DIR] [--limit N]"""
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
import r5_core as N  # noqa: E402
import r6_core as K  # noqa: E402

ARMS = ('none', 'near', 'b2', 'b3')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'name', 'ds', 'split', 'tdir'):
        ap.add_argument(x)
    ap.add_argument('seed', type=int)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--nch', type=int, required=True)
    ap.add_argument('--side', type=int, required=True)
    ap.add_argument('--udir', default='')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    s, arms = a.seed, a.arms.split(',')
    if not set(arms) <= set(ARMS):
        stop(f'unknown arm in {arms}')
    if 'b3' in arms and not a.udir:
        stop('b3 needs --udir')
    r_px = N.r_of(N.F_GRID[N.F_NAMES.index(cfg['f_star'])], a.side)
    fin = os.path.join(a.out, f'pseudo_done_{a.name}_seed{s}.json')
    if os.path.exists(fin):
        print(f'  skip pseudo {a.name} seed {s} (done)')
        return
    qcsv = os.path.join(a.out, f'pseudo_quality_{a.name}_seed{s}.csv')
    cdir = os.path.join(a.out, 'check', a.name, f'seed{s}')
    pdir = lambda arm: os.path.join(a.out, 'dumps', 'pseudo', f'{a.name}_{arm}_seed{s}')
    part = [p for p in [qcsv, cdir] + [pdir(x) for x in arms] if os.path.exists(p)]
    if part:
        stop(f'partial pseudo output for {a.name} seed {s}, move aside: {part}')
    stems, _, _ = C.load_set(a.out, 'prep', a.ds, a.split, labels=False, limit=a.limit, images=False)
    if not a.limit and len(stems) != cfg['expected_pool'][a.name]:
        stop(f'{a.name} has {len(stems)} pool images, expected {cfg["expected_pool"][a.name]}')
    # pass 1: dumps only
    hq = hu = sq = None
    npx = 0
    for st in stems:
        q = C.read_png(os.path.join(a.tdir, st + '.png'))
        h = K.q_hist(q)
        hq = h if hq is None else hq + h
        sq = q.reshape(-1, q.shape[-1]).sum(0, dtype=np.int64) + (0 if sq is None else sq)
        npx += q.shape[0] * q.shape[1]
        if a.udir:
            u = C.read_png(os.path.join(a.udir, st + '.png'))
            if u.shape != q.shape:
                stop(f'{st}: uncertainty {u.shape} vs dump {q.shape}')
            hu_ = K.q_hist(u)
            hu = hu_ if hu is None else hu + hu_
    pri = K.priors(sq.tolist(), npx)
    thr = K.cbst_thresholds(hq)
    shares = K.cbst_shares(hq, thr)
    med = K.upl_medians(hu) if hu is not None else None
    # pass 2: build
    for arm in arms:
        os.makedirs(pdir(arm))
    for st in stems:
        q = C.read_png(os.path.join(a.tdir, st + '.png'))
        u = C.read_png(os.path.join(a.udir, st + '.png')) if a.udir else None
        for arm in arms:
            C.write_png_x(os.path.join(pdir(arm), st + '.png'), K.build(q, arm, r_px=r_px, thr=thr, u=u, med=med))
    print(f'[pseudo] {a.name} seed {s}: {arms} on {len(stems)} images; priors {[round(p, 5) for p in pri]}; '
          f'b2 thresholds {thr}; b3 medians {med}')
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
                                 miss=int((g & (q[..., i] < 26)).sum()), true_label=int((g & lb).sum()),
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
        if a.udir:
            shutil.copyfile(os.path.join(a.udir, st + '.png'), os.path.join(d, 'unc.png'))
        for arm in arms:
            shutil.copyfile(os.path.join(pdir(arm), st + '.png'), os.path.join(d, f'{arm}.png'))
    with open(fin, 'x') as fh:
        json.dump(dict(name=a.name, ds=a.ds, split=a.split, seed=s, arms=arms, f_star=cfg['f_star'], r_px=r_px,
                       side=a.side, limit=a.limit, n_pool=len(stems), n_px=npx, priors=pri, b2_thresholds=thr,
                       b2_shares=shares, b3_medians=med, check_stems=chk, teacher_dump=os.path.abspath(a.tdir),
                       unc_dump=os.path.abspath(a.udir) if a.udir else None, core_sha256=sha(K.__file__),
                       script_sha256=sha(os.path.abspath(__file__))), fh, indent=1)


if __name__ == '__main__':
    main()
