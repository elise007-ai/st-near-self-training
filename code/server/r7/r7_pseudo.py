#!/usr/bin/env python3
"""r7_pseudo.py -- Chapter 3, R7 (PREREG/PREREG_R7.md §3). CPU. One pool and ONE seed per call. From the uint8 teacher
dump of an unlabelled pool (q = rint(255 p)) builds the new pseudo-label arms with r7_core:
  rand    st-rand at f* (R5's f_star from the config) -- the control
  near64  st-near at f = 1/64        near32  st-near at f = 1/32   -- the radius arms
  posonly R4's rule via the pinned r4_core.build(q, 'posonly') -- for the new seeds 3 and 4
No label is read while they are built. rand_counts_r7_<name>_seed<s>.csv records, per image and channel, k (pixels
st-near ignores) and the shortfall. Then, for measurement only, the pool labels are read: pseudo_quality_r7_<name>_
seed<s>.csv; check_r7/<name>/seed<s>/<stem>/ holds teacher.png and every arm's pseudo-label for the first n_check
images. pseudo_done_r7_<name>_seed<s>.json is written last. File names differ from R6's, so R6 outputs are never
touched. Never overwrites; a finished call is skipped, a partial one stops.
USAGE: python3 r7_pseudo.py <out> <config> <name> <ds> <split> <teacher dump dir> <seed> --arms a,b --nch N --side S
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
import r5_core as N  # noqa: E402
import r7_core as R  # noqa: E402
import r4_core as R4  # noqa: E402

ARMS = ('rand', 'near64', 'near32', 'posonly')  # posonly: R4's rule, r4_core.build(q, 'posonly') (seeds 3 and 4)
F_OF = {'near64': '1/64', 'near32': '1/32'}


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_csv_x(p, rows):
    with open(p, 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'name', 'ds', 'split', 'tdir'):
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
    r_star = N.r_of(N.F_GRID[N.F_NAMES.index(cfg['f_star'])], a.side)
    r_of = {arm: N.r_of(N.F_GRID[N.F_NAMES.index(F_OF[arm])], a.side) for arm in arms if arm in F_OF}
    fin = os.path.join(a.out, f'pseudo_done_r7_{a.name}_seed{s}.json')
    if os.path.exists(fin):
        print(f'  skip r7 pseudo {a.name} seed {s} (done)')
        return
    qcsv = os.path.join(a.out, f'pseudo_quality_r7_{a.name}_seed{s}.csv')
    kcsv = os.path.join(a.out, f'rand_counts_r7_{a.name}_seed{s}.csv')
    cdir = os.path.join(a.out, 'check_r7', a.name, f'seed{s}')
    pdir = lambda arm: os.path.join(a.out, 'dumps', 'pseudo', f'{a.name}_{arm}_seed{s}')
    part = [p for p in [qcsv, kcsv, cdir] + [pdir(x) for x in arms] if os.path.exists(p)]
    if part:
        stop(f'partial r7 pseudo output for {a.name} seed {s}, move aside: {part}')
    stems, _, _ = C.load_set(a.out, 'prep', a.ds, a.split, labels=False, limit=a.limit, images=False)
    if not a.limit and len(stems) != cfg['expected_pool'][a.name]:
        stop(f'{a.name} has {len(stems)} pool images, expected {cfg["expected_pool"][a.name]}')
    for arm in arms:
        os.makedirs(pdir(arm))
    krows = []
    for st in stems:
        q = C.read_png(os.path.join(a.tdir, st + '.png'))
        for arm in arms:
            if arm == 'rand':
                lab, info = R.build_rand(q, r_star, a.name, s, st)
                for i, (k, short) in enumerate(info[:a.nch]):
                    krows.append(dict(seed=s, stem=st, channel=i, k=k, shortfall=short))
            elif arm == 'posonly':
                lab = R4.build(q, 'posonly', None, None)
            else:
                lab = N.build_near(q, r_of[arm])
            C.write_png_x(os.path.join(pdir(arm), st + '.png'), lab)
    if 'rand' in arms:
        write_csv_x(kcsv, krows)
    short_total = int(sum(r['shortfall'] for r in krows))
    print(f'[r7 pseudo] {a.name} seed {s}: {arms} on {len(stems)} images; R* {r_star}; radius arms {r_of}; '
          f'st-rand shortfall {short_total}')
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
    write_csv_x(qcsv, rows)
    chk = stems[:cfg['n_check']]
    for st in chk:
        d = os.path.join(cdir, st)
        os.makedirs(d)
        shutil.copyfile(os.path.join(a.tdir, st + '.png'), os.path.join(d, 'teacher.png'))
        for arm in arms:
            shutil.copyfile(os.path.join(pdir(arm), st + '.png'), os.path.join(d, f'{arm}.png'))
    with open(fin, 'x') as fh:
        json.dump(dict(name=a.name, ds=a.ds, split=a.split, seed=s, arms=arms, f_star=cfg['f_star'], r_star=r_star,
                       r_radius_arms=r_of, side=a.side, limit=a.limit, n_pool=len(stems),
                       rand_shortfall_total=short_total, rand_seed_rule='sha256("12345:pool:seed:stem:channel")[:8] '
                       'big-endian unsigned -> numpy default_rng; rng.choice(candidates, k, replace=False)',
                       numpy_version=np.__version__, check_stems=chk, teacher_dump=os.path.abspath(a.tdir),
                       core_sha256=sha(R.__file__), script_sha256=sha(os.path.abspath(__file__))), fh, indent=1)


if __name__ == '__main__':
    main()
