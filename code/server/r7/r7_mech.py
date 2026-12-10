#!/usr/bin/env python3
"""r7_mech.py -- Chapter 3, R7 mechanism analysis (PREREG/PREREG_R7.md §7; descriptive). CPU, server side. Reads the
HEI-MED test probability dumps (uint8 q = rint(255 p), at the prep size 1024) of the teacher, st-none, st-near and
st-rand and the test labels; returns only per-region statistics, never maps.
Regions, EX channel, per image (GT = label bit of EX):
  ex_small   GT exudate pixels in 4-connected components of <= 64 px
  ex_large   GT exudate pixels in 4-connected components of > 64 px
  bg_near    background pixels (not GT exudate) within 8 px (Euclidean distance <= 8) of a GT exudate pixel
  bg_far     background pixels farther than 8 px; on an image without GT exudate, every pixel
For each (arm, seed, image, region) a 256-bin histogram of q. The local analysis computes from it the mean predicted
probability and the recall (share of the region at or above the arm's fair threshold), with the thresholds fixed
there from DDR valid. Arm dump folders under <fundus out>/dumps/prob:
  seeds 0 to 2: hd_teacher, hd_st-none, hd_st-near, heimed_st-rand  (_seed<s>/heimed_test)
  seeds 3, 4:   teacher, heimed_st-none, heimed_st-near, heimed_st-rand
Writes mech_hist_r7.csv (columns arm, seed, stem, has_ex, region, n_px, h0..h255) and mech_done_r7.json last.
Never overwrites; a finished call is skipped, a partial one stops.
USAGE: python3 r7_mech.py <fundus out> <config> <seeds old comma> <seeds new comma> [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402

EX = C.LESIONS.index('EX')
SMALL_MAX, NEAR_PX = 64, 8.0
REGIONS = ('ex_small', 'ex_large', 'bg_near', 'bg_far')
ARMS = ('teacher', 'st-none', 'st-near', 'st-rand')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def regions(gt):
    """Boolean masks of the four regions from the GT exudate mask (H, W) bool."""
    lab, n = ndi.label(gt, structure=C.CROSS)
    if n:
        size = np.bincount(lab.ravel(), minlength=n + 1)
        small = (size <= SMALL_MAX)
        small[0] = False
        ex_small = small[lab] & gt
        d = ndi.distance_transform_edt(~gt)
        near = (~gt) & (d <= NEAR_PX)
    else:
        ex_small = np.zeros(gt.shape, bool)
        near = np.zeros(gt.shape, bool)
    return dict(ex_small=ex_small, ex_large=gt & ~ex_small, bg_near=near, bg_far=(~gt) & ~near)


def dump_dir(fund, arm, seed, new):
    if new:
        name = {'teacher': 'teacher', 'st-none': 'heimed_st-none', 'st-near': 'heimed_st-near',
                'st-rand': 'heimed_st-rand'}[arm]
    else:
        name = {'teacher': 'hd_teacher', 'st-none': 'hd_st-none', 'st-near': 'hd_st-near',
                'st-rand': 'heimed_st-rand'}[arm]
    return os.path.join(fund, 'dumps', 'prob', f'{name}_seed{seed}', 'heimed_test')


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'old', 'new'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    fin = os.path.join(a.out, 'mech_done_r7.json')
    if os.path.exists(fin):
        print('  skip mechanism statistics (done)')
        return
    csvp = os.path.join(a.out, 'mech_hist_r7.csv')
    if os.path.exists(csvp):
        stop(f'partial mechanism output {csvp}, move aside')
    old = [int(s) for s in a.old.split(',') if s != '']
    new = [int(s) for s in a.new.split(',') if s != '']
    stems, _, labs = C.load_set(a.out, 'prep', 'heimed', 'test', limit=a.limit, images=False)
    if not a.limit and len(stems) != cfg['expected_fundus']['heimed_test']:
        stop(f'heimed test has {len(stems)} images, expected {cfg["expected_fundus"]["heimed_test"]}')
    regs = {}
    for st, lab in zip(stems, labs):
        gt = C.bit(lab, EX)
        regs[st] = (bool(gt.any()), regions(gt))
    n_rows = 0
    with open(csvp, 'x', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['arm', 'seed', 'stem', 'has_ex', 'region', 'n_px'] + [f'h{i}' for i in range(256)])
        for seeds, is_new in ((old, False), (new, True)):
            for s in seeds:
                for arm in ARMS:
                    d = dump_dir(a.out, arm, s, is_new)
                    for st in stems:
                        q = C.read_png(os.path.join(d, st + '.png'))
                        if q.ndim != 3 or q.shape[:2] != regs[st][1]['bg_far'].shape:
                            stop(f'{d}/{st}: dump {q.shape} does not match the label')
                        qe = q[..., EX]
                        has_ex, rg = regs[st]
                        tot = 0
                        for r in REGIONS:
                            h = np.bincount(qe[rg[r]], minlength=256)
                            tot += int(h.sum())
                            w.writerow([arm, s, st, int(has_ex), r, int(h.sum())] + h.tolist())
                            n_rows += 1
                        if tot != qe.size:
                            stop(f'{d}/{st}: regions cover {tot} of {qe.size} pixels')
    with open(fin, 'x') as fh:
        json.dump(dict(seeds_old=old, seeds_new=new, arms=list(ARMS), regions=list(REGIONS), small_max_px=SMALL_MAX,
                       near_px=NEAR_PX, n_images=len(stems), n_with_ex=sum(v[0] for v in regs.values()),
                       n_rows=n_rows, limit=a.limit, csv_sha256=sha(csvp),
                       script_sha256=sha(os.path.abspath(__file__)), core_sha256=sha(C.__file__)), fh, indent=1)
    print(f'[mech] {len(stems)} HEI-MED test images, seeds {old + new}, {n_rows} region histograms')


if __name__ == '__main__':
    main()
