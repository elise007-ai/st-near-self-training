#!/usr/bin/env python3
"""r7_gt.py -- Chapter 3, R7 arm st-gt (PREREG/PREREG_R7.md §3, locked, sha256 21f66112...d7d0). CPU. One pool per
call. Copies the pool's own packed ground-truth labels (prep/<ds>_<split>/lab) into dumps/pseudo/<name>_gt, so the
unchanged trainer trains st-gt with --pseudo <that dir> ("the pool's own ground-truth labels instead of
pseudo-labels, no ignore"). Seed-independent: one label set serves every seed.
Checks: every label has its ignore nibble (bits 4 to 7) equal to 0, so no pixel is ignored; the copy is byte-equal.
Records per channel the number of positive pixels and of images holding the channel. A channel the dataset does not
annotate is all zero and is trained as background, as the locked rule reads; gt_done_r7_<name>.json shows which.
Never overwrites; a finished call is skipped, a partial one stops.
USAGE: python3 r7_gt.py <out> <config> <name> <ds> <split> [--limit N]"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'name', 'ds', 'split'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    fin = os.path.join(a.out, f'gt_done_r7_{a.name}.json')
    if os.path.exists(fin):
        print(f'  skip r7 gt {a.name} (done)')
        return
    dst = os.path.join(a.out, 'dumps', 'pseudo', f'{a.name}_gt')
    if os.path.exists(dst):
        stop(f'partial r7 gt output {dst}, move aside')
    stems, _, _ = C.load_set(a.out, 'prep', a.ds, a.split, labels=False, limit=a.limit, images=False)
    if not a.limit and len(stems) != cfg['expected_pool'][a.name]:
        stop(f'{a.name} has {len(stems)} pool images, expected {cfg["expected_pool"][a.name]}')
    src = os.path.join(C.prep_dir(a.out, 'prep', a.ds, a.split), 'lab')
    os.makedirs(dst)
    pos = np.zeros(4, np.int64)
    imgs_with = np.zeros(4, np.int64)
    for st in stems:
        sp, dp = os.path.join(src, st + '.png'), os.path.join(dst, st + '.png')
        lab = C.read_png(sp)
        if lab.ndim != 2 or lab.dtype != np.uint8:
            stop(f'{st}: label is {lab.dtype} {lab.shape}, expected 2-D uint8')
        if (lab >> 4).any():
            stop(f'{st}: ground-truth label has ignore bits set')
        for i in range(4):
            n = int(C.bit(lab, i).sum())
            pos[i] += n
            imgs_with[i] += n > 0
        with open(dp, 'xb') as f, open(sp, 'rb') as g:
            shutil.copyfileobj(g, f)
        if sha(sp) != sha(dp):
            stop(f'{st}: copy differs')
    with open(fin, 'x') as fh:
        json.dump(dict(name=a.name, ds=a.ds, split=a.split, limit=a.limit, n_pool=len(stems), label_dir=dst,
                       positive_pixels=dict(zip(C.LESIONS, pos.tolist())),
                       images_with_channel=dict(zip(C.LESIONS, imgs_with.tolist())),
                       unannotated_channels=[l for l, n in zip(C.LESIONS, pos.tolist()) if n == 0],
                       script_sha256=sha(os.path.abspath(__file__)), core_sha256=sha(C.__file__)), fh, indent=1)
    print(f'[r7 gt] {a.name}: {len(stems)} labels copied; positive pixels {dict(zip(C.LESIONS, pos.tolist()))}')


if __name__ == '__main__':
    main()
