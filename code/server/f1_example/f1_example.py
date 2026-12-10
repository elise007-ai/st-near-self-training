#!/usr/bin/env python3
"""f1_example.py -- real example for Figure F1 of the Chapter 3 project chapter. CPU only, numpy and scipy.
IDRiD pool (CC BY 4.0), R1 teacher seed 0, exudate channel. The image is chosen by a fixed rule, not by eye: the pool image
holding exudates with the MEDIAN exudate pixel count. Builds the st-none, st-posonly and st-near labels for the EX channel
with the pinned r5_core at f* = 1/128 (R = 8 px at 1024 px), and checks st-near against r5_core.build_near (packed label).
Writes to <outdir>: candidates.csv, info.json, img.png (RGB 1024), gt_ex.png, teacher_ex.png (q, uint8), and
label_none.png, label_posonly.png, label_near.png (0 background, 1 foreground, 2 ignore). Never overwrites.
USAGE: python3 f1_example.py <prep root with prep_index.csv and dumps/prep> <teacher dump dir> <outdir>
       e.g. <R1_OUT> <R1_OUT>/dumps/prob/teacher_seed0/idrid_train <outdir>"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import r5_core as N  # noqa: E402

EXI = 2


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    root, tdir, out = sys.argv[1:4]
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f'STOP: {out} exists and is not empty')
    os.makedirs(out, exist_ok=True)
    stems, imgs, labs = C.load_set(root, 'prep', 'idrid', 'train')
    if len(stems) != 54:
        sys.exit(f'STOP: {len(stems)} IDRiD pool images, expected 54')
    rows = []
    for st, lab in zip(stems, labs):
        q = C.read_png(os.path.join(tdir, st + '.png'))
        g = C.bit(lab, EXI)
        rows.append(dict(stem=st, gt_ex=int(g.sum()), teacher_pos=int((q[..., EXI] >= C.HI_Q if hasattr(C, 'HI_Q') else q[..., EXI] >= 128).sum()),
                         misses=int((g & (q[..., EXI] < 26)).sum())))
    with open(os.path.join(out, 'candidates.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    hold = sorted([r for r in rows if r['gt_ex'] > 0], key=lambda r: (r['gt_ex'], r['stem']))
    pick = hold[len(hold) // 2]
    i = stems.index(pick['stem'])
    q = C.read_png(os.path.join(tdir, pick['stem'] + '.png'))
    side = q.shape[0]
    r_px = N.r_of(N.F_GRID[N.F_NAMES.index('1/128')], side)
    qe = q[..., EXI]
    pos = qe >= 128
    near_ign = N.near_ignore(qe, r_px)
    lab_none = pos.astype(np.uint8)
    lab_posonly = np.where(pos, 1, 2).astype(np.uint8)
    lab_near = np.where(pos, 1, np.where(near_ign, 2, 0)).astype(np.uint8)
    packed = N.build_near(q, r_px)
    if not (np.array_equal(C.bit(packed, EXI), pos) and np.array_equal(C.bit(packed, EXI + 4), near_ign)):
        sys.exit('STOP: st-near label differs from r5_core.build_near')
    C.write_png_x(os.path.join(out, 'img.png'), imgs[i])
    C.write_png_x(os.path.join(out, 'gt_ex.png'), (C.bit(labs[i], EXI) * 255).astype(np.uint8))
    C.write_png_x(os.path.join(out, 'teacher_ex.png'), qe)
    C.write_png_x(os.path.join(out, 'label_none.png'), lab_none)
    C.write_png_x(os.path.join(out, 'label_posonly.png'), lab_posonly)
    C.write_png_x(os.path.join(out, 'label_near.png'), lab_near)
    info = dict(stem=pick['stem'], rule='median exudate pixel count among pool images holding exudates', n_holding=len(hold),
                side=int(side), r_px=float(r_px), gt_ex=pick['gt_ex'], teacher_pos=pick['teacher_pos'], misses_q_lt_26=pick['misses'],
                ignored_by_near=int(near_ign.sum()), ignored_by_posonly=int((~pos).sum()),
                identity_with_build_near=True, tdir=os.path.abspath(tdir),
                r1_core_sha256=sha(C.__file__), r5_core_sha256=sha(N.__file__), script_sha256=sha(os.path.abspath(__file__)))
    with open(os.path.join(out, 'info.json'), 'x') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
