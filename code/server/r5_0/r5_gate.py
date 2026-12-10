#!/usr/bin/env python3
"""r5_gate.py -- Chapter 3, R5 step F-0 (PREREG/PREREG_R5.md, locked 2026-11-17, sha256 daa7273c...5de3). CPU, no
training. Reads, read-only, the existing teacher pool dumps and prep labels of three earlier outputs:
  idrid_train   R1 output    dumps/prob/teacher_seed<s>/idrid_train, prep idrid train (fundus, 1024 px)
  eophtha_pool  stage 2 out  dumps/prob/teacher_seed<s>/eophtha_pool, prep eophtha pool (fundus, 1024 px)
  vendorB_pool  stage 3 out  dumps/prob/teacher_seed<s>/pool, prep mnms pool (M&Ms, 288 px)
Each teacher is checked against its pin through the inference record next to the dump (metrics/<...>.json).
For every image, seed, channel and f in the prereg grid (R = f x side), the st-near ignore set (r5_core) and, as a
reference, st-posonly's (q < 128); coverage and cost counted exactly as R4 (r4_core.counts): fundus pixels from the
R4 fundus mask of the prep image, M&Ms all pixels; lesion = any label bit. Gate G-R5 on IDRiD EX (r5_core.select_f).
Writes counts_r5_0.csv, ratios_r5_0.csv, check/<ds>/<stem>/ (teacher dumps, label, image) for the first n_check
images, gate_r5_0.json last. Never overwrites.
USAGE: python3 r5_gate.py <out> <config> --r1 DIR --s2 DIR --s3 DIR [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402
import r5_core as N  # noqa: E402


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('config')
    for x in ('--r1', '--s2', '--s3'):
        ap.add_argument(x, required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    fin = os.path.join(a.out, 'gate_r5_0.json')
    if os.path.exists(fin):
        print('  skip gate (done)')
        return
    part = [p for p in ('counts_r5_0.csv', 'ratios_r5_0.csv', 'check') if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial output, move aside: {part}')
    os.makedirs(a.out, exist_ok=True)
    roots = dict(r1=a.r1, s2=a.s2, s3=a.s3)
    seeds = [int(s) for s in cfg['seeds']]
    rows, used = [], {}
    for D in cfg['datasets']:
        root = roots[D['root']]
        stems, _, _ = C.load_set(root, 'prep', D['ds'], D['split'], labels=False, limit=a.limit, images=False)
        if not a.limit and len(stems) != D['expected']:
            stop(f'{D["name"]}: {len(stems)} images, expected {D["expected"]}')
        pdir = C.prep_dir(root, 'prep', D['ds'], D['split'])
        tdir = {}
        for s in seeds:
            info = json.load(open(os.path.join(root, 'metrics', D['info'].format(s=s))))
            if info['ckpt_sha256'] != D['teacher_sha256'][str(s)]:
                stop(f'{D["name"]} seed {s}: dump written by checkpoint {info["ckpt_sha256"]}, pinned '
                     f'{D["teacher_sha256"][str(s)]}')
            tdir[s] = os.path.join(root, D['dump'].format(s=s))
            if not info.get('dump') or os.path.basename(info['dump'].replace('\\', '/').rstrip('/')) != \
                    os.path.basename(tdir[s].rstrip('/\\')):
                stop(f'{D["name"]} seed {s}: inference record does not name the dump folder {tdir[s]}')
        names = list(C.LESIONS) if D['fundus'] else [f'S{i + 1}' for i in range(3)]
        rs = {nm: N.r_of(f, D['side']) for nm, f in zip(N.F_NAMES, N.F_GRID)}
        for k, st in enumerate(stems):
            lab = C.read_png(os.path.join(pdir, 'lab', st + '.png'))
            if D['fundus']:
                img = C.read_png(os.path.join(pdir, 'img', st + '.png'))
                fundus = R.fundus_mask(img)
            else:
                fundus = np.ones(lab.shape, bool)
            any_les = (lab & 0x0F) > 0
            qs = {s: C.read_png(os.path.join(tdir[s], st + '.png')) for s in seeds}
            for s in seeds:
                q = qs[s]
                if q.shape[:2] != lab.shape:
                    stop(f'{D["name"]} {st}: dump {q.shape} vs label {lab.shape}')
                for i, nm_l in enumerate(names):
                    qi, gt = q[..., i], C.bit(lab, i)
                    d = N.dist_to_pos(qi)
                    arms = {'posonly': qi < N.HI_Q}
                    arms.update({nm: N.near_ignore(qi, r, d) for nm, r in rs.items()})
                    for arm, ign in arms.items():
                        r_ = dict(arm=arm, ds=D['name'], seed=s, stem=st, lesion=nm_l)
                        r_.update(R.counts(qi, gt, ign, fundus, any_les))
                        rows.append(r_)
            if k < cfg['n_check']:
                cd = os.path.join(a.out, 'check', D['name'], st)
                os.makedirs(cd)
                shutil.copyfile(os.path.join(pdir, 'lab', st + '.png'), os.path.join(cd, 'lab.png'))
                if D['fundus']:
                    shutil.copyfile(os.path.join(pdir, 'img', st + '.png'), os.path.join(cd, 'img.png'))
                for s in seeds:
                    shutil.copyfile(os.path.join(tdir[s], st + '.png'), os.path.join(cd, f'teacher_seed{s}.png'))
        used[D['name']] = len(stems)
        print(f'[f0] {D["name"]}: {len(stems)} images x seeds {seeds}')
    with open(os.path.join(a.out, 'counts_r5_0.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    rat = R.ratios(pd.DataFrame(rows))
    with open(os.path.join(a.out, 'ratios_r5_0.csv'), 'x', newline='') as f:
        rat.to_csv(f, index=False, lineterminator='\n')
    pick, considered = N.select_f(rat)
    for r_ in considered:
        print(f'[gate] IDRiD EX f = {r_["f"]:5}: coverage {r_["coverage"]:.4f}, cost {r_["cost"]:.4f} '
              f'{"qualifies" if r_["qualifies"] else ""}')
    print(f'[gate] G-R5: ' + (f'f* = {pick} -> F-1 may run' if pick else 'no f qualifies -> R5 stops'))
    with open(fin, 'x') as f:
        json.dump(dict(f_star=pick, considered=considered, gate=N.GATE, seeds=seeds, limit=a.limit, n_images=used,
                       script_sha256=sha(os.path.abspath(__file__)), core_sha256=sha(N.__file__)), f, indent=1)


if __name__ == '__main__':
    main()
