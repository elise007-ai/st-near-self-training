#!/usr/bin/env python3
"""r1_prep.py -- Chapter 3, R1 step prep (PREREG_R1 §2). CPU. Finds images and lesion masks exactly as R0 did
(imports the pinned retina_inventory.py: same names, splits and stems), crops each image to its fundus box, resizes
to SIZE x SIZE (bilinear image, nearest masks) and writes, never overwriting:
  dumps/prep/<ds>_<split>/img/<stem>.png   RGB uint8
  dumps/prep/<ds>_<split>/lab/<stem>.png   packed label, bit i = LESIONS[i] (MA, HE, EX, SE); a missing mask = empty
  prep_index.csv                           one row per image, written last (the step's done marker)
A missing lesion mask counts as no lesion of that type (IDRiD ships no file then). The image count per split must
equal the config's expected counts (DDR 383/149/225, IDRiD 54/27), else STOP.
USAGE: python3 r1_prep.py <out> <config.json> ddr=<path> idrid=<path> [--limit N] [--workers W]"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import retina_inventory as RI  # noqa: E402

Image.MAX_IMAGE_PIXELS = 400_000_000


def find(ds, root):
    imgs, masks = {}, {}
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            ext = os.path.splitext(f)[1].lower()
            les, sp = RI.lesion_of(rel), RI.split_of(rel)
            if les and ext in RI.MASK_EXT:
                masks.setdefault(((sp, RI.key_of(p, les)), les), p)
            elif not les and ext in RI.IMG_EXT and not RI.re.search(r'(^|[^a-z])(od|optic)([^a-z]|$)', rel.lower()):
                imgs.setdefault((sp, RI.key_of(p)), p)
    orphans = [k for (k, l) in masks if k not in imgs]
    if orphans:
        sys.exit(f'STOP: {ds}: {len(orphans)} masks without an image, e.g. {orphans[:3]}')
    return imgs, masks


def work(job):
    ds, sp, stem, ip, mp, root, out, size = job
    d = C.prep_dir(out, 'prep', ds, sp)
    with Image.open(ip) as im:
        rgb = np.asarray(im.convert('RGB'))
    ms = {}
    for l in C.LESIONS:
        if l in mp:
            m, _ = RI.load_mask(mp[l])
            if m.shape != rgb.shape[:2]:
                return dict(error=f'{ds} {stem} {l}: mask {m.shape} vs image {rgb.shape[:2]}')
            ms[l] = m
    img, lab, box = C.crop_resize(rgb, ms, size)
    C.write_png_x(os.path.join(d, 'img', stem + '.png'), img)
    C.write_png_x(os.path.join(d, 'lab', stem + '.png'), lab)
    r = dict(ds=ds, split=sp, stem=stem, src=os.path.relpath(ip, root), H=rgb.shape[0], W=rgb.shape[1],
             y0=box[0], y1=box[1], x0=box[2], x1=box[3])
    for i, l in enumerate(C.LESIONS):
        g = C.bit(lab, i)
        r[f'has_{l}'] = int(l in mp)
        r[f'pix_{l}'] = int(g.sum())
        r[f'comp_{l}'] = C.comps(g)[1]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('config')
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    idx_path = os.path.join(a.out, 'prep_index.csv')
    if os.path.exists(idx_path):
        print('  skip prep (done)')
        return
    jobs = []
    for spec in a.roots:
        ds, root = spec.split('=', 1)
        imgs, masks = find(ds, root)
        for sp in sorted({k[0] for k in imgs}):
            keys = sorted(k for k in imgs if k[0] == sp)
            want = cfg['expected_images'][ds].get(sp)
            if not a.limit and want is not None and len(keys) != want:
                sys.exit(f'STOP: {ds} {sp}: {len(keys)} images, expected {want}')
            if a.limit:
                keys = keys[:a.limit]
            d = C.prep_dir(a.out, 'prep', ds, sp)
            for s in ('img', 'lab'):
                os.makedirs(os.path.join(d, s), exist_ok=True)
            for k in keys:
                mp = {l: masks[(k, l)] for l in C.LESIONS if (k, l) in masks}
                jobs.append((ds, sp, k[1], imgs[k], mp, root, a.out, cfg['size']))
        missing = set(cfg['expected_images'][ds]) - {k[0] for k in imgs}
        if missing:
            sys.exit(f'STOP: {ds}: splits {sorted(missing)} not found')
    with Pool(max(1, a.workers)) as pool:
        rows = pool.map(work, jobs, chunksize=1)
    bad = [r['error'] for r in rows if 'error' in r]
    if bad:
        sys.exit(f'STOP: {len(bad)} size mismatches, e.g. {bad[:3]}')
    import pandas as pd
    pd.DataFrame(rows).to_csv(idx_path + '.tmp', index=False)
    os.replace(idx_path + '.tmp', idx_path)
    n = pd.DataFrame(rows).groupby(['ds', 'split']).size().to_dict()
    print(f'[prep] {len(rows)} images at {cfg["size"]} px: {n}')


if __name__ == '__main__':
    main()
