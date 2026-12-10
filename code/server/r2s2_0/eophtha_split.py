#!/usr/bin/env python3
"""eophtha_split.py -- Chapter 3, plan R2 stage 2, step S2-0 (PREREG/PREREG_R2S2.md). GROUND TRUTH ONLY, no model.
Layout-aware inventory of e-ophtha-EX, then the frozen pool/test split (prereg §3).
Why not retina_inventory.main(): R0's name-token rule would read every image under a folder named 'EX' as an exudate
mask. This driver classifies by path instead and reuses the pinned R0 functions load_mask, resized and stats
(retina_inventory.py is imported, never edited) for every mask measurement.
Classification (every file is listed in eophtha_files.csv with its kind):
  - mask:  a .png/.tif/.bmp/.gif/.jpg file with a path segment containing 'annot' (case-insensitive);
  - image: a .jpg/.jpeg/.png/.tif file with no such segment and no 'od'/'optic' token;
  - ignored: everything else.
  Pairing: mask stem with a trailing '_EX' / '-EX' / ' EX' removed equals the image stem (case-insensitive) and the
  stems are unique among images; else STOP. An image without a mask is a healthy image (no EX).
Unit: the image's parent folder name if that folder holds more than one image (e-ophtha folders are patients),
  else the stem. A unit is an EX unit if any of its images has >= 1 EX component at native size. Within each stratum
  (EX / non-EX unit) units are ordered by sha256("12345:" + unit) and assigned alternately pool, test, pool, ...
Outputs (never overwritten): eophtha_files.csv, eophtha_inventory.csv (per image and size: n_comp, area, largest
  fraction, n_le4, n_le16, mask size == image size), eophtha_split.csv (image, stem, unit, holds_ex, split),
  eophtha_split_meta.json (counts, abort S2-A0: fewer than 20 test images with EX).
USAGE: python3 eophtha_split.py --out DIR --root PATH [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import retina_inventory as RI  # noqa: E402

SEED = '12345'
MIN_TEST_EX = 20
IMG_EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
MASK_EXT = ('.png', '.tif', '.tiff', '.bmp', '.gif', '.jpg')
Image.MAX_IMAGE_PIXELS = 400_000_000


def classify(rel):
    low = rel.lower().replace('\\', '/')
    segs = low.split('/')
    ext = os.path.splitext(low)[1]
    if any('annot' in s for s in segs[:-1]) and ext in MASK_EXT:
        return 'mask'
    if ext in IMG_EXT and not re.search(r'(^|[^a-z])(od|optic)([^a-z]|$)', low):
        return 'image'
    return 'ignored'


def mstem(path):
    s = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r'[_\-\s]ex$', '', s, flags=re.I).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    names = ('eophtha_files.csv', 'eophtha_inventory.csv', 'eophtha_split.csv', 'eophtha_split_meta.json')
    if any(os.path.exists(os.path.join(a.out, n)) for n in names):
        sys.exit(f'STOP: outputs exist in {a.out}; nothing overwritten')
    if not os.path.isdir(a.root):
        sys.exit(f'STOP: {a.root} is not a directory')
    os.makedirs(a.out, exist_ok=True)
    files, imgs, masks = [], {}, {}
    for dp, dn, fn in os.walk(a.root):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, a.root)
            kind = classify(rel)
            if kind == 'image':
                st = os.path.splitext(f)[0].lower()
                if st in imgs:
                    sys.exit(f'STOP: two images share the stem {st}: {imgs[st]} and {p}')
                imgs[st] = p
            elif kind == 'mask':
                st = mstem(p)
                if st in masks:
                    sys.exit(f'STOP: two masks share the stem {st}')
                masks[st] = p
            files.append(dict(rel=rel, kind=kind))
    orphan = sorted(set(masks) - set(imgs))
    for st in orphan:
        files.append(dict(rel=os.path.relpath(masks[st], a.root), kind='mask_unmatched'))
    with open(os.path.join(a.out, 'eophtha_files.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['rel', 'kind'])
        w.writeheader()
        w.writerows(files)
    if orphan:
        sys.exit(f'STOP: {len(orphan)} masks without an image, e.g. {orphan[:3]} (see eophtha_files.csv)')
    if not imgs:
        sys.exit('STOP: no image found (see eophtha_files.csv)')
    stems = sorted(imgs)[:a.limit] if a.limit else sorted(imgs)
    inv, rows = [], []
    for st in stems:
        ip = imgs[st]
        with Image.open(ip) as im:
            W, Hh = im.size
        holds = 0
        if st in masks:
            m, nu = RI.load_mask(masks[st])
            same = m.shape == (Hh, W)
            for s in RI.SIZES:
                r = dict(stem=st, size=s, img_w=W, img_h=Hh, mask_matches_image=int(same), mask_unique_values=nu)
                r.update(RI.stats(RI.resized(m, s)))
                inv.append(r)
                if s == 'native' and r['n_comp'] > 0:
                    holds = 1
        parent = os.path.basename(os.path.dirname(ip))
        rows.append(dict(image=os.path.relpath(ip, a.root), stem=st, parent=parent, holds_ex=holds))
    per_parent = {}
    for r in rows:
        per_parent[r['parent']] = per_parent.get(r['parent'], 0) + 1
    for r in rows:
        r['unit'] = r['parent'] if per_parent[r['parent']] > 1 else r['stem']
    ex_unit = {}
    for r in rows:
        ex_unit[r['unit']] = ex_unit.get(r['unit'], False) or bool(r['holds_ex'])
    assign = {}
    for stratum in (True, False):
        mem = sorted([u for u in ex_unit if ex_unit[u] == stratum],
                     key=lambda u: hashlib.sha256(f'{SEED}:{u}'.encode()).hexdigest())
        for i, u in enumerate(mem):
            assign[u] = 'pool' if i % 2 == 0 else 'test'
    for r in rows:
        r['split'] = assign[r['unit']]
    with open(os.path.join(a.out, 'eophtha_inventory.csv'), 'x', newline='') as f:
        fields = ['stem', 'size', 'img_w', 'img_h', 'mask_matches_image', 'mask_unique_values', 'n_comp', 'area',
                  'largest_frac', 'recall_lcc', 'n_le4', 'n_le16']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(inv)
    with open(os.path.join(a.out, 'eophtha_split.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image', 'stem', 'unit', 'holds_ex', 'split'])
        w.writeheader()
        w.writerows([{k: r[k] for k in ('image', 'stem', 'unit', 'holds_ex', 'split')} for r in rows])
    cnt = lambda sp, ex=None: sum(1 for r in rows if r['split'] == sp and (ex is None or r['holds_ex'] == ex))
    meta = dict(n_images=len(rows), n_masks=len(masks), n_healthy=sum(1 for r in rows if not r['holds_ex']),
                n_units=len(ex_unit), grouped_by_folder=any(v > 1 for v in per_parent.values()),
                n_pool=cnt('pool'), n_test=cnt('test'), n_pool_ex=cnt('pool', 1), n_test_ex=cnt('test', 1),
                n_mask_size_mismatch=sum(1 - r['mask_matches_image'] for r in inv if r['size'] == 'native'),
                seed=SEED, min_test_ex=MIN_TEST_EX, abort_S2A0=cnt('test', 1) < MIN_TEST_EX, limit=a.limit,
                inventory_functions_sha256=RI.sha(os.path.abspath(RI.__file__)),
                script_sha256=RI.sha(os.path.abspath(__file__)))
    with open(os.path.join(a.out, 'eophtha_split_meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(f'[s2-0] {len(rows)} images ({meta["n_healthy"]} without EX), {len(masks)} masks, {meta["n_units"]} units '
          f'(grouped by folder: {meta["grouped_by_folder"]}); pool {meta["n_pool"]} (EX {meta["n_pool_ex"]}), '
          f'test {meta["n_test"]} (EX {meta["n_test_ex"]}); mask size mismatches {meta["n_mask_size_mismatch"]}')
    print('[s2-0] ' + (f'ABORT S2-A0: {meta["n_test_ex"]} EX test images (< {MIN_TEST_EX}); S2-1 must not run'
                       if meta['abort_S2A0'] else f'S2-A0 passed: {meta["n_test_ex"]} EX test images'))


if __name__ == '__main__':
    main()
