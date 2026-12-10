#!/usr/bin/env python3
"""retina_inventory.py -- Chapter 3, retinal transfer test, step R0. GROUND TRUTH ONLY: no model, no GPU.
Decides, before anything is pre-registered or trained, which lesion types and input size the test can use.
It answers two questions:
  (a) how many lesions does an image hold, and how many survive downsizing to 1024 or 512 px;
  (b) how much would keep-largest destroy even with a PERFECT prediction: lesion recall = 1 / n_components and
      area kept = largest / total.
It walks each dataset root, sorts files into images and lesion masks (MA, HE, EX, SE) from their names, pairs masks
with images by stem, and writes (never overwriting):
  r0_masks.csv     one row per (dataset, split, image, lesion or union, size)
  r0_summary.csv   per (dataset, split, lesion, size)
  r0_files.csv     every file seen and how it was classified (images, masks, unmatched, ignored)
  r0_meta.json     roots, counts, script sha256
USAGE: python3 retina_inventory.py --out DIR --root DATASET=PATH [--root DATASET=PATH ...] [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label as cc_label

Image.MAX_IMAGE_PIXELS = 400_000_000
LESIONS = ('MA', 'HE', 'EX', 'SE')
NAMES = {'MA': r'microaneurysms?', 'HE': r'ha?emorrhages?', 'EX': r'hard[ _\-]?exudates?',
         'SE': r'soft[ _\-]?exudates?|cotton[ _\-]?wool'}
UNIONS = {'HE+EX': ('HE', 'EX'), 'ALL': LESIONS}
SIZES = ('native', 1024, 512)
IMG_EXT, MASK_EXT = ('.jpg', '.jpeg', '.png'), ('.tif', '.tiff', '.png', '.bmp', '.gif', '.jpg')
SPLITS = (('train', r'train(ing)?'), ('valid', r'val(id(ation)?)?'), ('test', r'test(ing)?'))


def tokens(s):
    return re.split(r'[^a-z0-9]+', s.lower())


def lesion_of(rel):
    """Lesion code from a relative path: a whole token (ma, he, ex, se) or a full name; None if neither or several."""
    low, toks = rel.lower(), set(tokens(rel))
    hit = {l for l in LESIONS if l.lower() in toks or re.search(NAMES[l], low)}
    return hit.pop() if len(hit) == 1 else None


def split_of(rel):
    toks = tokens(rel)
    for name, pat in SPLITS:
        if any(re.fullmatch(pat, t) for t in toks):
            return name
    return 'all'


def key_of(path, lesion=None):
    stem = os.path.splitext(os.path.basename(path))[0]
    if lesion:
        stem = re.sub(rf'[_\-\s]*({lesion}|{NAMES[lesion]})$', '', stem, flags=re.I)
    return stem.lower()


def load_mask(path):
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].max(-1)
    n_unique = int(len(np.unique(a)))
    return (a > (127 if a.max() > 1 else 0)), n_unique


def resized(m, s):
    if s == 'native':
        return m
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((s, s), Image.NEAREST)) > 0


def stats(m):
    lab, n = cc_label(m)
    if n == 0:
        return dict(n_comp=0, area=0, largest_frac=np.nan, recall_lcc=np.nan, n_le4=0, n_le16=0)
    a = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return dict(n_comp=int(n), area=int(a.sum()), largest_frac=float(a.max() / a.sum()), recall_lcc=float(1 / n),
                n_le4=int((a <= 4).sum()), n_le16=int((a <= 16).sum()))


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', action='append', required=True, help='DATASET=PATH (repeatable)')
    ap.add_argument('--limit', type=int, default=0, help='first N images per dataset (smoke run)')
    a = ap.parse_args()
    paths = {k: os.path.join(a.out, f'r0_{k}.{e}') for k, e in
             (('masks', 'csv'), ('summary', 'csv'), ('files', 'csv'), ('meta', 'json'))}
    if any(os.path.exists(p) for p in paths.values()):
        sys.exit(f'STOP: outputs exist in {a.out}; nothing overwritten')
    os.makedirs(a.out, exist_ok=True)
    rows, files, meta = [], [], dict(script_sha256=sha(os.path.abspath(__file__)), roots={}, limit=a.limit)
    for spec in a.root:
        ds, root = spec.split('=', 1)
        if not os.path.isdir(root):
            sys.exit(f'STOP: {root} is not a directory')
        imgs, masks = {}, {}
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for f in sorted(fn):
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root)
                ext = os.path.splitext(f)[1].lower()
                les = lesion_of(rel)
                sp = split_of(rel)
                if les and ext in MASK_EXT:
                    k = (sp, key_of(p, les))
                    kind = 'mask_dup' if (k, les) in masks else 'mask'
                    masks.setdefault((k, les), p)
                elif not les and ext in IMG_EXT and not re.search(r'(^|[^a-z])(od|optic)([^a-z]|$)', rel.lower()):
                    k = (sp, key_of(p))
                    kind = 'image_dup' if k in imgs else 'image'
                    imgs.setdefault(k, p)
                else:
                    kind = 'ignored'
                files.append(dict(dataset=ds, rel=rel, kind=kind, lesion=les or '', split=sp))
        keys = sorted(imgs)[:a.limit] if a.limit else sorted(imgs)
        n_unmatched = sum(1 for (k, l) in masks if k not in imgs)
        for (k, l) in masks:
            if k not in imgs:
                files.append(dict(dataset=ds, rel=os.path.relpath(masks[(k, l)], root), kind='mask_unmatched',
                                  lesion=l, split=k[0]))
        n_used = 0
        for k in keys:
            ip = imgs[k]
            with Image.open(ip) as im:
                W, H = im.size
            have = {l: masks[(k, l)] for l in LESIONS if (k, l) in masks}
            if not have:
                continue
            n_used += 1
            ms = {}
            for l, mp in have.items():
                m, nu = load_mask(mp)
                ms[l] = (m, nu, m.shape == (H, W))
            for name in list(have) + [u for u, parts in UNIONS.items() if all(p in have for p in parts)]:
                if name in have:
                    m, nu, same = ms[name]
                else:
                    shp = {ms[p][0].shape for p in UNIONS[name]}
                    if len(shp) != 1:
                        continue
                    m, nu, same = np.logical_or.reduce([ms[p][0] for p in UNIONS[name]]), -1, \
                        all(ms[p][2] for p in UNIONS[name])
                for s in SIZES:
                    r = dict(dataset=ds, split=k[0], image=k[1], lesion=name, size=s, img_w=W, img_h=H,
                             mask_matches_image=int(same), mask_unique_values=nu)
                    r.update(stats(resized(m, s)))
                    rows.append(r)
        meta['roots'][ds] = dict(path=os.path.abspath(root), n_images_found=len(imgs), n_masks_found=len(masks),
                                 n_masks_unmatched=n_unmatched, n_images_with_masks=n_used)
        print(f'[r0] {ds}: {len(imgs)} images, {len(masks)} masks ({n_unmatched} unmatched), '
              f'{n_used} images with masks used')
    if not rows:
        sys.exit('STOP: no image had a mask; check the roots (see r0_files.csv)')
    summ = []
    keyf = lambda r: (r['dataset'], r['split'], r['lesion'], str(r['size']))
    for key in sorted({keyf(r) for r in rows}):
        g = [r for r in rows if keyf(r) == key]
        nc = np.array([r['n_comp'] for r in g])
        pos = [r for r in g if r['n_comp'] > 0]
        summ.append(dict(dataset=key[0], split=key[1], lesion=key[2], size=key[3], n_images=len(g),
                         n_with_lesion=len(pos), total_components=int(nc.sum()),
                         median_comp=float(np.median(nc[nc > 0])) if len(pos) else np.nan,
                         p90_comp=float(np.percentile(nc[nc > 0], 90)) if len(pos) else np.nan,
                         share_multi=float(np.mean(nc[nc > 0] > 1)) if len(pos) else np.nan,
                         mean_largest_frac=float(np.mean([r['largest_frac'] for r in pos])) if pos else np.nan,
                         mean_recall_lcc=float(np.mean([r['recall_lcc'] for r in pos])) if pos else np.nan,
                         share_comp_le4=float(sum(r['n_le4'] for r in g) / max(1, nc.sum())),
                         share_comp_le16=float(sum(r['n_le16'] for r in g) / max(1, nc.sum())),
                         n_mask_size_mismatch=int(sum(1 - r['mask_matches_image'] for r in g))))
    for k, data in (('masks', rows), ('summary', summ), ('files', files)):
        with open(paths[k], 'x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    with open(paths['meta'], 'x') as f:
        json.dump(meta, f, indent=1)
    print(f'[r0] {len(rows)} mask rows, {len(summ)} summary rows -> {a.out}')


if __name__ == '__main__':
    main()
