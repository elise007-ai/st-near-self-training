#!/usr/bin/env python3
"""r2s2_prep.py -- Chapter 3, plan R2 stage 2, step S2-1 (PREREG/PREREG_R2S2.md, locked 2026-11-16, sha256
ed32e67e...164e). CPU. Builds the stage 2 working folder <out> that r1_torch_s2.py reads (never writes into r1_out):
  1. checks every e-ophtha-EX image and mask against the pinned data manifest (eophtha_data_manifest.csv, sha256 per
     file; any missing or different file STOPs) and the frozen split (eophtha_split.csv) against its pinned sha256;
  2. preprocesses e-ophtha with R1's exact pipeline (r1_core.crop_resize: fundus crop, size from r1_config,
     bilinear image, nearest mask; masks read with the pinned R0 load_mask; the EX bit from the EX mask, the other
     bits empty because e-ophtha-EX annotates only exudates) into dumps/prep/eophtha_{pool,test}/{img,lab}/;
  3. links R1's preprocessed DDR train and DDR test folders read-only (symlink; a copy only where symlinks are not
     allowed, recorded in prep_done.json);
  4. writes prep_index.csv (R1's DDR train / test rows plus the e-ophtha rows), then prep_done.json last.
Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 r2s2_prep.py <r1_out> <out> <eophtha root> <r2s2_config> <r1_config> [--limit N] [--workers W]"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import retina_inventory as RI  # noqa: E402

Image.MAX_IMAGE_PIXELS = 400_000_000


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def work(job):
    split, stem, ip, mp, out, size = job
    with Image.open(ip) as im:
        rgb = np.asarray(im.convert('RGB'))
    ms = {}
    if mp:
        m, _ = RI.load_mask(mp)
        if m.shape != rgb.shape[:2]:
            return dict(error=f'{stem}: mask {m.shape} vs image {rgb.shape[:2]}')
        ms['EX'] = m
    img, lab, box = C.crop_resize(rgb, ms, size)
    d = C.prep_dir(out, 'prep', 'eophtha', split)
    C.write_png_x(os.path.join(d, 'img', stem + '.png'), img)
    C.write_png_x(os.path.join(d, 'lab', stem + '.png'), lab)
    r = dict(ds='eophtha', split=split, stem=stem, src=os.path.basename(ip), H=rgb.shape[0], W=rgb.shape[1],
             y0=box[0], y1=box[1], x0=box[2], x1=box[3])
    for i, l in enumerate(C.LESIONS):
        g = C.bit(lab, i)
        r[f'has_{l}'] = int(l == 'EX' and bool(mp))
        r[f'pix_{l}'] = int(g.sum())
        r[f'comp_{l}'] = C.comps(g)[1]
    return r


def link(src, dst):
    try:
        os.symlink(src, dst, target_is_directory=True)
        return 'symlink'
    except OSError:
        shutil.copytree(src, dst)
        return 'copy'


def main():
    ap = argparse.ArgumentParser()
    for x in ('r1_out', 'out', 'root', 'config', 'r1_config'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg, rc = json.load(open(a.config)), json.load(open(a.r1_config))
    done = os.path.join(a.out, 'prep_done.json')
    if os.path.exists(done):
        print('  skip prep (done)')
        return
    part = [p for p in ('prep_index.csv', os.path.join('dumps', 'prep')) if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial prep output, move aside: {part}')
    # 1. data and split pins
    for f in ('eophtha_split.csv', 'eophtha_data_manifest.csv'):
        if sha(os.path.join(H, f)) != cfg['pins'][f]:
            stop(f'{f} does not match its pin')
    man = list(csv.DictReader(open(os.path.join(H, 'eophtha_data_manifest.csv'))))
    bad = [m['rel'] for m in man if not os.path.isfile(os.path.join(a.root, m['rel']))
           or sha(os.path.join(a.root, m['rel'])) != m['sha256']]
    if bad:
        stop(f'{len(bad)} of {len(man)} e-ophtha files missing or different from the manifest, e.g. {bad[:3]}')
    print(f'[prep] e-ophtha: {len(man)} files match the pinned manifest')
    masks = {}
    for m in man:
        if m['kind'] == 'mask':
            st = os.path.splitext(os.path.basename(m['rel']))[0]
            st = st[:-3] if st.lower().endswith('_ex') else st
            masks[st.lower()] = os.path.join(a.root, m['rel'])
    split = list(csv.DictReader(open(os.path.join(H, 'eophtha_split.csv'))))
    jobs = []
    for sp in ('pool', 'test'):
        rows = sorted((r for r in split if r['split'] == sp), key=lambda r: r['stem'])
        want = cfg['expected_images'][f'eophtha_{sp}']
        if len(rows) != want:
            stop(f'split has {len(rows)} {sp} images, expected {want}')
        if a.limit:
            rows = rows[:a.limit]
        d = C.prep_dir(a.out, 'prep', 'eophtha', sp)
        for s in ('img', 'lab'):
            os.makedirs(os.path.join(d, s), exist_ok=True)
        for r in rows:
            ip = os.path.join(a.root, r['image'].replace('\\', '/'))
            mp = masks.get(r['stem'])
            if bool(mp) != (r['holds_ex'] == '1'):
                stop(f'{r["stem"]}: holds_ex {r["holds_ex"]} but mask {"found" if mp else "missing"}')
            jobs.append((sp, r['stem'], ip, mp, a.out, rc['size']))
    with Pool(max(1, a.workers)) as pool:
        rows = pool.map(work, jobs, chunksize=1)
    errs = [r['error'] for r in rows if 'error' in r]
    if errs:
        stop(f'{len(errs)} size mismatches, e.g. {errs[:3]}')
    # 3. DDR, read-only
    how = {}
    for sp in ('train', 'test'):
        how[sp] = link(os.path.abspath(C.prep_dir(a.r1_out, 'prep', 'ddr', sp)), C.prep_dir(a.out, 'prep', 'ddr', sp))
    import pandas as pd
    r1i = pd.read_csv(os.path.join(a.r1_out, 'prep_index.csv'), dtype={'stem': str})
    ddr = r1i[(r1i.ds == 'ddr') & r1i.split.isin(['train', 'test'])]
    want = cfg['expected_ddr']
    if not a.limit and (len(ddr[ddr.split == 'train']) != want['train'] or len(ddr[ddr.split == 'test']) != want['test']):
        stop(f'R1 prep index does not hold DDR train {want["train"]} and test {want["test"]}')
    idx = pd.concat([ddr, pd.DataFrame(rows)], ignore_index=True)[list(r1i.columns)]
    idx.to_csv(os.path.join(a.out, 'prep_index.csv') + '.tmp', index=False)
    os.replace(os.path.join(a.out, 'prep_index.csv') + '.tmp', os.path.join(a.out, 'prep_index.csv'))
    n = pd.DataFrame(rows).groupby('split').agg(n=('stem', 'size'), ex=('comp_EX', lambda v: int((v > 0).sum())))
    with open(done, 'x') as f:
        json.dump(dict(limit=a.limit, size=rc['size'], n_manifest=len(man), ddr_link=how,
                       eophtha={k: dict(n_images=int(v.n), n_with_ex=int(v.ex)) for k, v in n.iterrows()},
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[prep] e-ophtha at {rc["size"]} px: ' + ', '.join(f'{k} {int(v.n)} ({int(v.ex)} with EX)' for k, v in n.iterrows())
          + f'; DDR train/test linked ({how})')


if __name__ == '__main__':
    main()
