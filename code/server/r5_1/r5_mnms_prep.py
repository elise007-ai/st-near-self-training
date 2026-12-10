#!/usr/bin/env python3
# R5 COPY of r2s3_prep.py (patch_r5_1.py): roles read from mnms_roles_r5.csv, vendorA as the target.
"""r2s3_prep.py -- Chapter 3, plan R2 stage 3, step S3-1 (PREREG/PREREG_R2S3.md, locked 2026-11-16, sha256
16310e6a...9ee4; amendment PREREG/PREREG_R2S3_A1.md, locked 2026-11-17, sha256 41257ecb...2280). CPU. Builds the
stage 3 working folder <out> that r1_torch_s3.py reads:
  1. checks the two frozen S3-0 files against their pins in r2s3_config.json, then every M&Ms image and mask against
     the pinned data manifest (sha256 per file; any missing or different file STOPs);
  2. reads the frozen roles (mnms_files_a1.csv: source_train, source_val, source_test, pool, target_test; case =
     the 3-digit subject ID, amendment A1) and checks the slice and case counts per role against the config;
  3. preprocesses every slice as the SynFoC M&Ms loader does: image read as grayscale, resized to size x size
     (bilinear), replicated to 3 channels; mask channel n == 255 -> structure n + 1, resized per structure
     (nearest) and packed into label bit n (bits 0, 1, 2; bit 3 empty). Written to dumps/prep/mnms_<role>/{img,lab}/
     under the key <vendor>_<folder>_<stem> (stems repeat across vendors);
  4. writes prep_index.csv (ds = mnms, split = role, key, vendor, folder, stem, case), then prep_done.json last.
Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 r2s3_prep.py <out> <mnms root> <r2s3_config> <torch_config> [--limit N] [--workers W]"""
import argparse
import csv
import hashlib
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def work(job):
    role, r, root, out, size = job
    ip = os.path.join(root, r['vendor'], r['folder'], 'image', r['stem'] + '.png')
    mp = os.path.join(root, r['vendor'], r['folder'], 'mask', r['stem'] + '.png')
    with Image.open(ip) as im:
        g = im.convert('L')
        W, Hh = g.size
        g = np.asarray(g.resize((size, size), Image.BILINEAR))
    img = np.ascontiguousarray(np.stack([g, g, g], -1))
    m = np.asarray(Image.open(mp))
    if m.ndim != 3 or m.shape[2] < 3 or m.shape[:2] != (Hh, W):
        return dict(error=f'{ip}: mask shape {m.shape}, image {(Hh, W)}')
    lab = np.zeros((size, size), np.uint8)
    pix = {}
    for n in range(3):
        s = m[..., n] == 255
        rs = np.asarray(Image.fromarray(s.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 0
        lab |= rs.astype(np.uint8) << n
        pix[f'pix_{n + 1}'] = int(rs.sum())
    key = f'{r["vendor"]}_{r["folder"]}_{r["stem"]}'
    d = C.prep_dir(out, 'prep', 'mnms', role)
    C.write_png_x(os.path.join(d, 'img', key + '.png'), img)
    C.write_png_x(os.path.join(d, 'lab', key + '.png'), lab)
    return dict(ds='mnms', split=role, stem=key, vendor=r['vendor'], folder=r['folder'], src_stem=r['stem'],
                case=f'{r["vendor"]}/{r["case"]}', H=Hh, W=W, **pix)


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'root', 'config', 'torch_config'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg, tc = json.load(open(a.config)), json.load(open(a.torch_config))
    done = os.path.join(a.out, 'prep_done.json')
    if os.path.exists(done):
        print('  skip prep (done)')
        return
    part = [p for p in ('prep_index.csv', os.path.join('dumps', 'prep')) if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial prep output, move aside: {part}')
    for f in ('mnms_roles_r5.csv', 'mnms_data_manifest.csv'):
        if sha(os.path.join(H, f)) != cfg['pins'][f]:
            stop(f'{f} does not match its pin')
    man = list(csv.DictReader(open(os.path.join(H, 'mnms_data_manifest.csv'), newline='')))
    bad = [m['rel'] for m in man if not os.path.isfile(os.path.join(a.root, m['rel']))
           or sha(os.path.join(a.root, m['rel'])) != m['sha256']]
    if bad:
        stop(f'{len(bad)} of {len(man)} M&Ms files missing or different from the manifest, e.g. {bad[:3]}')
    print(f'[prep] M&Ms: {len(man)} files match the pinned manifest')
    files = list(csv.DictReader(open(os.path.join(H, 'mnms_roles_r5.csv'), newline=''), ))
    jobs, counts = [], {}
    for role in cfg['roles']:
        rows = sorted((r for r in files if r['role'] == role), key=lambda r: (r['vendor'], r['folder'], r['stem']))
        nc = len({(r['vendor'], r['case']) for r in rows})
        counts[role] = dict(slices=len(rows), cases=nc)
        if len(rows) != cfg['expected_slices'][role] or nc != cfg['expected_cases'][role]:
            stop(f'{role}: {len(rows)} slices / {nc} cases, expected {cfg["expected_slices"][role]} / '
                 f'{cfg["expected_cases"][role]}')
        if a.limit:
            rows = rows[:a.limit]
        d = C.prep_dir(a.out, 'prep', 'mnms', role)
        for s in ('img', 'lab'):
            os.makedirs(os.path.join(d, s), exist_ok=True)
        jobs += [(role, r, a.root, a.out, tc['size']) for r in rows]
    with Pool(max(1, a.workers)) as pool:
        rows = pool.map(work, jobs, chunksize=4)
    errs = [r['error'] for r in rows if 'error' in r]
    if errs:
        stop(f'{len(errs)} mask problems, e.g. {errs[:3]}')
    cols = list(rows[0])
    with open(os.path.join(a.out, 'prep_index.csv') + '.tmp', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(os.path.join(a.out, 'prep_index.csv') + '.tmp', os.path.join(a.out, 'prep_index.csv'))
    made = {}
    for r in rows:
        m = made.setdefault(r['split'], dict(slices=0, cases=set()))
        m['slices'] += 1
        m['cases'].add(r['case'])
    made = {k: dict(slices=v['slices'], cases=len(v['cases'])) for k, v in made.items()}
    with open(done, 'x') as f:
        json.dump(dict(limit=a.limit, size=tc['size'], n_manifest=len(man), frozen=counts, prepared=made,
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[prep] M&Ms at {tc["size"]} px: ' + ', '.join(f'{k} {v["slices"]} slices / {v["cases"]} cases'
                                                       for k, v in made.items()))


if __name__ == '__main__':
    main()
