#!/usr/bin/env python3
"""e4_isic_prep.py -- E4 (thesis PREREG_E4 section 3, locked sha256 c26d3587...; amendment A1 4e772955...). CPU.
Builds the E4 working folder <out> that the pinned Chapter 5 trainer r1_torch_s3.py reads, from the server's ISIC2017
root used by SynFoC:
  1. finds every image of the three domain folders (melanoma, seborrheic_keratosis, nevus) under <train|test>/image,
     with its mask at the same path under mask/; a missing mask STOPs;
  2. assigns the roles of PREREG_E4 section 3: source validation = the 10 % of nevus train images with the smallest
     sha256("12345:" + file name) (floor), source train = the other nevus train images, source test = nevus test,
     pool = melanoma and seborrheic_keratosis train, target test = melanoma and seborrheic_keratosis test;
  3. checks the gates of section 3: every mask present and the three count gates (target test >= 50, pool >= 50,
     source validation >= 20) STOP before anything is written; a mask with values other than 0 and 255 STOPs the prep
     before its index is written (and so before any training);
  4. writes isic_data_manifest.csv (sha256 of every file used), then preprocesses as the SynFoC ISIC loader: RGB image
     resized to size x size (Lanczos), mask resized (nearest) and lesion = value > 127 packed into label bit 0 (bits 1
     to 3 empty). Written to dumps/prep/isic_<role>/{img,lab}/ under the key <domain>_<folder>_<stem>;
  5. writes prep_index.csv and prep_done.json last.
Never writes into the ISIC root. Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 e4_isic_prep.py <out> <isic root> <e4_config> <torch_config> [--limit N] [--workers W] [--plan]
       --plan: inventory, role counts and gates only (the DRY run); writes nothing."""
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

DOMAINS = ('melanoma', 'seborrheic_keratosis', 'nevus')
SOURCE = 'nevus'
SPLIT_SEED = '12345'


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def key_hash(name):
    return hashlib.sha256((SPLIT_SEED + ':' + name).encode()).hexdigest()


def inventory(root):
    """Every (domain, folder, stem) with its image and mask paths, sorted. STOPs on a missing mask."""
    rows, missing = [], []
    for d in DOMAINS:
        for folder in ('train', 'test'):
            idir = os.path.join(root, d, folder, 'image')
            if not os.path.isdir(idir):
                stop(f'{idir} missing (is ISIC= the SynFoC ISIC2017 root?)')
            for n in sorted(os.listdir(idir)):
                if not n.endswith('.png'):
                    continue
                mp = os.path.join(root, d, folder, 'mask', n)
                if not os.path.isfile(mp):
                    missing.append(os.path.join(d, folder, 'mask', n))
                rows.append(dict(domain=d, folder=folder, name=n, stem=n[:-4], img=os.path.join(idir, n), mask=mp))
    if missing:
        stop(f'{len(missing)} masks missing, e.g. {missing[:3]}')
    if not rows:
        stop('no images found')
    return rows


def assign_roles(rows):
    """PREREG_E4 section 3. The key is the file name as stored, extension included (the literal reading of the rule)."""
    src_train = [r for r in rows if r['domain'] == SOURCE and r['folder'] == 'train']
    n_val = int(len(src_train) * 0.10)
    val = {r['name'] for r in sorted(src_train, key=lambda r: key_hash(r['name']))[:n_val]}
    for r in rows:
        if r['domain'] == SOURCE:
            if r['folder'] == 'test':
                r['role'] = 'source_test'
            else:
                r['role'] = 'source_val' if r['name'] in val else 'source_train'
        else:
            r['role'] = 'pool' if r['folder'] == 'train' else 'target_test'
    return rows


def plan(rows, cfg):
    """Role counts and the gates of section 3; STOPs on a failed gate. Writes nothing."""
    counts = {role: sum(1 for r in rows if r['role'] == role) for role in cfg['roles']}
    print('[prep] roles: ' + ', '.join(f'{k} {v}' for k, v in counts.items()))
    g = cfg['gates']
    for role, least in (('target_test', g['min_target_test']), ('pool', g['min_pool']),
                        ('source_val', g['min_source_val'])):
        if counts[role] < least:
            stop(f'gate: {role} holds {counts[role]} images, at least {least} required (PREREG_E4 section 3)')
    return counts


def work(job):
    r, out, size = job
    with Image.open(r['img']) as im:
        rgb = im.convert('RGB')
        W, Hh = rgb.size
        img = np.asarray(rgb.resize((size, size), Image.LANCZOS))
    with Image.open(r['mask']) as mk:
        m = np.asarray(mk.convert('L'))
        vals = sorted(int(v) for v in np.unique(m))
        if not set(vals) <= {0, 255}:
            return dict(error=f'{r["mask"]}: mask values {vals[:5]}, expected only 0 and 255')
        rs = np.asarray(Image.fromarray(m).resize((size, size), Image.NEAREST)) > 127
    lab = rs.astype(np.uint8)                       # lesion -> bit 0; bits 1 to 3 stay empty
    key = f'{r["domain"]}_{r["folder"]}_{r["stem"]}'
    d = C.prep_dir(out, 'prep', 'isic', r['role'])
    C.write_png_x(os.path.join(d, 'img', key + '.png'), np.ascontiguousarray(img))
    C.write_png_x(os.path.join(d, 'lab', key + '.png'), lab)
    return dict(ds='isic', split=r['role'], stem=key, domain=r['domain'], folder=r['folder'], src_stem=r['stem'],
                case=key, H=Hh, W=W, pix_1=int(rs.sum()))


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'root', 'config', 'torch_config'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--plan', action='store_true', help='inventory, roles and gates only; writes nothing')
    a = ap.parse_args()
    cfg, tc = json.load(open(a.config)), json.load(open(a.torch_config))
    if a.plan:
        plan(assign_roles(inventory(a.root)), cfg)
        print('[prep] plan only: every mask is present and the count gates hold; mask values are checked by the prep')
        return
    done = os.path.join(a.out, 'prep_done.json')
    if os.path.exists(done):
        print('  skip prep (done)')
        return
    part = [p for p in ('prep_index.csv', 'isic_data_manifest.csv', os.path.join('dumps', 'prep'))
            if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial prep output, move aside: {part}')
    rows = assign_roles(inventory(a.root))
    counts = plan(rows, cfg)
    used = []
    for role in cfg['roles']:
        rr = sorted((r for r in rows if r['role'] == role), key=lambda r: (r['domain'], r['folder'], r['stem']))
        used += rr[:a.limit] if a.limit else rr
    os.makedirs(a.out, exist_ok=True)
    man = [dict(rel=os.path.relpath(r[k], a.root).replace(os.sep, '/'), kind=k, sha256=sha(r[k]))
           for r in used for k in ('img', 'mask')]
    with open(os.path.join(a.out, 'isic_data_manifest.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['rel', 'kind', 'sha256'], lineterminator='\n')
        w.writeheader()
        w.writerows(man)
    print(f'[prep] data manifest: {len(man)} files hashed (every file used)')
    for role in cfg['roles']:
        for s in ('img', 'lab'):
            os.makedirs(os.path.join(C.prep_dir(a.out, 'prep', 'isic', role), s), exist_ok=True)
    jobs = [(r, a.out, tc['size']) for r in used]
    with Pool(max(1, a.workers)) as pool:
        out_rows = pool.map(work, jobs, chunksize=4)
    errs = [r['error'] for r in out_rows if 'error' in r]
    if errs:
        stop(f'{len(errs)} mask problems, e.g. {errs[:3]}')
    cols = [c for c in out_rows[0] if c != 'error']
    with open(os.path.join(a.out, 'prep_index.csv') + '.tmp', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(out_rows)
    os.replace(os.path.join(a.out, 'prep_index.csv') + '.tmp', os.path.join(a.out, 'prep_index.csv'))
    made = {}
    for r in out_rows:
        made[r['split']] = made.get(r['split'], 0) + 1
    with open(done, 'x') as f:
        json.dump(dict(limit=a.limit, size=tc['size'], n_manifest=len(man), roles=counts, prepared=made,
                       split_seed=SPLIT_SEED, split_key='sha256("12345:" + file name with extension), smallest 10 % '
                       '(floor) of nevus train = source_val', source_domain=SOURCE, domains=list(DOMAINS),
                       data_manifest_sha256=sha(os.path.join(a.out, 'isic_data_manifest.csv')),
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[prep] ISIC at {tc["size"]} px: ' + ', '.join(f'{k} {v} images' for k, v in made.items()))


if __name__ == '__main__':
    main()
