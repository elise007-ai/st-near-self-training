#!/usr/bin/env python3
r"""mnms_inventory.py -- Chapter 3, plan R2 stage 3, step S3-0 (PREREG/PREREG_R2S3.md, locked 2026-11-16, sha256
16310e6a...9ee4). CPU, GROUND TRUTH ONLY, no model. Reads <root>/vendor{A,B,C,D}/{train,test}/image/*.png and the
matching mask (same path with /image/ -> /mask/, as the SynFoC MNMSSegmentation loader).
Operationalisation of prereg §3, fixed in this script before it runs:
  - case: the image stem with a trailing slice number removed (regex ^(.+?)[_-]?\d+$). If no such key is shared by
    two or more images of the same vendor and folder, the case is the image itself (case_rule 'image').
  - mask check: at least 3 channels; the first 3 channels hold only 0 and 255; at most one channel is 255 per pixel.
    Structure n + 1 = channel n == 255.
  - case-disjointness: no vendorB case in both train and test, else overlap_stop (stage 3 not runnable as designed).
  - source validation: the source vendors' (A, C, D) train cases ordered by sha256("12345:" + vendor/case); the first
    ceil(10 %) are source_val, the rest source_train. vendorB train = pool, vendorB test = target_test, source test
    folders = source_test.
  - abort S3-A0: fewer than 20 cases in vendorB test.
Writes (never overwriting) mnms_files.csv, mnms_cases.csv, mnms_data_manifest.csv, then mnms_meta.json last.
A missing mask or an unreadable file STOPs the run.
USAGE: python3 mnms_inventory.py --out DIR --root PATH [--limit N]"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image

VENDORS = ('vendorA', 'vendorB', 'vendorC', 'vendorD')
TARGET, SOURCES = 'vendorB', ('vendorA', 'vendorC', 'vendorD')
FOLDERS = ('train', 'test')
SEED, VAL_SHARE, MIN_TEST_CASES = '12345', 0.10, 20
CASE_RE = re.compile(r'^(.+?)[_\-]?\d+$')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    names = ('mnms_files.csv', 'mnms_cases.csv', 'mnms_data_manifest.csv', 'mnms_meta.json')
    if any(os.path.exists(os.path.join(a.out, n)) for n in names):
        sys.exit(f'STOP: outputs exist in {a.out}; nothing overwritten')
    missing = [v for v in VENDORS for f in FOLDERS if not os.path.isdir(os.path.join(a.root, v, f, 'image'))]
    if missing:
        sys.exit(f'STOP: missing image folders under {a.root}: {missing[:4]}')
    os.makedirs(a.out, exist_ok=True)
    files, man = [], []
    for v in VENDORS:
        for fo in FOLDERS:
            d = os.path.join(a.root, v, fo, 'image')
            ims = sorted(f for f in os.listdir(d) if f.lower().endswith('.png'))
            if a.limit:
                ims = ims[:a.limit]
            stems = [os.path.splitext(f)[0] for f in ims]
            keys = [(CASE_RE.match(s).group(1) if CASE_RE.match(s) else '') for s in stems]
            shared = any(k and keys.count(k) > 1 for k in keys)
            for f, s, k in zip(ims, stems, keys):
                ip = os.path.join(d, f)
                mp = os.path.join(a.root, v, fo, 'mask', f)
                if not os.path.isfile(mp):
                    sys.exit(f'STOP: no mask for {v}/{fo}/image/{f}')
                with Image.open(ip) as im:
                    W, H, mode = im.size[0], im.size[1], im.mode
                m = np.asarray(Image.open(mp))
                ch = 1 if m.ndim == 2 else m.shape[2]
                ok = ch >= 3 and m.shape[:2] == (H, W)
                pix = [0, 0, 0]
                if ch >= 3:
                    c3 = m[..., :3]
                    vals_ok = bool(np.isin(c3, (0, 255)).all())
                    excl_ok = bool(((c3 == 255).sum(-1) <= 1).all())
                    ok = ok and vals_ok and excl_ok
                    pix = [int((c3[..., n] == 255).sum()) for n in range(3)]
                files.append(dict(vendor=v, folder=fo, stem=s, case=(k if shared and k else s),
                                  case_rule='prefix' if shared else 'image', W=W, H=H, mode=mode,
                                  mask_channels=ch, mask_ok=int(ok), pix_1=pix[0], pix_2=pix[1], pix_3=pix[2]))
                rel = lambda p: os.path.relpath(p, a.root).replace('\\', '/')
                man.append(dict(rel=rel(ip), kind='image', sha256=sha(ip)))
                man.append(dict(rel=rel(mp), kind='mask', sha256=sha(mp)))
    cases = {}
    for r in files:
        c = cases.setdefault((r['vendor'], r['folder'], r['case']), dict(vendor=r['vendor'], folder=r['folder'],
                                                                         case=r['case'], n_slices=0))
        c['n_slices'] += 1
    btr = {k[2] for k in cases if k[0] == TARGET and k[1] == 'train'}
    bte = {k[2] for k in cases if k[0] == TARGET and k[1] == 'test'}
    overlap = sorted(btr & bte)
    src_train = sorted((k for k in cases if k[0] in SOURCES and k[1] == 'train'),
                       key=lambda k: hashlib.sha256(f'{SEED}:{k[0]}/{k[2]}'.encode()).hexdigest())
    n_val = math.ceil(VAL_SHARE * len(src_train))
    val = set(src_train[:n_val])
    for k, c in cases.items():
        if k[0] == TARGET:
            c['role'] = 'pool' if k[1] == 'train' else 'target_test'
        elif k[1] == 'test':
            c['role'] = 'source_test'
        else:
            c['role'] = 'source_val' if k in val else 'source_train'
    for r in files:
        r['role'] = cases[(r['vendor'], r['folder'], r['case'])]['role']
    for nm, rows in (('mnms_files.csv', files), ('mnms_cases.csv', list(cases.values())),
                     ('mnms_data_manifest.csv', man)):
        with open(os.path.join(a.out, nm), 'x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    by = lambda role, what: sum(1 for c in cases.values() if c['role'] == role) if what == 'cases' else \
        sum(c['n_slices'] for c in cases.values() if c['role'] == role)
    meta = dict(limit=a.limit, n_images=len(files), n_mask_bad=sum(1 - r['mask_ok'] for r in files),
                case_rules=sorted({(r['vendor'], r['folder'], r['case_rule']) for r in files}),
                roles={role: dict(cases=by(role, 'cases'), slices=by(role, 'slices'))
                       for role in ('source_train', 'source_val', 'source_test', 'pool', 'target_test')},
                target=TARGET, sources=list(SOURCES), overlap_cases=overlap[:20], n_overlap=len(overlap),
                overlap_stop=bool(overlap), min_test_cases=MIN_TEST_CASES,
                abort_S3A0=len(bte) < MIN_TEST_CASES, script_sha256=sha(os.path.abspath(__file__)))
    meta['case_rules'] = [list(x) for x in meta['case_rules']]
    with open(os.path.join(a.out, 'mnms_meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(f'[s3-0] {len(files)} images, {meta["n_mask_bad"]} bad masks; ' +
          ', '.join(f'{k} {v["cases"]} cases / {v["slices"]} slices' for k, v in meta['roles'].items()))
    print(f'[s3-0] case rules: {meta["case_rules"]}')
    if overlap:
        print(f'[s3-0] STOP-OVERLAP: {len(overlap)} vendorB cases in both train and test, e.g. {overlap[:3]}; '
              'stage 3 is not runnable as designed')
    print('[s3-0] ' + (f'ABORT S3-A0: {len(bte)} vendorB test cases (< {MIN_TEST_CASES})' if meta['abort_S3A0']
                       else f'S3-A0 passed: {len(bte)} vendorB test cases'))


if __name__ == '__main__':
    main()
