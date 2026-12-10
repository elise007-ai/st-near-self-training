#!/usr/bin/env python3
r"""heimed_inventory.py -- Chapter 3, R6 step R6-0 (PREREG/PREREG_R6.md, locked 2026-11-18, sha256 ee831f8f...7918).
CPU, GROUND TRUTH ONLY, no model. Reads the HEI-MED folder DMED/ (never writes it):
  per image (<id>).jpg: size; (<id>).map.gz decoded with heimed_core.read_map (no map = healthy, as Dmed.getGT);
  (<id>).GND blob labels; EX mask = blobs labelled 'exudate'; EX pixel and component counts (4-connected);
  (<id>).meta patient key (DOB, gender, race; else the image).
Unit = patient key. A unit is an EX unit if any of its images holds >= 1 EX pixel. Within each stratum (EX / non-EX
unit) units are ordered by sha256("12345:" + unit) and assigned alternately pool, test, pool, ... (as stage 2).
Abort R6-A0 (prereg §2): any label map that cannot be decoded, no blob labelled exudate, or fewer than 20 test images
holding EX. Outputs are written whatever the gate says (never overwriting): heimed_files.csv, heimed_labels.csv,
heimed_split.csv, heimed_data_manifest.csv (sha256 of every file read), then heimed_meta.json last.
USAGE: python3 heimed_inventory.py --out DIR --root DMED_DIR [--limit N]"""
import argparse
import collections
import csv
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import heimed_core as HC  # noqa: E402

SEED, MIN_TEST_EX = '12345', 20
Image.MAX_IMAGE_PIXELS = 200_000_000
CROSS = ndi.generate_binary_structure(2, 1)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_csv(p, rows, fields):
    with open(p, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    names = ('heimed_files.csv', 'heimed_labels.csv', 'heimed_split.csv', 'heimed_data_manifest.csv',
             'heimed_meta.json')
    if any(os.path.exists(os.path.join(a.out, n)) for n in names):
        sys.exit(f'STOP: outputs exist in {a.out}; nothing overwritten')
    if not os.path.isdir(a.root):
        sys.exit(f'STOP: {a.root} is not a folder')
    os.makedirs(a.out, exist_ok=True)
    ids = sorted(f[:-4] for f in os.listdir(a.root) if f.lower().endswith('.jpg'))
    if not ids:
        sys.exit(f'STOP: no .jpg in {a.root}')
    if a.limit:
        ids = ids[:a.limit]
    files, man, errors = [], [], []
    labels = collections.Counter()
    label_px = collections.Counter()
    for i in ids:
        p = lambda ext: os.path.join(a.root, i + ext)
        with Image.open(p('.jpg')) as im:
            W, Hh = im.size
        man.append(dict(rel=i + '.jpg', kind='image', sha256=sha(p('.jpg'))))
        r = dict(id=i, W=W, H=Hh, has_map=int(os.path.isfile(p('.map.gz'))), byte_order='', n_blobs=0,
                 n_ex_blobs=0, ex_px=0, ex_comp=0, holds_ex=0, key='', error='')
        if os.path.isfile(p('.meta')):
            man.append(dict(rel=i + '.meta', kind='meta', sha256=sha(p('.meta'))))
            r['key'] = HC.patient_key(HC.parse_meta(p('.meta')), i)
        else:
            r['key'] = f'img:{i}'
        if r['has_map']:
            man.append(dict(rel=i + '.map.gz', kind='map', sha256=sha(p('.map.gz'))))
            try:
                if not os.path.isfile(p('.GND')):
                    raise ValueError('map without .GND')
                man.append(dict(rel=i + '.GND', kind='gnd', sha256=sha(p('.GND'))))
                lab, bo, _ = HC.read_map(p('.map.gz'), (Hh, W))
                lbs = HC.parse_gnd(p('.GND'))
                ex = HC.ex_mask(lab, lbs)
                r.update(byte_order=bo, n_blobs=len(lbs), n_ex_blobs=len(HC.ex_blob_ids(lbs)), ex_px=int(ex.sum()),
                         ex_comp=int(ndi.label(ex, CROSS)[1]), holds_ex=int(ex.any()))
                for k, l in enumerate(lbs):
                    labels[l] += 1
                    label_px[l] += int((lab == k + 1).sum())
            except (ValueError, OSError, EOFError) as e:
                r['error'] = str(e)[:200]
                errors.append(f'{i}: {r["error"]}')
        files.append(r)
    units = collections.defaultdict(list)
    for r in files:
        units[r['key']].append(r)
    ex_unit = {u: any(r['holds_ex'] for r in rs) for u, rs in units.items()}
    assign = {}
    for stratum in (True, False):
        mem = sorted((u for u in ex_unit if ex_unit[u] == stratum),
                     key=lambda u: hashlib.sha256(f'{SEED}:{u}'.encode()).hexdigest())
        for k, u in enumerate(mem):
            assign[u] = 'pool' if k % 2 == 0 else 'test'
    unit_id = {u: f'u{k:03d}' for k, u in enumerate(sorted(units))}
    split = [dict(id=r['id'], unit=unit_id[r['key']], holds_ex=r['holds_ex'], split=assign[r['key']]) for r in files]
    fl = [{k: v for k, v in r.items() if k != 'key'} | {'unit': unit_id[r['key']]} for r in files]
    write_csv(os.path.join(a.out, 'heimed_files.csv'), fl, list(fl[0]))
    write_csv(os.path.join(a.out, 'heimed_labels.csv'),
              [dict(label=l, n_blobs=n, pixels=label_px[l], counted_as_ex=int(bool(HC.EX_RE.search(l))))
               for l, n in sorted(labels.items())], ['label', 'n_blobs', 'pixels', 'counted_as_ex'])
    write_csv(os.path.join(a.out, 'heimed_split.csv'), split, ['id', 'unit', 'holds_ex', 'split'])
    write_csv(os.path.join(a.out, 'heimed_data_manifest.csv'), man, ['rel', 'kind', 'sha256'])
    cnt = lambda sp, ex=None: sum(1 for s in split if s['split'] == sp and (ex is None or s['holds_ex'] == ex))
    n_ex_label = sum(n for l, n in labels.items() if HC.EX_RE.search(l))
    reasons = []
    if errors:
        reasons.append(f'{len(errors)} label maps could not be decoded')
    if n_ex_label == 0:
        reasons.append('no blob is labelled as exudate')
    if cnt('test', 1) < MIN_TEST_EX:
        reasons.append(f'{cnt("test", 1)} test images hold EX (< {MIN_TEST_EX})')
    meta = dict(limit=a.limit, n_images=len(files), n_maps=sum(r['has_map'] for r in files),
                n_holds_ex=sum(r['holds_ex'] for r in files), n_units=len(units),
                n_units_multi=sum(len(rs) > 1 for rs in units.values()),
                n_key_from_meta=sum(not r['key'].startswith('img:') for r in files),
                byte_orders=dict(collections.Counter(r['byte_order'] for r in files if r['byte_order'])),
                labels=dict(labels), n_pool=cnt('pool'), n_test=cnt('test'), n_pool_ex=cnt('pool', 1),
                n_test_ex=cnt('test', 1), decode_errors=errors[:20], n_decode_errors=len(errors), seed=SEED,
                min_test_ex=MIN_TEST_EX, abort_R6A0=bool(reasons), abort_reasons=reasons,
                core_sha256=sha(HC.__file__), script_sha256=sha(os.path.abspath(__file__)))
    with open(os.path.join(a.out, 'heimed_meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(f'[r6-0] {meta["n_images"]} images, {meta["n_maps"]} label maps, {meta["n_holds_ex"]} with EX; '
          f'{meta["n_units"]} patient units ({meta["n_units_multi"]} with more than one image); byte order '
          f'{meta["byte_orders"]}; labels {meta["labels"]}')
    print(f'[r6-0] pool {meta["n_pool"]} (EX {meta["n_pool_ex"]}), test {meta["n_test"]} (EX {meta["n_test_ex"]})')
    print('[r6-0] ' + ('ABORT R6-A0: ' + '; '.join(reasons) if reasons else
                       f'R6-A0 passed: {meta["n_test_ex"]} test images hold EX'))


if __name__ == '__main__':
    main()
