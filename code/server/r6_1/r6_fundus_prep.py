#!/usr/bin/env python3
"""r6_fundus_prep.py -- Chapter 3, R6 step R6-1 (PREREG/PREREG_R6.md §2 to §5; amendment A1). CPU. Builds the fundus
working folder <out> that r1_torch_s6.py reads:
  1. checks R1's and stage 2's prep_index.csv against their pins and their counts against the config, and the
     inference records of the pinned R1 teacher dumps of the IDRiD pool (R1) and the e-ophtha pool (stage 2);
  2. links R1's preprocessed ddr_{train,valid,test} and idrid_{train,test}, and stage 2's eophtha_{pool,test},
     read-only (symlink to the resolved folder; a copy only where symlinks are not allowed);
  3. checks the frozen HEI-MED split and data manifest against their pins and every HEI-MED file against the
     manifest, then preprocesses HEI-MED exactly as R1 (r1_core.crop_resize, size from r1_config, EX bit from the
     exudate blobs decoded by heimed_core, the other bits empty) into dumps/prep/heimed_{pool,test}/{img,lab}/;
  4. writes prep_index.csv (R1 rows, stage 2 e-ophtha rows, HEI-MED rows; R1's columns), then prep_done.json last.
Never writes into R1, stage 2 or HEI-MED. Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 r6_fundus_prep.py <out> <r1_out> <r2s2_out> <heimed DMED dir> <config> <r1_config> <seeds comma>
       [--limit N] [--workers W]"""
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
import heimed_core as HC  # noqa: E402

Image.MAX_IMAGE_PIXELS = 200_000_000
R1_DIRS = ('ddr_train', 'ddr_valid', 'ddr_test', 'idrid_train', 'idrid_test')
S2_DIRS = ('eophtha_pool', 'eophtha_test')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    try:
        os.symlink(src, dst, target_is_directory=True)
        return 'symlink'
    except OSError:
        shutil.copytree(src, dst)
        return 'copy'


def work(job):
    split, hid, root, out, size = job
    ip = os.path.join(root, hid + '.jpg')
    with Image.open(ip) as im:
        rgb = np.asarray(im.convert('RGB'))
    ex = np.zeros(rgb.shape[:2], bool)
    mp = os.path.join(root, hid + '.map.gz')
    if os.path.isfile(mp):
        lab, _, _ = HC.read_map(mp, rgb.shape[:2])
        ex = HC.ex_mask(lab, HC.parse_gnd(os.path.join(root, hid + '.GND')))
    img, plab, box = C.crop_resize(rgb, {'EX': ex}, size)
    d = C.prep_dir(out, 'prep', 'heimed', split)
    C.write_png_x(os.path.join(d, 'img', hid + '.png'), img)
    C.write_png_x(os.path.join(d, 'lab', hid + '.png'), plab)
    r = dict(ds='heimed', split=split, stem=hid, src=hid + '.jpg', H=rgb.shape[0], W=rgb.shape[1],
             y0=box[0], y1=box[1], x0=box[2], x1=box[3])
    for i, l in enumerate(C.LESIONS):
        g = C.bit(plab, i)
        r[f'has_{l}'] = int(l == 'EX')
        r[f'pix_{l}'] = int(g.sum())
        r[f'comp_{l}'] = C.comps(g)[1]
    return r


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'r1_out', 'r2s2_out', 'heimed', 'config', 'r1_config', 'seeds'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    cfg, rc = json.load(open(a.config)), json.load(open(a.r1_config))
    seeds = [int(s) for s in a.seeds.split(',')]
    done = os.path.join(a.out, 'prep_done.json')
    if os.path.exists(done):
        print('  skip fundus prep (done)')
        return
    part = [p for p in ('prep_index.csv', os.path.join('dumps', 'prep')) if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial fundus prep, move aside: {part}')
    # 1. R1 and stage 2 inputs
    import pandas as pd
    for nm, root in (('r1', a.r1_out), ('r2s2', a.r2s2_out)):
        if sha(os.path.join(root, 'prep_index.csv')) != cfg['pins'][f'{nm}_prep_index']:
            stop(f'{root}/prep_index.csv does not match its pin')
    r1i = pd.read_csv(os.path.join(a.r1_out, 'prep_index.csv'), dtype={'stem': str})
    s2i = pd.read_csv(os.path.join(a.r2s2_out, 'prep_index.csv'), dtype={'stem': str})
    got = {f'{d}_{s}': int(n) for (d, s), n in pd.concat([r1i, s2i[s2i.ds == 'eophtha']]).groupby(['ds', 'split']).size()
           .items()}
    want = cfg['expected_fundus']
    if any(got.get(k) != v for k, v in want.items() if not k.startswith('heimed')):
        stop(f'R1 / stage 2 prep counts {got}, expected {want}')
    for s in seeds:
        pin = cfg['r1_teacher_sha256'][str(s)]
        for root, rec, dump in ((a.r1_out, f'teacher_seed{s}_idrid_train.json', 'idrid_train'),
                                (a.r2s2_out, f'teacher_seed{s}_eophtha_pool.json', 'eophtha_pool')):
            info = json.load(open(os.path.join(root, 'metrics', rec)))
            if info['ckpt_sha256'] != pin or os.path.basename(str(info.get('dump', '')).replace('\\', '/').rstrip('/')) != dump:
                stop(f'{root}/metrics/{rec}: not the pinned teacher seed {s} or not the {dump} dump')
            if not os.path.isdir(os.path.join(root, 'dumps', 'prob', f'teacher_seed{s}', dump)):
                stop(f'{root} teacher seed {s} {dump} dump missing')
    # 3. HEI-MED pins (checked before anything is written)
    for f in ('heimed_split.csv', 'heimed_data_manifest.csv'):
        if sha(os.path.join(H, f)) != cfg['pins'][f]:
            stop(f'{f} does not match its pin')
    man = list(csv.DictReader(open(os.path.join(H, 'heimed_data_manifest.csv'), newline='')))
    bad = [m['rel'] for m in man if not os.path.isfile(os.path.join(a.heimed, m['rel']))
           or sha(os.path.join(a.heimed, m['rel'])) != m['sha256']]
    if bad:
        stop(f'{len(bad)} of {len(man)} HEI-MED files missing or different from the manifest, e.g. {bad[:3]}')
    print(f'[prep] HEI-MED: {len(man)} files match the pinned manifest')
    split = list(csv.DictReader(open(os.path.join(H, 'heimed_split.csv'), newline='')))
    # 2. links
    os.makedirs(os.path.join(a.out, 'dumps', 'prep'))
    how = {}
    for root, dirs in ((a.r1_out, R1_DIRS), (a.r2s2_out, S2_DIRS)):
        for d in dirs:
            src = os.path.realpath(C.prep_dir(root, 'prep', *d.split('_', 1)))
            if not os.path.isdir(os.path.join(src, 'img')):
                stop(f'{src}/img missing')
            how[d] = link(src, C.prep_dir(a.out, 'prep', *d.split('_', 1)))
    # 3. HEI-MED preprocessing
    jobs = []
    for sp in ('pool', 'test'):
        ids = sorted(r['id'] for r in split if r['split'] == sp)
        if len(ids) != want[f'heimed_{sp}']:
            stop(f'HEI-MED split has {len(ids)} {sp} images, expected {want[f"heimed_{sp}"]}')
        if a.limit:
            ids = ids[:a.limit]
        d = C.prep_dir(a.out, 'prep', 'heimed', sp)
        for s in ('img', 'lab'):
            os.makedirs(os.path.join(d, s), exist_ok=True)
        jobs += [(sp, i, a.heimed, a.out, rc['size']) for i in ids]
    with Pool(max(1, a.workers)) as pool:
        rows = pool.map(work, jobs, chunksize=1)
    hx = pd.DataFrame(rows)
    ex_test = int(((hx.split == 'test') & (hx.comp_EX > 0)).sum())
    if not a.limit and ex_test != cfg['expected_heimed_test_ex']:
        print(f'[prep] NOTE: {ex_test} HEI-MED test images hold EX at {rc["size"]} px; R6-0 counted '
              f'{cfg["expected_heimed_test_ex"]} at native size (recorded, analysis uses the prep-size count)')
    idx = pd.concat([r1i, s2i[s2i.ds == 'eophtha'], hx], ignore_index=True)[list(r1i.columns)]
    idx.to_csv(os.path.join(a.out, 'prep_index.csv') + '.tmp', index=False)
    os.replace(os.path.join(a.out, 'prep_index.csv') + '.tmp', os.path.join(a.out, 'prep_index.csv'))
    n = hx.groupby('split').agg(n=('stem', 'size'), ex=('comp_EX', lambda v: int((v > 0).sum())))
    with open(done, 'x') as f:
        json.dump(dict(limit=a.limit, size=rc['size'], n_heimed_manifest=len(man), link=how, heimed_test_ex=ex_test,
                       counts={k: int(v) for k, v in got.items()},
                       heimed={k: dict(n_images=int(v.n), n_with_ex=int(v.ex)) for k, v in n.iterrows()},
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[prep] linked {how}; HEI-MED at {rc["size"]} px: ' +
          ', '.join(f'{k} {int(v.n)} ({int(v.ex)} with EX)' for k, v in n.iterrows()))


if __name__ == '__main__':
    main()
