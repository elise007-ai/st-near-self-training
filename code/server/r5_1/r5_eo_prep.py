#!/usr/bin/env python3
"""r5_eo_prep.py -- Chapter 3, R5 step F-1 (PREREG/PREREG_R5.md §4 (F)). CPU, seconds. Builds the e-ophtha working
folder <out> for the st-near students without copying or preprocessing anything again:
  1. checks stage 2's prep_index.csv against its pin (it lists R1's DDR train / test rows and the e-ophtha rows) and
     its counts against the config;
  2. per seed: the R1 teacher's done.json and checkpoint file match the pinned sha256, and stage 2's inference record
     of the e-ophtha pool dump names that checkpoint and that dump folder;
  3. links stage 2's preprocessed folders dumps/prep/{eophtha_pool, eophtha_test, ddr_train, ddr_test} read-only
     (symlink to the resolved folder; a copy only where symlinks are not allowed, recorded in eo_prep_done.json);
  4. copies prep_index.csv; writes eo_prep_done.json last.
Never writes into the R1 or stage 2 folders. Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 r5_eo_prep.py <out> <r2s2_out> <r1_out> <config> <seeds comma>"""
import collections
import csv
import hashlib
import json
import os
import shutil
import sys

DIRS = ('eophtha_pool', 'eophtha_test', 'ddr_train', 'ddr_test')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    out, s2, r1, cfgp, seeds = sys.argv[1:6]
    seeds = [int(s) for s in seeds.split(',')]
    cfg = json.load(open(cfgp))
    done = os.path.join(out, 'eo_prep_done.json')
    if os.path.exists(done):
        print('  skip e-ophtha prep (done)')
        return
    part = [p for p in ('prep_index.csv', os.path.join('dumps', 'prep')) if os.path.exists(os.path.join(out, p))]
    if part:
        stop(f'partial e-ophtha prep, move aside: {part}')
    pi = os.path.join(s2, 'prep_index.csv')
    if sha(pi) != cfg['r2s2_prep_index_sha256']:
        stop(f'{pi} does not match its pin')
    n = collections.Counter(f'{r["ds"]}_{r["split"]}' for r in csv.DictReader(open(pi, newline='')))
    want = cfg['expected_eo']
    if any(n[k] != v for k, v in want.items()):
        stop(f'stage 2 prep index counts {dict(n)}, expected {want}')
    for s in seeds:
        pin = cfg['r1_teacher_sha256'][str(s)]
        dj = json.load(open(os.path.join(r1, 'runs', f'teacher_seed{s}', 'done.json')))
        if dj['ckpt_sha256'] != pin or sha(dj['ckpt']) != pin:
            stop(f'R1 teacher seed {s}: done.json or checkpoint file does not match the pin {pin}')
        info = json.load(open(os.path.join(s2, 'metrics', f'teacher_seed{s}_eophtha_pool.json')))
        if info['ckpt_sha256'] != pin:
            stop(f'stage 2 e-ophtha pool dump seed {s} written by {info["ckpt_sha256"]}, pinned {pin}')
        if not info.get('dump') or os.path.basename(info['dump'].replace('\\', '/').rstrip('/')) != 'eophtha_pool':
            stop(f'stage 2 inference record seed {s} does not name the eophtha_pool dump')
        if not os.path.isdir(os.path.join(s2, 'dumps', 'prob', f'teacher_seed{s}', 'eophtha_pool')):
            stop(f'stage 2 teacher dump seed {s} missing')
    os.makedirs(os.path.join(out, 'dumps', 'prep'))
    how = {}
    for d in DIRS:
        src = os.path.realpath(os.path.join(s2, 'dumps', 'prep', d))
        if not os.path.isdir(os.path.join(src, 'img')):
            stop(f'{src}/img missing')
        dst = os.path.join(out, 'dumps', 'prep', d)
        try:
            os.symlink(src, dst, target_is_directory=True)
            how[d] = 'symlink'
        except OSError:
            shutil.copytree(src, dst)
            how[d] = 'copy'
    shutil.copyfile(pi, os.path.join(out, 'prep_index.csv'))
    with open(done, 'x') as f:
        json.dump(dict(r2s2_out=os.path.abspath(s2), r1_out=os.path.abspath(r1), prep_index_sha256=sha(pi),
                       counts={k: n[k] for k in want}, seeds=seeds, link=how,
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[eo-prep] teachers and dumps pinned for seeds {seeds}; linked {how}; counts {dict((k, n[k]) for k in want)}')


if __name__ == '__main__':
    main()
