#!/usr/bin/env python3
"""r6_mnms_prep.py -- Chapter 3, R6 step R6-1 (PREREG/PREREG_R6.md §4, amendment A1). CPU, seconds. Builds the M&Ms
working folder <out> from R5's (vendorA target) without preprocessing again:
  1. checks R5's mnms/prep_index.csv against its pin and counts; per seed, R5's teacher done.json and checkpoint file
     against the pin, and the inference record of its vendorA pool dump;
  2. links R5's mnms_{source_train, source_val, source_test, pool, target_test} prep folders read-only;
  3. copies prep_index.csv; writes prep_done.json last.
Never writes into R5. Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 r6_mnms_prep.py <out> <r5_1_out> <config> <seeds comma>"""
import collections
import csv
import hashlib
import json
import os
import shutil
import sys

ROLES = ('source_train', 'source_val', 'source_test', 'pool', 'target_test')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    out, r5, cfgp, seeds = sys.argv[1:5]
    seeds = [int(s) for s in seeds.split(',')]
    cfg = json.load(open(cfgp))
    done = os.path.join(out, 'prep_done.json')
    if os.path.exists(done):
        print('  skip M&Ms prep (done)')
        return
    part = [p for p in ('prep_index.csv', os.path.join('dumps', 'prep')) if os.path.exists(os.path.join(out, p))]
    if part:
        stop(f'partial M&Ms prep, move aside: {part}')
    m = os.path.join(r5, 'mnms')
    pi = os.path.join(m, 'prep_index.csv')
    if sha(pi) != cfg['pins']['r5_mnms_prep_index']:
        stop(f'{pi} does not match its pin')
    n = collections.Counter(r['split'] for r in csv.DictReader(open(pi, newline='')))
    if any(n[k] != cfg['expected_mnms'][k] for k in ROLES):
        stop(f'R5 M&Ms prep counts {dict(n)}, expected {cfg["expected_mnms"]}')
    for s in seeds:
        pin = cfg['r5_mnms_teacher_sha256'][str(s)]
        dj = json.load(open(os.path.join(m, 'runs', f'teacher_seed{s}', 'done.json')))
        if dj['ckpt_sha256'] != pin or sha(dj['ckpt']) != pin:
            stop(f'R5 M&Ms teacher seed {s}: done.json or checkpoint file does not match the pin {pin}')
        info = json.load(open(os.path.join(m, 'metrics', f'teacher_seed{s}_pool.json')))
        if info['ckpt_sha256'] != pin or os.path.basename(str(info.get('dump', '')).replace('\\', '/').rstrip('/')) != 'pool':
            stop(f'R5 M&Ms pool dump seed {s}: not written by the pinned teacher')
        if not os.path.isdir(os.path.join(m, 'dumps', 'prob', f'teacher_seed{s}', 'pool')):
            stop(f'R5 M&Ms teacher seed {s} pool dump missing')
    os.makedirs(os.path.join(out, 'dumps', 'prep'))
    how = {}
    for r in ROLES:
        src = os.path.realpath(os.path.join(m, 'dumps', 'prep', f'mnms_{r}'))
        if not os.path.isdir(os.path.join(src, 'img')):
            stop(f'{src}/img missing')
        dst = os.path.join(out, 'dumps', 'prep', f'mnms_{r}')
        try:
            os.symlink(src, dst, target_is_directory=True)
            how[r] = 'symlink'
        except OSError:
            shutil.copytree(src, dst)
            how[r] = 'copy'
    shutil.copyfile(pi, os.path.join(out, 'prep_index.csv'))
    with open(done, 'x') as f:
        json.dump(dict(r5_out=os.path.abspath(r5), prep_index_sha256=sha(pi), counts={k: n[k] for k in ROLES},
                       seeds=seeds, link=how, script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[mnms-prep] R5 teachers and pool dumps pinned for seeds {seeds}; linked {how}')


if __name__ == '__main__':
    main()
