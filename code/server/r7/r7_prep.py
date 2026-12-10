#!/usr/bin/env python3
"""r7_prep.py -- Chapter 3, R7 (PREREG/PREREG_R7.md §2, §8). CPU, seconds. Builds the R7 working folders <out>/fundus
and <out>/mnms from R6-1's (r6_1_out) without preprocessing again:
  1. checks r6_1_out/{fundus,mnms}/prep_index.csv against their pins and the split counts;
  2. per seed, checks the pinned teachers (R1 fundus, R5 M&Ms: done.json and checkpoint file against the pin) and that
     each pool's teacher dump exists: IDRiD in r1_out, e-ophtha in r2s2_out, HEI-MED in r6_1_out, vendorA in r5_1_out;
  3. links every prep split folder of r6_1_out read-only (symlink to its real path; copy if symlinks fail), copies
     prep_index.csv, writes prep_done.json last.
Never writes into the inputs. Never overwrites; a finished prep is skipped, a partial one stops.
USAGE: python3 r7_prep.py <out> <config> <r1_out> <r2s2_out> <r5_1_out> <r6_1_out> <seeds comma>"""
import collections
import csv
import hashlib
import json
import os
import shutil
import sys


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def pinned_teacher(run, pin, what):
    dj = json.load(open(os.path.join(run, 'done.json')))
    if dj['ckpt_sha256'] != pin or sha(dj['ckpt']) != pin:
        stop(f'{what}: done.json or checkpoint does not match the pin {pin}')


def main():
    out, cfgp, r1, r2s2, r5, r6 = sys.argv[1:7]
    seeds = [int(s) for s in sys.argv[7].split(',')]
    cfg = json.load(open(cfgp))
    done = os.path.join(out, 'prep_done.json')
    if os.path.exists(done):
        print('  skip R7 prep (done)')
        return
    part = [p for p in ('fundus', 'mnms') if os.path.exists(os.path.join(out, p, 'dumps', 'prep'))]
    if part:
        stop(f'partial R7 prep, move aside: {part}')
    for s in seeds:
        pinned_teacher(os.path.join(r1, 'runs', f'teacher_seed{s}'), cfg['r1_teacher_sha256'][str(s)],
                       f'R1 teacher seed {s}')
        pinned_teacher(os.path.join(r5, 'mnms', 'runs', f'teacher_seed{s}'), cfg['r5_mnms_teacher_sha256'][str(s)],
                       f'R5 M&Ms teacher seed {s}')
        for d in (os.path.join(r1, 'dumps', 'prob', f'teacher_seed{s}', 'idrid_train'),
                  os.path.join(r2s2, 'dumps', 'prob', f'teacher_seed{s}', 'eophtha_pool'),
                  os.path.join(r6, 'fundus', 'dumps', 'prob', f'teacher_seed{s}', 'heimed_pool'),
                  os.path.join(r5, 'mnms', 'dumps', 'prob', f'teacher_seed{s}', 'pool')):
            if not os.path.isdir(d) or not os.listdir(d):
                stop(f'teacher pool dump missing: {d}')
    how = {}
    for sub, pin, exp in (('fundus', cfg['pins']['r6_fundus_prep_index'], cfg['expected_fundus']),
                          ('mnms', cfg['pins']['r6_mnms_prep_index'], cfg['expected_mnms_split'])):
        src_dir = os.path.join(r6, sub)
        pi = os.path.join(src_dir, 'prep_index.csv')
        if sha(pi) != pin:
            stop(f'{pi} does not match its pin')
        n = collections.Counter(f'{r["ds"]}_{r["split"]}' for r in csv.DictReader(open(pi, newline='')))
        if any(n[k] != v for k, v in exp.items()):
            stop(f'{sub} prep counts {dict(n)}, expected {exp}')
        os.makedirs(os.path.join(out, sub, 'dumps', 'prep'))
        for k in exp:
            src = os.path.realpath(os.path.join(src_dir, 'dumps', 'prep', k))
            if not os.path.isdir(os.path.join(src, 'img')):
                stop(f'{src}/img missing')
            dst = os.path.join(out, sub, 'dumps', 'prep', k)
            try:
                os.symlink(src, dst, target_is_directory=True)
                how[f'{sub}/{k}'] = 'symlink'
            except OSError:
                shutil.copytree(src, dst)
                how[f'{sub}/{k}'] = 'copy'
        shutil.copyfile(pi, os.path.join(out, sub, 'prep_index.csv'))
    with open(done, 'x') as f:
        json.dump(dict(r6_1_out=os.path.abspath(r6), seeds=seeds, link=how,
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    print(f'[r7-prep] teachers and pool dumps pinned for seeds {seeds}; linked {len(how)} split folders')


if __name__ == '__main__':
    main()
