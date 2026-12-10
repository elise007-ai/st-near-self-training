#!/usr/bin/env python3
"""make_r7v_config.py -- builds server/r7v/r7v_config.json from the returned R6-1 and R7 inference records: for each
of the 40 HEI-MED test tables (8 arms x 5 seeds) the run that produced it (server path made relative to code_1) and
its checkpoint sha256, plus where the table sits in the returns (for the local analysis). Pins of the package files
are copied from server/r7/r7_config.json (same files, already pinned for R7).
USAGE: python -I -B make_r7v_config.py <r6_1_out> <r7_out> <server code_1 root> <server/r7/r7_config.json> <out json>
       [--root-in-records PATH]  (the code_1 path written in the records, default = the server code_1 root)"""
import json
import os
import sys

r6, r7, root, r7cfg, outp = sys.argv[1:6]
rec_root = sys.argv[sys.argv.index('--root-in-records') + 1] if '--root-in-records' in sys.argv else root
if os.path.exists(outp):
    sys.exit(f'STOP: {outp} exists')
ARMS = ('teacher', 'st-none', 'st-near', 'st-b1', 'st-b2', 'st-b3', 'st-rand', 'st-mt')
J = os.path.join
runs = []
for arm in ARMS:
    for s in range(5):
        if arm == 'teacher':
            src, rel = ('r6', f'fundus/metrics/teacher_seed{s}_heimed_test') if s <= 2 else \
                       ('r7', f'fundus/metrics/teacher_seed{s}_heimed_test')
        elif arm in ('st-rand', 'st-mt') or s >= 3:
            src, rel = 'r7', f'fundus/metrics/heimed_{arm}_seed{s}_heimed_test'
        else:
            src, rel = 'r6', f'fundus/metrics/heimed_{arm}_seed{s}_heimed_test'
        d = json.load(open(J(r6 if src == 'r6' else r7, rel + '.json')))
        run = d['run'].replace('\\', '/')
        pre = rec_root.rstrip('/') + '/'
        if not run.startswith(pre) or d['ds'] != 'heimed' or d['split'] != 'test':
            sys.exit(f'STOP: {rel}.json: run {run} not under {pre}, or not HEI-MED test')
        runs.append(dict(tag=arm, seed=s, run=run[len(pre):], ckpt_sha256=d['ckpt_sha256'], table_return=src,
                         table=rel + '.csv'))
pins = json.load(open(r7cfg))['pins']
cfg = dict(prereg='PREREG/PREREG_R7V.md', step='R7-V: HEI-MED test exact AP inputs, 8 arms x 5 seeds',
           prep_out='r7_out/fundus', input_roots=['r1_out', 'r6_1_out', 'r7_out'],
           expected_heimed_test=85, expected_heimed_test_ex=28,
           pins={k: pins[k] for k in ('r1_core.py', 'r5_core.py', 'r6_core.py', 'r1_torch_s6.py', 'r1_config.json',
                                      'pack_s62h.py')},
           runs=runs)
with open(outp, 'x', newline='\n') as f:
    json.dump(cfg, f, indent=1)
print(f'[config] {outp}: {len(runs)} runs; distinct run folders {len({r["run"] for r in runs})}')
