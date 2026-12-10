#!/usr/bin/env python3
"""make_r7v2_config.py -- builds the R7-V2 config from the returned IDRiD-test / e-ophtha-test inference records
listed in the inventory (RESULTS/r7v/inventory_idrid_eophtha_ap.csv). Per record: a unique id, the return (short
name), tag, dataset, seed (from the file name), the run path relative to code_1, the checkpoint sha256 the record
names, the run's architecture (from the run's returned done.json), and the per-image table path relative to the
RETURNS root (for the local analysis). Pins of the package files come from server/r7/r7_config.json.
USAGE: python -I -B make_r7v2_config.py <RETURNS dir> <inventory csv> <server/r7/r7_config.json> <out json>
       [--root-in-records PATH]  (default /opt/data/private/SynFoC/code_1)"""
import glob
import json
import os
import re
import sys

import pandas as pd

root, invp, r7cfg, outp = sys.argv[1:5]
rec_root = sys.argv[sys.argv.index('--root-in-records') + 1] if '--root-in-records' in sys.argv \
    else '/opt/data/private/SynFoC/code_1'
if os.path.exists(outp):
    sys.exit(f'STOP: {outp} exists')
ROOTS = ('r1_out', 'r2s0_out', 'r2s1_out', 'r2s2_out', 'r4_out', 'r5_1_out', 'r6_1_out', 'r7_out')
dones = {}
for p in glob.glob(os.path.join(root, '**', 'runs', '*', 'done.json'), recursive=True):
    q = p.replace('\\', '/')
    for r in ROOTS:
        k = q.find('/' + r + '/')
        if k >= 0:
            dones.setdefault(q[k + 1:-len('/done.json')], p)
inv = pd.read_csv(invp)
runs = []
pre = rec_root.rstrip('/') + '/'
for _, r in inv.sort_values('file').iterrows():
    rec = json.load(open(os.path.join(root, r.file)))
    run = str(rec['run']).replace('\\', '/')
    if not run.startswith(pre):
        sys.exit(f'STOP: {r.file}: run {run} not under {pre}')
    rel = run[len(pre):]
    if rel not in dones:
        sys.exit(f'STOP: {r.file}: no returned done.json for {rel}')
    dj = json.load(open(dones[rel]))
    if dj['ckpt_sha256'] != rec['ckpt_sha256']:
        sys.exit(f'STOP: {r.file}: record checkpoint differs from the run done.json')
    m = re.search(r'_seed(\d+)_', os.path.basename(r.file))
    seed = int(m.group(1))
    short = r.ret.split('_20')[0]
    table = r.file[:-5] + '.csv'
    if not os.path.exists(os.path.join(root, table)):
        sys.exit(f'STOP: {table} missing')
    runs.append(dict(id=f'{short}__{rec["tag"]}__{rec["ds"]}__seed{seed}', ret=short, tag=rec['tag'], ds=rec['ds'],
                     seed=seed, run=rel, ckpt_sha256=rec['ckpt_sha256'], arch=dj.get('arch', 'unet'), table=table))
ids = [x['id'] for x in runs]
if len(ids) != len(set(ids)):
    sys.exit('STOP: run ids are not unique')
pins = json.load(open(r7cfg))['pins']
cfg = dict(prereg='PREREG/PREREG_R7V2.md',
           step='R7-V2: exact AP inputs (EX, HE) of the returned IDRiD-test and e-ophtha-test tables',
           prep_out='r7_out/fundus', input_roots=list(ROOTS), channels=['EX', 'HE'],
           expected_test={'idrid': 27, 'eophtha': 40},
           pins={k: pins[k] for k in ('r1_core.py', 'r5_core.py', 'r6_core.py', 'r1_torch_s6.py', 'r1_config.json',
                                      'pack_s62h.py')},
           runs=runs)
with open(outp, 'x', newline='\n') as f:
    json.dump(cfg, f, indent=1)
print(f'[config] {outp}: {len(runs)} runs; by return {pd.Series([x["ret"] for x in runs]).value_counts().to_dict()}; '
      f'arch {pd.Series([x["arch"] for x in runs]).value_counts().to_dict()}')
