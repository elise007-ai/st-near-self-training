#!/usr/bin/env python3
"""scope_runs.py -- scoping only (no analysis). For every IDRiD-test / e-ophtha-test inference record in the returns
(the R7-V2 inventory), finds the run's done.json in some returned folder (by the run path relative to code_1), and
reports: the run root, the architecture (done.json 'arch', default unet), the config sha256 the run was trained with
(done.json 'config_sha256'), whether the record's checkpoint sha256 equals the done.json's, and the seeds per tag.
USAGE: python -I -B scope_runs.py <RETURNS dir> <inventory csv> <pinned r1_config sha256>"""
import glob
import json
import os
import sys

import pandas as pd

root, invp, pin_cfg = sys.argv[1:4]
inv = pd.read_csv(invp)
# index of every returned done.json by its path relative to the run root (e.g. r1_out/runs/teacher_seed0)
dones = {}
for p in glob.glob(os.path.join(root, '**', 'runs', '*', 'done.json'), recursive=True):
    q = p.replace('\\', '/')
    for r in ('r1_out', 'r2s0_out', 'r2s1_out', 'r2s2_out', 'r4_out', 'r5_1_out', 'r6_1_out', 'r7_out'):
        k = q.find('/' + r + '/')
        if k >= 0:
            dones.setdefault(q[k + 1:-len('/done.json')], q)
rows = []
for _, r in inv.iterrows():
    rel = r.run.split('/code_1/')[1] if '/code_1/' in r.run else r.run
    dp = dones.get(rel)
    d = json.load(open(dp)) if dp else {}
    rows.append(dict(ret=r.ret, ds=r.ds, tag=r.tag, seed=r.seed, rel=rel, have_done=bool(dp),
                     arch=d.get('arch', 'unet') if dp else None,
                     cfg_ok=(d.get('config_sha256') == pin_cfg) if dp and d.get('config_sha256') else None,
                     cfg=str(d.get('config_sha256', ''))[:12] if dp else None,
                     ckpt_match=(str(d.get('ckpt_sha256', ''))[:12] == r.ckpt) if dp else None))
T = pd.DataFrame(rows)
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 300)
print('records', len(T), '| done.json found', int(T.have_done.sum()), '| ckpt matches record', int((T.ckpt_match == True).sum()))
print('\narch:', T.arch.value_counts(dropna=False).to_dict())
print('config sha (first 12) of the runs:', T.cfg.value_counts(dropna=False).to_dict())
print('\nnot found / mismatched:')
print(T[(~T.have_done) | (T.ckpt_match == False)].to_string(index=False))
print('\nseeds per (ret, ds, tag):')
print(T.groupby(['ret', 'ds', 'tag']).seed.apply(lambda x: sorted(set(x))).to_string())
