#!/usr/bin/env python3
"""inventory_ap_tables.py -- scoping only (no analysis). Lists every returned inference record (metrics/*.json) on
IDRiD test and e-ophtha test across the extracted returns: return, tag, seed, the run path and checkpoint sha256 it
names, the run's trainer (from the run's done.json in the same return, if present), and whether its per-image table
has an AP column. Writes a CSV and prints a summary per return and dataset.
USAGE: python -I -B inventory_ap_tables.py <RETURNS dir> <out csv>"""
import glob
import json
import os
import sys

import pandas as pd

root, outp = sys.argv[1:3]
rows = []
for js in glob.glob(os.path.join(root, '**', 'metrics', '*.json'), recursive=True):
    try:
        d = json.load(open(js))
    except Exception:  # noqa: BLE001
        continue
    if not isinstance(d, dict) or d.get('split') != 'test' or d.get('ds') not in ('idrid', 'eophtha'):
        continue
    rel = os.path.relpath(js, root).replace('\\', '/')
    ret = rel.split('/')[0]
    csvp = js[:-5] + '.csv'
    has_ap = False
    if os.path.exists(csvp):
        has_ap = 'ap' in pd.read_csv(csvp, nrows=1).columns
    rows.append(dict(ret=ret, file=rel, ds=d['ds'], tag=d.get('tag'), seed=d.get('seed'),
                     run=str(d.get('run', '')).replace('\\', '/'), ckpt=str(d.get('ckpt_sha256', ''))[:12],
                     has_ap=has_ap))
T = pd.DataFrame(rows).sort_values(['ret', 'ds', 'tag', 'file'])
T.to_csv(outp, index=False)
pd.set_option('display.width', 220)
pd.set_option('display.max_rows', 400)
print(T.groupby(['ret', 'ds']).agg(n=('file', 'size'), tags=('tag', lambda x: ','.join(sorted(set(map(str, x))))))
      .to_string())
print('\ndistinct checkpoints:', T.ckpt.nunique(), '| tables with AP:', int(T.has_ap.sum()), 'of', len(T))
print('run roots:', sorted({r.split('/code_1/')[1].split('/')[0] for r in T.run if '/code_1/' in r}))
