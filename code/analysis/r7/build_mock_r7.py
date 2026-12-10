#!/usr/bin/env python3
"""build_mock_r7.py -- SYNTHETIC fixture for the R7 dry run. Builds the package with build_r7_pkg.py (same file list
as the shipped zip, pins checked), then for the mock: replaces r1_config.json with the R1 mock's (128 px fundus) and
rewrites r7_config.json from the mock R1, stage 2, R5 and R6-1 outputs (prep-index pins, teacher checkpoint pins,
split counts, fundus side 128, seeds 0 and 1, new seed 3); fresh MANIFEST. The mocks are read only. NOT a finding.
USAGE: python -I -B build_mock_r7.py <server dir> <mock r1_config.json> <mock r1_out> <mock r2s2_out> <mock r5_1_out>
       <mock r6_1_out> <dir>"""
import collections
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys

srv, r1cfg, r1, s2, r5, r6, d = sys.argv[1:8]
if os.path.exists(d):
    sys.exit(f'STOP: {d} exists')
B = os.path.dirname(os.path.abspath(__file__))
pkg = os.path.join(d, 'pkg')
subprocess.run([sys.executable, '-I', '-B', os.path.join(B, 'build_r7_pkg.py'), srv, pkg], check=True)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


os.remove(os.path.join(pkg, 'MANIFEST.sha256'))
os.remove(os.path.join(pkg, 'r1_config.json'))
shutil.copyfile(r1cfg, os.path.join(pkg, 'r1_config.json'))
cp = os.path.join(pkg, 'r7_config.json')
cfg = json.load(open(cp))
cfg['step'] = 'SYNTHETIC dry-run config (mock inputs). NOT for the server.'
cfg['seeds'], cfg['seeds_new'] = [0, 1], [3]
cfg['pins']['r1_config.json'] = sha(r1cfg)
cfg['pins']['r6_fundus_prep_index'] = sha(os.path.join(r6, 'fundus', 'prep_index.csv'))
cfg['pins']['r6_mnms_prep_index'] = sha(os.path.join(r6, 'mnms', 'prep_index.csv'))
cnt = collections.Counter(f'{r["ds"]}_{r["split"]}' for r in csv.DictReader(open(os.path.join(r6, 'fundus', 'prep_index.csv'))))
cfg['expected_fundus'] = {k: cnt[k] for k in cfg['expected_fundus']}
cm = collections.Counter(f'{r["ds"]}_{r["split"]}' for r in csv.DictReader(open(os.path.join(r6, 'mnms', 'prep_index.csv'))))
cfg['expected_mnms_split'] = {k: cm[k] for k in cfg['expected_mnms_split']}
cfg['expected_pool'] = dict(idrid=cnt['idrid_train'], eophtha=cnt['eophtha_pool'], heimed=cnt['heimed_pool'],
                            mnms=cm['mnms_pool'])
cfg['expected_slices'] = dict(source_test=cm['mnms_source_test'], target_test=cm['mnms_target_test'])
cfg['r1_teacher_sha256'] = {str(s): json.load(open(os.path.join(r1, 'runs', f'teacher_seed{s}', 'done.json')))['ckpt_sha256']
                            for s in (0, 1)}
cfg['r5_mnms_teacher_sha256'] = {str(s): json.load(open(os.path.join(r5, 'mnms', 'runs', f'teacher_seed{s}',
                                                                    'done.json')))['ckpt_sha256'] for s in (0, 1)}
cfg['fundus_side'] = json.load(open(os.path.join(r6, 'fundus', 'prep_done.json')))['size']
cfg['expected_heimed_test_ex'] = json.load(open(os.path.join(r6, 'fundus', 'prep_done.json')))['heimed']['test']['n_with_ex']
json.dump(cfg, open(cp, 'w'), indent=1)
with open(os.path.join(pkg, 'MANIFEST.sha256'), 'x', newline='\n') as fh:
    for f in sorted(os.listdir(pkg)):
        if f != 'MANIFEST.sha256':
            fh.write(f'{sha(os.path.join(pkg, f))}  {f}\n')
print(f'[mock] {pkg}: SYNTHETIC config; fundus side {cfg["fundus_side"]}; counts {cfg["expected_pool"]}')
