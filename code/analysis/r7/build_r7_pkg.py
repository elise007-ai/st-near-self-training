#!/usr/bin/env python3
"""build_r7_pkg.py -- assembles the R7 server package folder <dst> from server/r7 (written for R7) and the inherited,
pinned files (copied byte-equal and checked against r7_config.json's pins). Writes MANIFEST.sha256 last. The same file
list serves the mock dry run (build_mock_r7.py) and the shipped zip.
USAGE: python -I -B build_r7_pkg.py <server dir> <dst>"""
import hashlib
import json
import os
import shutil
import sys

srv, dst = sys.argv[1:3]
if os.path.exists(dst):
    sys.exit(f'STOP: {dst} exists')
R7 = ('run_r7.sh', 'r7_config.json', 'r7_mt.py', 'r7_selftest.py', 'r1_torch_s7.py', 'r7_core.py', 'r7_pseudo.py',
      'r7_gt.py', 'r7_prep.py', 'r7_identity.py', 'r7_mnms_score.py', 'r7_teacher_gate.py', 'r7_mech.py', 'README_r7.md')
INHERITED = {  # file -> source folder under server/
    'r1_core.py': 'r6_1', 'r5_core.py': 'r6_1', 'r6_core.py': 'r6_1', 'r6_pseudo.py': 'r6_1', 'pack_s62h.py': 'r6_1',
    'r1_torch_s6.py': 'r6_1', 'metric_family.py': 'r6_1', 'r1_config.json': 'r6_1', 'r2s3_torch_config.json': 'r6_1',
    'r4_core.py': 'r5_1'}


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


pins = json.load(open(os.path.join(srv, 'r7', 'r7_config.json')))['pins']
os.makedirs(dst)
for f in R7:
    shutil.copyfile(os.path.join(srv, 'r7', f), os.path.join(dst, f))
for f, d in INHERITED.items():
    src = os.path.join(srv, d, f)
    if f in pins and sha(src) != pins[f]:
        sys.exit(f'STOP: {src} does not match its pin')
    if f not in pins:
        sys.exit(f'STOP: inherited {f} has no pin in r7_config.json')
    shutil.copyfile(src, os.path.join(dst, f))
with open(os.path.join(dst, 'MANIFEST.sha256'), 'x', newline='\n') as fh:
    for f in sorted(os.listdir(dst)):
        if f != 'MANIFEST.sha256':
            fh.write(f'{sha(os.path.join(dst, f))}  {f}\n')
print(f'[pkg] {dst}: {len(R7)} R7 files, {len(INHERITED)} inherited (pins checked); MANIFEST written')
