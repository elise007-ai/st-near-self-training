#!/usr/bin/env python3
"""build_r7v2_pkg.py -- assembles the R7-V2 server package folder <dst>: server/r7v2 files (written for R7-V2), the
import check from server/r7v, the given config as r7v2_config.json, and the inherited pinned files (copied byte-equal
from server/r6_1 and checked against the config's pins). MANIFEST.sha256 last. Serves both the mock dry run and the
shipped zip.
USAGE: python -I -B build_r7v2_pkg.py <server dir> <config json> <dst>"""
import hashlib
import json
import os
import shutil
import sys

srv, cfgp, dst = sys.argv[1:4]
if os.path.exists(dst):
    sys.exit(f'STOP: {dst} exists')
OWN = (('r7v2', 'run_r7v2.sh'), ('r7v2', 'r7v2_fine.py'), ('r7v2', 'README_r7v2.md'), ('r7v', 'r7v_imports.py'))
INHERITED = ('r1_core.py', 'r5_core.py', 'r6_core.py', 'r1_torch_s6.py', 'r1_config.json', 'pack_s62h.py')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


pins = json.load(open(cfgp))['pins']
os.makedirs(dst)
for d, f in OWN:
    shutil.copyfile(os.path.join(srv, d, f), os.path.join(dst, f))
shutil.copyfile(cfgp, os.path.join(dst, 'r7v2_config.json'))
for f in INHERITED:
    s = os.path.join(srv, 'r6_1', f)
    if sha(s) != pins[f]:
        sys.exit(f'STOP: {s} does not match its pin')
    shutil.copyfile(s, os.path.join(dst, f))
with open(os.path.join(dst, 'MANIFEST.sha256'), 'x', newline='\n') as fh:
    for f in sorted(os.listdir(dst)):
        if f != 'MANIFEST.sha256':
            fh.write(f'{sha(os.path.join(dst, f))}  {f}\n')
print(f'[pkg] {dst}: {len(OWN)} R7-V2 files, config, {len(INHERITED)} inherited (pins checked); MANIFEST written')
