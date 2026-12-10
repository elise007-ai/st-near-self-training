#!/usr/bin/env python3
"""build_r7v_pkg.py -- assembles the R7-V server package folder <dst>: server/r7v files (written for R7-V), the given
config as r7v_config.json, and the inherited pinned files (copied byte-equal from server/r6_1 and checked against
the config's pins). MANIFEST.sha256 last. Serves both the mock dry run and the shipped zip.
USAGE: python -I -B build_r7v_pkg.py <server dir> <config json> <dst>"""
import hashlib
import json
import os
import shutil
import sys

srv, cfgp, dst = sys.argv[1:4]
if os.path.exists(dst):
    sys.exit(f'STOP: {dst} exists')
OWN = ('run_r7v.sh', 'r7v_fine.py', 'r7v_imports.py', 'README_r7v.md')
INHERITED = ('r1_core.py', 'r5_core.py', 'r6_core.py', 'r1_torch_s6.py', 'r1_config.json', 'pack_s62h.py')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


pins = json.load(open(cfgp))['pins']
os.makedirs(dst)
for f in OWN:
    shutil.copyfile(os.path.join(srv, 'r7v', f), os.path.join(dst, f))
shutil.copyfile(cfgp, os.path.join(dst, 'r7v_config.json'))
for f in INHERITED:
    s = os.path.join(srv, 'r6_1', f)
    if sha(s) != pins[f]:
        sys.exit(f'STOP: {s} does not match its pin')
    shutil.copyfile(s, os.path.join(dst, f))
with open(os.path.join(dst, 'MANIFEST.sha256'), 'x', newline='\n') as fh:
    for f in sorted(os.listdir(dst)):
        if f != 'MANIFEST.sha256':
            fh.write(f'{sha(os.path.join(dst, f))}  {f}\n')
print(f'[pkg] {dst}: {len(OWN)} R7-V files, config, {len(INHERITED)} inherited (pins checked); MANIFEST written')
