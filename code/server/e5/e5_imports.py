#!/usr/bin/env python3
"""r7v_imports.py -- import closure check of a package folder (no torch needed). Every top-level module imported by
any .py in the folder must be in the standard library, in the allowed third-party list, or a .py file in the folder.
Added after the first R7-V server run stopped on a missing r5_core.py (D-72): the SYNTHETIC test mode never imports
the trainer, so the dry run could not see it.
USAGE: python3 r7v_imports.py <package dir>"""
import ast
import os
import sys

THIRD = {'numpy', 'scipy', 'PIL', 'pandas', 'torch', 'torchvision'}
d = sys.argv[1]
local = {f[:-3] for f in os.listdir(d) if f.endswith('.py')}
std = set(getattr(sys, 'stdlib_module_names', ()))
missing = []
for f in sorted(os.listdir(d)):
    if not f.endswith('.py'):
        continue
    tree = ast.parse(open(os.path.join(d, f), encoding='utf-8').read(), f)
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name.split('.')[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module.split('.')[0]]
        for n in names:
            if n not in local and n not in THIRD and n not in std:
                missing.append(f'{f} imports {n}')
if missing:
    sys.exit('STOP: package import closure: ' + '; '.join(sorted(set(missing))))
print(f'[imports] {len(local)} package modules; every import resolves to the package, the standard library or '
      f'{sorted(THIRD)}')
