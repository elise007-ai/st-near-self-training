#!/usr/bin/env python3
"""check_predict_identity.py -- scoping only. For every trainer copy in server/*/r1_torch*.py, extracts the source of
the functions and classes the R7-V2 inference path uses (predict, autocast, block, UNet, DeepLab, make_net, load_ckpt)
and normalisation in r1_core (normalise, read_png, load_set), and compares each with the pinned R6 trainer
(server/r6_1/r1_torch_s6.py) and the pinned r1_core. Prints one row per file and the names that differ.
USAGE: python -I -B check_predict_identity.py <server dir>"""
import ast
import glob
import hashlib
import os
import sys

srv = sys.argv[1]
NAMES_T = ('predict', 'autocast', 'block', 'UNet', 'DeepLab', 'make_net', 'load_ckpt')
NAMES_C = ('normalise', 'read_png', 'load_set', 'prep_dir')


def defs(path, names):
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            out[n.name] = hashlib.sha256(ast.get_source_segment(src, n).encode()).hexdigest()[:10]
    return out


ref_t = defs(os.path.join(srv, 'r6_1', 'r1_torch_s6.py'), NAMES_T)
ref_c = defs(os.path.join(srv, 'r6_1', 'r1_core.py'), NAMES_C)
print('reference r1_torch_s6:', ref_t)
print('reference r1_core:', ref_c)
for p in sorted(glob.glob(os.path.join(srv, '*', 'r1_torch*.py'))):
    d = defs(p, NAMES_T)
    diff = [k for k in d if k in ref_t and d[k] != ref_t[k]]
    print(f'{os.path.relpath(p, srv):40s} has {sorted(d)} differs {diff}')
for p in sorted(glob.glob(os.path.join(srv, '*', 'r1_core.py'))):
    d = defs(p, NAMES_C)
    diff = [k for k in d if k in ref_c and d[k] != ref_c[k]]
    print(f'{os.path.relpath(p, srv):40s} differs {diff}')
