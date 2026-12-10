"""test_r7_gt.py -- SYNTHETIC CPU checks of server/r7/r7_gt.py on a mock pool.
USAGE: python -I test_r7_gt.py <server/r7> <server/r6_1> <empty scratch dir>"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

r7, r61, scratch = sys.argv[1:4]
sys.path.insert(0, r61)
import r1_core as C  # noqa: E402

fails = []


def check(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"}  {name} {info}')
    if not cond:
        fails.append(name)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


os.makedirs(scratch, exist_ok=False)
shim = os.path.join(scratch, 'shim')
os.makedirs(shim)
open(os.path.join(shim, 'r1_core.py'), 'wb').write(open(os.path.join(r61, 'r1_core.py'), 'rb').read())
open(os.path.join(shim, 'r7_gt.py'), 'wb').write(open(os.path.join(r7, 'r7_gt.py'), 'rb').read())
cfg = os.path.join(scratch, 'cfg.json')
json.dump(dict(expected_pool=dict(heimed=3, bad=1)), open(cfg, 'w'))
rng = np.random.default_rng(1)


def mock(out, ds, n, bad=False):
    d = C.prep_dir(out, 'prep', ds, 'pool')
    os.makedirs(os.path.join(d, 'lab'))
    stems = [f'{ds}{i:02d}' for i in range(n)]
    for st in stems:
        lab = np.zeros((32, 32), np.uint8)
        lab[rng.random((32, 32)) < 0.05] |= 1 << C.LESIONS.index('EX')
        if bad:
            lab[0, 0] |= 1 << 6
        C.write_png_x(os.path.join(d, 'lab', st + '.png'), lab)
    return stems


out = os.path.join(scratch, 'out')
stems = mock(out, 'heimed', 3)
mock(out, 'bad', 1, bad=True)
idx = pd.concat([pd.DataFrame(dict(stem=stems, ds='heimed', split='pool')),
                 pd.DataFrame(dict(stem=['bad00'], ds='bad', split='pool'))])
idx.to_csv(os.path.join(out, 'prep_index.csv'), index=False)
cmd = [sys.executable, '-I', os.path.join(shim, 'r7_gt.py'), out, cfg, 'heimed', 'heimed', 'pool']
p = subprocess.run(cmd, capture_output=True, text=True)
print(p.stdout.strip(), p.stderr.strip())
check('r7_gt.py runs', p.returncode == 0)
src = os.path.join(C.prep_dir(out, 'prep', 'heimed', 'pool'), 'lab')
dst = os.path.join(out, 'dumps', 'pseudo', 'heimed_gt')
check('every label copied byte-equal', all(sha(os.path.join(src, s + '.png')) == sha(os.path.join(dst, s + '.png'))
                                           for s in stems))
done = json.load(open(os.path.join(out, 'gt_done_r7_heimed.json')))
others = [l for l in C.LESIONS if l != 'EX']
check('unannotated channels listed (all but EX)', done['unannotated_channels'] == others, done['unannotated_channels'])
check('EX positives counted', done['positive_pixels']['EX'] > 0 and done['images_with_channel']['EX'] == 3)
lab = C.read_png(os.path.join(dst, stems[0] + '.png'))
t, v = C.targets(lab)
check('trainer decodes: no pixel ignored', bool((v == 1).all()))
p2 = subprocess.run(cmd, capture_output=True, text=True)
check('rerun skips (done)', p2.returncode == 0 and 'skip' in p2.stdout)
p3 = subprocess.run([sys.executable, '-I', os.path.join(shim, 'r7_gt.py'), out, cfg, 'bad', 'bad', 'pool'],
                    capture_output=True, text=True)
check('label with ignore bits stops', p3.returncode != 0 and 'ignore bits' in p3.stderr, p3.stderr.strip())

print(f'\nSYNTHETIC: {"ALL PASS" if not fails else "FAILED: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)
