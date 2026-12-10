"""test_r7_mech.py -- SYNTHETIC CPU checks of server/r7/r7_mech.py.
USAGE: python -I test_r7_mech.py <server/r7> <server/r6_1> <empty scratch dir>"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

r7, r61, scratch = sys.argv[1:4]
sys.path.insert(0, r61)
import r1_core as C  # noqa: E402

fails = []


def check(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"}  {name} {info}')
    if not cond:
        fails.append(name)


EX = C.LESIONS.index('EX')
os.makedirs(scratch, exist_ok=False)
shim = os.path.join(scratch, 'shim')
os.makedirs(shim)
open(os.path.join(shim, 'r1_core.py'), 'wb').write(open(os.path.join(r61, 'r1_core.py'), 'rb').read())
open(os.path.join(shim, 'r7_mech.py'), 'wb').write(open(os.path.join(r7, 'r7_mech.py'), 'rb').read())
out = os.path.join(scratch, 'fundus')
ld = os.path.join(C.prep_dir(out, 'prep', 'heimed', 'test'), 'lab')
os.makedirs(ld)
stems = ['a', 'b']
gt_a = np.zeros((64, 64), bool)
gt_a[5:8, 5:8] = True          # small component, 9 px
gt_a[30:40, 30:40] = True      # large component, 100 px
labs = {'a': gt_a.astype(np.uint8) << EX, 'b': np.zeros((64, 64), np.uint8)}
labs['a'][0, 0] |= 1           # an MA pixel: must not count as exudate
for st in stems:
    C.write_png_x(os.path.join(ld, st + '.png'), labs[st])
pd.DataFrame(dict(stem=stems, ds='heimed', split='test')).to_csv(os.path.join(out, 'prep_index.csv'), index=False)
rng = np.random.default_rng(3)
dirs = {0: ['hd_teacher', 'hd_st-none', 'hd_st-near', 'heimed_st-rand'],
        3: ['teacher', 'heimed_st-none', 'heimed_st-near', 'heimed_st-rand']}
qs = {}
for s, names in dirs.items():
    for nm in names:
        d = os.path.join(out, 'dumps', 'prob', f'{nm}_seed{s}', 'heimed_test')
        os.makedirs(d)
        for st in stems:
            q = rng.integers(0, 256, (64, 64, 4)).astype(np.uint8)
            qs[(nm, s, st)] = q
            C.write_png_x(os.path.join(d, st + '.png'), q)
cfg = os.path.join(scratch, 'cfg.json')
json.dump(dict(expected_fundus=dict(heimed_test=2)), open(cfg, 'w'))
cmd = [sys.executable, '-I', os.path.join(shim, 'r7_mech.py'), out, cfg, '0', '3']
p = subprocess.run(cmd, capture_output=True, text=True)
print(p.stdout.strip(), p.stderr.strip())
check('r7_mech.py runs', p.returncode == 0)
df = pd.read_csv(os.path.join(out, 'mech_hist_r7.csv'))
check('rows = 2 seeds x 4 arms x 2 images x 4 regions', len(df) == 64, len(df))
hcols = [f'h{i}' for i in range(256)]
check('n_px equals histogram sum', bool((df[hcols].sum(1) == df.n_px).all()))
a0 = df[(df.arm == 'teacher') & (df.seed == 0) & (df.stem == 'a')].set_index('region')
check('ex_small = 9 px', a0.loc['ex_small', 'n_px'] == 9)
check('ex_large = 100 px', a0.loc['ex_large', 'n_px'] == 100)
near = (~gt_a) & (ndi.distance_transform_edt(~gt_a) <= 8)
check('bg_near = direct count', a0.loc['bg_near', 'n_px'] == int(near.sum()), int(near.sum()))
check('regions cover the image', int(a0.n_px.sum()) == 64 * 64)
b0 = df[(df.arm == 'st-rand') & (df.seed == 3) & (df.stem == 'b')].set_index('region')
check('no-exudate image: all bg_far', b0.loc['bg_far', 'n_px'] == 4096 and b0.n_px.sum() == 4096)
check('has_ex flags', set(df[df.stem == 'a'].has_ex) == {1} and set(df[df.stem == 'b'].has_ex) == {0})
# histogram content and a recall recomputation (q >= 128) against the maps
ok = True
for (arm, nm_idx) in (('teacher', 0), ('st-near', 2)):
    for s in (0, 3):
        q = qs[(dirs[s][nm_idx], s, 'a')][..., EX]
        r = df[(df.arm == arm) & (df.seed == s) & (df.stem == 'a') & (df.region == 'ex_large')].iloc[0]
        want = np.bincount(q[30:40, 30:40].ravel(), minlength=256)
        ok &= bool(np.array_equal(r[hcols].to_numpy(int), want))
        rec_h = r[hcols].to_numpy(int)[128:].sum() / r.n_px
        ok &= abs(rec_h - (q[30:40, 30:40] >= 128).mean()) < 1e-12
check('histograms and recall at q >= 128 match the maps (old and new seed folders)', ok)
p2 = subprocess.run(cmd, capture_output=True, text=True)
check('rerun skips (done)', p2.returncode == 0 and 'skip' in p2.stdout)
print(f'\nSYNTHETIC: {"ALL PASS" if not fails else "FAILED: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)
