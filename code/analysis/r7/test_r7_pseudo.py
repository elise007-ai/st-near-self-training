"""test_r7_pseudo.py -- SYNTHETIC CPU checks of server/r7/r7_core.py and r7_pseudo.py (st-rand, radius arms).
USAGE: python -I test_r7_pseudo.py <server/r7> <server/r6_1> <empty scratch dir>"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

r7, r61, scratch = sys.argv[1:4]
sys.path.insert(0, r7)
sys.path.insert(1, r61)
import r1_core as C  # noqa: E402
import r5_core as N  # noqa: E402
import r7_core as R  # noqa: E402

fails = []


def check(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"}  {name} {info}')
    if not cond:
        fails.append(name)


rng = np.random.default_rng(0)


def synth(h=96, w=96):
    q = (rng.random((h, w, 4)) * 100).astype(np.uint8)  # all low
    for c in range(3):  # channel 3 has no positives
        for _ in range(4):
            y, x = rng.integers(5, h - 5, 2)
            q[y - 2:y + 3, x - 2:x + 3, c] = 200
    return q


q = synth()
r = 8.0
lab, info = R.build_rand(q, r, 'heimed', 0, 'img001')
near = N.build_near(q, r)
for c in range(4):
    kept_r, ign_r = C.bit(lab, c), C.bit(lab, c + 4)
    kept_n, ign_n = C.bit(near, c), C.bit(near, c + 4)
    d = N.dist_to_pos(q[..., c])
    k, short = info[c]
    check(f'ch{c} label equals st-near label', np.array_equal(kept_r, kept_n))
    check(f'ch{c} k equals st-near ignore count', k == int(ign_n.sum()), f'k={k}')
    check(f'ch{c} ignored count = k - shortfall', int(ign_r.sum()) == k - short)
    if d is not None and ign_r.any():
        check(f'ch{c} ignored pixels all low and farther than R',
              bool((q[..., c][ign_r] < 128).all() and (d[ign_r] > r).all()))
    check(f'ch{c} no overlap label/ignore', not (kept_r & ign_r).any())
check('channel without positives: nothing ignored', info[3] == (0, 0) and not C.bit(lab, 7).any())

lab2, _ = R.build_rand(q, r, 'heimed', 0, 'img001')
check('deterministic for same pool/seed/stem', np.array_equal(lab, lab2))
lab3, _ = R.build_rand(q, r, 'heimed', 1, 'img001')
check('different seed -> different placement', not np.array_equal(lab, lab3))
lab4, _ = R.build_rand(q, r, 'heimed', 0, 'img002')
check('different stem -> different placement', not np.array_equal(lab, lab4))
want = int.from_bytes(hashlib.sha256(b'12345:heimed:0:img001:2').digest()[:8], 'big')
check('seed rule = sha256 first 8 bytes big-endian', R.rand_seed('heimed', 0, 'img001', 2) == want)

# shortfall: block 1..18 in a 20 x 20 image, R = 1: the 72 edge pixels are at distance 1 (ignored by st-near, k = 72);
# only the 4 corners are farther than R (distance sqrt 2), so the shortfall must be 72 - 4 = 68
qs = np.zeros((20, 20, 4), np.uint8)
qs[1:19, 1:19, 0] = 200
_, inf_s = R.build_rand(qs, 1.0, 'x', 0, 's')
k, short = inf_s[0]
check('shortfall recorded when candidates < k', k == 72 and short == 68, f'k={k} short={short}')

# end-to-end r7_pseudo.py on a mock pool
os.makedirs(scratch, exist_ok=False)
out = os.path.join(scratch, 'out')
tdir = os.path.join(scratch, 'teacher')
labdir = C.prep_dir(out, 'prep', 'heimed', 'pool')
os.makedirs(os.path.join(labdir, 'lab'))
os.makedirs(tdir)
stems = [f'im{i:02d}' for i in range(3)]
for st in stems:
    qq = synth()
    C.write_png_x(os.path.join(tdir, st + '.png'), qq)
    gt = np.zeros(qq.shape[:2], np.uint8)
    gt[qq[..., 0] >= 128] |= 1
    C.write_png_x(os.path.join(labdir, 'lab', st + '.png'), gt)
pd.DataFrame(dict(stem=stems, ds='heimed', split='pool')).to_csv(os.path.join(out, 'prep_index.csv'), index=False)
cfg = os.path.join(scratch, 'cfg.json')
json.dump(dict(f_star='1/128', expected_pool=dict(heimed=3), n_check=2), open(cfg, 'w'))
env = dict(os.environ)
cmd = [sys.executable, '-I', os.path.join(r7, 'r7_pseudo.py'), out, cfg, 'heimed', 'heimed', 'pool', tdir, '3',
       '--arms', 'rand,near64,near32,posonly', '--nch', '1', '--side', '1024']
# r7_pseudo imports r1_core/r5_core/r4_core from its own folder on the server; here they come from server/r6_1, r5_1
shim = os.path.join(scratch, 'shim')
os.makedirs(shim)
for f in ('r1_core.py', 'r5_core.py'):
    open(os.path.join(shim, f), 'wb').write(open(os.path.join(r61, f), 'rb').read())
open(os.path.join(shim, 'r4_core.py'), 'wb').write(open(os.path.join(os.path.dirname(r61), 'r5_1', 'r4_core.py'), 'rb').read())
for f in ('r7_core.py', 'r7_pseudo.py'):
    open(os.path.join(shim, f), 'wb').write(open(os.path.join(r7, f), 'rb').read())
cmd[2] = os.path.join(shim, 'r7_pseudo.py')
p = subprocess.run(cmd, capture_output=True, text=True, env=env)
print(p.stdout.strip(), p.stderr.strip())
check('r7_pseudo.py runs', p.returncode == 0)
done = json.load(open(os.path.join(out, 'pseudo_done_r7_heimed_seed3.json')))
check('R* = 8 px at side 1024', done['r_star'] == 8.0)
check('radius arms 16 and 32 px', done['r_radius_arms'] == dict(near64=16.0, near32=32.0))
for st in stems:
    qq = C.read_png(os.path.join(tdir, st + '.png'))
    want_r, _ = R.build_rand(qq, 8.0, 'heimed', 3, st)
    got_r = C.read_png(os.path.join(out, 'dumps', 'pseudo', f'heimed_rand_seed3', st + '.png'))
    check(f'{st} rand dump recomputes', np.array_equal(want_r, got_r))
    got_n = C.read_png(os.path.join(out, 'dumps', 'pseudo', f'heimed_near32_seed3', st + '.png'))
    check(f'{st} near32 dump = build_near(R=32)', np.array_equal(got_n, N.build_near(qq, 32.0)))
    got_p = C.read_png(os.path.join(out, 'dumps', 'pseudo', f'heimed_posonly_seed3', st + '.png'))
    want_p = C.encode_pseudo([qq[..., i] >= 128 for i in range(4)], [qq[..., i] < 128 for i in range(4)])
    check(f'{st} posonly dump = label q>=128, ignore q<128', np.array_equal(got_p, want_p))
p2 = subprocess.run(cmd, capture_output=True, text=True, env=env)
check('rerun skips (done)', p2.returncode == 0 and 'skip' in p2.stdout)
kc = pd.read_csv(os.path.join(out, 'rand_counts_r7_heimed_seed3.csv'))
check('rand_counts has one row per image (nch 1)', len(kc) == 3)

print(f'\nSYNTHETIC: {"ALL PASS" if not fails else "FAILED: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)
