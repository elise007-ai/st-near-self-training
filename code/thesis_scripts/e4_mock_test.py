'''e4_mock_test.py -- end-to-end test of the E4 package on a SYNTHETIC ISIC tree, with no GPU and no torch: prep, mock training and inference, pseudo-labels, scoring, packing and analyse_e4.py. Everything it makes is synthetic and never evidence. The shell scripts are not run here (no bash on this machine); DRY=1 and the smoke phase check them on the server.
USAGE: python -X utf8 e4_mock_test.py <new work dir> <e4_pkg dir>'''
import hashlib
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, '_lib')
sys.path.insert(0, LIB)
from PIL import Image  # noqa: E402

T, PKG = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
if os.path.exists(T) and os.listdir(T):
    sys.exit('STOP: work dir is not empty')
os.makedirs(T, exist_ok=True)
P, O, ROOT = (os.path.join(T, x) for x in ('pkg', 'e4_out', 'isic'))
shutil.copytree(PKG, P, ignore=shutil.ignore_patterns('MANIFEST.sha256', '__pycache__'))
names = sorted(f for f in os.listdir(P) if os.path.isfile(os.path.join(P, f)))
with open(os.path.join(P, 'MANIFEST.sha256'), 'w', newline=chr(10)) as fh:
    for n in names:
        fh.write('%s  %s' % (hashlib.sha256(open(os.path.join(P, n), 'rb').read()).hexdigest(), n) + chr(10))
ENV = dict(os.environ, PYTHONPATH=LIB, E4_PKG=P)
EV = dict(ENV, R1_SRC_DS='isic', R1_SRC_SPLIT='source_train', R1_VAL_DS='isic', R1_VAL_SPLIT='source_val',
          R1_VAL_LESIONS='MA', R1_POOL_DS='isic', R1_POOL_SPLIT='pool')
CFG, MCFG = os.path.join(P, 'e4_config.json'), os.path.join(P, 'e4_torch_config.json')
TR = os.path.join(HERE, 'e4_mock_trainer.py')
PY = lambda n: os.path.join(P, n)


def run(args, env=ENV):
    r = subprocess.run([sys.executable] + args, env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit('FAILED ' + ' '.join(args[:3]) + chr(10) + (r.stdout + r.stderr)[-3000:])
    return r.stdout


rng = np.random.default_rng(0)
yy, xx = np.mgrid[:80, :80]
k = 0
for dom, folder, n in (('melanoma', 'train', 40), ('melanoma', 'test', 30), ('seborrheic_keratosis', 'train', 30),
                       ('seborrheic_keratosis', 'test', 30), ('nevus', 'train', 220), ('nevus', 'test', 40)):
    for i in range(n):
        k += 1
        cy, cx, rad = (int(v) for v in (rng.integers(25, 55), rng.integers(25, 55), rng.integers(8, 20)))
        m = ((yy - cy) ** 2 + (xx - cx) ** 2) < rad * rad
        img = np.clip(rng.integers(60, 120, (80, 80, 3)) + m[..., None] * 80, 0, 255).astype(np.uint8)
        for sub, arr in (('image', img), ('mask', (m * 255).astype(np.uint8))):
            d = os.path.join(ROOT, dom, folder, sub)
            os.makedirs(d, exist_ok=True)
            Image.fromarray(arr).save(os.path.join(d, 'ISIC_%07d.png' % k))
print('synthetic ISIC tree: %d images' % k)

seeds = [0, 1, 2]
run([PY('e4_isic_prep.py'), O, ROOT, CFG, MCFG, '--workers', '2'])
for s in seeds:
    t = os.path.join(O, 'runs', 'teacher_seed%d' % s)
    dump = lambda tag, sp: os.path.join(O, 'dumps', 'prob', '%s_seed%d' % (tag, s), sp)
    run([TR, 'train', O, MCFG, '--mode', 'teacher', '--seed', str(s), '--run', t,
         '--ckpt', os.path.join(O, 'dumps', 'ckpt', 'teacher_seed%d.pt' % s)], EV)
    run([TR, 'infer', O, MCFG, '--run', t, '--ds', 'isic', '--split', 'pool', '--tag', 'teacher',
         '--metrics', os.path.join(O, 'metrics', 'teacher_seed%d_pool.csv' % s), '--dump', dump('teacher', 'pool')], EV)
    for sp in ('target_test', 'source_test'):
        run([TR, 'infer', O, MCFG, '--run', t, '--ds', 'isic', '--split', sp, '--tag', 'teacher', '--labelled',
             '--metrics', os.path.join(O, 'metrics', 'teacher_seed%d_%s.csv' % (s, sp)), '--dump', dump('teacher', sp)], EV)
    run([PY('e4_pseudo.py'), O, CFG, 'isic', 'pool', dump('teacher', 'pool'), str(s), '--arms', 'none,posonly,near',
         '--nch', '1', '--side', '256'])
    for a in ('none', 'near', 'posonly'):
        sr = os.path.join(O, 'runs', 'st-%s_seed%d' % (a, s))
        run([TR, 'train', O, MCFG, '--mode', 'student', '--seed', str(s), '--init-run', t,
             '--pseudo', os.path.join(O, 'dumps', 'pseudo', '%s_seed%d' % (a, s)), '--run', sr,
             '--ckpt', os.path.join(O, 'dumps', 'ckpt', 'st-%s_seed%d.pt' % (a, s))], EV)
        for sp in ('target_test', 'source_test'):
            run([TR, 'infer', O, MCFG, '--run', sr, '--ds', 'isic', '--split', sp, '--tag', 'st-' + a, '--labelled',
                 '--metrics', os.path.join(O, 'metrics', 'st-%s_seed%d_%s.csv' % (a, s, sp)), '--dump', dump('st-' + a, sp)], EV)
    print('seed %d done' % s)

run([PY('e4_isic_score.py'), O, CFG, '0,1,2'])
shutil.copy(CFG, os.path.join(O, 'e4_config_used.json'))
shutil.copy(PY('MANIFEST.sha256'), os.path.join(O, 'package_MANIFEST.sha256'))
print(run([PY('pack_s62h.py'), O, os.path.join(T, 'e4_return'), '18']))
out = run([PY('analyse_e4.py'), O, os.path.join(T, 'adjudication'), P])
print(chr(10).join(out.splitlines()[-45:]))
print('SYNTHETIC end-to-end test finished: analyse_e4.py exited 0')
