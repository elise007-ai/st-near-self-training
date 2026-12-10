#!/usr/bin/env python3
"""Mock test of SERVER/e5_pkg on this CPU machine: runs e5_fine.py end to end against a synthetic HEI-MED-shaped
prepared folder and a synthetic pinned run, with E5_TEST=1, and checks what the package must guarantee.

Synthetic outputs are never evidence. What is tested:
  1. e5_fine.py writes the npz and json a run must produce, and skips a finished run.
  2. It stops when the checkpoint hash does not match its pin (the first gate of PREREG_E5 section 4).
  3. The compact counts reproduce ap_exact to 1e-12, as the script asserts on the server.
  4. The gate-4 column n_distinct_top is written and counts what it claims.
  5. The gate-4 comparison itself: a float16-output model yields no more distinct values above 0.999 than a float32
     one, and the float32 one exceeds the 892 ceiling. This is the check the whole experiment rests on, so it is
     tested here with both precisions rather than taken on trust.
  6. Every package file compiles and the MANIFEST covers them.
USAGE: python -I -B CODE/e5_mock_test.py     (-B so importing from the package leaves no __pycache__ in it)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'SERVER', 'e5_pkg')
sys.path.insert(0, os.path.join(ROOT, 'CODE', '_lib'))
import numpy as np

OK = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    OK.append(bool(cond))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---- 5. the premise of the experiment, tested directly on both precisions
def attainable(dtype):
    """How many probabilities sigmoid(float32(h)) can take in [0.999, 1] over the positive grid of `dtype`."""
    if dtype == np.float16:
        bits = np.arange(0, 0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)
    else:
        # a representative float32 sweep of the logit range that maps into [0.999, 1]
        bits = np.linspace(6.9, 30.0, 4_000_000, dtype=np.float32)
    h = bits[np.isfinite(bits)]
    p = (1.0 / (1.0 + np.exp(-h.astype(np.float64)))).astype(np.float32)
    return int(np.unique(p[p >= 0.999]).size)


n16, n32 = attainable(np.float16), attainable(np.float32)
print('attainable probabilities in [0.999, 1]: float16 output %d, float32 output %d' % (n16, n32))
check(n16 == 892, 'the float16 ceiling is the 892 of ledger C3-118 (got %d)' % n16)
check(n32 > 2 * n16, 'a float32 forward pass can express more than twice as many values there (%d)' % n32)

# ---- 6. every package file compiles, and the MANIFEST covers them
names = sorted(n for n in os.listdir(PKG)
               if n != 'MANIFEST.sha256' and os.path.isfile(os.path.join(PKG, n)))
man = {}
for line in open(os.path.join(PKG, 'MANIFEST.sha256'), encoding='utf-8'):
    h, n = line.split()
    man[n] = h
check(set(man) == set(names), 'MANIFEST covers exactly the %d package files' % len(names))
check(all(man[n] == sha(os.path.join(PKG, n)) for n in names), 'every MANIFEST hash matches its file')
for n in names:
    if n.endswith('.py'):
        src = open(os.path.join(PKG, n), 'rb').read()
        try:
            compile(src.decode('utf-8'), n, 'exec')
        except SyntaxError as e:
            check(False, '%s compiles (%s)' % (n, e))
        else:
            check(True, '%s compiles' % n)
check(all(b'\r\n' not in open(os.path.join(PKG, n), 'rb').read() for n in names), 'every file has LF endings')
cfg = json.load(open(os.path.join(PKG, 'e5_config.json'), encoding='utf-8'))
check(len(cfg['runs']) == 40 and cfg['fp16_top_ceiling'] == 892 and cfg['top'] == 0.999,
      '40 runs pinned, gate constants carried (ceiling %d, top %.3f)' % (cfg['fp16_top_ceiling'], cfg['top']))
check(sha(os.path.join(ROOT, 'PREREG', 'PREREG_E5.md')) in cfg['prereg'],
      'the config names the locked pre-registration by its current hash')

# ---- 1 to 4. e5_fine.py end to end on a synthetic prepared folder and a synthetic pinned run
from PIL import Image  # noqa: E402

N_IMG, SIDE = 6, 96
tmp = tempfile.mkdtemp(prefix='e5mock_')
try:
    prep = os.path.join(tmp, 'prep')
    d = os.path.join(prep, 'dumps', 'prep', 'heimed_test')
    os.makedirs(os.path.join(d, 'img'))
    os.makedirs(os.path.join(d, 'lab'))
    rng = np.random.default_rng(7)
    stems = ['m%02d' % i for i in range(N_IMG)]
    with open(os.path.join(prep, 'prep_index.csv'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('ds,split,stem\n')
        for s in stems:
            f.write('heimed,test,%s\n' % s)
    for i, s in enumerate(stems):
        Image.fromarray(rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8)).save(
            os.path.join(d, 'img', s + '.png'))
        lab = np.zeros((SIDE, SIDE), np.uint8)
        if i:                                   # the first image holds no exudate, so the skip path is exercised
            lab[10:10 + 6 * i, 10:26] |= 1 << 2   # EX is bit 2 of the packed label
        Image.fromarray(lab).save(os.path.join(d, 'lab', s + '.png'))

    run = os.path.join(tmp, 'run')
    os.makedirs(run)
    ck = os.path.join(run, 'ckpt.pt')
    open(ck, 'wb').write(b'synthetic checkpoint, never a real model')
    pin = sha(ck)
    json.dump(dict(ckpt=ck, ckpt_sha256=pin, arch='unet'), open(os.path.join(run, 'done.json'), 'w'))

    out = os.path.join(tmp, 'out')
    # PYTHONDONTWRITEBYTECODE: the subprocess imports from the package folder, which must stay exactly as shipped
    env = dict(os.environ, E5_TEST='1', PYTHONPATH=os.path.join(ROOT, 'CODE', '_lib'),
               PYTHONDONTWRITEBYTECODE='1')
    cmd = [sys.executable, os.path.join(PKG, 'e5_fine.py'), out, os.path.join(PKG, 'r1_config.json'),
           prep, run, 'st-near', '0', pin]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(r.stdout.strip() or r.stderr.strip()[-400:])
    check(r.returncode == 0, 'e5_fine.py runs in test mode')
    base = os.path.join(out, 'fine', 'st-near_seed0')
    check(os.path.exists(base + '.npz') and os.path.exists(base + '.json'), 'it writes the npz and the json')
    if os.path.exists(base + '.npz'):
        z = np.load(base + '.npz', allow_pickle=False)
        j = json.load(open(base + '.json', encoding='utf-8'))
        check(j['amp'] is False and j['precision'] == 'float32', 'the record says the pass ran in full precision')
        check(j['test_mode'] is True, 'the record marks the run SYNTHETIC')
        check(len(z['stems']) == N_IMG - 1, 'the image without exudate is skipped (%d of %d kept)'
              % (len(z['stems']), N_IMG))
        check('n_distinct_top' in z.files and len(z['n_distinct_top']) == len(z['stems']),
              'the gate-4 column is written, one count per image')
        # 3. the compact counts must reproduce ap_exact, the check the script makes on the server
        sys.path.insert(0, PKG)
        import r1_core as C           # noqa: E402
        import e5_fine as F           # noqa: E402
        worst = 0.0
        for i in range(len(z['stems'])):
            a, b = int(z['start'][i]), int(z['start'][i + 1])
            worst = max(worst, abs(F.ap_counts(z['pos'][a:b], z['neg'][a:b]) - float(z['ap_server'][i])))
        check(worst <= 1e-12, 'compact counts reproduce ap_exact (largest difference %.2e)' % worst)
        # 4. n_distinct_top counts what it claims, recomputed from the synthetic model
        lab = np.asarray(Image.open(os.path.join(d, 'lab', str(z['stems'][0]) + '.png')))
        p = F.synthetic_prob(lab, 'st-near', 0, str(z['stems'][0]))[C.LESIONS.index('EX')]
        check(int(np.unique(p[p >= 0.999]).size) == int(z['n_distinct_top'][0]),
              'n_distinct_top equals the distinct values above 0.999 of that image')
        # 7. gate 2 as amended (PREREG_E5_A1), on stand-in tensors shaped like the pinned U-Net's: 18 BatchNorm
        # layers, each with float32 weight, bias, running mean and variance and one int64 num_batches_tracked
        class T_:
            def __init__(self, dt):
                self.dtype = dt

            def is_floating_point(self):
                return not self.dtype.startswith('torch.int')

        class Net_:
            def __init__(self, pdt='torch.float32', bdt='torch.float32'):
                self.p = [T_(pdt) for _ in range(18 * 2 + 1)]
                self.b = [T_(bdt) for _ in range(18 * 2)] + [T_('torch.int64') for _ in range(18)]

            def named_parameters(self):
                return [('p%d' % i, t) for i, t in enumerate(self.p)]

            def named_buffers(self):
                return [('b%d' % i, t) for i, t in enumerate(self.b)]

        _, ib, bad = F.gate2(Net_())
        check(not bad and ib == {'torch.int64': 18},
              'gate 2 passes a float32 U-Net and records its 18 int64 step counters (the first run\'s false stop)')
        check(F.gate2(Net_(pdt='torch.float16'))[2] == {'torch.float16': 37}, 'gate 2 stops on a half-precision weight')
        check(F.gate2(Net_(bdt='torch.float16'))[2] == {'torch.float16': 36},
              'gate 2 stops on a half-precision BatchNorm running statistic')
    # 1. a finished run is skipped
    r2 = subprocess.run(cmd, capture_output=True, text=True, env=env)
    check(r2.returncode == 0 and 'skip' in r2.stdout, 'a finished run is skipped, not redone')
    # 2. a wrong pin stops the run. A fresh output folder, because a finished run is skipped before the pin is read
    # (the rerun behaviour of check 1, carried over from R7-V), so the pin check is only reached on unfinished work.
    cmd2 = [sys.executable, os.path.join(PKG, 'e5_fine.py'), os.path.join(tmp, 'out2'),
            os.path.join(PKG, 'r1_config.json'), prep, run, 'st-near', '0', '0' * 64]
    r3 = subprocess.run(cmd2, capture_output=True, text=True, env=env)
    check(r3.returncode != 0 and 'not the pin' in (r3.stdout + r3.stderr),
          'a checkpoint that does not match its pin stops the run')
    # and the same for a checkpoint file whose content has changed under a matching done.json
    open(ck, 'ab').write(b'tampered')
    cmd3 = [sys.executable, os.path.join(PKG, 'e5_fine.py'), os.path.join(tmp, 'out3'),
            os.path.join(PKG, 'r1_config.json'), prep, run, 'st-near', '0', pin]
    r4 = subprocess.run(cmd3, capture_output=True, text=True, env=env)
    check(r4.returncode != 0 and 'does not match the pin' in (r4.stdout + r4.stderr),
          'a tampered checkpoint file stops the run even when done.json still matches')
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print('\n%d checks, %d passed' % (len(OK), sum(OK)))
sys.exit(0 if all(OK) else 1)

