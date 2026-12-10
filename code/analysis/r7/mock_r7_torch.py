#!/usr/bin/env python3
"""mock_r7_torch.py -- SYNTHETIC stand-in for server/r7/r1_torch_s7.py in the R7 dry run. Runs the R6 mock
(CODE/r6_build/mock_r6_torch.py, which wraps the stage 3 mock) with the same command line, then adds what R7 needs:
  train: STOP if R7_MT=1 together with --pseudo (as r1_torch_s7.py); done.json gains mt, n_pseudo_per_batch,
         torch_seed, best_val_score (teachers; deterministic in [0.9, 1.0) so the M&Ms gate can read it) and
         iters; train_log.csv with it and loss (loss a deterministic function of seed, mode and iterations, so the
         identity check of two equal runs passes)
  env:   as the R6 mock.
NOT a finding."""
import json
import os
import runpy
import sys
import zlib

B = os.path.dirname(os.path.abspath(__file__))
R6MOCK = os.path.join(os.path.dirname(B), 'r6_build', 'mock_r6_torch.py')


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


cmd = sys.argv[1] if len(sys.argv) > 1 else ''
mt = os.environ.get('R7_MT', '') == '1'
if cmd == 'train' and mt and '--pseudo' in sys.argv:
    sys.exit('STOP: st-mt takes no --pseudo')
pre = cmd == 'train' and os.path.exists(os.path.join(arg('--run'), 'done.json'))
# st-mt has no --pseudo: the stage 3 mock then reads the pool's own labels as a stand-in (the real trainer reads none)
runpy.run_path(R6MOCK, run_name='__main__')
if cmd == 'train' and not pre:
    run = arg('--run')
    p = os.path.join(run, 'done.json')
    d = json.load(open(p))
    seed, mode = int(arg('--seed', 0)), arg('--mode')
    iters = int(arg('--iters', 0) or 0) or 6000
    h = zlib.crc32(f'{mode}|{seed}'.encode()) / 2 ** 32
    d.update(mt=mt, n_pseudo_per_batch=0 if mode == 'teacher' else 4,
             torch_seed=seed + (100 if mode == 'student' else 0), iters=iters,
             best_val_score=(0.9 + 0.1 * h) if mode == 'teacher' else -1.0)
    json.dump(d, open(p, 'w'))
    its = sorted(set(list(range(50, iters + 1, 50)) + [iters]))
    with open(os.path.join(run, 'train_log.csv'), 'x', newline='') as f:
        f.write('it,loss\n')
        for i in its:
            f.write(f'{i},{1.0 / (1 + i / 100) + h * 0.01:.10f}\n')
