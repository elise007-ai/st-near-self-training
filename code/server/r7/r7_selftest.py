#!/usr/bin/env python3
"""r7_selftest.py -- Chapter 3, R7 (PREREG/PREREG_R7.md §8-9). GPU server, before any job. Writes selftest.json
(never overwriting) and exits non-zero if any Mean Teacher check fails (§9: stop before any training):
  consistency  torch mt_consistency equals the numpy reference (tolerance 1e-6 relative) on random logits;
  ema          torch ema_update on a small conv net equals the numpy reference over steps 0, 1, 2, 50, 500
               (tolerance 1e-6), and alpha follows min(1 - 1/(t + 1), 0.99);
  weight       cons_weight at iterations 0, 149, 150, 3000, 5999, 6000, 9000 equals the closed form;
  noise        ema_noise_torch changes the input by at most 0.2 everywhere.
All checks run on the CPU.
USAGE: python3 r7_selftest.py <out dir>"""
import json
import math
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r7_mt as M  # noqa: E402

out = sys.argv[1]
p = os.path.join(out, 'selftest.json')
if os.path.exists(p):
    print('  skip self-test (done)')
    sys.exit(0 if json.load(open(p))['all_ok'] else 1)
import torch  # noqa: E402

torch.manual_seed(7)
rng = np.random.default_rng(7)
res = {}

# consistency
z1, z2 = rng.normal(size=(3, 4, 16, 16)) * 3, rng.normal(size=(3, 4, 16, 16)) * 3
ref = M.mt_consistency_numpy(z1, z2)
got = float(M.mt_consistency_torch(torch.tensor(z1, dtype=torch.float32), torch.tensor(z2, dtype=torch.float32)))
res['consistency'] = dict(numpy=ref, torch=got, ok=bool(abs(got - ref) <= 1e-6 * max(1.0, abs(ref))))

# ema
net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.Conv2d(4, 2, 1))
ema = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.Conv2d(4, 2, 1))
ema.load_state_dict(net.state_dict())
ref_e = [q.detach().double().numpy().copy() for q in ema.parameters()]
rows, ok_e = [], True
for step in (0, 1, 2, 50, 500):
    with torch.no_grad():
        for q in net.parameters():
            q.add_(torch.randn_like(q) * 0.1)
    a = M.ema_update_torch(ema, net, step)
    ref_e = M.ema_update_numpy(ref_e, [q.detach().double().numpy() for q in net.parameters()], step)
    err = max(float(np.max(np.abs(q.detach().double().numpy() - r))) for q, r in zip(ema.parameters(), ref_e))
    a_ok = abs(a - min(1.0 - 1.0 / (step + 1), 0.99)) < 1e-12
    ok_e = ok_e and err <= 1e-6 and a_ok
    rows.append(dict(step=step, alpha=a, max_abs_err=err, ok=bool(err <= 1e-6 and a_ok)))
res['ema'] = dict(rows=rows, ok=bool(ok_e))

# weight
wrows, ok_w = [], True
for it in (0, 149, 150, 3000, 5999, 6000, 9000):
    r = min(it // 150, 40) / 40.0
    want = 0.1 * math.exp(-5.0 * (1.0 - r) ** 2)
    got_w = M.cons_weight(it)
    good = abs(got_w - want) < 1e-12
    ok_w = ok_w and good
    wrows.append(dict(it=it, weight=got_w, expected=want, ok=bool(good)))
res['weight'] = dict(rows=wrows, ok=bool(ok_w))

# noise
x = torch.zeros(2, 3, 64, 64)
d = (M.ema_noise_torch(x) - x).abs().max().item()
res['noise'] = dict(max_abs=d, ok=bool(0.0 < d <= 0.2 + 1e-7))

res['all_ok'] = bool(all(res[k]['ok'] for k in ('consistency', 'ema', 'weight', 'noise')))
os.makedirs(out, exist_ok=True)
with open(p, 'x') as f:
    json.dump(res, f, indent=1)
print('[selftest R7] ' + ' '.join(f'{k}={"OK" if res[k]["ok"] else "FAIL"}'
                                  for k in ('consistency', 'ema', 'weight', 'noise')))
sys.exit(0 if res['all_ok'] else 1)
