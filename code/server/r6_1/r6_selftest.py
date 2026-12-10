#!/usr/bin/env python3
"""r6_selftest.py -- Chapter 3, R6 step R6-1 (amendment A1.2 and A1.7). GPU server, before any job. Writes
selftest.json (never overwriting) and exits non-zero if the nnPU check fails:
  nnpu   the torch nnPU risk of r1_torch_s6.py equals the numpy reference r6_core.nnpu_numpy (tolerance 1e-4) on a
         random case and on a case in the -gamma branch, on the CPU;
  deeplab whether torchvision's deeplabv3_resnet50 builds without pretrained weights and gives a 4-channel logit map
         of the input size on a 2 x 3 x 64 x 64 input (R6_ARCH=deeplab); a failure here is recorded, not fatal
         (A1.7: the second backbone is then not run).
USAGE: python3 r6_selftest.py <out dir>"""
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
out = sys.argv[1]
p = os.path.join(out, 'selftest.json')
if os.path.exists(p):
    print('  skip self-test (done)')
    sys.exit(0 if json.load(open(p))['nnpu_ok'] else 1)
import torch  # noqa: E402
import r1_torch_s6 as T  # noqa: E402
import r6_core as K  # noqa: E402

rng = np.random.default_rng(7)
res = dict(nnpu=[])
ok = True
for name, z, t, pi in (('random', rng.normal(size=(2, 4, 16, 16)) * 2, (rng.random((2, 4, 16, 16)) < 0.3), [0.1, 0.2, 0.05, 0.3]),
                       ('gamma_branch', None, (rng.random((2, 4, 16, 16)) < 0.3), [0.9] * 4)):
    t = t.astype(np.float32)
    if z is None:
        z = np.where(t > 0.5, 8.0, -8.0)
    ref, neg = K.nnpu_numpy(z, t, pi, detail=True)
    got = float(T.nnpu_torch(torch.tensor(z, dtype=torch.float32), torch.tensor(t), pi))
    good = abs(got - ref) <= 1e-4 * max(1.0, abs(ref))
    ok = ok and good and (name != 'gamma_branch' or all(neg))
    res['nnpu'].append(dict(case=name, numpy=ref, torch=got, gamma_branch_channels=neg, ok=bool(good)))
res['nnpu_ok'] = bool(ok)
try:
    from torchvision.models.segmentation import deeplabv3_resnet50
    m = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=4, aux_loss=False).eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 3, 64, 64))['out']
    res['deeplab_ok'] = bool(tuple(y.shape) == (2, 4, 64, 64))
    res['deeplab_note'] = f'out shape {tuple(y.shape)}'
except Exception as e:  # noqa: BLE001  (recorded, not fatal: A1.7)
    res['deeplab_ok'] = False
    res['deeplab_note'] = f'{type(e).__name__}: {str(e)[:200]}'
os.makedirs(out, exist_ok=True)
with open(p, 'x') as f:
    json.dump(res, f, indent=1)
print(f'[selftest] nnPU torch vs numpy: {"OK" if ok else "FAIL"} {res["nnpu"]}; DeepLabV3: '
      f'{"OK" if res["deeplab_ok"] else "not available"} ({res["deeplab_note"]})')
sys.exit(0 if ok else 1)
