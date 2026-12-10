#!/usr/bin/env python3
"""Build SERVER/e5_pkg: the E5 config (PREREG/PREREG_E5.md) and MANIFEST, then zip the package.

The 40 pinned runs and the six file pins are carried over from the R7-V config unchanged, so E5 reads exactly the
checkpoints whose fp16 results the thesis reports. Only the step, the output folder and the precision differ.
USAGE: python -I CODE/e5_build_pkg.py [<r7v_config.json>]
"""
import hashlib
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'SERVER', 'e5_pkg')
R7V = sys.argv[1] if len(sys.argv) > 1 else r'D:\chapt_3\server\r7v_pkg\r7v_config.json'
PREREG = os.path.join(ROOT, 'PREREG', 'PREREG_E5.md')
NL = '\n'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


r = json.load(open(R7V, encoding='utf-8'))
assert len(r['runs']) == 40, len(r['runs'])
assert sorted({x['tag'] for x in r['runs']}) == sorted(
    ['teacher', 'st-none', 'st-near', 'st-rand', 'st-mt', 'st-b1', 'st-b2', 'st-b3'])
assert sorted({x['seed'] for x in r['runs']}) == [0, 1, 2, 3, 4]
assert r['expected_heimed_test'] == 85 and r['expected_heimed_test_ex'] == 28

# the six pinned files, carried over and re-checked against the copies in the package
pins = dict(r['pins'])
for f, want in pins.items():
    got = sha(os.path.join(PKG, f))
    if got != want:
        sys.exit('STOP: %s in the package is %s, the R7-V pin is %s' % (f, got[:16], want[:16]))

cfg = {
    'prereg': 'PREREG/PREREG_E5.md sha256 ' + sha(PREREG),
    'amendment': 'PREREG/PREREG_E5_A1.md sha256 ' + sha(PREREG.replace('.md', '_A1.md')),
    'step': 'E5: HEI-MED test exact AP inputs under FULL PRECISION, 8 arms x 5 seeds (R7-V repeated with amp off)',
    'precision': 'float32 forward pass (amp off); R7-V ran the same runs with amp on',
    'prep_out': r['prep_out'],
    'input_roots': r['input_roots'],
    'expected_heimed_test': r['expected_heimed_test'],
    'expected_heimed_test_ex': r['expected_heimed_test_ex'],
    'top': 0.999,
    'fp16_top_ceiling': 892,          # ledger C3-118: values a float16 output allows in [0.999, 1]
    'gate_min_runs_more_values': 36,  # PREREG_E5 section 4, gate 4
    'pins': pins,
    'runs': [{k: v for k, v in run.items() if k in ('tag', 'seed', 'run', 'ckpt_sha256')} for run in r['runs']],
}
p = os.path.join(PKG, 'e5_config.json')
with open(p, 'w', encoding='utf-8', newline=NL) as f:
    f.write(json.dumps(cfg, indent=1) + NL)
print('wrote', p, sha(p)[:16])

# only the package's own files; a __pycache__ left by a local import is never shipped
names = sorted(n for n in os.listdir(PKG)
               if n != 'MANIFEST.sha256' and os.path.isfile(os.path.join(PKG, n)))
man = os.path.join(PKG, 'MANIFEST.sha256')
with open(man, 'w', encoding='utf-8', newline=NL) as f:
    for n in names:
        f.write('%s  %s%s' % (sha(os.path.join(PKG, n)), n, NL))
print('MANIFEST covers %d files' % len(names))

z = os.path.join(ROOT, 'SERVER', 'e5_pkg.zip')
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for n in names + ['MANIFEST.sha256']:
        zf.write(os.path.join(PKG, n), 'e5_pkg/' + n)
print('wrote', z, sha(z)[:16])
