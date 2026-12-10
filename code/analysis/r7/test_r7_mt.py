"""test_r7_mt.py -- CPU checks of server/r7/r7_mt.py (numpy side; torch is checked on the server by r7_selftest.py).
USAGE: python -I test_r7_mt.py <path to server/r7>"""
import math
import py_compile
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import r7_mt as M  # noqa: E402

fails = []


def check(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"}  {name} {info}')
    if not cond:
        fails.append(name)


# weight schedule: UA-MT closed form, ramp over 6000 iterations, steps of 150
check('w(0) = 0.1 exp(-5)', abs(M.cons_weight(0) - 0.1 * math.exp(-5)) < 1e-15, M.cons_weight(0))
check('w(149) = w(0)', M.cons_weight(149) == M.cons_weight(0))
check('w(150) = 0.1 exp(-5 (39/40)^2)', abs(M.cons_weight(150) - 0.1 * math.exp(-5 * (39 / 40) ** 2)) < 1e-15)
check('w(3000) = 0.1 exp(-5/4)', abs(M.cons_weight(3000) - 0.1 * math.exp(-1.25)) < 1e-15, M.cons_weight(3000))
check('w(5999) < 0.1', M.cons_weight(5999) < 0.1, M.cons_weight(5999))
check('w(6000) = 0.1', M.cons_weight(6000) == 0.1)
check('w(9000) = 0.1 (clipped)', M.cons_weight(9000) == 0.1)
ws = [M.cons_weight(i) for i in range(0, 6001, 50)]
check('w non-decreasing over 0..6000', all(b >= a for a, b in zip(ws, ws[1:])))

# EMA alpha: UA-MT warm start
check('alpha(0) = 0 (EMA copies student at step 0)', M.ema_alpha(0) == 0.0)
check('alpha(1) = 0.5', M.ema_alpha(1) == 0.5)
check('alpha(98) = 0.99 - tiny', abs(M.ema_alpha(98) - (1 - 1 / 99)) < 1e-15)
check('alpha(99) = 0.99', abs(M.ema_alpha(99) - 0.99) < 1e-15)
check('alpha(5000) = 0.99', M.ema_alpha(5000) == 0.99)

# EMA update numpy
e = [np.ones(3)]
s = [np.zeros(3)]
check('ema step 0 -> student', np.allclose(M.ema_update_numpy(e, s, 0)[0], 0.0))
check('ema step 500 -> 0.99 ema', np.allclose(M.ema_update_numpy(e, s, 500)[0], 0.99))

# consistency numpy
check('consistency equal inputs = 0', M.mt_consistency_numpy(np.ones((2, 2)), np.ones((2, 2))) == 0.0)
z1, z2 = np.array([0.0, 0.0]), np.array([0.0, 100.0])
check('consistency hand case = 0.125', abs(M.mt_consistency_numpy(z1, z2) - 0.125) < 1e-12)

# self-test file compiles
try:
    py_compile.compile(sys.argv[1] + '/r7_selftest.py', doraise=True, cfile=None)
    check('r7_selftest.py compiles', True)
except py_compile.PyCompileError as ex:
    check('r7_selftest.py compiles', False, str(ex))

print(f'\n{"ALL PASS" if not fails else "FAILED: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)
