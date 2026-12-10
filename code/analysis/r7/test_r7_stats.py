"""test_r7_stats.py -- known-answer tests of CODE/r7/r7_stats.py (SYNTHETIC inputs with hand-computed answers).
USAGE: python -I test_r7_stats.py <CODE/r7>"""
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, sys.argv[1])
import r7_stats as S  # noqa: E402

fails = []


def check(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"}  {name} {info}')
    if not cond:
        fails.append(name)


NB = S.NB
pos, neg = np.zeros(NB), np.zeros(NB)
pos[1000], neg[0] = 50, 950                       # perfect separation
check('AP perfect = 1', S.ap_hist(pos, neg) == 1.0)
check('AUPR-33 perfect = 1 (curve closed at recall 0)', abs(S.aupr33(pos, neg) - 1.0) < 1e-12, S.aupr33(pos, neg))
pos2, neg2 = np.zeros(NB), np.zeros(NB)
pos2[500], neg2[500] = 30, 70                     # no separation: every threshold <= 0.5 gives P/(P+N)
# curve points: (0,1) anchor; thresholds k/32 <= 0.5 -> (1, 0.3); > 0.5 -> (0, 1). Trapezoid: (1-0)*(1+0.3)/2
check('AUPR-33 no separation = 0.65 (anchor (0,1) to (1,0.3))', abs(S.aupr33(pos2, neg2) - 0.65) < 1e-12,
      S.aupr33(pos2, neg2))
check('AP no separation = prevalence 0.3', abs(S.ap_hist(pos2, neg2) - 0.3) < 1e-12)
check('AUPR-33 no positives = nan', np.isnan(S.aupr33(np.zeros(NB), neg)))

# ECE: perfectly calibrated histogram (per bin, share of positives = bin centre) -> 0
c = np.minimum((np.arange(NB) + 0.5) / (NB - 1), 1.0)
n = np.full(NB, 1000.0)
check('ECE calibrated = 0', S.ece15(c * n, (1 - c) * n) < 1e-12, S.ece15(c * n, (1 - c) * n))
# all pixels at p ~ 0.9 (bin 900), all negative -> ECE = 0.9005
p3, n3 = np.zeros(NB), np.zeros(NB)
n3[900] = 100
check('ECE overconfident = 0.9005', abs(S.ece15(p3, n3) - 0.9005) < 1e-12, S.ece15(p3, n3))

# Dice and fair threshold (as r6_core)
pos4, neg4 = np.zeros((2, NB), np.int64), np.zeros((2, NB), np.int64)
pos4[:, 600], neg4[:, 200] = 10, 40
check('Dice at 0.5 perfect = 1', np.allclose(S.dice_at(pos4, neg4, 0.5), 1.0))
check('Dice at 0.1 = 20/60', np.allclose(S.dice_at(pos4, neg4, 0.1), 20 / 60))
grid = (0.01, 0.05, 0.25, 0.3, 0.45, 0.5, 0.55, 0.65, 0.7)
# every t in (0.2, 0.6] gives Dice 1: tie -> closest to 0.5 -> 0.5
check('fair t tie -> closest to 0.5', S.fair_t(pos4, neg4, grid) == 0.5)
check('fair t tie at equal distance -> smaller', S.fair_t(pos4, neg4, (0.45, 0.55)) == 0.45)

# pooling
r = S.pool([0.1, 0.1, 0.1], [0.01, 0.02, 0.04])
check('equal effects: tau2 0, fixed = random = 0.1, I2 0', r['tau2'] == 0 and abs(r['fixed'] - 0.1) < 1e-12
      and abs(r['random'] - 0.1) < 1e-12 and r['i2'] == 0)
r = S.pool([0.0, 0.5], [0.01, 0.01])
# hand: w = 100 each; fe 0.25; Q = 100*0.0625*2 = 12.5; tau2 = 11.5 / (200 - 100) = 0.115; re 0.25;
# wr = 1/0.125 = 8; se_hk = sqrt(8*0.0625*2 / (1 * 16)) = 0.25; CI 0.25 +- t(0.975, 1) * 0.25
tq = stats.t.ppf(0.975, 1)
check('DL tau2 = 0.115', abs(r['tau2'] - 0.115) < 1e-12, r['tau2'])
check('Q = 12.5, I2 = 0.92', abs(r['Q'] - 12.5) < 1e-12 and abs(r['i2'] - 11.5 / 12.5) < 1e-12)
check('random = 0.25, HKSJ CI = 0.25 +- t_1 x 0.25', abs(r['random'] - 0.25) < 1e-12
      and abs(r['hksj_lo'] - (0.25 - tq * 0.25)) < 1e-12 and abs(r['hksj_hi'] - (0.25 + tq * 0.25)) < 1e-12)
check('fixed CI = 0.25 +- 1.96 / sqrt(200)', abs(r['fixed_lo'] - (0.25 - 1.96 / np.sqrt(200))) < 1e-12)
print(f'\nKNOWN-ANSWER: {"ALL PASS" if not fails else "FAILED: " + ", ".join(fails)}')
sys.exit(1 if fails else 0)
