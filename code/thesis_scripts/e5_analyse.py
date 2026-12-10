#!/usr/bin/env python3
"""e5_analyse.py -- off-server adjudication of PREREG_E5 (with amendment A1).

Reads the returned E5 (fp32) value tables and the released R7-V (fp16) value tables of the same 40 runs, applies the
four gates of PREREG_E5 section 4 (gate 2 as corrected by A1), then the locked R6 and R7 rules of section 5 on the
fp32 per-image exact AP, seed mean per image, 28 HEI-MED images holding exudates.

Holm families as the rounds locked them: R6 over its five comparisons; R7 over three, where the third member (H-R7c,
vendor A per-case Dice non-inferiority) is a Dice endpoint that E5 does not touch, so its locked p enters unchanged.

USAGE: python -I -B e5_analyse.py <e5_out dir> <r7v_out dir> <out dir>   (out dir must not exist)"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib'))
import numpy as np
from scipy.stats import wilcoxon

e5, r7v, outd = sys.argv[1:4]
if os.path.exists(outd):
    sys.exit('STOP: %s exists' % outd)
J = os.path.join
TOP, CEIL, MINRUNS = 0.999, 892, 36
RNG, NBOOT = 12345, 2000
H_R7C_P = 9.5367431640625e-06  # locked p of H-R7c, D:\chapt_3\RESULTS\r7\confirmatory\r7_confirmatory.csv
R6 = ('teacher', 'st-none', 'st-b1', 'st-b2', 'st-b3')
R7 = ('st-rand', 'st-mt')
TARGET = 'st-near'


def ap_tied(pos, neg):
    P = pos.sum()
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    return float(np.sum(np.diff(np.r_[0.0, tp / P]) * (tp / (tp + fp))))


def load(root, tag, seed, check_server=True):
    z = np.load(J(root, 'fine', '%s_seed%d.npz' % (tag, seed)), allow_pickle=False)
    ap, ntop = {}, {}
    for i, st in enumerate(str(x) for x in z['stems']):
        a, b = int(z['start'][i]), int(z['start'][i + 1])
        v = z['value'][a:b]
        if not (np.all(np.isfinite(v)) and v.min() >= 0 and v.max() <= 1):
            sys.exit('STOP: probability outside [0, 1] (%s %d %s)' % (tag, seed, st))
        if np.any(np.diff(v.astype(np.float64)) >= 0):
            sys.exit('STOP: values not strictly decreasing (%s %d %s)' % (tag, seed, st))
        po, ne = z['pos'][a:b].astype(np.float64), z['neg'][a:b].astype(np.float64)
        x = ap_tied(po, ne)
        if check_server and abs(x - float(z['ap_server'][i])) > 1e-12:
            sys.exit('STOP gate 3: exact AP differs from ap_server (%s %d %s)' % (tag, seed, st))
        ap[st] = x
        ntop[st] = int(np.sum(v >= TOP))
    return ap, ntop


log = []


def say(s=''):
    print(s)
    log.append(s)


cfg5 = json.load(open(J(e5, 'e5_config_used.json')))
cfg7 = json.load(open(J(r7v, 'r7v_config_used.json')))
pins = {(r['tag'], int(r['seed'])): r['ckpt_sha256'] for r in cfg7['runs']}
say('E5 config prereg: %s' % cfg5['prereg'])
say('E5 config amendment: %s' % cfg5.get('amendment'))

# gate 1: every checkpoint matches its R7-V pin, and the core/trainer pins agree
g1 = []
for r in cfg5['runs']:
    k = (r['tag'], int(r['seed']))
    m = json.load(open(J(e5, 'fine', '%s_seed%d.json' % k)))
    g1.append(pins.get(k) == m['ckpt_sha256'] == r['ckpt_sha256'])
    if m['trainer_sha256'] != cfg5['pins']['r1_torch_s6.py'] or m['core_sha256'] != cfg5['pins']['r1_core.py']:
        sys.exit('STOP gate 1: trainer or core pin differs (%s %d)' % k)
if len(g1) != 40 or not all(g1):
    sys.exit('STOP gate 1: %d of %d checkpoints match their pins' % (sum(g1), len(g1)))
say('gate 1: 40 of 40 checkpoints match their R7-V pins; trainer and core pins agree')

# gate 2 (A1): parameters and floating buffers float32; integer buffers recorded
bad = []
for r in cfg5['runs']:
    m = json.load(open(J(e5, 'fine', '%s_seed%d.json' % (r['tag'], int(r['seed'])))))
    if set(m['param_dtypes']) != {'torch.float32'} or m.get('amp') is not False or m.get('test_mode'):
        bad.append((r['tag'], r['seed']))
if bad:
    sys.exit('STOP gate 2: %s' % bad)
say('gate 2 (A1): 40 of 40 runs hold only float32 parameters and floating buffers, amp off, not test mode')

# load both precisions; gate 3 runs inside load()
AP5, AP16, more, n5tot, n16tot, mx5 = {}, {}, 0, {}, {}, 0
for r in cfg5['runs']:
    k = (r['tag'], int(r['seed']))
    a5, t5 = load(e5, *k)
    a16, t16 = load(r7v, *k)
    if set(a5) != set(a16) or len(a5) != 28:
        sys.exit('STOP: image sets differ (%s %d)' % k)
    AP5[k], AP16[k] = a5, a16
    n5tot[k], n16tot[k] = sum(t5.values()), sum(t16.values())
    more += n5tot[k] > n16tot[k]
    mx5 = max(mx5, max(t5.values()))
say('gate 3: every exact AP of both returns agrees with its ap_server to 1e-12')
g4 = more >= MINRUNS and mx5 > CEIL
say('gate 4: %d of 40 runs have more distinct values >= %.3f under fp32 than fp16 (need %d); largest per-image '
    'fp32 count %d (need > %d): %s' % (more, TOP, MINRUNS, mx5, CEIL, 'PASS' if g4 else 'FAIL'))
if not g4:
    sys.exit('STOP gate 4')

stems = sorted(next(iter(AP5.values())))
seeds = sorted({k[1] for k in AP5})


def seedmean(AP, tag):
    return np.array([np.mean([AP[(tag, s)][st] for s in seeds]) for st in stems])


def test(d):
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(RNG).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), p, len(nz)


def holm(ps):
    o = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


rows = ['hypothesis,precision,comparator,n,n_nonzero,mean_target,mean_comp,mean_diff,ci_lo,ci_hi,p,p_holm,holds']
verdict = {}
for prec, AP in (('fp32', AP5), ('fp16', AP16)):
    t = seedmean(AP, TARGET)
    for H, fam in (('H-E5.1', R6), ('H-E5.2', R7)):
        res = [(b,) + test(t - seedmean(AP, b)) + (float(seedmean(AP, b).mean()),) for b in fam]
        ps = [x[4] for x in res] + ([H_R7C_P] if H == 'H-E5.2' else [])
        adj = holm(np.array(ps))
        n_hold = 0
        say('\n%s %s (Holm over %d)' % (H, prec, len(ps)))
        for (b, m, lo, hi, p, nz, mb), pa in zip(res, adj):
            ok = pa < 0.05 and lo > 0
            n_hold += ok
            rows.append('%s,%s,%s,28,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6g,%.6g,%d'
                        % (H, prec, b, nz, t.mean(), mb, m, lo, hi, p, pa, ok))
            say('  vs %-8s %+.4f [%+.4f, %+.4f]  p %.4g  p_Holm %.4g  %s' % (b, m, lo, hi, p, pa,
                                                                                'holds' if ok else 'does not hold'))
        verdict[(H, prec)] = (n_hold, len(fam))
        say('  %d of %d hold -> %s' % (n_hold, len(fam), 'SUPPORTED' if n_hold == len(fam) else 'NOT SUPPORTED')
            if prec == 'fp32' else '  %d of %d hold (fp16 reproduction of the locked result)' % (n_hold, len(fam)))

say('\nDescriptive (no correction)')
for tag in (TARGET,) + R6 + R7:
    d = seedmean(AP5, tag) - seedmean(AP16, tag)
    n5 = np.mean([n5tot[(tag, s)] / 28 for s in seeds])
    n16 = np.mean([n16tot[(tag, s)] / 28 for s in seeds])
    say('  %-8s fp32 - fp16 per-image AP: mean %+.5f, max |d| %.5f; mean distinct >= %.3f per image fp16 %.1f, '
        'fp32 %.1f' % (tag, d.mean(), np.abs(d).max(), TOP, n16, n5))
say('\nInside each seed (fp32, locked rule per seed, uncorrected):')
for b in R6 + R7:
    k = 0
    for s in seeds:
        d = np.array([AP5[(TARGET, s)][st] - AP5[(b, s)][st] for st in stems])
        m, lo, hi, p, nz = test(d)
        k += p < 0.05 and lo > 0
    say('  vs %-8s %d of %d seeds' % (b, k, len(seeds)))

os.makedirs(outd)
open(J(outd, 'e5_verdicts.csv'), 'w', newline='\n').write('\n'.join(rows) + '\n')
open(J(outd, 'e5_report.txt'), 'w', encoding='utf-8', newline='\n').write('\n'.join(log) + '\n')
print('\nwritten %s' % outd)
