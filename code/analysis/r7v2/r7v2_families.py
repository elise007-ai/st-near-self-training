"""r7v2_families.py -- the confirmatory per-image AP tests of R1, stage 0, stage 1, R4, stage 2 and R5, transcribed
from the analysis scripts that adjudicated them (CODE/r1/analyse_r1.py, CODE/r2s0/analyse_r2s0.py,
CODE/r2s1/analyse_r2s1_lowmem.py, CODE/r4/analyse_r4.py, CODE/r2s2/analyse_r2s2.py, CODE/r5/analyse_r5_1.py).
Every round: per-image AP over the test images holding the lesion, seed mean per image (seeds 0 to 2); one-sided
Wilcoxon signed-rank, zero differences dropped; bootstrap of the mean difference (2000 resamples, a fresh
default_rng(12345) per comparison); Holm over the round's family; supported = p_Holm < 0.05 and CI lower bound > 0.
Round specifics:
  R1    H-R1 st-sel > st-none, H-R2 st-sel > st-size; EX and HE; Holm over 4. Positive control C-R (st-none >
        teacher, ft-src > teacher), unadjusted, pass = p < 0.05 and CI above 0; a lesion whose C-R fails is not read
        as evidence (flag only; the verdict is computed as written).
  S0    H-S0a st-recall_oracle > R1 st-none, H-S0b st-recall_oracle > R1 teacher; EX and HE; Holm over 4.
  S1    H-S1a st-band > R1 st-none, H-S1b st-acp > st-band, H-S1c st-acp > R1 teacher; EX and HE; H-S1b and H-S1c
        on HE not testable (A2-S1, the selector was not fitted for HE) and excluded from Holm (Holm over 4).
  R4    arms st-posonly and st-cand, each > R1 st-none (H-R4a), > stage 1 st-band (H-R4b), > R1 teacher (H-R4c);
        EX only; Holm over 6.
  S2    H-S2a st-posonly > teacher, H-S2b st-posonly > st-none; e-ophtha EX; Holm over 2.
  R5    H-R5c R5 st-near > stage 2 teacher, e-ophtha EX; Holm over 3 with the p values of H-R5a and H-R5b (vendorA,
        not AP) taken from the R5 table.
AP sources are given as a function ap(ret, tag, ds) -> Series indexed by (lesion, stem) holding the seed-mean AP."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

NBOOT, BSEED = 2000, 12345


def paired(a, b):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    d = (j.a - j.b).to_numpy()
    nz = d[d != 0]
    p = float(wilcoxon(nz, alternative='greater', zero_method='wilcox').pvalue) if len(nz) else 1.0
    bs = d[np.random.default_rng(BSEED).integers(0, len(d), (NBOOT, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(d), mean_diff=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi), p=p)


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    q = np.empty(m)
    q[o] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return q


def _family(rows, extra_p=()):
    """rows: list of dicts with p and testable; Holm over the testable rows plus extra_p."""
    T = [r for r in rows if r.get('testable', True)]
    q = holm([r['p'] for r in T] + list(extra_p))
    for k, r in enumerate(T):
        r['p_holm'] = float(q[k])
        r['supported'] = bool(q[k] < 0.05 and r['ci_lo'] > 0)
    for r in rows:
        if not r.get('testable', True):
            r['p_holm'], r['supported'] = float('nan'), False
    return rows


def lesion(s, l):
    return s.loc[l] if l in s.index.get_level_values(0) else pd.Series(dtype=float)


def families(ap, r5_other_p):
    """All six families. ap(ret, tag, ds) -> Series (lesion, stem). r5_other_p: [p(H-R5a), p(H-R5b)]."""
    out = []
    # R1
    rows = []
    for name, a, b in (('H-R1', 'st-sel', 'st-none'), ('H-R2', 'st-sel', 'st-size')):
        for l in ('EX', 'HE'):
            rows.append(dict(round='R1', test=name, lesion=l, a=a, b=b,
                             **paired(lesion(ap('r1', a, 'idrid'), l), lesion(ap('r1', b, 'idrid'), l))))
    _family(rows)
    cr = {}
    for l in ('EX', 'HE'):
        cr[l] = any((lambda r: r['p'] < 0.05 and r['ci_lo'] > 0)(paired(lesion(ap('r1', a, 'idrid'), l),
                                                                       lesion(ap('r1', 'teacher', 'idrid'), l)))
                    for a in ('st-none', 'ft-src'))
    for r in rows:
        r['note'] = '' if cr[r['lesion']] else 'C-R failed: not read as evidence'
    out += rows
    # S0
    rows = []
    for name, b, src in (('H-S0a', 'st-none', 'r1'), ('H-S0b', 'teacher', 'r1')):
        for l in ('EX', 'HE'):
            rows.append(dict(round='S0', test=name, lesion=l, a='st-recall_oracle', b=b,
                             **paired(lesion(ap('r2s0', 'st-recall_oracle', 'idrid'), l), lesion(ap(src, b, 'idrid'), l))))
    out += _family(rows)
    # S1
    rows = []
    for name, (ra, a), (rb, b) in (('H-S1a', ('r2s1', 'st-band'), ('r1', 'st-none')),
                                   ('H-S1b', ('r2s1', 'st-acp'), ('r2s1', 'st-band')),
                                   ('H-S1c', ('r2s1', 'st-acp'), ('r1', 'teacher'))):
        for l in ('EX', 'HE'):
            rows.append(dict(round='S1', test=name, lesion=l, a=a, b=b, testable=not (name != 'H-S1a' and l == 'HE'),
                             **paired(lesion(ap(ra, a, 'idrid'), l), lesion(ap(rb, b, 'idrid'), l))))
    out += _family(rows)
    # R4
    rows = []
    for a in ('st-posonly', 'st-cand'):
        for name, (rb, b) in (('H-R4a', ('r1', 'st-none')), ('H-R4b', ('r2s1', 'st-band')), ('H-R4c', ('r1', 'teacher'))):
            rows.append(dict(round='R4', test=name, lesion='EX', a=a, b=b,
                             **paired(lesion(ap('r4', a, 'idrid'), 'EX'), lesion(ap(rb, b, 'idrid'), 'EX'))))
    out += _family(rows)
    # S2
    rows = [dict(round='S2', test=n, lesion='EX', a='st-posonly', b=b,
                 **paired(lesion(ap('r2s2', 'st-posonly', 'eophtha'), 'EX'), lesion(ap('r2s2', b, 'eophtha'), 'EX')))
            for n, b in (('H-S2a', 'teacher'), ('H-S2b', 'st-none'))]
    out += _family(rows)
    # R5
    rows = [dict(round='R5', test='H-R5c', lesion='EX', a='st-near', b='teacher',
                 **paired(lesion(ap('r5_1', 'st-near', 'eophtha'), 'EX'), lesion(ap('r2s2', 'teacher', 'eophtha'), 'EX')))]
    out += _family(rows, extra_p=r5_other_p)
    return pd.DataFrame(out)


def reported(results_dir):
    """The reported confirmatory tables, normalised to (round, test, lesion, a, b, mean_diff, p, p_holm,
    supported). R4's table names the arm 'arm'; S2, R5 have no lesion column (EX)."""
    import os
    J = os.path.join
    fr = []
    for rnd, f in (('R1', 'r1/r1_confirmatory.csv'), ('S0', 'r2s0/r2s0_confirmatory.csv'),
                   ('S1', 'r2s1/r2s1_confirmatory.csv'), ('R4', 'r4/r4_confirmatory.csv'),
                   ('S2', 'r2s2/r2s2_confirmatory.csv'), ('R5', 'r5_1/r5_1_confirmatory.csv')):
        t = pd.read_csv(J(results_dir, f))
        if 'arm' in t.columns:
            t = t.rename(columns={'arm': 'a'})
        if 'lesion' not in t.columns:
            t['lesion'] = 'EX'
        if rnd == 'R5':
            t = t[t.test == 'H-R5c']
        t['round'] = rnd
        fr.append(t[['round', 'test', 'lesion', 'a', 'b', 'mean_diff', 'p', 'p_holm', 'supported']])
    return pd.concat(fr, ignore_index=True)


def r5_other_p(results_dir):
    import os
    t = pd.read_csv(os.path.join(results_dir, 'r5_1', 'r5_1_confirmatory.csv')).set_index('test')
    return [float(t.loc['H-R5a', 'p']), float(t.loc['H-R5b', 'p'])]
