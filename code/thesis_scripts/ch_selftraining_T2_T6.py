#!/usr/bin/env python3
"""ch_selftraining_T2_T6.py -- Tables T2 (all pre-registered tests, verdicts as locked) and T6 (reproduction summary)
of the Chapter 3 project chapter. Reads, read-only, the source project's confirmatory tables under RESULTS and the
R7-V / R7-V2 verdict tables; writes TABLES/ch_selftraining_T2_tests.(csv|md) and ch_selftraining_T6_repro.(csv|md).
Nothing is recomputed: every value is copied from its source row, and each input's sha256 is printed.
USAGE: python -I ch_selftraining_T2_T6.py <D:/chapt_3/RESULTS> <TABLES dir>   (outputs must not exist)"""
import csv
import hashlib
import os
import sys

res, td = sys.argv[1:3]
NL = chr(10)
SRC = [('R1', 'r1/r1_confirmatory.csv'), ('Stage 0', 'r2s0/r2s0_confirmatory.csv'),
       ('Stage 1', 'r2s1/r2s1_confirmatory.csv'), ('Stage 2', 'r2s2/r2s2_confirmatory.csv'),
       ('Stage 3', 'r2s3/r2s3_confirmatory.csv'), ('R4', 'r4/r4_confirmatory.csv'),
       ('R5', 'r5_1/r5_1_confirmatory.csv'), ('R6', 'r6_1/r6_1_confirmatory.csv'),
       ('R7', 'r7/confirmatory/r7_confirmatory.csv')]


def rd(p):
    with open(os.path.join(res, p), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def sha(p):
    with open(os.path.join(res, p), 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def fm(v):
    try:
        return f'{float(v):.4f}'
    except (TypeError, ValueError):
        return ''


outs = {k: os.path.join(td, f'ch_selftraining_{k}') for k in ('T2_tests.csv', 'T2_tests.md', 'T6_repro.csv', 'T6_repro.md')}
for p in outs.values():
    if os.path.exists(p):
        sys.exit(f'STOP: {p} exists; nothing overwritten')
os.makedirs(td, exist_ok=True)

T2 = []
for rnd, path in SRC:
    for r in rd(path):
        what = r.get('lesion') or r.get('metric') or r.get('endpoint') or ''
        a = r.get('a') or r.get('arm') or ''
        n = r.get('n') or r.get('n_cases') or ''
        ver = 'supported' if r['supported'] == 'True' else 'not supported'
        if r.get('testable') == 'False':
            ver = 'not testable'
        T2.append([rnd, r['test'], what, a, r['b'], n, fm(r['mean_diff']), fm(r['ci_lo']), fm(r['ci_hi']),
                   fm(r['p_holm']), ver])
H2 = ['Round', 'Test', 'Endpoint', 'Arm', 'Comparator', 'n', 'Mean difference', 'CI low', 'CI high', 'p_Holm', 'Verdict']

T6 = []
for step, path, rep_d, rep_s, col in (('R7-V (HEI-MED)', 'r7v/r7v_verdicts.csv', 'reported_mean_diff', 'reported_supported', 'mean_diff'),
                                      ('R7-V2 (IDRiD, e-ophtha)', 'r7v2/r7v2_verdicts.csv', 'mean_diff_rep', 'supported_rep', 'mean_diff')):
    rows = rd(path)
    kept = sum(1 for r in rows if r['supported'] == r[rep_s])
    mx = max(abs(float(r[col]) - float(r[rep_d])) for r in rows)
    T6.append([step, len(rows), kept, f'{mx:.5f}', 'verdicts and mean differences recomputed from exact returned inputs'])
H6 = ['Step', 'Confirmatory rows', 'Verdicts kept', 'Max abs difference in mean difference', 'What was recomputed']


def write(csvp, mdp, head, rows):
    with open(csvp, 'x', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    with open(mdp, 'x', encoding='utf-8') as f:
        f.write('| ' + ' | '.join(head) + ' |' + NL + '|' + '---|' * len(head) + NL)
        for r in rows:
            f.write('| ' + ' | '.join(str(x) for x in r) + ' |' + NL)


write(outs['T2_tests.csv'], outs['T2_tests.md'], H2, T2)
write(outs['T6_repro.csv'], outs['T6_repro.md'], H6, T6)
print(f'T2 rows: {len(T2)}; T6 rows: {len(T6)}')
for rnd, path in SRC + [('R7-V', 'r7v/r7v_verdicts.csv'), ('R7-V2', 'r7v2/r7v2_verdicts.csv')]:
    print(f'input  {sha(path)}  {path}')
for p in outs.values():
    print(f'output {hashlib.sha256(open(p, "rb").read()).hexdigest()}  {p}')
print(NL.join(' | '.join(map(str, r)) for r in T6))
