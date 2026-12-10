#!/usr/bin/env python3
"""ch_selftraining_F2_F3.py -- Figures F2 and F3 of the Chapter 3 project chapter.
F2: per-image AP difference st-near minus teacher, st-none, st-rand, st-mt on HEI-MED test (28 images, seed mean over
    seeds 0-4), from the R7-V exact values (RESULTS/r7v/r7v_per_image.csv, column ap_new).
F3: recall difference st-near minus teacher, st-none, st-rand by region (RESULTS/r7/descriptive/r7_G_mechanism.csv,
    server-computed, descriptive), with the 95 % intervals in that table.
Inputs are read only; nothing is recomputed except seed means. Outputs must not exist.
USAGE: python -I ch_selftraining_F2_F3.py <D:/chapt_3/RESULTS> <FIGURES dir>"""
import collections
import csv
import hashlib
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

res, fd = sys.argv[1:3]
outs = [os.path.join(fd, f'ch_selftraining_{k}.{e}') for k in ('F2_per_image_diff', 'F3_mechanism') for e in ('pdf', 'png')]
if any(os.path.exists(p) for p in outs):
    sys.exit('STOP: an output exists; nothing overwritten')
os.makedirs(fd, exist_ok=True)
P1 = os.path.join(res, 'r7v', 'r7v_per_image.csv')
P2 = os.path.join(res, 'r7', 'descriptive', 'r7_G_mechanism.csv')
rows = list(csv.DictReader(open(P1, encoding='utf-8')))
d = collections.defaultdict(list)
for r in rows:
    d[(r['tag'], r['stem'])].append(float(r['ap_new']))
m = {k: sum(v) / len(v) for k, v in d.items()}
stems = sorted({k[1] for k in m})
fig, axs = plt.subplots(1, 4, figsize=(11, 4), sharey=True)
for ax, t in zip(axs, ('teacher', 'st-none', 'st-rand', 'st-mt')):
    dif = sorted(m[('st-near', s)] - m[(t, s)] for s in stems)
    ax.barh(range(len(dif)), dif, color=['#4c78a8' if x >= 0 else '#e45756' for x in dif])
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(f'st-near minus {t}', fontsize=10)
    ax.set_xlabel('per-image AP difference')
    print(t, 'images', len(dif), 'positive', sum(x > 0 for x in dif), 'mean', round(sum(dif) / len(dif), 4))
axs[0].set_ylabel('HEI-MED test images (sorted)')
fig.tight_layout()
fig.savefig(outs[0])
fig.savefig(outs[1], dpi=200)
plt.close(fig)
M = [r for r in csv.DictReader(open(P2, encoding='utf-8')) if r['measure'] == 'recall']
reg = [('ex_small', 'exudate, small'), ('ex_large', 'exudate, large'), ('bg_near', 'background within 8 px'), ('bg_far', 'background farther')]
fig, ax = plt.subplots(figsize=(7, 4))
for j, (b, c) in enumerate((('teacher', '#4c78a8'), ('st-none', '#f58518'), ('st-rand', '#54a24b'))):
    for i, (rk, _) in enumerate(reg):
        r = [x for x in M if x['region'] == rk and x['b'] == b][0]
        y = float(r['diff'])
        ax.errorbar(i + (j - 1) * 0.2, y, yerr=[[y - float(r['ci_lo'])], [float(r['ci_hi']) - y]], fmt='o', color=c,
                    capsize=3, label=f'vs {b}' if i == 0 else None)
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(range(len(reg)))
ax.set_xticklabels([n for _, n in reg], fontsize=8)
ax.set_ylabel('recall difference, st-near minus comparator')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(outs[2])
fig.savefig(outs[3], dpi=200)
plt.close(fig)
for p in (P1, P2):
    print('input ', hashlib.sha256(open(p, 'rb').read()).hexdigest(), p)
for p in outs:
    print('output', hashlib.sha256(open(p, 'rb').read()).hexdigest(), p)
