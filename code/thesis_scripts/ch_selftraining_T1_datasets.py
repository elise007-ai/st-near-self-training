#!/usr/bin/env python3
"""ch_selftraining_T1_datasets.py -- Table T1 of the Chapter 3 project's chapter: datasets, roles and counts.
Recomputes every count from the returned prep indexes of the source project (read only):
  fundus  D:\\chapt_3\\RETURNS\\r6_1_2026-11-19\\extracted\\r6_1_out\\fundus\\prep_index.csv
          (one row per preprocessed image; pix_<lesion> = lesion pixels at 1024 px, so "holding" = pix > 0;
          has_<lesion> only says the dataset annotates that lesion, and HE is 'n/a' where it does not)
  M&Ms    D:\\chapt_3\\RETURNS\\r6_1_2026-11-19\\extracted\\r6_1_out\\mnms\\prep_index.csv
          (one row per slice; case = vendor/subject)
Prints the sha256 of both inputs and of the outputs. Writes TABLES/ch_selftraining_T1_datasets.csv and .md.
  stage 3 D:\\chapt_3\\RETURNS\\r2s3_2026-11-17\\extracted\\r2s3_out\\prep_index.csv (vendor B as target), optional
USAGE: python -I ch_selftraining_T1_datasets.py <fundus prep_index.csv> <mnms prep_index.csv> <TABLES dir>
       [<stage 3 prep_index.csv>]"""
import hashlib
import os
import sys

import pandas as pd

fp, mp, td = sys.argv[1:4]
s3p = sys.argv[4] if len(sys.argv) > 4 else None  # stage 3 prep index (vendor B target), optional


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


ROLE = {('ddr', 'train'): 'source train', ('ddr', 'valid'): 'source validation (checkpoint, fair threshold)',
        ('ddr', 'test'): 'source test (descriptive)', ('idrid', 'train'): 'target pool (unlabelled)',
        ('idrid', 'test'): 'target test', ('eophtha', 'pool'): 'target pool (unlabelled)',
        ('eophtha', 'test'): 'target test', ('heimed', 'pool'): 'target pool (unlabelled)',
        ('heimed', 'test'): 'target test (primary, never read before R6)'}
NAME = {'ddr': 'DDR', 'idrid': 'IDRiD', 'eophtha': 'e-ophtha', 'heimed': 'HEI-MED'}
F = pd.read_csv(fp, dtype={'stem': str})
rows = []
for (ds, sp), g in F.groupby(['ds', 'split'], sort=False):
    rows.append(dict(dataset=NAME[ds], split=sp, role=ROLE[(ds, sp)], cases='', images=len(g),
                     with_EX=int((g.pix_EX > 0).sum()), with_HE=int((g.pix_HE > 0).sum()) if g.has_HE.any() else 'n/a'))
M = pd.read_csv(mp, dtype={'stem': str, 'case': str})
MROLE = {'source_train': 'source train (vendors B, C, D)', 'source_val': 'source validation (checkpoint)',
         'source_test': 'source test (descriptive)', 'pool': 'target pool, vendor A train (unlabelled)',
         'target_test': 'target test, vendor A test (primary)'}
for sp in ('source_train', 'source_val', 'source_test', 'pool', 'target_test'):
    g = M[M.split == sp]
    rows.append(dict(dataset='M&Ms (R5 to R7)', split=sp, role=MROLE[sp], cases=g.case.nunique(), images=len(g),
                     with_EX='', with_HE=''))
if s3p:
    S3 = pd.read_csv(s3p, dtype={'stem': str, 'case': str})
    S3ROLE = {'source_train': 'source train (vendors A, C, D)', 'source_val': 'source validation (checkpoint)',
              'source_test': 'source test (descriptive)', 'pool': 'target pool, vendor B train (unlabelled)',
              'target_test': 'target test, vendor B test'}
    for sp in ('source_train', 'source_val', 'source_test', 'pool', 'target_test'):
        g = S3[S3.split == sp]
        rows.append(dict(dataset='M&Ms (stage 3)', split=sp, role=S3ROLE[sp], cases=g.case.nunique(),
                         images=len(g), with_EX='', with_HE=''))
T = pd.DataFrame(rows)
os.makedirs(td, exist_ok=True)
out_csv = os.path.join(td, 'ch_selftraining_T1_datasets.csv')
out_md = os.path.join(td, 'ch_selftraining_T1_datasets.md')
for p in (out_csv, out_md):
    if os.path.exists(p):
        sys.exit(f'STOP: {p} exists; nothing overwritten')
T.to_csv(out_csv, index=False)
with open(out_md, 'x', encoding='utf-8') as f:
    f.write('| Dataset | Split | Role | Cases | Images (M&Ms: slices) | Holding EX | Holding HE |\n|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write(f'| {r["dataset"]} | {r["split"]} | {r["role"]} | {r["cases"]} | {r["images"]} | {r["with_EX"]} | '
                f'{r["with_HE"]} |\n')
print(T.to_string(index=False))
print(f'\ninput  {sha(fp)}  {fp}\ninput  {sha(mp)}  {mp}')
if s3p:
    print(f'input  {sha(s3p)}  {s3p}')
print(f'output {sha(out_csv)}  {out_csv}\noutput {sha(out_md)}  {out_md}')
