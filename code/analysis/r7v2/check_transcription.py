#!/usr/bin/env python3
"""check_transcription.py -- V0 of R7-V2, run BEFORE the rule is locked and before any R7-V2 data exist. Computes the
six confirmatory families (r7v2_families.py) from the RETURNED per-image tables (the server's reported AP) and
compares them with the reported confirmatory tables written by the original analysis scripts. It checks the
transcription of the test families, not the AP. Pass: every row matches (mean difference and p within 1e-9; p_Holm
within 1e-9 where testable; verdict equal).
USAGE: python -I -B check_transcription.py <r7v2 config> <RETURNS dir> <RESULTS dir> [out csv]"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r7v2_families as FAM  # noqa: E402

cfgp, root, res = sys.argv[1:4]
cfg = json.load(open(cfgp))
TAB = {}
for r in cfg['runs']:
    TAB.setdefault((r['ret'], r['tag'], r['ds']), []).append((r['seed'], r['table']))


def ap(ret, tag, ds):
    fr = []
    for s, t in sorted(TAB[(ret, tag, ds)]):
        if s not in (0, 1, 2):
            continue
        x = pd.read_csv(os.path.join(root, t), dtype={'stem': str})
        fr.append(x)
    D = pd.concat(fr, ignore_index=True)
    return D.groupby(['lesion', 'stem']).ap.mean()


F = FAM.families(ap, FAM.r5_other_p(res))
R = FAM.reported(res)
M = F.merge(R, on=['round', 'test', 'lesion', 'a', 'b'], how='outer', suffixes=('', '_rep'), indicator=True)
bad = []
for _, r in M.iterrows():
    if r['_merge'] != 'both':
        bad.append(f'{r["round"]} {r.test} {r.lesion} {r.a}>{r.b}: only in {r["_merge"]}')
        continue
    ok = abs(r.mean_diff - r.mean_diff_rep) < 1e-9 and abs(r.p - r.p_rep) < 1e-9 and \
        bool(r.supported) == bool(r.supported_rep) and \
        (np.isnan(r.p_holm_rep) if np.isnan(r.p_holm) else abs(r.p_holm - r.p_holm_rep) < 1e-9)
    if not ok:
        bad.append(f'{r["round"]} {r.test} {r.lesion} {r.a}>{r.b}: mean {r.mean_diff:.6f}/{r.mean_diff_rep:.6f} '
                   f'p {r.p:.3g}/{r.p_rep:.3g} holm {r.p_holm:.3g}/{r.p_holm_rep:.3g} '
                   f'sup {r.supported}/{r.supported_rep}')
pd.set_option('display.width', 220)
print(F[['round', 'test', 'lesion', 'a', 'b', 'n', 'mean_diff', 'p', 'p_holm', 'supported', 'note']]
      .to_string(index=False, float_format=lambda v: f'{v:.4g}'))
if len(sys.argv) > 4:
    F.to_csv(sys.argv[4], index=False)
print(f'\nV0 transcription: {len(M) - len(bad)}/{len(M)} rows match the reported tables')
for b in bad:
    print('  MISMATCH', b)
sys.exit(1 if bad else 0)
