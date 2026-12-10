#!/usr/bin/env python3
"""analyse_r7v2.py -- Chapter 3, R7-V2 (PREREG/PREREG_R7V2.md §3). CPU. Written and tested on SYNTHETIC data before
the return. Decides whether the IDRiD-test and e-ophtha-test per-image AP of R1 to R7 are independently reproduced.
  integrity  return MANIFEST; package MANIFEST and config used equal the shipped ones; every run present, pin and
             npz hash
  V1         AP from the returned counts (own code here) equals the server's ap_exact within 1e-12 for every run,
             image and channel; counts sum to the image's pixels; values strictly descending; lesion pixel count
             equals the reported table's gt_pixels; the images holding the lesion equal the table's
  V2         |AP_new - AP_table| <= 0.001 for every run, image and channel (all 115 tables)
  V3         the six confirmatory families (r7v2_families.py, transcription checked by V0) recomputed with AP_new;
             verdicts, R1's C-R flags and mean differences (within 0.001) equal the reported ones
USAGE: python -I -B analyse_r7v2.py <r7v2_out> <out dir> <RETURNS dir> <RESULTS dir> <shipped package dir>"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r7v2_families as FAM  # noqa: E402

J = os.path.join
src, out, root, res, pkg = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
TOL_V1, TOL_V2 = 1e-12, 0.001
LOG, FAILS = [], []


def say(s=''):
    print(s)
    LOG.append(s)


def check(ok, msg):
    say(f'{"PASS" if ok else "FAIL"}  {msg}')
    if not ok:
        FAILS.append(msg)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def ap_counts(pos, neg):
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    m = pos > 0
    return float(np.sum(pos[m] / tp[-1] * tp[m] / (tp[m] + fp[m])))


say('== integrity')
rows = [l.split('  ', 1) for l in open(J(src, 'MANIFEST.sha256')).read().splitlines() if l.strip()]
bad = [p for h, p in rows if not os.path.exists(J(src, p)) or sha(J(src, p)) != h]
check(not bad, f'return MANIFEST: {len(rows) - len(bad)}/{len(rows)} files match')
check(sha(J(src, 'package_MANIFEST.sha256')) == sha(J(pkg, 'MANIFEST.sha256')), 'package MANIFEST equals the shipped one')
check(sha(J(src, 'r7v2_config_used.json')) == sha(J(pkg, 'r7v2_config.json')), 'config used equals the shipped one')
cfg = json.load(open(J(src, 'r7v2_config_used.json')))

say('\n== V1 (tool) and V2 (reported tables)')
NEW, v1_bad, v2 = {}, [], []
pin_bad = []
for r in cfg['runs']:
    base = J(src, 'fine', r['id'])
    if not os.path.exists(base + '.json'):
        pin_bad.append(f'{r["id"]}: missing')
        continue
    info = json.load(open(base + '.json'))
    if info['ckpt_sha256'] != r['ckpt_sha256'] or sha(base + '.npz') != info['npz_sha256'] or info['arch'] != r['arch']:
        pin_bad.append(f'{r["id"]}: pin, arch or npz hash differs')
    z = np.load(base + '.npz')
    t = pd.read_csv(J(root, r['table']), dtype={'stem': str})
    t = t[t.lesion.isin(['EX', 'HE'])].set_index(['lesion', 'stem'])
    got = {}
    for i, (st, ch) in enumerate(zip((str(x) for x in z['stems']), (str(x) for x in z['chan']))):
        a, b = z['start'][i], z['start'][i + 1]
        v, po, ne = z['value'][a:b], z['pos'][a:b], z['neg'][a:b]
        ap = ap_counts(po, ne)
        ok = (abs(ap - z['ap_server'][i]) <= TOL_V1 and int(po.sum() + ne.sum()) == int(z['n_px'][i])
              and bool(np.all(np.diff(v) < 0)) and (ch, st) in t.index and int(po.sum()) == int(t.loc[(ch, st), 'gt_pixels']))
        if not ok:
            v1_bad.append(f'{r["id"]} {st} {ch}')
        got[(ch, st)] = ap
        if (ch, st) in t.index:
            v2.append(dict(id=r['id'], ret=r['ret'], tag=r['tag'], ds=r['ds'], seed=r['seed'], lesion=ch, stem=st,
                           ap_new=ap, ap_table=float(t.loc[(ch, st), 'ap']), diff=ap - float(t.loc[(ch, st), 'ap'])))
    want = set(t.index[t.gt_pixels > 0])
    if set(got) != want:
        v1_bad.append(f'{r["id"]}: image x lesion set differs from the table ({len(got)} vs {len(want)})')
    NEW[r['id']] = pd.Series(got)
check(not pin_bad, f'every run present with its pin, arch and npz hash ({len(cfg["runs"]) - len(pin_bad)}/'
      f'{len(cfg["runs"])}{": " + ", ".join(pin_bad[:5]) if pin_bad else ""})')
V2 = pd.DataFrame(v2)
V2.to_csv(J(out, 'r7v2_per_image.csv'), index=False)
check(not v1_bad, f'V1: AP from returned counts equals server ap_exact, counts, order and image sets consistent '
      f'({len(V2)} run x image x lesion rows; failures {len(v1_bad)}{": " + ", ".join(v1_bad[:5]) if v1_bad else ""})')
mx = float(V2['diff'].abs().max())
over = V2[V2['diff'].abs() > TOL_V2]
check(over.empty, f'V2: |AP_new - AP_table| <= {TOL_V2} on all rows (max {mx:.2e}; rows over {len(over)}'
      f'{"; tables " + ", ".join(sorted(set(over.id))[:5]) if len(over) else ""})')
say(V2.groupby(['ret', 'ds', 'lesion'])['diff'].agg(rows='size', max_abs=lambda x: x.abs().max())
    .to_string(float_format=lambda v: f'{v:.2e}'))

say('\n== V3 (the six confirmatory families recomputed with AP_new)')
IDX = {}
for r in cfg['runs']:
    IDX.setdefault((r['ret'], r['tag'], r['ds']), []).append(r)


def ap_new(ret, tag, ds):
    fr = [NEW[r['id']].rename(r['seed']) for r in sorted(IDX[(ret, tag, ds)], key=lambda x: x['seed'])
          if r['seed'] in (0, 1, 2)]
    s = pd.concat(fr, axis=1).mean(1)
    s.index = pd.MultiIndex.from_tuples(s.index, names=['lesion', 'stem'])
    return s.sort_index()


F = FAM.families(ap_new, FAM.r5_other_p(res))
R = FAM.reported(res)
M = F.merge(R, on=['round', 'test', 'lesion', 'a', 'b'], how='left', suffixes=('', '_rep'))
cr = pd.read_csv(J(res, 'r1', 'r1_confirmatory.csv')).set_index(['test', 'lesion'])['C-R_pass']
for _, r in M.iterrows():
    ok = bool(r.supported) == bool(r.supported_rep) and abs(r.mean_diff - r.mean_diff_rep) <= TOL_V2
    flag = ''
    if r['round'] == 'R1':
        rep_pass = bool(cr.loc[(r.test, r.lesion)])
        ok = ok and ((r.note == '') == rep_pass)
        flag = f', C-R {"pass" if r.note == "" else "fail"} (reported {"pass" if rep_pass else "fail"})'
    check(ok, f'{r["round"]} {r.test} {r.lesion} {r.a} > {r.b}: mean diff {r.mean_diff:+.4f} (reported '
              f'{r.mean_diff_rep:+.4f}), p_Holm {r.p_holm:.4g}, supported {bool(r.supported)} (reported '
              f'{bool(r.supported_rep)}){flag}')
M.to_csv(J(out, 'r7v2_verdicts.csv'), index=False)
say(f'\nRESULT: {"REPRODUCED (V1, V2, V3 hold)" if not FAILS else "NOT REPRODUCED: " + "; ".join(FAILS)}')
with open(J(out, 'r7v2_analysis_log.txt'), 'w') as f:
    f.write('\n'.join(LOG) + '\n')
sys.exit(1 if FAILS else 0)
