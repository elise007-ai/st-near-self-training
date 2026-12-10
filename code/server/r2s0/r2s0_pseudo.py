#!/usr/bin/env python3
"""r2s0_pseudo.py -- Chapter 3, plan R2 stage 0 (PREREG/PREREG_R2S0.md, locked 2026-11-15, sha256 39bdd844...1311).
CPU. Reads the R1 server output (never writes there) and, per seed:
  G0  recomputes R1's 'none' and 'oracle' pseudo-labels of the IDRiD pool from the teacher's probability dump (and,
      for 'oracle', the pool labels) with the pinned r1_core, and compares them byte for byte with R1's stored files.
      Any mismatch: STOP.
  builds, into <out>/dumps/pseudo/<arm>_seed<s>/:
      recall_oracle  R1 'none' + every true lesion pixel that 'none' marks as background -> ignore
      both_oracle    R1 'oracle' + the same recall-side ignore
      truelabel      the pool's true labels, no ignore
  and writes pseudo_quality_pool.csv (true and false pixels as label / ignore / background per arm, including R1's
  'none' and 'oracle').
Packed format as r1_core.encode_pseudo: low nibble = label bits, high nibble = ignore bits (MA, HE, EX, SE).
Never overwrites; a finished arm is skipped, a partial one stops.
USAGE: python3 r2s0_pseudo.py <r1_out> <out> <seeds comma> [--limit N]"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402

ARMS = ('recall_oracle', 'both_oracle', 'truelabel')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def r1_pseudo(prob, gt_lab, arm):
    """Recompute R1's 'none' or 'oracle' pseudo-label exactly as r1_ops.cmd_pseudo does."""
    kept, removed = [], []
    for i in range(4):
        lab, n = C.comps(prob[i] >= C.THR)
        if arm == 'none' or n == 0:
            keep = np.ones(n, bool)
        else:
            glab, ng = C.gt_plain(C.bit(gt_lab, i))
            E = C.edges(lab, glab, ng)
            keep = np.zeros(n, bool)
            if len(E):
                keep[np.unique(E[:, 0]) - 1] = True
        km = np.r_[False, keep][lab]
        kept.append(km)
        removed.append((lab > 0) & ~km)
    return C.encode_pseudo(kept, removed)


def add_recall_ignore(ps, gt_lab):
    """True lesion pixels that ps marks as background (neither label nor ignore) become ignore."""
    out = ps.copy()
    for i in range(4):
        miss = C.bit(gt_lab, i) & ~C.bit(ps, i) & ~C.bit(ps, i + 4)
        out |= (miss.astype(np.uint8) << (i + 4))
    return out


def quality(arm, seed, stem, ps, gt_lab):
    rows = []
    for i, l in enumerate(C.LESIONS):
        g, lb, ig = C.bit(gt_lab, i), C.bit(ps, i), C.bit(ps, i + 4)
        bg = ~lb & ~ig
        rows.append(dict(arm=arm, seed=seed, stem=stem, lesion=l, gt_pixels=int(g.sum()),
                         true_label=int((g & lb).sum()), true_ignore=int((g & ig).sum()),
                         true_background=int((g & bg).sum()), false_label=int((~g & lb).sum()),
                         false_ignore=int((~g & ig).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('r1_out')
    ap.add_argument('out')
    ap.add_argument('seeds')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    qp = os.path.join(a.out, 'pseudo_quality_pool.csv')
    gp = os.path.join(a.out, 'g0.json')
    if os.path.exists(qp) and os.path.exists(gp):
        print('  skip pseudo (done)')
        return
    for p in (qp, gp):
        if os.path.exists(p):
            stop(f'partial output {p}; move it aside')
    seeds = [int(s) for s in a.seeds.split(',')]
    stems, _, gts = C.load_set(a.r1_out, 'prep', 'idrid', 'train', limit=a.limit, images=False)
    g0, Q = {}, []
    for s in seeds:
        dd = os.path.join(a.r1_out, 'dumps', 'prob', f'teacher_seed{s}', 'idrid_train')
        r1p = {arm: os.path.join(a.r1_out, 'dumps', 'pseudo', f'{arm}_seed{s}') for arm in ('none', 'oracle')}
        stored, bad = {}, {'none': [], 'oracle': []}
        for stem, g in zip(stems, gts):
            prob = C.dequant(C.read_png(os.path.join(dd, stem + '.png')))
            for arm in ('none', 'oracle'):
                st = C.read_png(os.path.join(r1p[arm], stem + '.png'))
                if not np.array_equal(st, r1_pseudo(prob, g, arm)):
                    bad[arm].append(stem)
                stored[(arm, stem)] = st
        g0[s] = {arm: dict(n_images=len(stems), n_mismatch=len(v), first=v[:3]) for arm, v in bad.items()}
        if any(bad.values()):
            stop(f'G0 seed {s}: stored R1 pseudo-labels differ from the recomputation: {g0[s]}')
        print(f'[g0] seed {s}: R1 none and oracle pseudo-labels reproduced on {len(stems)} images')
        for stem, g in zip(stems, gts):
            for arm in ('none', 'oracle'):
                Q += quality(arm, s, stem, stored[(arm, stem)], g)
        for arm in ARMS:
            d = os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}')
            marker = d + '.json'
            if os.path.exists(marker):
                print(f'  skip {arm} seed {s} (done)')
                built = {stem: C.read_png(os.path.join(d, stem + '.png')) for stem in stems}
            else:
                if os.path.isdir(d) and os.listdir(d):
                    stop(f'partial pseudo-labels {d}; move it aside')
                os.makedirs(d, exist_ok=True)
                built = {}
                for stem, g in zip(stems, gts):
                    if arm == 'recall_oracle':
                        ps = add_recall_ignore(stored[('none', stem)], g)
                    elif arm == 'both_oracle':
                        ps = add_recall_ignore(stored[('oracle', stem)], g)
                    else:
                        ps = (g & 0x0F).astype(np.uint8)
                    C.write_png_x(os.path.join(d, stem + '.png'), ps)
                    built[stem] = ps
                with open(marker, 'x') as f:
                    json.dump(dict(arm=arm, seed=s, n_images=len(stems), limit=a.limit,
                                   r1_none=os.path.abspath(r1p['none']), r1_oracle=os.path.abspath(r1p['oracle'])), f)
                print(f'[pseudo] {arm} seed {s}: {len(stems)} images')
            for stem, g in zip(stems, gts):
                Q += quality(arm, s, stem, built[stem], g)
    pd.DataFrame(Q).to_csv(qp + '.tmp', index=False)
    with open(gp, 'x') as f:
        json.dump(dict(result='PASS', seeds=seeds, limit=a.limit, per_seed=g0, core_sha256=sha(C.__file__),
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    os.replace(qp + '.tmp', qp)
    q = pd.DataFrame(Q).groupby(['arm', 'lesion'])[['gt_pixels', 'true_background', 'true_ignore']].sum()
    q['true_as_background'] = q.true_background / q.gt_pixels.where(q.gt_pixels > 0)
    print('[pseudo] share of true lesion pixels taught as background (seeds pooled):')
    print(q.true_as_background.unstack('lesion').round(3).to_string())


if __name__ == '__main__':
    main()
