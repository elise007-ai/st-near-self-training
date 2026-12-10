#!/usr/bin/env python3
"""r2s1_pseudo.py -- Chapter 3, plan R2 stage 1 (PREREG/PREREG_R2S1.md, locked 2026-11-15, sha256 fc47f9f8...ad275).
CPU. Reads the R1 server output (never writes there):
  G0   R1's stored 'none' pseudo-labels of the IDRiD pool recomputed byte for byte from each teacher's dump. STOP on
       any mismatch.
  fit  on DDR valid (source labels only), per lesion type, seeds pooled: candidates = 4-connected components of
       p >= 0.1 whose maximum is below 0.5; features = R1's FEATS over the image's candidates + dist_to_confident;
       label = overlaps the ground truth by >= 1 px; L2 logistic regression (r1_core.fit_lr); tau = the smallest grid
       value at which the lesion precision of promoted candidates is at least the lesion precision of the confident
       components (p >= 0.5) on DDR valid; A2-S1 (fewer than min_n true or false candidates, or no grid value
       meets the rule) -> not fitted, st-acp equals st-band for that lesion type.
  pseudo  IDRiD-pool pseudo-labels per seed: band (ignore 0.1 <= p < 0.5), acp (band + promoted candidates as
       labels), band25 (ignore 0.25 <= p < 0.5). Labels at p >= 0.5 as R1; nothing above 0.5 is filtered.
  Writes cand_ddr_valid.csv, conf_ddr_valid.csv, ops_s1.json, cand_pool.csv, pseudo_quality_pool.csv, check/ (the
  probability dump and the band and acp pseudo-labels of the first 5 pool images per seed, for the local
  recomputation), and stage1_pseudo_done.json last. The pool labels are read only for cand_pool's label column and the
  quality table, after every pseudo-label is written.
Thresholds act on the dumped values q / 255. For 0.1 and 0.5 this is exact (rint(255 p) >= 26 <=> p >= 0.1,
>= 128 <=> p >= 0.5); for 0.25 (descriptive arm) values from 0.2490 to 0.25 count as >= 0.25.
USAGE: python3 r2s1_pseudo.py <r1_out> <out> <config> <seeds comma> [--limit N]"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402

CFEATS = list(C.FEATS) + ['dist_to_confident']
DIST_CAP = 1024.0
ARMS = ('band', 'acp', 'band25')
N_CHECK = 5


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def candidates(p, lo):
    """Isolated sub-threshold components of one channel: (label map, n, features or None)."""
    lab0, n0 = C.comps(p >= lo)
    if n0 == 0:
        return np.zeros(p.shape, np.int32), 0, None
    mx = np.asarray(ndi.maximum(p, lab0, np.arange(1, n0 + 1)), np.float64)
    keep = mx < C.THR
    n = int(keep.sum())
    remap = np.zeros(n0 + 1, np.int32)
    remap[1:][keep] = np.arange(1, n + 1)
    lab = remap[lab0]
    if n == 0:
        return lab, 0, None
    F = C.features(p, lab, n)
    conf = p >= C.THR
    if conf.any():
        d = np.asarray(ndi.minimum(ndi.distance_transform_edt(~conf), lab, np.arange(1, n + 1)), np.float64)
        F['dist_to_confident'] = np.minimum(d, DIST_CAP)
    else:
        F['dist_to_confident'] = np.full(n, DIST_CAP)
    return lab, n, F


def overlap_label(lab, n, gt):
    if n == 0:
        return np.zeros(0, int)
    return (np.bincount(lab[gt], minlength=n + 1)[1:] > 0).astype(int)


def fit_promote(T, conf_prec, min_n, grid=C.SEL_GRID):
    """Selector and tau for one lesion type from its DDR-valid candidate table (prereg §3)."""
    y = T.label.to_numpy(np.float64)
    nt, nf = int(y.sum()), int(len(y) - y.sum())
    out = dict(n_cand=int(len(T)), n_true=nt, n_false=nf, conf_precision=float(conf_prec))
    if nt < min_n or nf < min_n:
        out.update(fitted=False, reason=f'A2-S1: {nt} true, {nf} false candidates (min {min_n})')
        return out
    X = T[CFEATS].to_numpy(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    w = C.fit_lr((X - mu) / sd, y)
    out.update(features=list(CFEATS), mean=mu.tolist(), sd=sd.tolist(), intercept=float(w[0]), coef=w[1:].tolist())
    s = C.sel_prob(out, X)
    prec = [float(y[s >= t].mean()) if (s >= t).any() else float('nan') for t in grid]
    out.update(grid=[float(t) for t in grid], grid_precision=prec, grid_n_promoted=[int((s >= t).sum()) for t in grid])
    ok = [t for t, pr in zip(grid, prec) if np.isfinite(pr) and pr >= conf_prec]
    if not ok:
        out.update(fitted=False, reason='A2-S1: no grid value meets the precision rule')
        return out
    tau = float(min(ok))
    out.update(fitted=True, tau=tau, n_promoted_ddr_valid=int((s >= tau).sum()),
               promoted_precision_ddr_valid=float(y[s >= tau].mean()))
    return out


def build(prob, arm, ops, lo):
    """Packed pseudo-label of one pool image for one arm, and per-lesion candidate details for acp."""
    kept, ign, det = [], [], {}
    for i, l in enumerate(C.LESIONS):
        p = prob[i]
        conf = p >= C.THR
        band = (p >= lo) & ~conf
        lb = conf.copy()
        if arm == 'acp' and ops[l]['fitted']:
            lab, n, F = candidates(p, lo)
            if n:
                s = C.sel_prob(ops[l], np.stack([F[c] for c in ops[l]['features']], 1))
                prom = s >= ops[l]['tau']
                pm = np.r_[False, prom][lab]
                lb |= pm
                band &= ~pm
                det[l] = (lab, n, F, s, prom)
        kept.append(lb)
        ign.append(band)
    return C.encode_pseudo(kept, ign), det


def r1_none(prob):
    """R1's 'none' pseudo-label: every component at p >= 0.5 kept, no ignore (r1_ops.cmd_pseudo)."""
    kept = [prob[i] >= C.THR for i in range(4)]
    return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])


def dump(r1_out, seed, split):
    return os.path.join(r1_out, 'dumps', 'prob', f'teacher_seed{seed}', split)


def main():
    ap = argparse.ArgumentParser()
    for a in ('r1_out', 'out', 'config', 'seeds'):
        ap.add_argument(a)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    fin = os.path.join(a.out, 'stage1_pseudo_done.json')
    if os.path.exists(fin):
        print('  skip pseudo (done)')
        return
    outs = [os.path.join(a.out, f) for f in ('cand_ddr_valid.csv', 'conf_ddr_valid.csv', 'ops_s1.json',
                                             'cand_pool.csv', 'pseudo_quality_pool.csv', 'check')] + \
        [os.path.join(a.out, 'dumps', 'pseudo')]
    have = [p for p in outs if os.path.exists(p)]
    if have:
        stop(f'partial stage 1 pseudo output, move aside: {have}')
    seeds = [int(s) for s in a.seeds.split(',')]
    lo = cfg['band_lo']
    pool, _, _ = C.load_set(a.r1_out, 'prep', 'idrid', 'train', labels=False, limit=a.limit, images=False)
    # ---- G0 ----
    g0 = {}
    for s in seeds:
        bad = [st for st in pool if not np.array_equal(
            C.read_png(os.path.join(a.r1_out, 'dumps', 'pseudo', f'none_seed{s}', st + '.png')),
            r1_none(C.dequant(C.read_png(os.path.join(dump(a.r1_out, s, 'idrid_train'), st + '.png')))))]
        g0[s] = dict(n_images=len(pool), n_mismatch=len(bad), first=bad[:3])
        if bad:
            stop(f'G0 seed {s}: {len(bad)} stored R1 none pseudo-labels differ from the recomputation, e.g. {bad[:3]}')
        print(f'[g0] seed {s}: R1 none pseudo-labels reproduced on {len(pool)} images')
    # ---- fit on DDR valid ----
    vst, _, vgt = C.load_set(a.r1_out, 'prep', 'ddr', 'valid', limit=a.limit, images=False)
    CR, KR = [], []
    for s in seeds:
        for st, g in zip(vst, vgt):
            prob = C.dequant(C.read_png(os.path.join(dump(a.r1_out, s, 'ddr_valid'), st + '.png')))
            for i, l in enumerate(C.LESIONS):
                gt = C.bit(g, i)
                clab, cn = C.comps(prob[i] >= C.THR)
                KR.append(dict(seed=s, stem=st, lesion=l, n_conf=cn, n_conf_true=int(overlap_label(clab, cn, gt).sum())))
                lab, n, F = candidates(prob[i], lo['acp'])
                if n:
                    d = pd.DataFrame({k: F[k] for k in ['comp', 'area'] + CFEATS})
                    d.insert(0, 'lesion', l)
                    d.insert(0, 'stem', st)
                    d.insert(0, 'seed', s)
                    d['label'] = overlap_label(lab, n, gt)
                    CR.append(d)
    CT = pd.concat(CR, ignore_index=True) if CR else pd.DataFrame(columns=['seed', 'stem', 'lesion', 'comp', 'area']
                                                                          + CFEATS + ['label'])
    KT = pd.DataFrame(KR)
    ops = {}
    for l in C.LESIONS:
        k = KT[KT.lesion == l]
        cp = k.n_conf_true.sum() / k.n_conf.sum() if k.n_conf.sum() else float('nan')
        ops[l] = fit_promote(CT[CT.lesion == l], cp, cfg['min_n'])
        o = ops[l]
        print(f'[fit] {l}: {o["n_cand"]} candidates ({o["n_true"]} true), confident precision {cp:.3f}, '
              + (f'tau {o["tau"]}, promoted {o["n_promoted_ddr_valid"]} at precision '
                 f'{o["promoted_precision_ddr_valid"]:.3f}' if o['fitted'] else o['reason']))
    os.makedirs(a.out, exist_ok=True)
    for df, nm in ((CT, 'cand_ddr_valid.csv'), (KT, 'conf_ddr_valid.csv')):
        df.to_csv(os.path.join(a.out, nm), index=False)
    with open(os.path.join(a.out, 'ops_s1.json'), 'x') as f:
        json.dump(dict(ops=ops, seeds=seeds, limit=a.limit, band_lo=lo, core_sha256=sha(C.__file__),
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    # ---- pseudo-labels (no pool label is read in this block) ----
    PR = []
    pdir = lambda arm, s: os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}')
    for s in seeds:
        for arm in ARMS:
            d = pdir(arm, s)
            os.makedirs(d)
            for st in pool:
                prob = C.dequant(C.read_png(os.path.join(dump(a.r1_out, s, 'idrid_train'), st + '.png')))
                ps, det = build(prob, arm, ops, lo[arm])
                C.write_png_x(os.path.join(d, st + '.png'), ps)
                for l, (lab, n, F, sc, prom) in det.items():
                    r = pd.DataFrame({k: F[k] for k in ['comp', 'area'] + CFEATS})
                    r.insert(0, 'lesion', l)
                    r.insert(0, 'stem', st)
                    r.insert(0, 'seed', s)
                    r['score'], r['promoted'] = sc, prom.astype(int)
                    PR.append(r)
            print(f'[pseudo] {arm} seed {s}: {len(pool)} images')
        ck = os.path.join(a.out, 'check', f'seed{s}')
        for sub in ('prob', 'band', 'acp'):
            os.makedirs(os.path.join(ck, sub))
        for st in pool[:N_CHECK]:
            shutil.copyfile(os.path.join(dump(a.r1_out, s, 'idrid_train'), st + '.png'), os.path.join(ck, 'prob', st + '.png'))
            for arm in ('band', 'acp'):
                shutil.copyfile(os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}', st + '.png'),
                                os.path.join(ck, arm, st + '.png'))
    # ---- quality (pool labels read from here on) ----
    _, _, pgt = C.load_set(a.r1_out, 'prep', 'idrid', 'train', limit=a.limit, images=False)
    G = dict(zip(pool, pgt))
    cp_rows = []
    for r in PR:
        # candidates are deterministic in the dump, so recomputing them gives the same comp numbering
        s, st, l = int(r.seed.iloc[0]), r.stem.iloc[0], r.lesion.iloc[0]
        i = C.LESIONS.index(l)
        prob = C.dequant(C.read_png(os.path.join(dump(a.r1_out, s, 'idrid_train'), st + '.png')))
        lab, n, _ = candidates(prob[i], lo['acp'])
        if n != len(r):
            stop(f'candidate recomputation differs for seed {s} {st} {l}: {n} vs {len(r)}')
        r['label'] = overlap_label(lab, n, C.bit(G[st], i))
        cp_rows.append(r)
    (pd.concat(cp_rows, ignore_index=True) if cp_rows else pd.DataFrame(
        columns=['seed', 'stem', 'lesion', 'comp', 'area'] + CFEATS + ['score', 'promoted', 'label'])).to_csv(
        os.path.join(a.out, 'cand_pool.csv'), index=False)
    Q = []
    for s in seeds:
        for arm in ARMS + ('none',):
            for st in pool:
                ps = C.read_png(os.path.join(pdir(arm, s) if arm != 'none' else
                                             os.path.join(a.r1_out, 'dumps', 'pseudo', f'none_seed{s}'), st + '.png'))
                for i, l in enumerate(C.LESIONS):
                    g, lb, ig = C.bit(G[st], i), C.bit(ps, i), C.bit(ps, i + 4)
                    bg = ~lb & ~ig
                    Q.append(dict(arm=arm, seed=s, stem=st, lesion=l, gt_pixels=int(g.sum()),
                                  true_label=int((g & lb).sum()), true_ignore=int((g & ig).sum()),
                                  true_background=int((g & bg).sum()), false_label=int((~g & lb).sum()),
                                  false_ignore=int((~g & ig).sum())))
    pd.DataFrame(Q).to_csv(os.path.join(a.out, 'pseudo_quality_pool.csv'), index=False)
    with open(fin, 'x') as f:
        json.dump(dict(result='PASS', seeds=seeds, limit=a.limit, g0=g0, n_pool=len(pool), n_ddr_valid=len(vst),
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)
    q = pd.DataFrame(Q).groupby(['arm', 'lesion'])[['gt_pixels', 'true_background']].sum()
    print('[pseudo] share of true lesion pixels taught as background (seeds pooled):')
    print((q.true_background / q.gt_pixels.where(q.gt_pixels > 0)).unstack('lesion').round(3).to_string())


if __name__ == '__main__':
    main()
