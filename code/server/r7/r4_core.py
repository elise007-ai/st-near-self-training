#!/usr/bin/env python3
"""r4_core.py -- Chapter 3, R4 (PREREG/PREREG_R4.md, locked 2026-11-16, sha256 e33a2f76...9656). Numpy and scipy only.
One definition, shared by the server scripts and the local checks, of:
  the fundus mask (prereg §3.2), the background estimate and residuals (§3.3, §3.4), the residual histograms and the
  budget threshold (§3.5), the bright and dark candidate masks (§3.6), the ignore sets of the two arms and the packed
  pseudo-label (§3), the per-image coverage and cost counts and the gate G-R4 (§4), and the component table for the
  convention check (§4). Everything works on uint8 / int16 arrays.
Constants are the prereg's and are not read from any config."""
import numpy as np
from scipy import ndimage as ndi

import r1_core as C

LESIONS = C.LESIONS
BRIGHT_IDX = (2, 3)          # EX, SE: bright residual
DARK_IDX = (0, 1)            # MA, HE: dark residual
LO_Q, HI_Q = 26, 128         # q < 26 <=> p < 0.1 ; q >= 128 <=> p >= 0.5  (q = rint(255 p))
ERODE, BLOCK, MED, UNI, BUDGET = 15, 4, 13, 9, 0.15
RMIN, NBINS = -256, 512      # residual sentinel outside the fundus; histogram index = residual + 256
CROSS = ndi.generate_binary_structure(2, 1)
ARMS = ('posonly', 'cand')
CNT = ['gt_pixels', 'miss', 'covered', 'nonlesion_fundus', 'cost_px', 'fundus_px']


# ---------- detector (image only) ----------
def fundus_mask(rgb):
    m = ndi.median_filter(rgb[..., :3].max(-1).astype(np.uint8), size=5) > 10
    return ndi.binary_erosion(m, structure=CROSS, iterations=ERODE)


def background(g):
    H, W = g.shape
    if H % BLOCK or W % BLOCK:
        raise SystemExit(f'STOP: image size {H}x{W} not divisible by {BLOCK}')
    bm = g.reshape(H // BLOCK, BLOCK, W // BLOCK, BLOCK).astype(np.float64).mean((1, 3))
    med = ndi.median_filter(bm, size=MED, mode='reflect')
    up = np.repeat(np.repeat(med, BLOCK, 0), BLOCK, 1)
    sm = ndi.uniform_filter(up, size=UNI, mode='reflect')
    return np.clip(np.rint(sm), 0, 255).astype(np.int16)


def residuals(rgb, fundus):
    g = rgb[..., 1].astype(np.int16)
    b = background(rgb[..., 1])
    rb, rd = g - b, b - g
    rb[~fundus] = RMIN
    rd[~fundus] = RMIN
    return rb, rd


def hist_residual(r, sel):
    """Histogram of residual values over the selected pixels; index = value + 256."""
    return np.bincount(r[sel].astype(np.int64) + 256, minlength=NBINS)


def fit_threshold(hist, budget=BUDGET):
    """Smallest integer t such that the share of counted pixels with residual >= t is at most budget (§3.5)."""
    tot = int(hist.sum())
    if tot == 0:
        return None
    tail = np.cumsum(hist[::-1])[::-1] / tot
    return int(np.flatnonzero(tail <= budget)[0]) - 256


def masks(rb, rd, tb, td):
    return (rb >= tb) & (rb > RMIN), (rd >= td) & (rd > RMIN)


def mask_for(i, bright, dark):
    return bright if i in BRIGHT_IDX else dark


# ---------- arms ----------
def ignore_set(q_ch, arm, mask_ch):
    below = q_ch < HI_Q
    if arm == 'posonly':
        return below
    if arm == 'cand':
        return ((q_ch >= LO_Q) & below) | (mask_ch & below)
    raise ValueError(arm)


def build(q, arm, bright, dark):
    """Packed pseudo-label from the teacher dump q (H, W, 4) uint8 and the masks. Labels q >= 128 as R1; the ignore
    set of the arm; label and ignore are disjoint because every ignore pixel has q < 128."""
    kept = [q[..., i] >= HI_Q for i in range(4)]
    ign = [ignore_set(q[..., i], arm, mask_for(i, bright, dark)) for i in range(4)]
    return C.encode_pseudo(kept, ign)


# ---------- measurement ----------
def counts(q_ch, gt, ign, fundus, any_lesion):
    miss = gt & (q_ch < LO_Q)
    nl = fundus & ~any_lesion
    return dict(gt_pixels=int(gt.sum()), miss=int(miss.sum()), covered=int((miss & ign).sum()),
                nonlesion_fundus=int(nl.sum()), cost_px=int((nl & ign).sum()), fundus_px=int(fundus.sum()))


def ratios(df):
    """Per (arm, ds, lesion): seed mean of the pooled coverage and cost; columns arm, ds, lesion, seed, CNT."""
    rows = []
    for (arm, ds, l), d in df.groupby(['arm', 'ds', 'lesion']):
        per = []
        for s, e in d.groupby('seed'):
            t = e[CNT].sum()
            per.append((t.covered / t.miss if t.miss else np.nan, t.cost_px / t.nonlesion_fundus if t.nonlesion_fundus
                        else np.nan, t.miss / t.gt_pixels if t.gt_pixels else np.nan))
        a = np.array(per, np.float64).reshape(-1, 3)
        rows.append(dict(arm=arm, ds=ds, lesion=l, n_seeds=len(a), coverage=float(np.mean(a[:, 0])),
                         cost=float(np.mean(a[:, 1])), miss_share=float(np.mean(a[:, 2]))))
    import pandas as pd
    return pd.DataFrame(rows)


def gate(df, cfg):
    """G-R4 (§4): st-cand runs only if, for EX on the pool, seed-mean coverage >= min and seed-mean cost <= max."""
    R = ratios(df)
    r = R[(R.arm == 'cand') & (R.ds == 'idrid_train') & (R.lesion == cfg['gate']['lesion'])]
    if len(r) != 1:
        raise SystemExit('STOP: gate row missing')
    cov, cost = float(r.coverage.iloc[0]), float(r.cost.iloc[0])
    ok = bool(np.isfinite(cov) and np.isfinite(cost) and cov >= cfg['gate']['min_coverage'] and
              cost <= cfg['gate']['max_cost'])
    return dict(cand_runs=ok, coverage=cov, cost=cost, min_coverage=cfg['gate']['min_coverage'],
                max_cost=cfg['gate']['max_cost'], lesion=cfg['gate']['lesion'], n_seeds=int(r.n_seeds.iloc[0]))


def component_rows(lab, qs, rb, rd, ds, stem):
    """Convention check (§4): one row per labelled component with its area, its contrast (mean bright residual for
    EX and SE, mean dark residual for MA and HE) and, per seed, whether the teacher fully missed it (no pixel with
    q >= 128). qs: {seed: (H, W, 4) uint8}."""
    rows = []
    for i, l in enumerate(LESIONS):
        glab, n = ndi.label(C.bit(lab, i), structure=CROSS)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        area = np.bincount(glab.ravel(), minlength=n + 1)[1:]
        r = rb if i in BRIGHT_IDX else rd
        contrast = np.asarray(ndi.mean(r.astype(np.float64), glab, idx), np.float64)
        missed = {s: np.asarray(ndi.maximum(q[..., i], glab, idx), np.float64) < HI_Q for s, q in qs.items()}
        for k in range(n):
            row = dict(ds=ds, stem=stem, lesion=l, comp=k + 1, area=int(area[k]), contrast=float(contrast[k]))
            for s in qs:
                row[f'missed_seed{s}'] = int(missed[s][k])
            rows.append(row)
    return rows
