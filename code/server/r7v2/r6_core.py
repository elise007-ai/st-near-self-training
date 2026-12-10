#!/usr/bin/env python3
"""r6_core.py -- Chapter 3, R6 step R6-1 (PREREG/PREREG_R6.md, locked 2026-11-18, sha256 ee831f8f...7918; amendment
PREREG/PREREG_R6_A1.md, locked 2026-11-18, sha256 a06879f5...6b0d). Numpy only. One definition, shared by the server
scripts and the local checks, of:
  the pseudo-label arms on a uint8 teacher dump q (q = rint(255 p)):
    none  R1's rule: label q >= 128, no ignore (also the labels of B1 nnPU, A1.2);
    near  R5's st-near (r5_core.build_near);
    b2    CBST-style (A1.3): per channel, label q >= t_fg, background q <= t_bg, ignore the rest; t_fg = 80th
          percentile of q over pool pixels with q >= 128, t_bg = 20th percentile over pool pixels with q < 128,
          both by the inverted CDF of the pool histogram;
    b3    UPL-style (A1.4): u = flip uncertainty (uint8 rint(510 u)); med = lower median of u over the pool; label
          q >= 128 and u <= med, ignore u > med, background the rest;
  the B1 class prior (mean q / 255 over the pool, per channel) and the nnPU risk (numpy reference for the server
  self-test of the torch version, A1.2);
  Dice at a threshold from the inference histograms (bins floor(1000 p)) and the fair threshold (A1.5).
Quantiles are exact integer arithmetic. Constants are the prereg's."""
import numpy as np

import r1_core as C
import r5_core as N

HI_Q = 128
NB = C.NB
T_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))
CB_FG, CB_BG, MED = (4, 5), (1, 5), (1, 2)       # 80th, 20th percentile, median as exact fractions


def inv_cdf(hist, num, den):
    """Smallest value v with cumulative count / total >= num / den (exact); None if the histogram is empty."""
    h = np.asarray(hist, np.int64)
    tot = int(h.sum())
    if tot == 0:
        return None
    return int(np.flatnonzero(np.cumsum(h) * den >= num * tot)[0])


def q_hist(q):
    """(C, 256) histogram of a (H, W, C) uint8 map."""
    return np.stack([np.bincount(q[..., i].ravel(), minlength=256) for i in range(q.shape[-1])]).astype(np.int64)


def cbst_thresholds(hq):
    """Per channel (t_fg, t_bg) from the pool histograms hq (C, 256); None where a side is empty."""
    out = []
    for h in hq:
        fg = inv_cdf(h[HI_Q:], *CB_FG)
        out.append((None if fg is None else HI_Q + fg, inv_cdf(h[:HI_Q], *CB_BG)))
    return out


def cbst_shares(hq, thr):
    """Achieved shares per channel: labelled / pool pixels with q >= 128, background / pool pixels with q < 128."""
    res = []
    for h, (tf, tb) in zip(hq, thr):
        nf, nb = int(h[HI_Q:].sum()), int(h[:HI_Q].sum())
        lab = int(h[tf:].sum()) if tf is not None else 0
        bg = int(h[:tb + 1].sum()) if tb is not None else 0
        res.append(dict(t_fg=tf, t_bg=tb, label_share=lab / nf if nf else None, bg_share=bg / nb if nb else None))
    return res


def upl_medians(hu):
    return [inv_cdf(h, *MED) for h in hu]


def priors(sum_q, n_px):
    return [float(s) / (255.0 * n_px) for s in sum_q]


def unc_quant(p4):
    """p4: (4 flips, C, H, W) probabilities -> (H, W, C) uint8 rint(510 * population std), clipped to 0..255."""
    u = np.asarray(p4, np.float64).std(0)
    return np.clip(np.rint(510.0 * u), 0, 255).astype(np.uint8).transpose(1, 2, 0)


def build(q, arm, r_px=None, thr=None, u=None, med=None):
    """Packed pseudo-label (r1_core.encode_pseudo) of one arm from the teacher dump q (H, W, 4) uint8."""
    n = q.shape[-1]
    if arm == 'none':
        kept = [q[..., i] >= HI_Q for i in range(n)]
        return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])
    if arm == 'near':
        return N.build_near(q, r_px)
    if arm == 'b2':
        kept, ign = [], []
        for i in range(n):
            tf, tb = thr[i]
            k = q[..., i] >= tf if tf is not None else np.zeros(q.shape[:2], bool)
            b = q[..., i] <= tb if tb is not None else np.zeros(q.shape[:2], bool)
            kept.append(k)
            ign.append(~k & ~b)
        return C.encode_pseudo(kept, ign)
    if arm == 'b3':
        kept = [(q[..., i] >= HI_Q) & (u[..., i] <= med[i]) for i in range(n)]
        ign = [u[..., i] > med[i] for i in range(n)]
        return C.encode_pseudo(kept, ign)
    raise ValueError(arm)


def _softplus(x):
    return np.logaddexp(0.0, x)


def nnpu_numpy(z, t, pi, beta=0.0, gamma=1.0, detail=False):
    """nnPU risk (A1.2), mean over channels. z logits, t targets (B, C, H, W); positives t > 0.5, unlabelled the rest."""
    risks, neg = [], []
    for c in range(z.shape[1]):
        zc, tc = np.asarray(z[:, c], np.float64).ravel(), np.asarray(t[:, c]).ravel()
        p = tc > 0.5
        u = ~p
        rpp = _softplus(-zc[p]).mean() if p.any() else 0.0
        rpn = _softplus(zc[p]).mean() if p.any() else 0.0
        run = _softplus(zc[u]).mean() if u.any() else 0.0
        rn = run - pi[c] * rpn
        neg.append(bool(rn < -beta))
        risks.append(pi[c] * rpp + rn if rn >= -beta else -gamma * rn)
    r = float(np.mean(risks))
    return (r, neg) if detail else r


def dice_at(pos, neg, t):
    """Dice of p >= t from bin counts (..., NB) of one channel (empty in both = 1); exact for t on the 0.001 grid."""
    b = int(round(t * (NB - 1)))
    pos, neg = np.asarray(pos, np.int64), np.asarray(neg, np.int64)
    tp, fp, fn = pos[..., b:].sum(-1), neg[..., b:].sum(-1), pos[..., :b].sum(-1)
    den = 2 * tp + fp + fn
    return np.where(den == 0, 1.0, 2.0 * tp / np.maximum(den, 1))


def fair_t(pos, neg):
    """t on T_GRID maximising the mean Dice over all images (and channels) given; ties: closest to 0.5, then smaller.
    Returns (t, mean Dice at t)."""
    best = None
    for t in T_GRID:
        d = float(np.mean(dice_at(pos, neg, t)))
        key = (d, -abs(t - 0.5), -t)
        if best is None or key > best[0]:
            best = (key, t, d)
    return best[1], best[2]
