#!/usr/bin/env python3
"""r5_core.py -- Chapter 3, R5 (PREREG/PREREG_R5.md, locked 2026-11-17, sha256 daa7273c...5de3). Numpy and scipy only.
One definition, shared by the server scripts and the local checks, of:
  the st-near ignore set (prereg §2): per channel, pixels with q < 128 within Euclidean distance R of a pixel with
  q >= 128 (scipy distance_transform_edt on the prep grid); no ignore in a channel with no pixel at q >= 128;
  the st-near packed pseudo-label (label q >= 128, the ignore set above, background elsewhere; r1_core.encode_pseudo);
  the F-0 grid of f (R = f x image side) and the selection rule of gate G-R5 (prereg §3).
Constants are the prereg's and are not read from any config."""
import numpy as np
from scipy import ndimage as ndi

import r1_core as C

HI_Q = 128                                        # q >= 128 <=> p >= 0.5 (q = rint(255 p))
F_GRID = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8)
F_NAMES = ('1/128', '1/64', '1/32', '1/16', '1/8')
GATE = dict(ds='idrid_train', lesion='EX', min_coverage=0.40, max_cost=0.20)


def dist_to_pos(q_ch):
    """Euclidean distance of every pixel to the nearest pixel with q >= 128; None if the channel has none."""
    pos = q_ch >= HI_Q
    if not pos.any():
        return None
    return ndi.distance_transform_edt(~pos)


def near_ignore(q_ch, r_px, d=None):
    """st-near ignore set of one channel: q < 128 and distance to a q >= 128 pixel at most r_px."""
    if d is None:
        d = dist_to_pos(q_ch)
    if d is None:
        return np.zeros(q_ch.shape, bool)
    return (q_ch < HI_Q) & (d <= r_px)


def build_near(q, r_px):
    """Packed st-near pseudo-label from the teacher dump q (H, W, 4) uint8."""
    kept = [q[..., i] >= HI_Q for i in range(4)]
    ign = [near_ignore(q[..., i], r_px) for i in range(4)]
    return C.encode_pseudo(kept, ign)


def r_of(f, side):
    return float(f) * float(side)


def select_f(ratios):
    """G-R5 (prereg §3). ratios: DataFrame with columns arm (one of F_NAMES), ds, lesion, coverage, cost (seed means).
    Returns (f name or None, rows considered)."""
    rows = []
    for nm in F_NAMES:
        r = ratios[(ratios.arm == nm) & (ratios.ds == GATE['ds']) & (ratios.lesion == GATE['lesion'])]
        if len(r) != 1:
            raise SystemExit(f'STOP: gate row missing for f = {nm}')
        cov, cost = float(r.coverage.iloc[0]), float(r.cost.iloc[0])
        ok = bool(np.isfinite(cov) and np.isfinite(cost) and cov >= GATE['min_coverage'] and cost <= GATE['max_cost'])
        rows.append(dict(f=nm, coverage=cov, cost=cost, qualifies=ok))
    pick = next((r['f'] for r in rows if r['qualifies']), None)
    return pick, rows
