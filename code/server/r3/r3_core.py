#!/usr/bin/env python3
"""r3_core.py -- Chapter 3, R3 step R3-0 (PREREG/PREREG_R3.md, locked 2026-11-15, sha256 3f96d6ff...cbad). Numpy only.
Shared by the server scripts and the local checks:
  the 8 dihedral views and their inverses (prereg §2, tta), quantisation to the R1 dump format (q = rint(255 p)),
  the integer thresholds (q < 26 <=> p < 0.1, q >= 128 <=> p >= 0.5), per-image counts on uint8 maps (§3),
  binned pooled AP on uint8 maps (same bins as r1_core.hist_counts on q / 255), and the gate G-R3 with its selection
  rule (§3). Everything works on uint8 arrays, so the local checks fit in little memory."""
import os

import numpy as np

LESIONS = ('MA', 'HE', 'EX', 'SE')
NB = 1001
LO_Q, HI_Q = 26, 128
SPLITS = (('idrid', 'train'), ('ddr', 'valid'))
GPU_SIGS = ('tta', 'adabn', 'adabn+tta')
ALL_SIGS = ('adabn', 'tta', 'ens', 'adabn+tta')
VIEWS = [(k, f) for f in (0, 1) for k in range(4)]      # (0, 0) first: the identity view
CNT = ['gt_pixels', 'miss', 'recovered', 'sig_pos', 'sig_pos_true', 't_pos', 't_pos_true']
BIN_LUT = np.clip(np.floor((np.arange(256, dtype=np.float64) / 255.0) * (NB - 1)).astype(np.int64), 0, NB - 1)


def fwd_view(a, k, f):
    """View (k quarter turns after an optional left-right flip) of an array (..., H, W)."""
    if f:
        a = np.flip(a, -1)
    return np.rot90(a, k, axes=(-2, -1))


def inv_view(a, k, f):
    a = np.rot90(a, -k, axes=(-2, -1))
    if f:
        a = np.flip(a, -1)
    return a


def quantize(p):
    """Probabilities (4, H, W) -> uint8 (H, W, 4), the R1 dump format. STOP on non-finite or out-of-range values."""
    p = np.asarray(p, np.float64)
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise SystemExit('STOP: probability outside [0, 1] or not finite')
    return np.ascontiguousarray(np.rint(p * 255.0).astype(np.uint8).transpose(1, 2, 0))


def sigdir(out, sig, seed, ds, split):
    if sig == 'ens':
        return os.path.join(out, 'dumps', 'signal', 'ens', f'{ds}_{split}')
    return os.path.join(out, 'dumps', 'signal', f'{sig}_seed{seed}', f'{ds}_{split}')


def counts(tq, sq, gt):
    """tq, sq: uint8 (H, W) teacher and signal maps of one lesion channel; gt: bool (H, W)."""
    miss = gt & (tq < LO_Q)
    sp, tp = sq >= HI_Q, tq >= HI_Q
    return dict(gt_pixels=int(gt.sum()), miss=int(miss.sum()), recovered=int((miss & sp).sum()),
                sig_pos=int(sp.sum()), sig_pos_true=int((sp & gt).sum()), t_pos=int(tp.sum()),
                t_pos_true=int((tp & gt).sum()))


def hist_q(q, gt):
    b = BIN_LUT[q]
    return np.bincount(b[gt], minlength=NB), np.bincount(b[~gt], minlength=NB)


def ap_hist(pos, neg):
    """As r1_core.ap_hist: AP from binned counts, each bin one tie group."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    P = pos.sum()
    if P == 0:
        return float('nan')
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    nz = (pos[::-1] + neg[::-1]) > 0
    tp, fp = tp[nz], fp[nz]
    return float(np.sum(np.diff(np.r_[0.0, tp / P]) * (tp / (tp + fp))))


def _ratio(a, b):
    return a / b if b else float('nan')


def gate(df, cfg):
    """G-R3 (prereg §3) from the per-image count table (columns signal, seed, ds, stem, lesion, CNT). Pool only,
    pixels pooled over images per seed, then the seed mean. A NaN anywhere makes that lesion fail."""
    g = cfg['gate']
    P = df[df.ds == 'idrid_train']
    rows = []
    for sig in cfg['signals']:
        for l in g['lesions']:
            per = []
            for s, d in P[(P.signal == sig) & (P.lesion == l)].groupby('seed'):
                t = d[CNT].sum()
                per.append((_ratio(t.recovered, t.miss), _ratio(t.sig_pos_true, t.sig_pos),
                            _ratio(t.t_pos_true, t.t_pos)))
            a = np.array(per, np.float64).reshape(-1, 3)
            rec, prec, tprec = (float(np.mean(a[:, j])) if len(a) else float('nan') for j in range(3))
            ok = bool(rec >= g['min_recovery'] and prec >= tprec - g['max_precision_drop'])
            rows.append(dict(signal=sig, lesion=l, n_seeds=len(a), recovery=rec, precision=prec,
                             teacher_precision=tprec, passes=ok))
    passing = sorted({r['signal'] for r in rows if r['passes']})
    ex = {r['signal']: r['recovery'] for r in rows if r['lesion'] == 'EX'}
    order = cfg['tie_order']
    key = lambda s: (-(ex.get(s, float('nan')) if np.isfinite(ex.get(s, float('nan'))) else -np.inf), order.index(s))
    sel = sorted(passing, key=key)[0] if passing else None
    return dict(decision='go' if sel else 'stop', selected=sel, passing=passing, table=rows)
