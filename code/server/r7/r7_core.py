#!/usr/bin/env python3
"""r7_core.py -- Chapter 3, R7 (PREREG/PREREG_R7.md, locked 2026-11-19, sha256 21f66112...d7d0). Pseudo-label rules
of the new arms. Uses r1_core (packing) and r5_core (st-near) unchanged.
  rand   st-rand (§3): per image and channel, k = number of pixels st-near ignores there at R = f* x side. Ignore k
         pixels drawn uniformly without replacement from the low-confidence pixels (q < 128) farther than R from every
         teacher-positive pixel (q >= 128). Generator: numpy default_rng(seed_int), seed_int = the first 8 bytes of
         sha256("12345:" + pool + ":" + seed + ":" + stem + ":" + channel), read as an unsigned big-endian integer
         (the byte order is fixed here, before any R7 data exist). Sampling: rng.choice(candidates, k,
         replace=False) over the row-major flat indices of the candidates. If fewer than k candidates exist, all
         are ignored and the shortfall is returned. Label: q >= 128; background elsewhere.
  near   st-near at another radius (§3 radius arms): r5_core.build_near(q, f x side)."""
import hashlib

import numpy as np

import r1_core as C
import r5_core as N

HI_Q = 128


def rand_seed(pool, seed, stem, channel):
    h = hashlib.sha256(f'12345:{pool}:{seed}:{stem}:{channel}'.encode('utf-8')).digest()
    return int.from_bytes(h[:8], 'big', signed=False)


def rand_ignore(q_ch, r_px, pool, seed, stem, channel):
    """(ignore mask, k, shortfall) of one channel."""
    d = N.dist_to_pos(q_ch)
    if d is None:
        return np.zeros(q_ch.shape, bool), 0, 0
    k = int(((q_ch < HI_Q) & (d <= r_px)).sum())
    cand = np.flatnonzero(((q_ch < HI_Q) & (d > r_px)).ravel())
    ign = np.zeros(q_ch.size, bool)
    if k == 0:
        return ign.reshape(q_ch.shape), 0, 0
    if len(cand) <= k:
        ign[cand] = True
        return ign.reshape(q_ch.shape), k, k - len(cand)
    rng = np.random.default_rng(rand_seed(pool, seed, stem, channel))
    ign[rng.choice(cand, size=k, replace=False)] = True
    return ign.reshape(q_ch.shape), k, 0


def build_rand(q, r_px, pool, seed, stem):
    """Packed st-rand pseudo-label of q (H, W, n) uint8, and per channel (k, shortfall)."""
    n = q.shape[-1]
    kept = [q[..., i] >= HI_Q for i in range(n)]
    ign, info = [], []
    for i in range(n):
        m, k, short = rand_ignore(q[..., i], r_px, pool, seed, stem, i)
        ign.append(m)
        info.append((k, short))
    # encode_pseudo packs 4 channels; pad with empty channels if n < 4 (as build_near assumes 4)
    while len(kept) < 4:
        kept.append(np.zeros(q.shape[:2], bool))
        ign.append(np.zeros(q.shape[:2], bool))
    return C.encode_pseudo(kept, ign), info
