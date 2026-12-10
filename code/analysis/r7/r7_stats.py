"""r7_stats.py -- formulas of the R7 descriptive analysis (analyse_r7_desc.py), kept apart so they can be tested
against known answers (test_r7_stats.py). Histograms are the inference records' per-pixel counts in NB = 1001 bins
of p (bin b holds p with floor(1000 p) = b)."""
import numpy as np
from scipy import stats

NB = 1001


def ap_hist(pos, neg):
    """AP from binned counts; each bin is one tie group (as r1_core.ap_hist)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    P = pos.sum()
    if P == 0:
        return np.nan
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    nz = (pos[::-1] + neg[::-1]) > 0
    tp, fp = tp[nz], fp[nz]
    return float(np.sum(np.diff(np.r_[0.0, tp / P]) * (tp / (tp + fp))))


def aupr33(pos, neg):
    """IDRiD-style AUPR: precision and recall of p >= k/32, k = 0..32 (Porwal et al. 2020 §6.1 thresholds), pixels
    pooled; the curve is closed at (recall 0, precision 1) as scikit-learn's precision_recall_curve does (the paper
    states neither pooling nor the end point; fixed here before any R7 data); trapezoid over recall."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    P = pos.sum()
    if P == 0:
        return np.nan
    pr, rc = [1.0], [0.0]
    for k in range(33):
        b = int(round(k / 32 * (NB - 1)))
        tp, fp = pos[b:].sum(), neg[b:].sum()
        rc.append(tp / P)
        pr.append(tp / (tp + fp) if tp + fp > 0 else 1.0)
    rc, pr = np.array(rc), np.array(pr)
    o = np.lexsort((-pr, rc))  # by recall, ties: higher precision first
    rc, pr = rc[o], pr[o]
    return float(np.sum(np.diff(rc) * (pr[1:] + pr[:-1]) / 2))


def ece15(pos, neg):
    """Expected calibration error over 15 equal-width bins of p; p of histogram bin b taken as its centre
    (b + 0.5) / 1000, capped at 1."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    centers = np.minimum((np.arange(NB) + 0.5) / (NB - 1), 1.0)
    k = np.minimum((centers * 15).astype(int), 14)
    n = pos + neg
    N = n.sum()
    e = 0.0
    for b in range(15):
        m = k == b
        nb = n[m].sum()
        if nb:
            e += nb / N * abs(pos[m].sum() / nb - (centers[m] * n[m]).sum() / nb)
    return float(e)


def dice_at(pos, neg, t):
    """Dice of p >= t from bin counts (..., NB); empty in both = 1 (as r6_core.dice_at)."""
    b = int(round(t * (NB - 1)))
    pos, neg = np.asarray(pos, np.int64), np.asarray(neg, np.int64)
    tp, fp, fn = pos[..., b:].sum(-1), neg[..., b:].sum(-1), pos[..., :b].sum(-1)
    den = 2 * tp + fp + fn
    return np.where(den == 0, 1.0, 2.0 * tp / np.maximum(den, 1))


def fair_t(pos, neg, grid):
    """t on grid maximising the mean Dice; ties: closest to 0.5, then smaller (as r6_core.fair_t)."""
    best = None
    for t in grid:
        d = float(np.mean(dice_at(pos, neg, t)))
        key = (d, -abs(t - 0.5), -t)
        if best is None or key > best[0]:
            best = (key, t)
    return best[1]


def pool(y, v):
    """Fixed effect (inverse variance, normal CI) and random effects (DerSimonian-Laird tau^2, Hartung-Knapp-Sidik-
    Jonkman CI with k - 1 degrees of freedom). y: estimates, v: their variances."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    k = len(y)
    w = 1 / v
    fe = float(np.sum(w * y) / w.sum())
    se_fe = float(1 / np.sqrt(w.sum()))
    Q = float(np.sum(w * (y - fe) ** 2))
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    i2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    wr = 1 / (v + tau2)
    re = float(np.sum(wr * y) / wr.sum())
    se_hk = float(np.sqrt(np.sum(wr * (y - re) ** 2) / ((k - 1) * wr.sum())))
    tq = stats.t.ppf(0.975, k - 1)
    return dict(k=k, fixed=fe, fixed_lo=fe - 1.96 * se_fe, fixed_hi=fe + 1.96 * se_fe, random=re,
                hksj_lo=re - tq * se_hk, hksj_hi=re + tq * se_hk, tau2=tau2, i2=i2, Q=Q)
