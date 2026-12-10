#!/usr/bin/env python3
"""r1_core.py -- Chapter 3, R1 (PREREG/PREREG_R1.md, locked 2026-11-14, sha256 c89a1adb...018e). Numpy only, no torch.
Shared by every R1 step so that the server and the local checks use one definition of each quantity:
  fundus crop and resize (prereg §2), label packing, 4-connected components and the selector features (§4.3),
  the operators none / lcc / size / sel / oracle, lesion F1 and the granularity-controlled F1 (§5), exact per-image AP
  and binned pooled AP, the P1 L2 logistic regression (Newton, L2 1.0, intercept free), operator fitting on DDR valid
  (§4.3, A2, G), pseudo-label encoding with ignore (§4.5), training-crop sampling, and the writer used by inference."""
import os

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

LESIONS = ('MA', 'HE', 'EX', 'SE')
THR = 0.5
FEATS = ['own_mean_prob', 'own_max_prob', 'log_area', 'size_rel_largest', 'dist_to_largest', 'n_components']
SIZE_GRID = (4, 8, 16, 32, 64, 128)
SEL_GRID = tuple(np.round(np.arange(1, 20) * 0.05, 2))
L2 = 1.0
NB = 1001
CROSS = ndi.generate_binary_structure(2, 1)
KEY = ['seed', 'stem']


# ---------- data ----------
def fundus_box(rgb):
    """Bounding box (y0, y1, x0, x1), end exclusive, of pixels with max RGB > 10 after a 5 x 5 median filter."""
    m = ndi.median_filter(rgb[..., :3].max(-1).astype(np.uint8), size=5) > 10
    r, c = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if len(r) == 0:
        return 0, rgb.shape[0], 0, rgb.shape[1]
    return int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1


def crop_resize(rgb, masks, size):
    """rgb uint8 HxWx3; masks {lesion: bool HxW or None}. Returns image size x size x 3 (bilinear), packed label
    (bit i = LESIONS[i], nearest) and the box."""
    y0, y1, x0, x1 = fundus_box(rgb)
    img = np.asarray(Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1, :3])).resize((size, size), Image.BILINEAR))
    lab = np.zeros((size, size), np.uint8)
    for i, l in enumerate(LESIONS):
        m = masks.get(l)
        if m is None:
            continue
        r = np.asarray(Image.fromarray(m[y0:y1, x0:x1].astype(np.uint8) * 255).resize((size, size), Image.NEAREST))
        lab |= ((r > 0).astype(np.uint8) << i)
    return img, lab, (y0, y1, x0, x1)


def bit(lab, i):
    return ((lab >> i) & 1).astype(bool)


def read_png(p):
    with Image.open(p) as im:
        return np.asarray(im).copy()


def write_png_x(p, a):
    """Write a PNG, never overwriting (exclusive create)."""
    with open(p, 'xb') as f:
        Image.fromarray(a).save(f, format='PNG')


def encode_pseudo(kept, removed):
    """kept, removed: lists of 4 bool maps. Low nibble = label bits, high nibble = ignore bits."""
    b = np.zeros(kept[0].shape, np.uint8)
    for i in range(4):
        b |= (kept[i].astype(np.uint8) << i) | (removed[i].astype(np.uint8) << (i + 4))
    return b


def targets(lab):
    """Packed label (DDR or pseudo) -> (targets 4xHxW float32, valid 4xHxW float32)."""
    t = np.stack([(lab >> i) & 1 for i in range(4)]).astype(np.float32)
    v = 1.0 - np.stack([(lab >> (i + 4)) & 1 for i in range(4)]).astype(np.float32)
    return t, v


def sample_crop(img, lab, crop, rng, aug):
    """Random crop, flips, rot90 and brightness/contrast jitter (identical geometry for image, targets and valid)."""
    H, W = lab.shape
    y, x = int(rng.integers(0, H - crop + 1)), int(rng.integers(0, W - crop + 1))
    im = img[y:y + crop, x:x + crop].astype(np.float32) / 255.0
    t, v = targets(lab[y:y + crop, x:x + crop])
    im = im.transpose(2, 0, 1)
    if rng.random() < 0.5:
        im, t, v = im[:, :, ::-1], t[:, :, ::-1], v[:, :, ::-1]
    if rng.random() < 0.5:
        im, t, v = im[:, ::-1], t[:, ::-1], v[:, ::-1]
    k = int(rng.integers(0, 4))
    im, t, v = (np.rot90(a, k, axes=(1, 2)) for a in (im, t, v))
    a = rng.uniform(1 - aug['contrast'], 1 + aug['contrast'])
    b = rng.uniform(-aug['brightness'], aug['brightness'])
    im = (np.clip(im * a + b, 0, 1) - 0.5) / 0.25
    return tuple(np.ascontiguousarray(z, dtype=np.float32) for z in (im, t, v))


def prep_dir(out, sub, ds, split):
    return os.path.join(out, 'dumps', sub, f'{ds}_{split}')


def load_set(out, sub, ds, split, labels=True, pseudo_dir=None, limit=0, images=True):
    """Preprocessed images of one split as uint8 arrays. labels: read the packed GT labels; pseudo_dir: read packed
    pseudo-labels instead (GT not read); images=False skips the images. Returns (stems, images or None, labels or
    None)."""
    idx = pd.read_csv(os.path.join(out, 'prep_index.csv'), dtype={'stem': str})
    stems = idx[(idx.ds == ds) & (idx.split == split)].stem.tolist()
    if limit:
        stems = stems[:limit]
    if not stems:
        raise SystemExit(f'STOP: no images for {ds} {split} in {sub}')
    d = prep_dir(out, sub, ds, split)
    imgs = [read_png(os.path.join(d, 'img', s + '.png')) for s in stems] if images else None
    if pseudo_dir:
        labs = [read_png(os.path.join(pseudo_dir, s + '.png')) for s in stems]
    elif labels:
        labs = [read_png(os.path.join(d, 'lab', s + '.png')) for s in stems]
    else:
        labs = None
    return stems, imgs, labs


def normalise(img):
    return np.ascontiguousarray(((img.astype(np.float32) / 255.0 - 0.5) / 0.25).transpose(2, 0, 1))


# ---------- components ----------
def comps(binary):
    lab, n = ndi.label(binary, structure=CROSS)
    return lab, int(n)


def gt_plain(gt):
    return comps(gt)


def gt_gran(gt):
    """Granularity control (prereg §5): dilate by a 3 x 3 cross twice, label, map the labels back to the GT pixels."""
    if not gt.any():
        return np.zeros(gt.shape, np.int32), 0
    dl, nd = ndi.label(ndi.binary_dilation(gt, CROSS, iterations=2), structure=CROSS)
    return np.where(gt, dl, 0), int(nd)


def features(prob, lab, n):
    if n == 0:
        return {k: np.zeros(0) for k in ['comp', 'area', 'is_largest'] + FEATS}
    idx = np.arange(1, n + 1)
    flat = lab.ravel()
    area = np.bincount(flat, minlength=n + 1)[1:].astype(np.float64)
    s = np.bincount(flat, weights=prob.ravel().astype(np.float64), minlength=n + 1)[1:]
    mx = np.asarray(ndi.maximum(prob.astype(np.float64), lab, idx), np.float64)
    rr, cc = np.nonzero(lab)
    ll = lab[rr, cc]
    cy = np.bincount(ll, weights=rr, minlength=n + 1)[1:] / area
    cx = np.bincount(ll, weights=cc, minlength=n + 1)[1:] / area
    big = int(area.argmax())
    return dict(comp=idx, area=area.astype(np.int64), is_largest=(idx == big + 1).astype(int), own_mean_prob=s / area,
                own_max_prob=mx, log_area=np.log(area), size_rel_largest=area / area[big],
                dist_to_largest=np.hypot(cy - cy[big], cx - cx[big]), n_components=np.full(n, float(n)))


def edges(lab, glab, ng):
    """Unique (pred comp, gt comp) pairs that share at least one pixel."""
    m = (lab > 0) & (glab > 0)
    if not m.any():
        return np.zeros((0, 2), np.int64)
    code = np.unique(lab[m].astype(np.int64) * (ng + 1) + glab[m])
    return np.stack([code // (ng + 1), code % (ng + 1)], 1)


def f1_vec(nk, tp, det, ng):
    nk, tp, det, ng = (np.asarray(z, np.float64) for z in (nk, tp, det, ng))
    P = np.divide(tp, nk, out=np.zeros_like(nk), where=nk > 0)
    R = np.divide(det, ng, out=np.zeros_like(ng), where=ng > 0)
    f = np.divide(2 * P * R, P + R, out=np.zeros_like(P), where=(P + R) > 0)
    return np.where((nk == 0) & (ng == 0), 1.0, np.where((nk == 0) | (ng == 0), 0.0, f))


def lesion_counts(keep, E):
    n_kept = int(np.sum(keep))
    if len(E) == 0 or n_kept == 0:
        return n_kept, 0, 0
    ek = E[np.asarray(keep, bool)[E[:, 0] - 1]]
    return n_kept, int(len(np.unique(ek[:, 0]))), int(len(np.unique(ek[:, 1])))


def dice(a, b):
    den = int(a.sum()) + int(b.sum())
    return 1.0 if den == 0 else float(2.0 * np.logical_and(a, b).sum() / den)


# ---------- AP ----------
def ap_exact(score, y):
    """Average precision over all pixels, ties grouped (sum over thresholds of delta recall x precision)."""
    s, y = np.asarray(score, np.float64).ravel(), np.asarray(y, bool).ravel()
    P = int(y.sum())
    if P == 0:
        return float('nan')
    o = np.argsort(-s, kind='mergesort')
    s, y = s[o], y[o]
    tp, fp = np.cumsum(y), np.cumsum(~y)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = tp[last], fp[last]
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * (tp / (tp + fp))))


def hist_counts(prob, gt):
    b = np.clip(np.floor(np.asarray(prob, np.float64) * (NB - 1)).astype(np.int64), 0, NB - 1)
    return np.bincount(b[gt], minlength=NB), np.bincount(b[~gt], minlength=NB)


def ap_hist(pos, neg):
    """AP from binned counts (bins floor(p * 1000)); each bin is one tie group."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    P = pos.sum()
    if P == 0:
        return float('nan')
    tp, fp = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
    nz = (pos[::-1] + neg[::-1]) > 0
    tp, fp = tp[nz], fp[nz]
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * (tp / (tp + fp))))


# ---------- per-image evaluation ----------
def analyse_channel(prob, gt):
    """Everything later steps need for one channel of one image: components, features, edges to plain and
    granularity-controlled GT components."""
    lab, n = comps(prob >= THR)
    glab, ng = gt_plain(gt)
    gglab, ngg = gt_gran(gt)
    return dict(lab=lab, n=n, F=features(prob, lab, n), E=edges(lab, glab, ng), Eg=edges(lab, gglab, ngg), ng=ng,
                ngg=ngg)


def mask_metrics(A, keep, gt):
    """Metrics of the mask made of the kept components of A (analyse_channel output)."""
    keep = np.asarray(keep, bool)
    mask = np.r_[False, keep][A['lab']] if A['n'] else np.zeros(gt.shape, bool)
    nk, tp, det = lesion_counts(keep, A['E'])
    _, _, detg = lesion_counts(keep, A['Eg'])
    return dict(n_kept=nk, tp_pred=tp, det=det, det_gran=detg, n_gt=A['ng'], n_gt_gran=A['ngg'],
                f1=float(f1_vec(nk, tp, det, A['ng'])), f1_gran=float(f1_vec(nk, tp, detg, A['ngg'])),
                dice=dice(mask, gt), pred_pixels=int(mask.sum()), gt_pixels=int(gt.sum())), mask


def label_of(A):
    lbl = np.zeros(A['n'], int)
    if len(A['E']):
        lbl[np.unique(A['E'][:, 0]) - 1] = 1
    return lbl


# ---------- selector ----------
def fit_lr(X, y):
    """L2-penalised (1.0, intercept free) logistic regression by Newton's method, as in P1 (p1b_score.fit_lr)."""
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    Pm = np.eye(Xb.shape[1]) * L2
    Pm[0, 0] = 0.0
    for _ in range(100):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + Pm @ w
        if np.linalg.norm(g) < 1e-8:
            return w
        Hs = Xb.T @ (Xb * (p * (1 - p))[:, None]) + Pm
        w -= np.linalg.solve(Hs, g)
    raise RuntimeError('Newton did not converge')


def sel_prob(mod, X):
    X = np.asarray(X, np.float64)
    z = mod['intercept'] + ((X - np.array(mod['mean'])) / np.array(mod['sd'])) @ np.array(mod['coef'])
    return 1 / (1 + np.exp(-z))


def keep_for(op, F, ops_l, label=None):
    """Keep vector over the components of one channel. ops_l: the fitted operators for this lesion."""
    n = len(F['comp'])
    if op == 'none' or n == 0:
        return np.ones(n, bool)
    if op == 'lcc':
        return F['is_largest'] == 1
    if op == 'size':
        return F['area'] >= ops_l['size_A']
    if op == 'sel':
        s = ops_l['sel']
        if not s['fitted']:
            return np.ones(n, bool)
        return sel_prob(s, np.stack([F[c] for c in s['features']], 1)) >= s['threshold']
    if op == 'oracle':
        return np.asarray(label, int) == 1
    raise ValueError(op)


def unit_f1(U, C, E, keep, gran=False):
    """Per-unit lesion F1 for one lesion. U: units (KEY, n_gt, n_gt_gran); C: components (KEY, comp) aligned with
    keep; E: edges (KEY, comp, gt, kind)."""
    Ck = C[KEY + ['comp']].copy()
    Ck['keep'] = np.asarray(keep, bool)
    nk = Ck.groupby(KEY).keep.sum()
    Ee = E[E.kind == ('gran' if gran else 'plain')].merge(Ck, on=KEY + ['comp'], how='left')
    Ee = Ee[Ee.keep.fillna(False).astype(bool)]
    tp = Ee.groupby(KEY).comp.nunique()
    det = Ee.groupby(KEY).gt.nunique()
    ix = pd.MultiIndex.from_frame(U[KEY])
    v = lambda s: s.reindex(ix).fillna(0).to_numpy(np.float64)
    return f1_vec(v(nk), v(tp), v(det), U['n_gt_gran' if gran else 'n_gt'].to_numpy(np.float64))


def fit_lesion(U, C, E, min_false):
    """Operator fitting for one lesion on DDR valid, seeds pooled (prereg §4.3, A2, G). Ties: smallest A, lowest t."""
    out = dict(n_units=int(len(U)), n_comp=int(len(C)), n_false=int((C.label == 0).sum()))
    f_none = unit_f1(U, C, E, np.ones(len(C), bool))
    f_orc = unit_f1(U, C, E, C.label.to_numpy() == 1)
    out.update(f1_none=float(f_none.mean()), f1_oracle=float(f_orc.mean()), headroom=float((f_orc - f_none).mean()))
    sz = [float(unit_f1(U, C, E, C.area.to_numpy() >= A).mean()) for A in SIZE_GRID]
    out.update(size_grid=list(SIZE_GRID), size_f1=sz, size_A=int(SIZE_GRID[int(np.argmax(sz))]), f1_size=max(sz))
    y = C.label.to_numpy(np.float64)
    if out['n_false'] < min_false or y.sum() == 0:
        out['sel'] = dict(fitted=False, reason=f"A2: {out['n_false']} false, {int(y.sum())} true components")
        return out
    X = C[FEATS].to_numpy(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    w = fit_lr((X - mu) / sd, y)
    mod = dict(fitted=True, features=list(FEATS), mean=mu.tolist(), sd=sd.tolist(), intercept=float(w[0]),
               coef=w[1:].tolist(), n_fit=int(len(C)))
    p = sel_prob(mod, X)
    f = [float(unit_f1(U, C, E, p >= t).mean()) for t in SEL_GRID]
    mod.update(grid=list(SEL_GRID), grid_f1=f, threshold=float(SEL_GRID[int(np.argmax(f))]), f1_sel=max(f))
    out['sel'] = mod
    return out


# ---------- inference writer (used by r1_torch.py; numpy side only) ----------
class InferWriter:
    """Collects per-image metrics and pooled-AP histograms for one (arm, seed, dataset split); optionally dumps the
    probabilities quantised to uint8 (q = rint(255 p); q >= 128 <=> p >= 0.5) as RGBA PNG (MA, HE, EX, SE)."""

    def __init__(self, arm, seed, ds, split, dump_dir=None, labelled=True):
        self.arm, self.seed, self.ds, self.split, self.dump, self.labelled = arm, seed, ds, split, dump_dir, labelled
        self.rows, self.stems, self.pos, self.neg = [], [], [], []
        self.pmin, self.pmax = 1.0, 0.0
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)

    def add(self, stem, prob, lab):
        prob = np.asarray(prob, np.float64)
        if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
            raise SystemExit(f'STOP: probability outside [0, 1] or not finite in {self.arm} {stem}')
        self.pmin, self.pmax = min(self.pmin, float(prob.min())), max(self.pmax, float(prob.max()))
        if self.labelled:
            P, N = np.zeros((4, NB), np.int32), np.zeros((4, NB), np.int32)
            for i, l in enumerate(LESIONS):
                gt = bit(lab, i)
                A = analyse_channel(prob[i], gt)
                m, _ = mask_metrics(A, np.ones(A['n'], bool), gt)
                P[i], N[i] = hist_counts(prob[i], gt)
                r = dict(arm=self.arm, seed=self.seed, ds=self.ds, split=self.split, stem=stem, lesion=l,
                         ap=ap_exact(prob[i], gt), pmin=float(prob[i].min()), pmax=float(prob[i].max()))
                r.update(m)
                self.rows.append(r)
            self.stems.append(stem)
            self.pos.append(P)
            self.neg.append(N)
        else:
            for i, l in enumerate(LESIONS):
                self.rows.append(dict(arm=self.arm, seed=self.seed, ds=self.ds, split=self.split, stem=stem, lesion=l,
                                      pmin=float(prob[i].min()), pmax=float(prob[i].max()),
                                      n_comp=comps(prob[i] >= THR)[1]))
        if self.dump:
            q = np.rint(prob * 255.0).astype(np.uint8).transpose(1, 2, 0)
            write_png_x(os.path.join(self.dump, stem + '.png'), q)

    def close(self, metrics_csv, hist_npz):
        for p in (metrics_csv, hist_npz):
            if os.path.exists(p):
                raise SystemExit(f'STOP: {p} exists; nothing overwritten')
        pd.DataFrame(self.rows).to_csv(metrics_csv + '.tmp', index=False)
        pooled = {}
        if self.labelled:
            pos, neg = np.stack(self.pos), np.stack(self.neg)
            with open(hist_npz + '.tmp', 'xb') as f:
                np.savez_compressed(f, stems=np.array(self.stems), pos=pos, neg=neg)
            os.replace(hist_npz + '.tmp', hist_npz)
            pooled = {l: ap_hist(pos[:, i].sum(0), neg[:, i].sum(0)) for i, l in enumerate(LESIONS)}
        os.replace(metrics_csv + '.tmp', metrics_csv)
        return dict(n_images=len(self.rows) // 4, pmin=self.pmin, pmax=self.pmax, labelled=self.labelled,
                    pooled_ap=pooled)


def dequant(q):
    """RGBA uint8 dump -> 4 x H x W float probabilities q / 255."""
    return (np.asarray(q, np.float64) / 255.0).transpose(2, 0, 1)
