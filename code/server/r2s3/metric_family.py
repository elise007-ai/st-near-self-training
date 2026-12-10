#!/usr/bin/env python3
"""
metric_family.py — score a dumped prediction set with the WHOLE metric family (session 57)
===========================================================================================
WHY THIS EXISTS
  JMI's desk rejection (2026-10-14) named one defect: the paper measures the topological
  confound for HD95 alone. This scorer extends Definition 1 (topology decomposition) to the
  family of metrics a segmentation reader actually sees — overlap (Dice, IoU), tolerance
  (NSD@tau, boundary IoU@d), average distance (ASSD, directed ASD) and extreme distance
  (HD, HD95 under BOTH definitions, HD90) — under every operator the paper already uses
  (raw, largest component, largest component + hole fill, GT-aware oracle).
  It runs on CPU from dumped masks (see eval_branch_baselines_s57.py / evaluate_arms_s57.py
  --dump_dir), so no GPU and no checkpoint is touched after the dump.

INSTRUMENT CONVENTIONS — the two things that bit us before (E-63, E-71, E-75) are explicit flags:
  --distance_target mask    distances from the surface points of one mask to the NEAREST PIXEL of
                            the other mask (measure_topology_and_envelope.hd95 = arm-table and
                            locked instruments).
  --distance_target border  distances from border points to the other mask's BORDER points
                            (medpy.metric.binary.__surface_distances = census instrument).
  Both HD95 definitions are always computed: hd95_max = larger of the two directed 95th
  percentiles; hd95_pooled = 95th percentile of the two directed sets pooled (medpy).
  --class_rule eq           class c is label == c (arm-table / locked tool; fundus: 1 = rim ring,
                            2 = cup; M&Ms: 1/2/3).
  --class_rule fundus_cum   cup = label >= 2, disc = label >= 1 (census branch evaluator).
  --class_rule binary       foreground = label > 0.
  Operators: raw | lcc (largest 4-connected component, NO fill) | lcc_fill (+ fill holes of the kept
  component = the locked tool's L) | oracle0 (delete components with no GT overlap, never empties)
  | oracle10 (also delete components with <= 10 % of own area on GT).
  Connectivity for components: 4 (scipy default cross), as in every instrument of the paper.

MISSING PREDICTIONS
  Distances are NaN when either mask is empty; the row carries pred_empty / gt_empty flags.
  Fill rules (fill-100, drop, etc.) are applied in analyze_metric_family.py and NAMED there,
  never here (rule 2.43 / E-63).

OUTPUT
  <out>/<name>__per_image.csv     one row per (image, class, operator)
  <out>/<name>__summary.csv       one row per (class, operator): means over defined rows,
                                  plus the share of every metric's ERROR removed by the operator
  Error convention for shares: E = metric for distance metrics (lower is better);
  E = 1 - metric for Dice, IoU, NSD, BIoU (higher is better). share = (E_raw - E_op) / E_raw,
  computed on AGGREGATE means (a per-run share), exactly as the census share is (R4).

USAGE
  python metric_family.py --dump preds_isic_seed42_s2bc.npz --name isic_s2bc_42 \
      --distance_target mask --class_rule eq --out mf_scores
  python metric_family.py --selftest
  python metric_family.py --pred_dir PREDS --gt_dir GTS --name external --class_rule binary
"""
from __future__ import annotations
import argparse, csv, glob, json, os, sys, time
import numpy as np
from scipy.ndimage import (binary_erosion, binary_fill_holes, distance_transform_edt,
                           label as cc_label)

VERSION = '1.0 (s57, 2026-10-15)'
OPERATORS = ['raw', 'lcc', 'lcc_fill', 'oracle0', 'oracle10']
DEFAULT_TAUS = (1, 2, 3, 5)      # NSD tolerances, px (5 px = the paper's band width)
DEFAULT_BIOU_D = (2, 5)           # boundary-IoU band widths, px


# ─────────────────────────── geometry primitives ───────────────────────────
def surface(mask):
    """Surface (border) pixels of a binary mask: mask minus its 4-connected erosion."""
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return mask & ~binary_erosion(mask, border_value=0)


def directed_distances(src, dst, dst_surf, target):
    """Distances from the surface points of `src` to `dst` (mask) or to `dst_surf` (border)."""
    s = surface(src)
    if target == 'mask':
        dt = distance_transform_edt(~dst)
    elif target == 'border':
        dt = distance_transform_edt(~dst_surf)
    else:
        raise ValueError(target)
    return dt[s]


def largest_cc(mask, fill=False):
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    lab, n = cc_label(mask)
    if n > 1:
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        mask = lab == int(sizes.argmax())
    return binary_fill_holes(mask) if fill else mask


def oracle_filter(pred, gt, min_frac=0.0):
    """Keep components with > min_frac of their own area on GT (min_frac=0: any overlap).
    Never empties: if nothing qualifies, the largest component is kept."""
    pred = pred.astype(bool)
    if not pred.any():
        return pred
    lab, n = cc_label(pred)
    if n <= 1:
        return pred
    out = np.zeros_like(pred)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    kept = 0
    for l in range(1, n + 1):
        comp = lab == l
        frac = (comp & gt).sum() / comp.sum()
        if frac > min_frac:
            out |= comp; kept += 1
    if kept == 0:
        out = lab == int(sizes.argmax())
    return out


def apply_operator(pred, gt, op):
    if op == 'raw':
        return pred
    if op == 'lcc':
        return largest_cc(pred, fill=False)
    if op == 'lcc_fill':
        return largest_cc(pred, fill=True)
    if op == 'oracle0':
        return oracle_filter(pred, gt, 0.0)
    if op == 'oracle10':
        return oracle_filter(pred, gt, 0.10)
    raise ValueError(op)


def topo(mask):
    mask = mask.astype(bool)
    if not mask.any():
        return 0, 0
    ncc = cc_label(mask)[1]
    nholes = cc_label(binary_fill_holes(mask) & ~mask)[1]
    return int(ncc), int(nholes)


# ─────────────────────────────── the family ────────────────────────────────
def score_pair(pred, gt, target='mask', taus=DEFAULT_TAUS, biou_d=DEFAULT_BIOU_D):
    """All metrics for one (pred, gt) pair of binary masks. Distances in pixels, NaN if undefined."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    r = {}
    inter = (pred & gt).sum(); sp, sg = int(pred.sum()), int(gt.sum())
    r['pred_area'], r['gt_area'] = sp, sg
    r['pred_empty'], r['gt_empty'] = int(sp == 0), int(sg == 0)
    r['dice'] = 1.0 if sp + sg == 0 else 2.0 * inter / (sp + sg)
    union = sp + sg - inter
    r['iou'] = 1.0 if union == 0 else inter / union
    ncc, nh = topo(pred); r['ncc'], r['nholes'] = ncc, nh
    r['frag'] = int(ncc > 1)
    nan = float('nan')
    keys = ['hd', 'hd95_max', 'hd95_pooled', 'hd90_max', 'assd', 'asd_pg', 'asd_gp',
            'n_surf_pred', 'n_surf_gt'] + [f'nsd{t}' for t in taus] + [f'biou{d}' for d in biou_d]
    if sp == 0 or sg == 0:
        for k in keys:
            r[k] = nan
        # bounded metrics are defined (= 0) when exactly one mask is empty; both empty -> 1
        both = sp == 0 and sg == 0
        for t in taus:
            r[f'nsd{t}'] = 1.0 if both else 0.0
        for d in biou_d:
            r[f'biou{d}'] = 1.0 if both else 0.0
        return r
    s_p, s_g = surface(pred), surface(gt)
    d_pg = directed_distances(pred, gt, s_g, target)
    d_gp = directed_distances(gt, pred, s_p, target)
    pooled = np.concatenate([d_pg, d_gp])
    r['n_surf_pred'], r['n_surf_gt'] = int(d_pg.size), int(d_gp.size)
    r['hd'] = float(pooled.max())
    r['hd95_max'] = float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))
    r['hd95_pooled'] = float(np.percentile(pooled, 95))
    r['hd90_max'] = float(max(np.percentile(d_pg, 90), np.percentile(d_gp, 90)))
    r['assd'] = float(pooled.mean())
    r['asd_pg'] = float(d_pg.mean()); r['asd_gp'] = float(d_gp.mean())
    for t in taus:   # normalized surface distance (surface Dice at tolerance t)
        r[f'nsd{t}'] = float(((d_pg <= t).sum() + (d_gp <= t).sum()) / pooled.size)
    for d in biou_d:  # boundary IoU (Cheng et al. 2021): inner bands of width d
        pb = pred & (distance_transform_edt(pred) <= d)
        gb = gt & (distance_transform_edt(gt) <= d)
        u = (pb | gb).sum()
        r[f'biou{d}'] = float((pb & gb).sum() / u) if u else 1.0
    return r


HIGHER_BETTER = ('dice', 'iou') + tuple(f'nsd{t}' for t in DEFAULT_TAUS) + \
                tuple(f'biou{d}' for d in DEFAULT_BIOU_D)
LOWER_BETTER = ('hd', 'hd95_max', 'hd95_pooled', 'hd90_max', 'assd', 'asd_pg', 'asd_gp')


def error_of(metric, value):
    return 1.0 - value if metric in HIGHER_BETTER else value


# ───────────────────────────── class extraction ────────────────────────────
def classes_for(rule, ncls, ds):
    if rule == 'binary':
        return [('fg', None)]
    if rule == 'fundus_cum':
        return [('disc', 1), ('cup', 2)]            # cumulative thresholds (>=)
    return [(f'c{c}', c) for c in range(1, ncls + 1)]


def masks_for(rule, label_map, cls):
    name, c = cls
    if rule == 'binary':
        return label_map > 0
    if rule == 'fundus_cum':
        return label_map >= c
    return label_map == c


# ──────────────────────────────── loading ──────────────────────────────────
def load_dump(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z['meta'])) if 'meta' in z else {}
    names = [str(n) for n in z['names']] if 'names' in z else [f'idx{i}' for i in range(len(z['gt']))]
    return meta, names, z['gt'], z['pred'], (z['domain'] if 'domain' in z else None), \
        (z['eval_idx'] if 'eval_idx' in z else None)


def load_dirs(pred_dir, gt_dir, thresh=127):
    from PIL import Image
    preds = sorted(glob.glob(os.path.join(pred_dir, '*.png')) + glob.glob(os.path.join(pred_dir, '*.npy')))
    names, G, Pm = [], [], []
    for p in preds:
        stem = os.path.splitext(os.path.basename(p))[0]
        g = [q for q in glob.glob(os.path.join(gt_dir, stem + '.*'))]
        if not g:
            continue
        rd = lambda f: np.load(f) if f.endswith('.npy') else np.array(Image.open(f).convert('L'))
        a, b = rd(p), rd(g[0])
        if a.max() > 10: a = (a > thresh).astype(np.uint8)
        if b.max() > 10: b = (b > thresh).astype(np.uint8)
        names.append(stem); Pm.append(a.astype(np.uint8)); G.append(b.astype(np.int16))
    return {}, names, np.stack(G), np.stack(Pm), None, None


# ─────────────────────────────── main scoring ──────────────────────────────
def score_dump(names, gt, pred, domain, eval_idx, args):
    ncls = int(max(gt.max(), 1))
    classes = classes_for(args.class_rule, ncls, args.dataset)
    ops = args.operators
    rows = []
    t0 = time.time()
    idx_set = set(int(i) for i in eval_idx) if (eval_idx is not None and args.eval_half_only) else None
    for i in range(len(names)):
        if idx_set is not None and i not in idx_set:
            continue
        for cls in classes:
            g = masks_for(args.class_rule, gt[i], cls)
            if g.sum() < args.min_gt_area and not args.keep_empty_gt:
                continue
            p_raw = masks_for(args.class_rule, pred[i], cls)
            for op in ops:
                p = apply_operator(p_raw, g, op)
                r = score_pair(p, g, args.distance_target, args.taus, args.biou_d)
                r.update(dict(name=args.name, dataset=args.dataset, seed=args.seed, run=args.run,
                              branch=args.branch, instrument=args.instrument,
                              distance_target=args.distance_target, class_rule=args.class_rule,
                              img=names[i], img_idx=i,
                              domain=(int(domain[i]) if domain is not None else -1),
                              cls=cls[0], operator=op))
                rows.append(r)
        if args.progress and (i + 1) % 50 == 0:
            print(f'  {i + 1}/{len(names)} images  {time.time() - t0:.0f}s', flush=True)
    return rows


def summarise(rows, taus, biou_d):
    """Means over defined rows per (cls, operator) + shares relative to raw."""
    import pandas as pd
    df = pd.DataFrame(rows)
    metrics = ['dice', 'iou'] + [f'nsd{t}' for t in taus] + [f'biou{d}' for d in biou_d] + \
              ['assd', 'asd_pg', 'hd90_max', 'hd95_max', 'hd95_pooled', 'hd']
    out = []
    for (cls, op), g in df.groupby(['cls', 'operator'], sort=False):
        raw = df[(df.cls == cls) & (df.operator == 'raw')]
        rec = dict(name=df.name.iloc[0], dataset=df.dataset.iloc[0], seed=df.seed.iloc[0],
                   run=df.run.iloc[0], branch=df.branch.iloc[0], instrument=df.instrument.iloc[0],
                   distance_target=df.distance_target.iloc[0], cls=cls, operator=op, n_rows=len(g),
                   n_pred_empty=int(g.pred_empty.sum()), ncc=float(g.ncc.mean()),
                   frag=float(g.frag.mean()))
        for m in metrics:
            v = g[m].astype(float); v_raw = raw[m].astype(float)
            rec[f'{m}'] = float(v.mean(skipna=True))
            rec[f'{m}_n'] = int(v.notna().sum())
            e_op, e_raw = error_of(m, rec[m]), error_of(m, float(v_raw.mean(skipna=True)))
            rec[f'{m}_share'] = float((e_raw - e_op) / e_raw) if e_raw > 0 else float('nan')
        out.append(rec)
    return pd.DataFrame(out)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ──────────────────────────────── selftest ─────────────────────────────────
def _disc(h, w, cy, cx, r):
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def selftest():
    """Checks the response classes of Proposition 2 on synthetic masks and the exact
    reproduction of the two HD95 definitions. Prints OK lines; exits 1 on failure."""
    H = W = 512
    gt = _disc(H, W, 256, 160, 100)
    # (1) a single-component prediction equal to GT: all errors zero / metrics perfect
    r = score_pair(gt, gt, 'mask')
    assert r['hd'] == 0 and r['assd'] == 0 and abs(r['dice'] - 1) < 1e-12 and r['nsd5'] == 1
    # (2) spurious satellite far away (D ~ 240 px): percentile gate vs graded responses
    base = score_pair(gt, gt, 'mask')
    shares_hd95, nsd_drop, assd_rise, dice_drop = [], [], [], []
    for rad in [3, 6, 9, 12, 20]:
        sat = _disc(H, W, 256, 460, rad)
        p = gt | sat
        s = score_pair(p, gt, 'mask')
        n_s, n_g = surface(sat).sum(), surface(gt).sum()
        f = n_s / (n_g + n_s)                 # fraction of the PREDICTED surface (max-of-directed N)
        f_pooled = n_s / (2 * n_g + n_s)      # fraction of the POOLED surface (medpy N; also NSD's denominator)
        shares_hd95.append((f, s['hd95_max'], s['hd95_pooled']))
        nsd_drop.append((f_pooled, 1 - s['nsd5'])); assd_rise.append((f, s['assd'])); dice_drop.append((f, 1 - s['dice']))
        assert s['hd'] > 150, 'HD must register any satellite'          # gate at 0
    # HD95 (max-of-directed): invisible below 5 % of predicted surface, decisive above
    below = [h for f, h, _ in shares_hd95 if f < 0.05]; above = [h for f, h, _ in shares_hd95 if f > 0.055]
    assert all(h <= 1.0 for h in below), f'HD95 should ignore satellites below the gate: {shares_hd95}'
    assert all(h > 150 for h in above), f'HD95 should report satellites above the gate: {shares_hd95}'
    # pooled definition needs ~2x the surface: the satellite that trips max-of-directed first must not trip pooled
    first_above = [p for p in shares_hd95 if p[0] > 0.05][0]
    assert first_above[2] <= 1.0 or first_above[0] > 0.10, f'pooled gate should sit higher: {first_above}'
    # NSD: graded and bounded — the drop equals n_S / (n_P + n_S + n_G) exactly (Proposition 2)
    for f, d in nsd_drop:
        assert abs(d - f) < 1e-9, f'NSD drop {d:.6f} should equal pooled surface fraction {f:.6f}'
    # ASSD: graded, monotone in f and unbounded in D (rises with f)
    assert all(b[1] > a[1] for a, b in zip(assd_rise, assd_rise[1:])), f'ASSD should rise with f: {assd_rise}'
    # Dice: graded, tiny
    assert all(d < 0.05 for _, d in dice_drop), f'Dice should barely move: {dice_drop}'
    # (3) the two surface-distance conventions differ on an interior border point
    p2 = _disc(H, W, 256, 160, 90)   # prediction strictly inside GT
    sm = score_pair(p2, gt, 'mask'); sb = score_pair(p2, gt, 'border')
    assert sm['asd_pg'] < 1e-9 and sb['asd_pg'] > 5, 'mask vs border convention must differ for interior surfaces'
    # (4) operators
    p = gt | _disc(H, W, 256, 460, 20)
    assert largest_cc(p).sum() == gt.sum() and oracle_filter(p, gt).sum() == gt.sum()
    ring = gt & ~_disc(H, W, 256, 160, 60)
    assert largest_cc(ring, fill=True).sum() == gt.sum() and largest_cc(ring).sum() == ring.sum()
    # (5) summary shares: HD95 share 1.0 for the satellite case, Dice share small
    rows = []
    for op in ('raw', 'lcc'):
        r = score_pair(apply_operator(p, gt, op), gt, 'mask'); r.update(dict(name='t', dataset='t', seed=0, run='t',
            branch='t', instrument='t', distance_target='mask', class_rule='binary', img='a', img_idx=0, domain=1,
            cls='fg', operator=op)); rows.append(r)
    S = summarise(rows, DEFAULT_TAUS, DEFAULT_BIOU_D).set_index('operator')
    assert S.loc['lcc', 'hd95_max_share'] > 0.99 and S.loc['lcc', 'nsd5_share'] > 0.99
    print(f'metric_family.py {VERSION} selftest OK: HD gate at 0, HD95 gate at 5 % (pooled ~2x), '
          f'NSD drop == surface fraction, ASSD graded, Dice ~inert, conventions distinct, operators OK')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dump', help='npz written by the s57 evaluators (--dump_dir)')
    ap.add_argument('--pred_dir'); ap.add_argument('--gt_dir')
    ap.add_argument('--name', default=''); ap.add_argument('--out', default='mf_scores')
    ap.add_argument('--dataset', default=''); ap.add_argument('--seed', default='')
    ap.add_argument('--run', default=''); ap.add_argument('--branch', default='')
    ap.add_argument('--instrument', default='', help='free text: census | arm_table | locked')
    ap.add_argument('--distance_target', choices=['mask', 'border'], default='mask')
    ap.add_argument('--class_rule', choices=['eq', 'fundus_cum', 'binary'], default='eq')
    ap.add_argument('--operators', nargs='+', default=OPERATORS, choices=OPERATORS)
    ap.add_argument('--taus', nargs='+', type=int, default=list(DEFAULT_TAUS))
    ap.add_argument('--biou_d', nargs='+', type=int, default=list(DEFAULT_BIOU_D))
    ap.add_argument('--eval_half_only', action='store_true',
                    help='score only the dump\'s eval_idx (arm-table instrument)')
    ap.add_argument('--min_gt_area', type=int, default=1)
    ap.add_argument('--keep_empty_gt', action='store_true')
    ap.add_argument('--progress', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.dump:
        meta, names, gt, pred, domain, eval_idx = load_dump(args.dump)
        for k in ('dataset', 'seed', 'run', 'branch', 'instrument'):
            if not getattr(args, k) and k in meta:
                setattr(args, k, str(meta[k]))
        if not args.name:
            args.name = os.path.splitext(os.path.basename(args.dump))[0]
    elif args.pred_dir and args.gt_dir:
        meta, names, gt, pred, domain, eval_idx = load_dirs(args.pred_dir, args.gt_dir)
        args.name = args.name or 'external'
    else:
        sys.exit('give --dump, or --pred_dir and --gt_dir, or --selftest')
    os.makedirs(args.out, exist_ok=True)
    rows = score_dump(names, gt, pred, domain, eval_idx, args)
    if not rows:
        sys.exit(f'{args.name}: no rows scored (check --class_rule / --eval_half_only)')
    pi = os.path.join(args.out, f'{args.name}__per_image.csv')
    write_csv(pi, rows)
    S = summarise(rows, args.taus, args.biou_d)
    S.to_csv(os.path.join(args.out, f'{args.name}__summary.csv'), index=False)
    with open(os.path.join(args.out, f'{args.name}__meta.json'), 'w') as f:
        json.dump(dict(version=VERSION, args=vars(args), dump_meta=meta, n_rows=len(rows)), f, indent=1)
    cols = ['cls', 'operator', 'dice', 'nsd5', 'assd', 'hd95_max', 'hd95_pooled', 'hd', 'hd95_max_share',
            'nsd5_share', 'assd_share', 'dice_share']
    print(S[cols].round(4).to_string(index=False))
    print(f'  rows: {len(rows)} -> {pi}')


if __name__ == '__main__':
    main()
