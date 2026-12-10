#!/usr/bin/env python3
"""r4_pseudo.py -- Chapter 3, R4 step R4-0 (PREREG/PREREG_R4.md, locked 2026-11-16, sha256 e33a2f76...9656). CPU.
Reads the R1 server output (never writes there). In this order:
  G0        R1's stored 'none' pseudo-labels of the IDRiD pool recomputed byte for byte from the teacher dumps. STOP
            on any mismatch.
  fit       residual histograms over the non-lesion fundus pixels of DDR valid (source labels), thresholds t_b, t_d
            at budget B (r4_core.fit_threshold).
  pool      per image: fundus mask, residuals, bright and dark masks from the IMAGE ONLY; per seed: the two arms'
            pseudo-labels written from the teacher dump and the masks (no pool label is read in that call); then,
            for measurement only, the pool label is read for the coverage / cost counts, the component table and the
            pseudo-label quality table.
  ddr valid the same counts and component table (descriptive; the cost there equals B up to the integer threshold).
  gate      G-R4 (r4_core.gate) -> gates_r4.json
  check     for the first n_check pool images: image, label, fundus and both masks, teacher dumps and both arms'
            pseudo-labels, copied for the local byte-for-byte recomputation.
Outputs (never overwritten): residual_hist_ddr_valid.csv, thresholds_r4.json, counts_r4.csv, components_r4.csv,
pseudo_quality_pool.csv, gates_r4.json, check/, dumps/pseudo/<arm>_seed<s>/, r4_pseudo_done.json (last).
USAGE: python3 r4_pseudo.py <r1_out> <out> <config> <seeds comma> [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import r4_core as R  # noqa: E402


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def tdir(r1_out, s, ds, sp):
    return os.path.join(r1_out, 'dumps', 'prob', f'teacher_seed{s}', f'{ds}_{sp}')


def r1_none(q):
    kept = [q[..., i] >= R.HI_Q for i in range(4)]
    return C.encode_pseudo(kept, [np.zeros_like(k) for k in kept])


def write_csv(path, rows):
    with open(path, 'x', newline='') as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def quality(arm, seed, stem, ps, lab, fundus):
    rows = []
    any_les = (lab & 0x0F) > 0
    for i, l in enumerate(R.LESIONS):
        g, lb, ig = C.bit(lab, i), C.bit(ps, i), C.bit(ps, i + 4)
        bg = ~lb & ~ig
        rows.append(dict(arm=arm, seed=seed, stem=stem, lesion=l, gt_pixels=int(g.sum()),
                         true_label=int((g & lb).sum()), true_ignore=int((g & ig).sum()),
                         true_background=int((g & bg).sum()), false_label=int((~g & lb).sum()),
                         false_ignore=int((~g & ig).sum()),
                         fundus_background_ignored=int((fundus & ~any_les & ig).sum()),
                         fundus_background=int((fundus & ~any_les).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    for a in ('r1_out', 'out', 'config', 'seeds'):
        ap.add_argument(a)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seeds = [int(s) for s in a.seeds.split(',')]
    fin = os.path.join(a.out, 'r4_pseudo_done.json')
    if os.path.exists(fin):
        print('  skip pseudo (done)')
        return
    names = ('residual_hist_ddr_valid.csv', 'thresholds_r4.json', 'counts_r4.csv', 'components_r4.csv',
             'pseudo_quality_pool.csv', 'gates_r4.json', 'check', os.path.join('dumps', 'pseudo'))
    have = [n for n in names if os.path.exists(os.path.join(a.out, n))]
    if have:
        stop(f'partial R4-0 output, move aside: {have}')
    os.makedirs(a.out, exist_ok=True)
    # ---- G0 ----
    pool, _, _ = C.load_set(a.r1_out, 'prep', 'idrid', 'train', labels=False, limit=a.limit, images=False)
    if not a.limit and len(pool) != cfg['expected_images']['idrid_train']:
        stop(f'pool has {len(pool)} images, expected {cfg["expected_images"]["idrid_train"]}')
    g0 = {}
    for s in seeds:
        bad = [st for st in pool if not np.array_equal(
            C.read_png(os.path.join(a.r1_out, 'dumps', 'pseudo', f'none_seed{s}', st + '.png')),
            r1_none(C.read_png(os.path.join(tdir(a.r1_out, s, 'idrid', 'train'), st + '.png'))))]
        g0[s] = dict(n_images=len(pool), n_mismatch=len(bad))
        if bad:
            stop(f'G0 seed {s}: {len(bad)} stored R1 none pseudo-labels differ, e.g. {bad[:3]}')
        print(f'[g0] seed {s}: R1 none pseudo-labels reproduced on {len(pool)} images')
    # ---- fit on DDR valid ----
    vst, vimg, vlab = C.load_set(a.r1_out, 'prep', 'ddr', 'valid', limit=a.limit)
    if not a.limit and len(vst) != cfg['expected_images']['ddr_valid']:
        stop(f'DDR valid has {len(vst)} images, expected {cfg["expected_images"]["ddr_valid"]}')
    hb, hd = np.zeros(R.NBINS, np.int64), np.zeros(R.NBINS, np.int64)
    vcache = []
    for st, img, lab in zip(vst, vimg, vlab):
        fundus = R.fundus_mask(img)
        rb, rd = R.residuals(img, fundus)
        nl = fundus & ((lab & 0x0F) == 0)
        hb += R.hist_residual(rb, nl)
        hd += R.hist_residual(rd, nl)
        vcache.append((st, lab, fundus, rb, rd))
    del vimg
    tb, td = R.fit_threshold(hb), R.fit_threshold(hd)
    if tb is None or td is None:
        stop('no non-lesion fundus pixel on DDR valid')
    write_csv(os.path.join(a.out, 'residual_hist_ddr_valid.csv'),
              [dict(value=v - 256, bright_count=int(hb[v]), dark_count=int(hd[v])) for v in range(R.NBINS)])
    with open(os.path.join(a.out, 'thresholds_r4.json'), 'x') as f:
        json.dump(dict(t_bright=tb, t_dark=td, budget=R.BUDGET, n_nonlesion_fundus_pixels=int(hb.sum()),
                       n_images=len(vst), constants=dict(erode=R.ERODE, block=R.BLOCK, median=R.MED, uniform=R.UNI)),
                  f, indent=1)
    print(f'[fit] DDR valid: {len(vst)} images, {int(hb.sum())} non-lesion fundus pixels, t_bright {tb}, t_dark {td}')
    # ---- pool: masks, pseudo-labels, then measurement ----
    CNT, COMP, Q = [], [], []
    for arm in R.ARMS:
        for s in seeds:
            os.makedirs(os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}'))
    ck = os.path.join(a.out, 'check')
    pst, pimg, _ = C.load_set(a.r1_out, 'prep', 'idrid', 'train', labels=False, limit=a.limit)
    for k, (st, img) in enumerate(zip(pst, pimg)):
        fundus = R.fundus_mask(img)
        rb, rd = R.residuals(img, fundus)
        bright, dark = R.masks(rb, rd, tb, td)
        qs = {s: C.read_png(os.path.join(tdir(a.r1_out, s, 'idrid', 'train'), st + '.png')) for s in seeds}
        built = {}
        for s in seeds:
            for arm in R.ARMS:
                ps = R.build(qs[s], arm, bright, dark)
                C.write_png_x(os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{s}', st + '.png'), ps)
                built[(arm, s)] = ps
        # measurement only from here on
        lab = C.read_png(os.path.join(C.prep_dir(a.r1_out, 'prep', 'idrid', 'train'), 'lab', st + '.png'))
        any_les = (lab & 0x0F) > 0
        for s in seeds:
            for arm in R.ARMS:
                for i, l in enumerate(R.LESIONS):
                    ign = R.ignore_set(qs[s][..., i], arm, R.mask_for(i, bright, dark))
                    r = dict(arm=arm, ds='idrid_train', seed=s, stem=st, lesion=l)
                    r.update(R.counts(qs[s][..., i], C.bit(lab, i), ign, fundus, any_les))
                    CNT.append(r)
                Q += quality(arm, s, st, built[(arm, s)], lab, fundus)
        COMP += R.component_rows(lab, qs, rb, rd, 'idrid_train', st)
        if k < cfg['n_check']:
            d = os.path.join(ck, st)
            os.makedirs(d)
            shutil.copyfile(os.path.join(C.prep_dir(a.r1_out, 'prep', 'idrid', 'train'), 'img', st + '.png'),
                            os.path.join(d, 'img.png'))
            C.write_png_x(os.path.join(d, 'lab.png'), lab)
            for nm, m in (('fundus', fundus), ('bright', bright), ('dark', dark)):
                C.write_png_x(os.path.join(d, nm + '.png'), m.astype(np.uint8) * 255)
            for s in seeds:
                C.write_png_x(os.path.join(d, f'teacher_seed{s}.png'), qs[s])
                for arm in R.ARMS:
                    C.write_png_x(os.path.join(d, f'{arm}_seed{s}.png'), built[(arm, s)])
    del pimg
    print(f'[pool] {len(pst)} images: masks, pseudo-labels for {R.ARMS} x seeds {seeds}, counts, components')
    # ---- DDR valid counts and components (descriptive) ----
    for st, lab, fundus, rb, rd in vcache:
        bright, dark = R.masks(rb, rd, tb, td)
        qs = {s: C.read_png(os.path.join(tdir(a.r1_out, s, 'ddr', 'valid'), st + '.png')) for s in seeds}
        any_les = (lab & 0x0F) > 0
        for s in seeds:
            for arm in R.ARMS:
                for i, l in enumerate(R.LESIONS):
                    ign = R.ignore_set(qs[s][..., i], arm, R.mask_for(i, bright, dark))
                    r = dict(arm=arm, ds='ddr_valid', seed=s, stem=st, lesion=l)
                    r.update(R.counts(qs[s][..., i], C.bit(lab, i), ign, fundus, any_les))
                    CNT.append(r)
        COMP += R.component_rows(lab, qs, rb, rd, 'ddr_valid', st)
    print(f'[ddr_valid] {len(vcache)} images: counts and components')
    write_csv(os.path.join(a.out, 'counts_r4.csv'), CNT)
    write_csv(os.path.join(a.out, 'components_r4.csv'), COMP)
    write_csv(os.path.join(a.out, 'pseudo_quality_pool.csv'), Q)
    import pandas as pd
    D = pd.DataFrame(CNT)
    g = R.gate(D, cfg)
    g.update(seeds=seeds, limit=a.limit, t_bright=tb, t_dark=td)
    with open(os.path.join(a.out, 'gates_r4.json'), 'x') as f:
        json.dump(g, f, indent=1)
    rat = R.ratios(D)
    for _, r in rat[rat.ds == 'idrid_train'].iterrows():
        print(f'[gate] {r.arm:8} {r.lesion}: coverage {r.coverage:.4f}, cost {r.cost:.4f} (miss share {r.miss_share:.3f})')
    print(f'[gate] G-R4 ({g["lesion"]}, cand): coverage {g["coverage"]:.4f} >= {g["min_coverage"]} and cost '
          f'{g["cost"]:.4f} <= {g["max_cost"]} -> st-cand {"runs" if g["cand_runs"] else "is dropped"}')
    with open(fin, 'x') as f:
        json.dump(dict(result='done', seeds=seeds, limit=a.limit, g0=g0, n_pool=len(pst), n_ddr_valid=len(vst),
                       check_stems=pst[:cfg['n_check']], core_sha256=sha(R.__file__),
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)


if __name__ == '__main__':
    main()
