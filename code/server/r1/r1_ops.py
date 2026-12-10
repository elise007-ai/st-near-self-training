#!/usr/bin/env python3
"""r1_ops.py -- Chapter 3, R1 (PREREG/PREREG_R1.md, locked, sha256 c89a1adb...018e). CPU. Works on the teachers'
uint8 probability dumps (q = rint(255 p); q >= 128 <=> p >= 0.5, so the threshold is exact). Subcommands:
  fit     A1 (DDR valid pooled AP, seed mean), component tables on DDR valid (seeds pooled), operator fitting per lesion
          (size A, selector and keep threshold; A2), go/no-go G. Writes comp_ddr_valid.csv, units_ddr_valid.csv,
          edges_ddr_valid.csv, ops.json and gates.json (decision: go / stop_A1 / stop_G).
  pseudo  IDRiD-train pseudo-labels of one teacher seed for arms none, size, sel, oracle (prereg §4.5): kept components
          are label, removed components ignore, the rest background. Only the oracle arm reads IDRiD-train labels.
  score   descriptive, after every student exists: mask-level filtering of each teacher on IDRiD test (none, lcc, size,
          sel, oracle) and pseudo-label quality on IDRiD train per arm (prereg §5 secondary, §7).
USAGE: python3 r1_ops.py fit    <out> <config> <seeds comma> [--limit N]
       python3 r1_ops.py pseudo <out> <config> <seed> [--limit N]
       python3 r1_ops.py score  <out> <config> <seeds comma> [--limit N]"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402

ARMS_PSEUDO = ('none', 'size', 'sel', 'oracle')


def stop(msg):
    sys.exit(f'STOP: {msg}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def dump_dir(out, seed, ds, split):
    return os.path.join(out, 'dumps', 'prob', f'teacher_seed{seed}', f'{ds}_{split}')


def write_x(df, p):
    if os.path.exists(p):
        stop(f'{p} exists; nothing overwritten')
    df.to_csv(p + '.tmp', index=False)
    os.replace(p + '.tmp', p)


def write_json_x(p, d):
    with open(p, 'x') as f:
        json.dump(d, f, indent=1)


def tables(out, seeds, ds, split, limit, lesions):
    """Component, unit and edge tables from the dumps. One unit per (seed, image, lesion)."""
    Cr, Ur, Er = {l: [] for l in lesions}, {l: [] for l in lesions}, {l: [] for l in lesions}
    for seed in seeds:
        stems, _, labs = C.load_set(out, 'prep', ds, split, limit=limit, images=False)
        dd = dump_dir(out, seed, ds, split)
        for stem, lab in zip(stems, labs):
            prob = C.dequant(C.read_png(os.path.join(dd, stem + '.png')))
            for i, l in enumerate(C.LESIONS):
                if l not in lesions:
                    continue
                A = C.analyse_channel(prob[i], C.bit(lab, i))
                Ur[l].append(dict(seed=seed, stem=stem, n_gt=A['ng'], n_gt_gran=A['ngg'], n_comp=A['n']))
                if A['n']:
                    f = pd.DataFrame({k: v for k, v in A['F'].items()})
                    f.insert(0, 'stem', stem)
                    f.insert(0, 'seed', seed)
                    f['label'] = C.label_of(A)
                    Cr[l].append(f)
                for kind, E in (('plain', A['E']), ('gran', A['Eg'])):
                    if len(E):
                        Er[l].append(pd.DataFrame(dict(seed=seed, stem=stem, comp=E[:, 0], gt=E[:, 1], kind=kind)))
    res = {}
    for l in lesions:
        cols_c = C.KEY + ['comp', 'area', 'is_largest'] + C.FEATS + ['label']
        Cl = pd.concat(Cr[l], ignore_index=True) if Cr[l] else pd.DataFrame(columns=cols_c)
        El = pd.concat(Er[l], ignore_index=True) if Er[l] else pd.DataFrame(columns=C.KEY + ['comp', 'gt', 'kind'])
        res[l] = (pd.DataFrame(Ur[l]), Cl[cols_c], El)
    return res


def cmd_fit(a, cfg):
    gp = os.path.join(a.out, 'gates.json')
    if os.path.exists(gp):
        print('  skip fit (done):', json.load(open(gp))['decision'])
        return
    od = os.path.join(a.out, 'ops')
    os.makedirs(od, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(',')]
    # A1: pooled AP on DDR valid from each teacher's infer json, seed mean
    ap = {}
    for s in seeds:
        j = json.load(open(os.path.join(a.out, 'metrics', f'teacher_seed{s}_ddr_valid.json')))
        ap[s] = j['pooled_ap']
    a1 = {l: float(np.mean([ap[s][l] for s in seeds])) for l in C.LESIONS}
    a1_fail = [l for l, t in cfg['A1_min_ap'].items() if not a1[l] >= t]
    T = tables(a.out, seeds, 'ddr', 'valid', a.limit, C.LESIONS)
    ops, rows = {}, []
    for l in C.LESIONS:
        U, Cl, El = T[l]
        for nm, df in (('units', U), ('comp', Cl), ('edges', El)):
            df2 = df.copy()
            df2.insert(0, 'lesion', l)
            rows.append((nm, df2))
        ops[l] = C.fit_lesion(U, Cl, El, cfg['A2_min_false'])
        s = ops[l]['sel']
        print(f'[fit] {l}: {ops[l]["n_comp"]} components ({ops[l]["n_false"]} false), F1 none '
              f'{ops[l]["f1_none"]:.3f}, oracle {ops[l]["f1_oracle"]:.3f}, headroom {ops[l]["headroom"]:.3f}, '
              f'size A={ops[l]["size_A"]} F1 {ops[l]["f1_size"]:.3f}, sel '
              + (f't={s["threshold"]} F1 {s["f1_sel"]:.3f}' if s['fitted'] else s['reason']))
    for nm in ('units', 'comp', 'edges'):
        write_x(pd.concat([d for n, d in rows if n == nm], ignore_index=True), os.path.join(od, f'{nm}_ddr_valid.csv'))
    head = {l: ops[l]['headroom'] for l in cfg['confirmatory']}
    g_stop = all(h < cfg['G_min_headroom'] for h in head.values())
    decision = 'stop_A1' if a1_fail else ('stop_G' if g_stop else 'go')
    write_json_x(os.path.join(od, 'ops.json'), dict(ops=ops, seeds=seeds, limit=a.limit, core_sha256=sha(C.__file__),
                                                    script_sha256=sha(os.path.abspath(__file__))))
    write_json_x(gp, dict(decision=decision, A1_seed_mean_pooled_ap_ddr_valid=a1, A1_min_ap=cfg['A1_min_ap'],
                          A1_fail=a1_fail, A1_per_seed=ap, G_headroom=head, G_min_headroom=cfg['G_min_headroom'],
                          A2_not_fitted=[l for l in C.LESIONS if not ops[l]['sel']['fitted']]))
    print(f'[fit] A1 seed-mean pooled AP on DDR valid: ' + ' '.join(f'{l}={v:.3f}' for l, v in a1.items())
          + f' -> {"FAIL " + str(a1_fail) if a1_fail else "PASS"}')
    print(f'[fit] G headroom: ' + ' '.join(f'{l}={v:.3f}' for l, v in head.items()) + f' -> decision {decision}')


def cmd_pseudo(a, cfg):
    seed = int(a.seeds)
    ops = json.load(open(os.path.join(a.out, 'ops', 'ops.json')))['ops']
    stems, _, _ = C.load_set(a.out, 'prep', 'idrid', 'train', labels=False, limit=a.limit, images=False)
    dd = dump_dir(a.out, seed, 'idrid', 'train')
    for arm in ARMS_PSEUDO:
        pd_ = os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{seed}')
        marker = pd_ + '.json'
        if os.path.exists(marker):
            print(f'  skip pseudo {arm} seed {seed} (done)')
            continue
        if os.path.isdir(pd_) and os.listdir(pd_):
            stop(f'partial pseudo-labels {pd_}; move aside')
        os.makedirs(pd_, exist_ok=True)
        if arm == 'oracle':
            _, _, gts = C.load_set(a.out, 'prep', 'idrid', 'train', limit=a.limit, images=False)
        stat = {l: dict(comp=0, kept=0) for l in C.LESIONS}
        for k, stem in enumerate(stems):
            prob = C.dequant(C.read_png(os.path.join(dd, stem + '.png')))
            kept, removed = [], []
            for i, l in enumerate(C.LESIONS):
                lab, n = C.comps(prob[i] >= C.THR)
                F = C.features(prob[i], lab, n)
                label = None
                if arm == 'oracle':
                    glab, ng = C.gt_plain(C.bit(gts[k], i))
                    E = C.edges(lab, glab, ng)
                    label = np.zeros(n, int)
                    if len(E):
                        label[np.unique(E[:, 0]) - 1] = 1
                keep = C.keep_for(arm, F, ops[l], label)
                km = np.r_[False, keep][lab]
                kept.append(km)
                removed.append((lab > 0) & ~km)
                stat[l]['comp'] += n
                stat[l]['kept'] += int(keep.sum())
            C.write_png_x(os.path.join(pd_, stem + '.png'), C.encode_pseudo(kept, removed))
        write_json_x(marker, dict(arm=arm, seed=seed, n_images=len(stems), components=stat,
                                  sel_fitted={l: ops[l]['sel']['fitted'] for l in C.LESIONS},
                                  size_A={l: ops[l]['size_A'] for l in C.LESIONS}))
        print(f'[pseudo] {arm} seed {seed}: ' + ' '.join(f'{l} {v["kept"]}/{v["comp"]}' for l, v in stat.items()))


def cmd_score(a, cfg):
    od = os.path.join(a.out, 'ops')
    pm, qp = os.path.join(od, 'maskfilter_idrid_test.csv'), os.path.join(od, 'pseudo_quality_idrid_train.csv')
    if os.path.exists(pm) and os.path.exists(qp):
        print('  skip score (done)')
        return
    seeds = [int(s) for s in a.seeds.split(',')]
    ops = json.load(open(os.path.join(od, 'ops.json')))['ops']
    rows = []
    for seed in seeds:
        stems, _, labs = C.load_set(a.out, 'prep', 'idrid', 'test', limit=a.limit, images=False)
        dd = dump_dir(a.out, seed, 'idrid', 'test')
        for stem, lab in zip(stems, labs):
            prob = C.dequant(C.read_png(os.path.join(dd, stem + '.png')))
            for i, l in enumerate(C.LESIONS):
                gt = C.bit(lab, i)
                A = C.analyse_channel(prob[i], gt)
                lbl = C.label_of(A)
                for op in ('none', 'lcc', 'size', 'sel', 'oracle'):
                    keep = C.keep_for(op, A['F'], ops[l], lbl)
                    m, mask = C.mask_metrics(A, keep, gt)
                    r = dict(seed=seed, stem=stem, lesion=l, op=op,
                             ap_removed0=C.ap_exact(np.where(mask, prob[i], 0.0), gt))
                    r.update(m)
                    rows.append(r)
    write_x(pd.DataFrame(rows), pm)
    q = []
    stems, _, gts = C.load_set(a.out, 'prep', 'idrid', 'train', limit=a.limit, images=False)
    for seed in seeds:
        for arm in ARMS_PSEUDO:
            pd_ = os.path.join(a.out, 'dumps', 'pseudo', f'{arm}_seed{seed}')
            for stem, g in zip(stems, gts):
                ps = C.read_png(os.path.join(pd_, stem + '.png'))
                for i, l in enumerate(C.LESIONS):
                    gt, kept = C.bit(g, i), C.bit(ps, i)
                    ign = C.bit(ps, i + 4)
                    lab, n = C.comps(kept)
                    glab, ng = C.gt_plain(gt)
                    E = C.edges(lab, glab, ng)
                    nk, tp, det = C.lesion_counts(np.ones(n, bool), E)
                    q.append(dict(seed=seed, arm=arm, stem=stem, lesion=l, n_kept=nk, tp_pred=tp, det=det, n_gt=ng,
                                  f1=float(C.f1_vec(nk, tp, det, ng)), pix_kept=int(kept.sum()),
                                  pix_kept_true=int((kept & gt).sum()), pix_ignore=int(ign.sum()),
                                  pix_ignore_true=int((ign & gt).sum()), pix_gt=int(gt.sum())))
    write_x(pd.DataFrame(q), qp)
    print(f'[score] {len(rows)} mask-filter rows, {len(q)} pseudo-quality rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'pseudo', 'score'])
    ap.add_argument('out')
    ap.add_argument('config')
    ap.add_argument('seeds')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    dict(fit=cmd_fit, pseudo=cmd_pseudo, score=cmd_score)[a.cmd](a, cfg)


if __name__ == '__main__':
    main()
