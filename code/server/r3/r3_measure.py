#!/usr/bin/env python3
"""r3_measure.py -- Chapter 3, R3 step R3-0 (PREREG/PREREG_R3.md, locked 2026-11-15, sha256 3f96d6ff...cbad). CPU.
  ens      mean of the R1 teachers' stored dumps (q / 255) over the configured seeds, quantised to the R1 format; one
           map per image, used for every seed (prereg §2). Written once for the IDRiD pool and DDR valid.
  measure  per signal (adabn, tta, ens, adabn+tta), seed, split (IDRiD pool, DDR valid), image and lesion: the counts
           of r3_core.counts against the same-seed R1 teacher dump; pooled binned AP of the signal and the teacher per
           seed, split and lesion; the gate G-R3 (r3_core.gate) on the pool. The labels are used only here, for
           measurement; no pseudo-label is built in R3-0.
  check    for the first N_CHECK pool images: the three teacher dumps, every signal dump and the packed label, copied
           so that the counts and the ensemble can be recomputed locally.
Writes counts_r3.csv, ap_r3.csv, hist_r3.npz, gates_r3.json, check/, then measure_done.json. Never overwrites.
USAGE: python3 r3_measure.py <r1_out> <out> <r3_config> <seeds comma> [--limit N]"""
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
import r3_core as R  # noqa: E402

N_CHECK = 2


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def tdir(r1_out, s, ds, sp):
    return os.path.join(r1_out, 'dumps', 'prob', f'teacher_seed{s}', f'{ds}_{sp}')


def stems_of(r1_out, ds, sp, limit):
    st, _, _ = C.load_set(r1_out, 'prep', ds, sp, labels=False, limit=limit, images=False)
    return st


def make_ens(r1_out, out, seeds, limit):
    mk = os.path.join(out, 'ens_done.json')
    if os.path.exists(mk):
        print('  skip ens (done)')
        return
    for ds, sp in R.SPLITS:
        d = R.sigdir(out, 'ens', None, ds, sp)
        if os.path.isdir(d) and os.listdir(d):
            stop(f'partial ensemble {d}; move it aside')
        os.makedirs(d, exist_ok=True)
        st = stems_of(r1_out, ds, sp, limit)
        for s_ in st:
            acc = None
            for s in seeds:
                q = C.read_png(os.path.join(tdir(r1_out, s, ds, sp), s_ + '.png')).astype(np.float64)
                acc = q if acc is None else acc + q
            p = (acc / len(seeds) / 255.0).transpose(2, 0, 1)
            C.write_png_x(os.path.join(d, s_ + '.png'), R.quantize(p))
        print(f'[ens] {ds}_{sp}: {len(st)} images from teachers {seeds}')
    with open(mk, 'x') as f:
        json.dump(dict(seeds=seeds, limit=limit), f)


def main():
    ap = argparse.ArgumentParser()
    for a in ('r1_out', 'out', 'config', 'seeds'):
        ap.add_argument(a)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seeds = [int(s) for s in a.seeds.split(',')]
    ens_seeds = [int(s) for s in cfg['seeds']] if not a.limit else seeds
    fin = os.path.join(a.out, 'measure_done.json')
    if os.path.exists(fin):
        print('  skip measure (done)')
        return
    names = ('counts_r3.csv', 'ap_r3.csv', 'hist_r3.npz', 'gates_r3.json', 'check')
    have = [n for n in names if os.path.exists(os.path.join(a.out, n))]
    if have:
        stop(f'partial measure output, move aside: {have}')
    for s in seeds:
        if not os.path.exists(os.path.join(a.out, f'signal_seed{s}.json')):
            stop(f'signal_seed{s}.json missing: run r3_signal.py first')
    make_ens(a.r1_out, a.out, ens_seeds, a.limit)
    rows, ap_rows, hist = [], [], {}
    for ds, sp in R.SPLITS:
        key = f'{ds}_{sp}'
        st, _, labs = C.load_set(a.r1_out, 'prep', ds, sp, limit=a.limit, images=False)
        for s in seeds:
            acc = {(sig, l): [np.zeros(R.NB, np.int64), np.zeros(R.NB, np.int64)]
                   for sig in ('teacher',) + R.ALL_SIGS for l in R.LESIONS}
            for stem, lab in zip(st, labs):
                tq = C.read_png(os.path.join(tdir(a.r1_out, s, ds, sp), stem + '.png'))
                sq = {sig: C.read_png(os.path.join(R.sigdir(a.out, sig, s, ds, sp), stem + '.png')) for sig in R.ALL_SIGS}
                for i, l in enumerate(R.LESIONS):
                    gt = C.bit(lab, i)
                    for sig, q in (('teacher', tq),) + tuple(sq.items()):
                        p_, n_ = R.hist_q(q[..., i], gt)
                        acc[(sig, l)][0] += p_
                        acc[(sig, l)][1] += n_
                    for sig in R.ALL_SIGS:
                        r = dict(signal=sig, seed=s, ds=key, stem=stem, lesion=l)
                        r.update(R.counts(tq[..., i], sq[sig][..., i], gt))
                        rows.append(r)
            for (sig, l), (p_, n_) in acc.items():
                hist[f'{sig}|{s}|{key}|{l}|pos'], hist[f'{sig}|{s}|{key}|{l}|neg'] = p_, n_
                ap_rows.append(dict(signal=sig, seed=s, ds=key, lesion=l, ap_pooled=R.ap_hist(p_, n_)))
        print(f'[measure] {key}: {len(st)} images, seeds {seeds}')
    with open(os.path.join(a.out, 'counts_r3.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, 'ap_r3.csv'), 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ap_rows[0]))
        w.writeheader()
        w.writerows(ap_rows)
    with open(os.path.join(a.out, 'hist_r3.npz'), 'xb') as f:
        np.savez_compressed(f, **hist)
    import pandas as pd
    g = R.gate(pd.DataFrame(rows), cfg)
    g.update(seeds=seeds, limit=a.limit)
    with open(os.path.join(a.out, 'gates_r3.json'), 'x') as f:
        json.dump(g, f, indent=1)
    for r in g['table']:
        print(f'[gate] {r["signal"]:10} {r["lesion"]}: recovery {r["recovery"]:.4f}, precision {r["precision"]:.4f} '
              f'(teacher {r["teacher_precision"]:.4f}) -> {"pass" if r["passes"] else "fail"}')
    print(f'[gate] decision {g["decision"]}, selected {g["selected"]}')
    ck = os.path.join(a.out, 'check')
    st = stems_of(a.r1_out, 'idrid', 'train', a.limit)[:N_CHECK]
    for stem in st:
        d = os.path.join(ck, stem)
        os.makedirs(d)
        shutil.copyfile(os.path.join(C.prep_dir(a.r1_out, 'prep', 'idrid', 'train'), 'lab', stem + '.png'),
                        os.path.join(d, 'lab.png'))
        for s in ens_seeds:
            shutil.copyfile(os.path.join(tdir(a.r1_out, s, 'idrid', 'train'), stem + '.png'),
                            os.path.join(d, f'teacher_seed{s}.png'))
        shutil.copyfile(os.path.join(R.sigdir(a.out, 'ens', None, 'idrid', 'train'), stem + '.png'),
                        os.path.join(d, 'ens.png'))
        for s in seeds:
            for sig in R.GPU_SIGS:
                shutil.copyfile(os.path.join(R.sigdir(a.out, sig, s, 'idrid', 'train'), stem + '.png'),
                                os.path.join(d, f'{sig}_seed{s}.png'))
    with open(fin, 'x') as f:
        json.dump(dict(result='done', seeds=seeds, ens_seeds=ens_seeds, limit=a.limit, n_rows=len(rows),
                       check_stems=st, core_sha256=sha(R.__file__), script_sha256=sha(os.path.abspath(__file__))), f,
                  indent=1)


if __name__ == '__main__':
    main()
