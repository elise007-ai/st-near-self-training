#!/usr/bin/env python3
# E4 COPY of Chapter 5 r5_mnms_score.py (R5): one lesion channel instead of three structures; counts from the E4 prep.
"""e4_isic_score.py -- E4 (thesis PREREG_E4 section 5). CPU. Scores every arm's probability dump on target_test and
source_test with the pinned metric_family.score_pair (mask distance target, its defaults):
  per image: prediction = dump channel 0 at q >= 128 (<=> p >= 0.5), ground truth = label bit 0, both at the prep size
  (256 x 256, the SynFoC ISIC loader's size). A prediction and ground truth both empty score 1 (score_pair's
  convention for Dice and NSD).
Writes scores/<tag>_seed<s>_<split>.csv (dice, nsd5 and the area / empty flags per image; the case is the image),
check_score/ (the dumps and labels of the first n_check target_test images, for the local recomputation), then
score_done.json last. Never overwrites; a finished step is skipped, a partial one stops.
USAGE: python3 e4_isic_score.py <out> <e4_config> <seeds comma> [--limit N]"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import metric_family as MF  # noqa: E402

TAGS = ('teacher', 'st-none', 'st-near', 'st-posonly')
SPLITS = ('target_test', 'source_test')
KEEP = ('dice', 'nsd5', 'pred_area', 'gt_area', 'pred_empty', 'gt_empty')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def score_image(q, lab):
    r = MF.score_pair(q[..., 0] >= 128, C.bit(lab, 0))
    return dict(structure=1, **{k: r[k] for k in KEEP})


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'seeds'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seeds = [int(s) for s in a.seeds.split(',')]
    fin = os.path.join(a.out, 'score_done.json')
    if os.path.exists(fin):
        print('  skip score (done)')
        return
    part = [p for p in ('scores', 'check_score') if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial score output, move aside: {part}')
    prep = json.load(open(os.path.join(a.out, 'prep_done.json')))
    os.makedirs(os.path.join(a.out, 'scores'))
    n = {}
    for sp in SPLITS:
        stems, _, labs = C.load_set(a.out, 'prep', 'isic', sp, limit=a.limit, images=False)
        if len(stems) != prep['prepared'][sp]:
            stop(f'{sp} has {len(stems)} images, the prep wrote {prep["prepared"][sp]}')
        n[sp] = len(stems)
        for t in TAGS:
            for s in seeds:
                d = os.path.join(a.out, 'dumps', 'prob', f'{t}_seed{s}', sp)
                rows = []
                for st, lab in zip(stems, labs):
                    q = C.read_png(os.path.join(d, st + '.png'))
                    if q.shape[:2] != lab.shape:
                        stop(f'{d}/{st}: dump {q.shape} vs label {lab.shape}')
                    rows.append(dict(tag=t, seed=s, split=sp, stem=st, case=st, **score_image(q, lab)))
                with open(os.path.join(a.out, 'scores', f'{t}_seed{s}_{sp}.csv'), 'x', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                    w.writeheader()
                    w.writerows(rows)
                print(f'[score] {t} seed {s} {sp}: {len(stems)} images')
    stems, _, _ = C.load_set(a.out, 'prep', 'isic', 'target_test', labels=False, limit=a.limit, images=False)
    chk = stems[:cfg['n_check']]
    lab_dir = C.prep_dir(a.out, 'prep', 'isic', 'target_test')
    for st in chk:
        d = os.path.join(a.out, 'check_score', st)
        os.makedirs(d)
        shutil.copyfile(os.path.join(lab_dir, 'lab', st + '.png'), os.path.join(d, 'lab.png'))
        for t in TAGS:
            for s in seeds:
                shutil.copyfile(os.path.join(a.out, 'dumps', 'prob', f'{t}_seed{s}', 'target_test', st + '.png'),
                                os.path.join(d, f'{t}_seed{s}.png'))
    with open(fin, 'x') as f:
        json.dump(dict(seeds=seeds, limit=a.limit, n_images=n, tags=list(TAGS), check_stems=chk,
                       metric_family_sha256=sha(MF.__file__), metric_family_version=MF.VERSION,
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)


if __name__ == '__main__':
    main()
