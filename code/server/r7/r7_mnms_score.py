#!/usr/bin/env python3
"""r2s3_score.py -- Chapter 3, plan R2 stage 3, step S3-1 (PREREG/PREREG_R2S3.md §5, amendment A1). CPU. Scores every
arm's probability dump on target_test (vendorB test) and source_test (vendors A, C, D test) with the pinned P1
metric_family.score_pair (mask distance target, its defaults):
  per slice and structure n in 1..3: prediction = dump channel n - 1 at q >= 128 (<=> p >= 0.5), ground truth =
  label bit n - 1; both at the prep size (the SynFoC M&Ms loader's 288 x 288). A structure empty in both scores 1
  (score_pair's convention for Dice and NSD).
Writes scores/<tag>_seed<s>_<split>.csv (dice, nsd5 and the area / empty flags per slice and structure; the case is
the A1 subject), check_score/ (the dumps and labels of the first n_check target_test slices, for the local
recomputation), then score_done.json last. Never overwrites; a finished step is skipped, a partial one stops.
USAGE: python3 r2s3_score.py <out> <r2s3_config> <seeds comma> [--limit N]"""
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

TAGS = ('st-b1', 'st-b2', 'st-b3')  # R6 COPY (patch_r6_1_score.py): the M&Ms baselines
if os.environ.get('R7_SCORE_TAGS'):  # R7 COPY (patch_r7_score.py)
    TAGS = tuple(os.environ['R7_SCORE_TAGS'].split(','))
SUF = os.environ.get('R7_SCORE_NAME', '')  # R7 COPY
SPLITS = ('target_test', 'source_test')
KEEP = ('dice', 'nsd5', 'pred_area', 'gt_area', 'pred_empty', 'gt_empty')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def score_slice(q, lab):
    out = []
    for i in range(3):
        r = MF.score_pair(q[..., i] >= 128, C.bit(lab, i))
        out.append(dict(structure=i + 1, **{k: r[k] for k in KEEP}))
    return out


def main():
    ap = argparse.ArgumentParser()
    for x in ('out', 'config', 'seeds'):
        ap.add_argument(x)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    seeds = [int(s) for s in a.seeds.split(',')]
    fin = os.path.join(a.out, f'score_done{SUF}.json')  # R7 COPY
    if os.path.exists(fin):
        print('  skip score (done)')
        return
    part = [p for p in (('scores', 'check_score') if not SUF else ('check_score' + SUF,))  # R7 COPY
            if os.path.exists(os.path.join(a.out, p))]
    if part:
        stop(f'partial score output, move aside: {part}')
    case = {}
    with open(os.path.join(a.out, 'prep_index.csv'), newline='') as f:
        for r in csv.DictReader(f):
            case[r['stem']] = (r['case'], r['vendor'])
    os.makedirs(os.path.join(a.out, 'scores'), exist_ok=bool(SUF))  # R7 COPY
    n = {}
    for sp in SPLITS:
        stems, _, labs = C.load_set(a.out, 'prep', 'mnms', sp, limit=a.limit, images=False)
        if not a.limit and len(stems) != cfg['expected_slices'][sp]:
            stop(f'{sp} has {len(stems)} slices, expected {cfg["expected_slices"][sp]}')
        n[sp] = len(stems)
        for t in TAGS:
            for s in seeds:
                d = os.path.join(a.out, 'dumps', 'prob', f'{t}_seed{s}', sp)
                rows = []
                for st, lab in zip(stems, labs):
                    q = C.read_png(os.path.join(d, st + '.png'))
                    if q.shape[:2] != lab.shape:
                        stop(f'{d}/{st}: dump {q.shape} vs label {lab.shape}')
                    for r in score_slice(q, lab):
                        rows.append(dict(tag=t, seed=s, split=sp, stem=st, case=case[st][0], vendor=case[st][1], **r))
                with open(os.path.join(a.out, 'scores', f'{t}_seed{s}_{sp}.csv'), 'x', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                    w.writeheader()
                    w.writerows(rows)
                print(f'[score] {t} seed {s} {sp}: {len(stems)} slices')
    stems, _, _ = C.load_set(a.out, 'prep', 'mnms', 'target_test', labels=False, limit=a.limit, images=False)
    chk = stems[:cfg['n_check']]
    lab_dir = C.prep_dir(a.out, 'prep', 'mnms', 'target_test')
    for st in chk:
        d = os.path.join(a.out, 'check_score' + SUF, st)  # R7 COPY
        os.makedirs(d)
        shutil.copyfile(os.path.join(lab_dir, 'lab', st + '.png'), os.path.join(d, 'lab.png'))
        for t in TAGS:
            for s in seeds:
                shutil.copyfile(os.path.join(a.out, 'dumps', 'prob', f'{t}_seed{s}', 'target_test', st + '.png'),
                                os.path.join(d, f'{t}_seed{s}.png'))
    with open(fin, 'x') as f:
        json.dump(dict(seeds=seeds, limit=a.limit, n_slices=n, tags=list(TAGS), check_stems=chk,
                       metric_family_sha256=sha(MF.__file__), metric_family_version=MF.VERSION,
                       script_sha256=sha(os.path.abspath(__file__))), f, indent=1)


if __name__ == '__main__':
    main()
