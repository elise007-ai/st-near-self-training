'''e4_mock_trainer.py -- SYNTHETIC stand-in for the pinned trainer r1_torch_s3.py, same command line. TEST ONLY: every output is synthetic and never evidence. Needs E4_PKG, the package folder that holds r1_core.py.'''
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ['E4_PKG'])
import r1_core as C  # noqa: E402

NOISE = {'teacher': 0.22, 'st-none': 0.20, 'st-near': 0.20, 'st-posonly': 0.22}


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def train(a, cfg):
    sec = cfg[a.mode]
    iters = a.iters or sec['iters']
    seed = a.seed + (cfg['student_seed_offset'] if a.mode == 'student' else 0)
    stems, _, _ = C.load_set(a.out, 'prep', os.environ['R1_SRC_DS'], os.environ['R1_SRC_SPLIT'], limit=a.limit, images=False)
    n_pool, init = 0, None
    if a.mode == 'teacher':
        C.load_set(a.out, 'prep', os.environ['R1_VAL_DS'], os.environ['R1_VAL_SPLIT'], limit=a.limit, images=False)
        assert os.environ['R1_VAL_LESIONS'] == 'MA'
    else:
        init = json.load(open(os.path.join(a.init_run, 'done.json')))
        ps, _, _ = C.load_set(a.out, 'prep', os.environ['R1_POOL_DS'], os.environ['R1_POOL_SPLIT'], pseudo_dir=a.pseudo, limit=a.limit)
        n_pool = len(ps)
    os.makedirs(a.run)
    os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
    k = int(hashlib.sha256(os.path.abspath(a.run).encode()).hexdigest()[:8], 16)
    open(a.ckpt, 'wb').write(np.random.default_rng(k).bytes(2048))
    d = dict(mode=a.mode, seed=a.seed, torch_seed=seed, iters=iters, ckpt=os.path.abspath(a.ckpt), ckpt_sha256=sha(a.ckpt),
             selected_it=iters, best_val_score=0.5 + (k % 100) / 1000.0, init_ckpt_sha256=init['ckpt_sha256'] if init else None,
             pseudo=os.path.abspath(a.pseudo) if a.pseudo else None, n_pseudo_per_batch=4 if n_pool else 0,
             n_ddr=len(stems), n_idrid=n_pool, limit=a.limit)
    with open(os.path.join(a.run, 'done.json'), 'x') as f:
        json.dump(d, f)


def infer(a, cfg):
    d = json.load(open(os.path.join(a.run, 'done.json')))
    assert sha(d['ckpt']) == d['ckpt_sha256'], 'checkpoint changed'
    stems, _, _ = C.load_set(a.out, 'prep', a.ds, a.split, labels=False, limit=a.limit, images=False)
    labdir = os.path.join(C.prep_dir(a.out, 'prep', a.ds, a.split), 'lab')
    os.makedirs(os.path.dirname(a.metrics), exist_ok=True)
    W = C.InferWriter(a.tag, d['seed'], a.ds, a.split, dump_dir=a.dump, labelled=a.labelled)
    rng = np.random.default_rng(d['torch_seed'] * 1000 + int(hashlib.sha256(a.tag.encode()).hexdigest()[:4], 16))
    for s in stems:
        lab = C.read_png(os.path.join(labdir, s + '.png'))
        g = C.bit(lab, 0).astype(np.float64)
        p = np.zeros((4,) + g.shape)
        p[0] = np.clip(0.1 + 0.8 * g + rng.normal(0, NOISE[a.tag], g.shape), 0, 1)
        if a.tag == 'st-posonly':
            p[0] = np.clip(p[0] + 0.15, 0, 1)
        W.add(s, p, lab if a.labelled else None)
    res = W.close(a.metrics, a.metrics[:-4] + '.npz')
    res.update(ckpt_sha256=d['ckpt_sha256'], run=os.path.abspath(a.run), ds=a.ds, split=a.split, tag=a.tag,
               dump=os.path.abspath(a.dump) if a.dump else None, seconds=0.0)
    with open(a.metrics[:-4] + '.json', 'x') as f:
        json.dump(res, f)


def main():
    if sys.argv[1] == 'env':
        os.makedirs(sys.argv[2], exist_ok=True)
        json.dump(dict(mock=True), open(os.path.join(sys.argv[2], 'env.json'), 'w'))
        return
    ap = argparse.ArgumentParser()
    for x in ('cmd', 'out', 'config'):
        ap.add_argument(x)
    for x in ('--mode', '--run', '--ckpt', '--init-run', '--pseudo', '--ds', '--split', '--tag', '--metrics', '--dump'):
        ap.add_argument(x)
    for x in ('--seed', '--limit', '--iters', '--val-every'):
        ap.add_argument(x, type=int, default=0)
    ap.add_argument('--labelled', action='store_true')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    (train if a.cmd == 'train' else infer)(a, cfg)


if __name__ == '__main__':
    main()
