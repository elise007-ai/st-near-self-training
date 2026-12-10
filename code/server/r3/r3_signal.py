#!/usr/bin/env python3
"""r3_signal.py -- Chapter 3, R3 step R3-0 (PREREG/PREREG_R3.md, locked 2026-11-15, sha256 3f96d6ff...cbad). GPU.
For one seed, from the pinned R1 teacher (read-only r1_out):
  adabn      the teacher with every BatchNorm layer's running mean and variance re-estimated on the IDRiD pool
             (idrid train, 54 images): reset, momentum None (cumulative average), one pass, batch 1, full 1024
             images, fp32, no gradients, weights unchanged (prereg §2)
  tta        mean probability over the 8 dihedral views (r3_core.VIEWS), each mapped back
  adabn+tta  adabn with tta
written as uint8 dumps (R1 format, q = rint(255 p)) for the IDRiD pool and DDR valid. No IDRiD test image is read.
Checks (prereg §5), all recorded in signal_seed<s>.json, any failure STOPs:
  teacher checkpoint sha256 equals the pin; adabn: statistics finite, variances >= 0, every BN layer saw every pool
  image, every non-statistic tensor byte-identical to the teacher's, a second estimation reproduces the statistics
  (relative tolerance from the config), the statistics changed; tta: the identity view equals the plain teacher
  prediction (r1_torch.predict) within the tolerance; the plain teacher reproduces R1's stored dumps within the
  configured number of uint8 levels; image counts; probabilities in [0, 1].
The re-estimated adabn state is saved (dumps/adabn/adabn_seed<s>.pt) with its sha256, for R3-1.
cudnn runs deterministic (benchmark off) so that the reproduction check is exact.
Never overwrites; a finished seed is skipped, a partial one stops.
USAGE: python3 r3_signal.py <r1_out> <out> <r3_config> <r1_config> <seed> [--limit N]"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402
import r1_torch as T  # noqa: E402
import r3_core as R  # noqa: E402

STATS = ('running_mean', 'running_var')


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def leaf(k):
    return k.rsplit('.', 1)[-1]


def load_teacher(r1_out, seed, want, base):
    dj = json.load(open(os.path.join(r1_out, 'runs', f'teacher_seed{seed}', 'done.json')))
    if dj['ckpt_sha256'] != want:
        stop(f'teacher seed {seed}: done.json sha256 {dj["ckpt_sha256"]}, pinned {want}')
    if sha(dj['ckpt']) != want:
        stop(f'teacher seed {seed}: checkpoint file does not match its pin')
    sd = torch.load(dj['ckpt'], map_location='cpu')
    net = T.UNet(base).to(T.DEV)
    net.load_state_dict(sd['model'], strict=True)
    net.eval()
    return net


@torch.no_grad()
def view_prob(net, x, k, f, amp):
    xv = np.ascontiguousarray(R.fwd_view(x, k, f))
    with T.autocast(amp):
        lo = net(torch.from_numpy(xv)[None].to(T.DEV))
    p = torch.sigmoid(lo.float())[0].cpu().numpy().astype(np.float64)
    return np.ascontiguousarray(R.inv_view(p, k, f))


def tta(net, img, amp):
    x = C.normalise(img)
    acc, p0 = None, None
    for j, (k, f) in enumerate(R.VIEWS):
        p = view_prob(net, x, k, f, amp)
        if j == 0:
            p0 = p
        acc = p.copy() if acc is None else acc + p
    return acc / len(R.VIEWS), p0


@torch.no_grad()
def adabn(teacher, imgs):
    net = copy.deepcopy(teacher)
    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    net.train()
    for img in imgs:
        net(torch.from_numpy(C.normalise(img))[None].to(T.DEV))
    net.eval()
    return net, bns


def main():
    ap = argparse.ArgumentParser()
    for a in ('r1_out', 'out', 'config', 'r1_config'):
        ap.add_argument(a)
    ap.add_argument('seed', type=int)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg, rc = json.load(open(a.config)), json.load(open(a.r1_config))
    s, amp = a.seed, bool(rc['amp'])
    done = os.path.join(a.out, f'signal_seed{s}.json')
    if os.path.exists(done):
        print(f'  skip signal seed {s} (done)')
        return
    dirs = [R.sigdir(a.out, sig, s, ds, sp) for sig in R.GPU_SIGS for ds, sp in R.SPLITS]
    ck = os.path.join(a.out, 'dumps', 'adabn', f'adabn_seed{s}.pt')
    part = [d for d in dirs if os.path.isdir(d) and os.listdir(d)] + ([ck] if os.path.exists(ck) else [])
    if part:
        stop(f'partial signal output for seed {s}, move aside: {part[:3]}')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    t0 = time.time()
    net = load_teacher(a.r1_out, s, cfg['teacher_sha256'][str(s)], rc['base'])
    pool_st, pool_im, _ = C.load_set(a.r1_out, 'prep', 'idrid', 'train', labels=False, limit=a.limit)
    if not a.limit and len(pool_st) != cfg['expected_images']['idrid_train']:
        stop(f'pool has {len(pool_st)} images, expected {cfg["expected_images"]["idrid_train"]}')
    # ---- adabn ----
    anet, bns = adabn(net, pool_im)
    sd_t, sd_a = net.state_dict(), anet.state_dict()
    stats = {k: v for k, v in sd_a.items() if leaf(k) in STATS}
    nbt = sorted({int(v) for k, v in sd_a.items() if leaf(k) == 'num_batches_tracked'})
    weights_identical = all(torch.equal(sd_t[k], sd_a[k]) for k in sd_t if leaf(k) not in STATS + ('num_batches_tracked',))
    finite = all(bool(torch.isfinite(v).all()) for v in stats.values())
    var_ok = all(bool((v >= 0).all()) for k, v in stats.items() if leaf(k) == 'running_var')
    anet2, _ = adabn(net, pool_im)
    sd2 = anet2.state_dict()
    rep = max(float(((sd2[k] - v).abs() / (1.0 + v.abs())).max()) for k, v in stats.items())
    changed = max(float((sd_t[k] - v).abs().max()) for k, v in stats.items())
    del anet2, sd2
    ad = dict(n_bn=len(bns), num_batches_tracked=nbt, n_pool=len(pool_st), weights_identical=weights_identical,
              finite=finite, var_nonneg=var_ok, reproduce_max_rel_diff=rep, max_abs_change_vs_teacher=changed)
    ad_fail = [m for m, ok in (('no BatchNorm layer', len(bns) > 0), ('num_batches_tracked', nbt == [len(pool_st)]),
                               ('weights changed', weights_identical), ('statistics not finite', finite),
                               ('negative variance', var_ok),
                               ('not reproduced', rep <= cfg['adabn']['reproduce_rel_tol']),
                               ('statistics unchanged', changed > 0)) if not ok]
    if ad_fail:
        fp = done[:-5] + '_FAILED.json'
        if not os.path.exists(fp):
            with open(fp, 'x') as f:
                json.dump(dict(adabn=ad, failed=ad_fail), f, indent=1)
        stop(f'adabn checks failed for seed {s}: {ad_fail}')
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    torch.save(dict(model=sd_a, seed=s, n_pool=len(pool_st), pool_stems=pool_st), ck + '.tmp')
    os.replace(ck + '.tmp', ck)
    ad['state_path'], ad['state_sha256'] = os.path.abspath(ck), sha(ck)
    print(f'[adabn] seed {s}: {len(bns)} BN layers re-estimated on {len(pool_st)} pool images; reproduce rel diff '
          f'{rep:.2e}; max change {changed:.3g}')
    del pool_im
    # ---- signals ----
    res = dict(seed=s, limit=a.limit, adabn=ad, splits={}, teacher_ckpt_sha256=cfg['teacher_sha256'][str(s)],
               tta_views=[list(v) for v in R.VIEWS], cudnn_deterministic=True)
    for ds, sp in R.SPLITS:
        stems, imgs, _ = C.load_set(a.r1_out, 'prep', ds, sp, labels=False, limit=a.limit)
        key = f'{ds}_{sp}'
        if not a.limit and len(stems) != cfg['expected_images'][key]:
            stop(f'{key} has {len(stems)} images, expected {cfg["expected_images"][key]}')
        for sig in R.GPU_SIGS:
            os.makedirs(R.sigdir(a.out, sig, s, ds, sp))
        r1d = os.path.join(a.r1_out, 'dumps', 'prob', f'teacher_seed{s}', key)
        ident, maxlev, ndiff, npix = 0.0, 0, 0, 0
        pr = {sig: [1.0, 0.0] for sig in R.GPU_SIGS}
        for st, img in zip(stems, imgs):
            p_tta, p0 = tta(net, img, amp)
            p_plain = T.predict(net, img, amp).double().cpu().numpy()
            ident = max(ident, float(np.abs(p0 - p_plain).max()))
            lev = np.abs(R.quantize(p_plain).astype(np.int16) - C.read_png(os.path.join(r1d, st + '.png')).astype(np.int16))
            maxlev, ndiff, npix = max(maxlev, int(lev.max())), ndiff + int((lev > 0).sum()), npix + lev.size
            pa_tta, pa0 = tta(anet, img, amp)
            for sig, p in (('tta', p_tta), ('adabn', pa0), ('adabn+tta', pa_tta)):
                pr[sig] = [min(pr[sig][0], float(p.min())), max(pr[sig][1], float(p.max()))]
                C.write_png_x(os.path.join(R.sigdir(a.out, sig, s, ds, sp), st + '.png'), R.quantize(p))
        res['splits'][key] = dict(n_images=len(stems), tta_identity_max_abs_diff=ident, r1_dump_max_level_diff=maxlev,
                                  r1_dump_share_pixels_diff=ndiff / max(1, npix), prob_range=pr)
        print(f'[signal] seed {s} {key}: {len(stems)} images; tta identity diff {ident:.2e}; R1 dump max level '
              f'diff {maxlev} ({ndiff / max(1, npix):.2e} of pixels)')
        if ident > cfg['tta_identity_tol']:
            stop(f'tta identity view differs from the plain teacher by {ident} in {key}')
        if maxlev > cfg['r1_dump_max_level_diff']:
            stop(f'plain teacher differs from R1 stored dumps by {maxlev} levels in {key}: not the R1 teacher')
    res['seconds'] = round(time.time() - t0, 1)
    res['script_sha256'] = sha(os.path.abspath(__file__))
    with open(done, 'x') as f:
        json.dump(res, f, indent=1)
    print(f'[signal] seed {s} done in {res["seconds"]:.0f} s')


if __name__ == '__main__':
    main()
