#!/usr/bin/env python3
"""r7v_fine.py -- Chapter 3, R7-V (PREREG/PREREG_R7V.md). GPU. Re-runs HEI-MED test inference of ONE pinned run with
the pinned trainer's own model builder and predict() (r1_torch_s6.py, unchanged; mixed precision as in r1_config.json)
and writes, per test image holding EX, the exact inputs of r1_core.ap_exact for the EX channel: the distinct float32
probability values in descending order with the number of exudate (pos) and other (neg) pixels at each; consecutive
groups without exudate pixels are merged into one (AP is unchanged by this merge). It also writes ap_exact computed
on the same probabilities, and stops if its own compact counts do not give the same AP.
Outputs <out>/fine/<tag>_seed<s>.npz (stems, start, value, pos, neg, ap_server, n_px) and <tag>_seed<s>.json last.
The run's done.json and checkpoint file must both match the pin. Never overwrites; a finished run is skipped.
TEST MODE (R7V_TEST=1): no torch; a deterministic SYNTHETIC model with float16 logits (synthetic_prob below).
USAGE: python3 r7v_fine.py <out> <r1_config.json> <prep out (r7_out/fundus)> <run dir> <tag> <seed> <pin sha256>"""
import hashlib
import json
import os
import sys
import time
import zlib

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402

EXI = C.LESIONS.index('EX')
TEST = os.environ.get('R7V_TEST') == '1'


def stop(m):
    sys.exit(f'STOP: {m}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def compact(prob, gt):
    """(value desc, pos, neg) of one channel; consecutive groups with pos == 0 merged (value = the run's largest)."""
    u, inv = np.unique(prob.ravel(), return_inverse=True)
    g = gt.ravel()
    pos = np.bincount(inv[g], minlength=len(u))[::-1]
    neg = np.bincount(inv[~g], minlength=len(u))[::-1]
    u = u[::-1]
    isp = pos > 0
    start = isp | np.r_[True, isp[:-1]]
    idx = np.cumsum(start) - 1
    return (u[start].astype(np.float32), np.bincount(idx, pos).astype(np.int64),
            np.bincount(idx, neg).astype(np.int64))


def ap_counts(pos, neg):
    """AP from descending tie groups: sum over groups of (pos / P) x precision at that group."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    P = tp[-1]
    if P == 0:
        return float('nan')
    m = pos > 0
    return float(np.sum(pos[m] / P * tp[m] / (tp[m] + fp[m])))


def synthetic_prob(lab, tag, seed, stem):
    """SYNTHETIC stand-in model: float16 logits (ties as under mixed precision), float32 sigmoid, (4, H, W)."""
    rng = np.random.default_rng(zlib.crc32(f'r7v|{tag}|{seed}|{stem}'.encode()))
    lo = rng.normal(-7.0, 3.0, (4,) + lab.shape)
    lo[EXI] += 9.0 * C.bit(lab, EXI) * rng.uniform(0.5, 1.0)
    lo = lo.astype(np.float16).astype(np.float32)
    return (1.0 / (1.0 + np.exp(-lo))).astype(np.float32)


def main():
    out, cfgp, prep, run, tag, seed, pin = sys.argv[1:8]
    seed = int(seed)
    cfg = json.load(open(cfgp))
    fd = os.path.join(out, 'fine')
    base = os.path.join(fd, f'{tag}_seed{seed}')
    if os.path.exists(base + '.json'):
        print(f'  skip {tag} seed {seed} (done)')
        return
    if os.path.exists(base + '.npz'):
        stop(f'partial output {base}.npz; move it aside')
    os.makedirs(fd, exist_ok=True)
    dj = json.load(open(os.path.join(run, 'done.json')))
    if dj['ckpt_sha256'] != pin:
        stop(f'{run}: done.json checkpoint {dj["ckpt_sha256"]} is not the pin {pin}')
    if sha(dj['ckpt']) != pin:
        stop(f'{run}: checkpoint file {dj["ckpt"]} does not match the pin {pin}')
    extra = {}
    if TEST:
        def prob_of(im, lab, st):
            return synthetic_prob(lab, tag, seed, st)
    else:
        if os.environ.get('R6_ARCH', 'unet') != 'unet' or dj.get('arch', 'unet') != 'unet':
            stop(f'{run}: not the U-Net')
        import r1_torch_s6 as T  # pinned trainer, unchanged
        T.torch.backends.cudnn.benchmark = True
        _, sd = T.load_ckpt(run)
        net = T.make_net(cfg).to(T.DEV)
        net.load_state_dict(sd['model'], strict=True)
        net.eval()
        extra = dict(torch=T.torch.__version__, trainer_sha256=sha(T.__file__), gpu=T.torch.cuda.get_device_name(0))

        def prob_of(im, lab, st):
            return T.predict(net, im, bool(cfg['amp'])).cpu().numpy()
    t0 = time.time()
    stems, imgs, labs = C.load_set(prep, 'prep', 'heimed', 'test')
    S, start, V, PO, NE, APS, NPX = [], [0], [], [], [], [], []
    for st, im, lab in zip(stems, imgs, labs):
        gt = C.bit(lab, EXI)
        p = np.asarray(prob_of(im, lab, st), np.float32)
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            stop(f'{tag} seed {seed} {st}: probability outside [0, 1] or not finite')
        if not gt.any():
            continue
        v, po, ne = compact(p[EXI], gt)
        ap = C.ap_exact(p[EXI], gt)
        if abs(ap_counts(po, ne) - ap) > 1e-12:
            stop(f'{tag} seed {seed} {st}: compact AP {ap_counts(po, ne)} differs from ap_exact {ap}')
        S.append(st)
        V.append(v)
        PO.append(po)
        NE.append(ne)
        APS.append(ap)
        NPX.append(gt.size)
        start.append(start[-1] + len(v))
    np.savez_compressed(base + '.tmp.npz', stems=np.array(S), start=np.array(start, np.int64),
                        value=np.concatenate(V), pos=np.concatenate(PO).astype(np.int32),
                        neg=np.concatenate(NE).astype(np.int32), ap_server=np.array(APS), n_px=np.array(NPX, np.int64))
    os.replace(base + '.tmp.npz', base + '.npz')
    with open(base + '.json', 'x') as f:
        json.dump(dict(tag=tag, seed=seed, run=os.path.abspath(run), ckpt_sha256=pin, n_images_test=len(stems),
                       n_images_ex=len(S), n_groups=int(start[-1]), amp=bool(cfg['amp']), test_mode=TEST,
                       seconds=round(time.time() - t0, 1), numpy=np.__version__, npz_sha256=sha(base + '.npz'),
                       script_sha256=sha(os.path.abspath(__file__)), core_sha256=sha(C.__file__), **extra), f, indent=1)
    print(f'[r7v] {tag} seed {seed}: {len(S)} images holding EX, {start[-1]} groups, mean AP {np.mean(APS):.4f}'
          f'{" (SYNTHETIC)" if TEST else ""}')


if __name__ == '__main__':
    main()
