#!/usr/bin/env python3
"""r1_torch.py -- Chapter 3, R1 (PREREG/PREREG_R1.md, locked, sha256 c89a1adb...018e). GPU. Three subcommands:
  env    writes env.json (torch, CUDA, GPU); STOP if CUDA is not available
  train  teacher (DDR train; checkpoint = best mean pooled AP over EX and HE on DDR valid, prereg §4.1) or student
         (initialised from the same-seed teacher, strict load and sha256 check; DDR train plus, if --pseudo, IDRiD train
         pseudo-labels with ignore bits, equal sampling; fixed iterations, final checkpoint, prereg §4.6)
  infer  one checkpoint (sha256 checked against its done.json) on one split: per-image metrics and histograms via
         r1_core.InferWriter, optional uint8 probability dumps. Unlabelled splits (IDRiD train) never read GT.
Every probability is asserted finite and in [0, 1]. Outputs are never overwritten; a finished step is skipped, a
partial one stops the run.
USAGE: python3 r1_torch.py env <out>
       python3 r1_torch.py train <out> <config> --mode teacher|student --seed S --run DIR --ckpt FILE
                [--init-run DIR] [--pseudo DIR] [--limit N] [--iters N] [--val-every N]
       python3 r1_torch.py infer <out> <config> --run DIR --ds ddr|idrid --split S --tag ARM --metrics CSV
                [--labelled] [--dump DIR] [--limit N]"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import r1_core as C  # noqa: E402

DEV = 'cuda'
# ---- R6 COPY (patch_r6_1.py): backbone switch, nnPU loss, flip uncertainty ----
import r6_core as K  # noqa: E402
ARCH = os.environ.get('R6_ARCH', 'unet')
PRIORS = [float(x) for x in os.environ['R6_NNPU_PRIORS'].split(',')] if os.environ.get('R6_NNPU_PRIORS') else None
FLIPS = (('h', lambda a: a[:, ::-1], lambda p: p[:, :, ::-1]), ('v', lambda a: a[::-1], lambda p: p[:, ::-1]),
         ('hv', lambda a: a[::-1, ::-1], lambda p: p[:, ::-1, ::-1]))


class DeepLab(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models.segmentation import deeplabv3_resnet50
        self.m = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=4, aux_loss=False)

    def forward(self, x):
        return self.m(x)['out']


def make_net(cfg):
    if ARCH == 'unet':
        return UNet(cfg['base'])
    if ARCH == 'deeplab':
        return DeepLab()
    stop(f'unknown R6_ARCH {ARCH}')


def nnpu_torch(lo, T, pri, beta=0.0, gamma=1.0):
    """nnPU risk (A1.2), mean over channels; positives T > 0.5, unlabelled the rest; logistic loss via softplus."""
    rs = []
    for c in range(lo.shape[1]):
        z, p = lo[:, c].reshape(-1), T[:, c].reshape(-1) > 0.5
        u = ~p
        zero = z.sum() * 0.0
        rpp = F.softplus(-z[p]).mean() if bool(p.any()) else zero
        rpn = F.softplus(z[p]).mean() if bool(p.any()) else zero
        run = F.softplus(z[u]).mean() if bool(u.any()) else zero
        rn = run - pri[c] * rpn
        rs.append(pri[c] * rpp + rn if float(rn) >= -beta else -gamma * rn)
    return torch.stack(rs).mean()


def step_loss(lo, T, V, n_ps):
    if PRIORS is None or n_ps == 0:
        return loss_fn(lo, T, V)
    return loss_fn(lo[n_ps:], T[n_ps:], V[n_ps:]) + nnpu_torch(lo[:n_ps], T[:n_ps], PRIORS)
# ---- end R6 COPY ----
# ---- R7 COPY (patch_r7_mt.py): st-mt, Mean Teacher with UA-MT settings (PREREG_R7 §3) ----
import copy  # noqa: E402
import r7_mt as MTM  # noqa: E402
MT = os.environ.get('R7_MT', '') == '1'
# ---- end R7 COPY ----


def stop(msg):
    sys.exit(f'STOP: {msg}')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json_x(p, d):
    with open(p, 'x') as f:
        json.dump(d, f, indent=1)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Plain 2D U-Net: 5 levels (base, 2b, 4b, 8b, 16b), max-pool down, transposed-conv up, 4 output logits."""

    def __init__(self, base=32, n_out=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(5)]
        self.enc = nn.ModuleList([block(3 if i == 0 else ch[i - 1], ch[i]) for i in range(5)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(4, 0, -1)])
        self.dec = nn.ModuleList([block(2 * ch[i - 1], ch[i - 1]) for i in range(4, 0, -1)])
        self.head = nn.Conv2d(ch[0], n_out, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)


def loss_fn(logit, t, v):
    """BCE + soft Dice per channel (prereg §4.1); pixels with valid = 0 (ignored pseudo-label components) carry no
    loss."""
    bce = (F.binary_cross_entropy_with_logits(logit, t, reduction='none') * v).sum() / v.sum().clamp_min(1.0)
    p = torch.sigmoid(logit)
    inter = (p * t * v).sum((0, 2, 3))
    den = ((p + t) * v).sum((0, 2, 3))
    return bce + (1.0 - (2.0 * inter + 1.0) / (den + 1.0)).mean()


def autocast(on):
    return torch.autocast('cuda', dtype=torch.float16, enabled=on)


@torch.no_grad()
def predict(net, img, amp):
    x = torch.from_numpy(C.normalise(img))[None].to(DEV)
    with autocast(amp):
        lo = net(x)
    return torch.sigmoid(lo.float())[0]


@torch.no_grad()
def validate(net, imgs, labs, amp):
    """Pooled AP per lesion on DDR valid, same binning as r1_core.hist_counts."""
    net.eval()
    pos, neg = np.zeros((4, C.NB), np.int64), np.zeros((4, C.NB), np.int64)
    for im, lb in zip(imgs, labs):
        p = predict(net, im, amp).double()
        b = torch.clamp(torch.floor(p * (C.NB - 1)).long(), 0, C.NB - 1)
        g = torch.from_numpy(lb).to(DEV)
        for i in range(4):
            gi = ((g >> i) & 1).bool()
            pos[i] += torch.bincount(b[i][gi], minlength=C.NB).cpu().numpy()
            neg[i] += torch.bincount(b[i][~gi], minlength=C.NB).cpu().numpy()
    net.train()
    return {l: C.ap_hist(pos[i], neg[i]) for i, l in enumerate(C.LESIONS)}


def lr_at(it, iters, warm):
    if warm and it <= warm:
        return it / warm
    return 0.5 * (1.0 + math.cos(math.pi * (it - warm) / max(1, iters - warm)))


def load_ckpt(run):
    dj = os.path.join(run, 'done.json')
    if not os.path.exists(dj):
        stop(f'{run} has no done.json')
    d = json.load(open(dj))
    if sha(d['ckpt']) != d['ckpt_sha256']:
        stop(f'checkpoint {d["ckpt"]} does not match its sha256 in {dj}')
    sd = torch.load(d['ckpt'], map_location='cpu')
    return d, sd


def train(a, cfg):
    done = os.path.join(a.run, 'done.json')
    if os.path.exists(done):
        print(f'  skip train {a.run} (done)')
        return
    if os.path.exists(a.run) and os.listdir(a.run):
        stop(f'partial run {a.run}; move it aside')
    if os.path.exists(a.ckpt):
        stop(f'{a.ckpt} exists without done.json; move it aside')
    os.makedirs(a.run, exist_ok=True)
    os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
    sec = cfg[a.mode]
    iters = a.iters or sec['iters']
    seed = a.seed + (cfg['student_seed_offset'] if a.mode == 'student' else 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    _, dimg, dlab = C.load_set(a.out, 'prep', os.environ.get('R1_SRC_DS', 'ddr'),  # R2S3 COPY
                               os.environ.get('R1_SRC_SPLIT', 'train'), limit=a.limit)
    pimg = plab = None
    if MT and a.pseudo:  # R7 COPY
        stop('st-mt takes no --pseudo')
    if a.pseudo or MT:  # R7 COPY
        _, pimg, plab = C.load_set(a.out, 'prep', os.environ.get('R1_POOL_DS', 'idrid'),  # R2S3 COPY
                                   os.environ.get('R1_POOL_SPLIT', 'train'), labels=not MT,  # R7 COPY
                                   pseudo_dir=a.pseudo, limit=a.limit)
        if MT:  # R7 COPY: pool labels never read; all-zero placeholders, unused by the loss
            plab = [np.zeros(im.shape[:2], np.uint8) for im in pimg]
    if a.mode == 'teacher':
        _, vimg, vlab = C.load_set(a.out, 'prep', os.environ.get('R1_VAL_DS', 'ddr'),  # R2S3 COPY
                                   os.environ.get('R1_VAL_SPLIT', 'valid'), limit=a.limit)
        val_every = a.val_every or sec['val_every']
    net = make_net(cfg).to(DEV)  # R6 COPY
    init = None
    if a.mode == 'student':
        if not a.init_run:
            stop('student needs --init-run')
        init, sd = load_ckpt(a.init_run)
        net.load_state_dict(sd['model'], strict=True)
    ema_net = None
    if MT:  # R7 COPY
        if a.mode != 'student' or PRIORS is not None:
            stop('st-mt needs --mode student and no R6_NNPU_PRIORS')
        ema_net = copy.deepcopy(net)
        for q in ema_net.parameters():
            q.requires_grad_(False)
        ema_net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=sec['lr'], weight_decay=sec['wd'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_at(i + 1, iters, sec['warmup']))
    amp = bool(cfg['amp'])
    scaler = (torch.amp.GradScaler('cuda', enabled=amp) if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=amp))
    bs, crop = cfg['batch'], cfg['crop']
    n_ps = int(round(bs * sec.get('pseudo_share', 0.0))) if pimg is not None else 0
    log, best, best_it = [], -1.0, 0
    logf = os.path.join(a.run, 'train_log.csv')
    net.train()
    for it in range(1, iters + 1):
        xs, ts, vs = [], [], []
        for j in range(bs):
            src_i, src_l = (pimg, plab) if j < n_ps else (dimg, dlab)
            k = int(rng.integers(0, len(src_i)))
            x, t, v = C.sample_crop(src_i[k], src_l[k], crop, rng, cfg['aug'])
            xs.append(x), ts.append(t), vs.append(v)
        X, T, V = (torch.from_numpy(np.stack(z)).to(DEV, non_blocking=True) for z in (xs, ts, vs))
        with autocast(amp):
            lo = net(X)
        if MT:  # R7 COPY: st-mt loss
            if n_ps == 0:
                stop('st-mt needs a pool half (pseudo_share > 0)')
            with torch.no_grad(), autocast(amp):
                lo_e = ema_net(MTM.ema_noise_torch(X[:n_ps]))
            loss = (loss_fn(lo[n_ps:].float(), T[n_ps:], V[n_ps:])
                    + MTM.cons_weight(it - 1) * MTM.mt_consistency_torch(lo[:n_ps].float(), lo_e.float()))
        else:
            loss = step_loss(lo.float(), T, V, n_ps)  # R6 COPY
        if not torch.isfinite(loss):
            stop(f'non-finite loss at iteration {it} in {a.run}')
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if MT:  # R7 COPY: EMA update, UA-MT step count
            MTM.ema_update_torch(ema_net, net, it - 1)
        row = None
        if it % 50 == 0 or it == iters:
            row = dict(it=it, loss=float(loss), lr=float(opt.param_groups[0]['lr']), sec=round(time.time() - t0, 1))
        if a.mode == 'teacher' and (it % val_every == 0 or it == iters):
            ap = validate(net, vimg, vlab, amp)
            fin = [v for v in (ap[l] for l in os.environ.get('R1_VAL_LESIONS', 'EX,HE').split(','))  # R2S3 COPY
                   if np.isfinite(v)]
            score = float(np.mean(fin)) if fin else float('nan')
            if not np.isfinite(score) and a.limit:
                score = 0.0
            row = row or dict(it=it, loss=float(loss), lr=float(opt.param_groups[0]['lr']),
                              sec=round(time.time() - t0, 1))
            row.update({f'val_ap_{l}': v for l, v in ap.items()}, val_score=score)
            if np.isfinite(score) and score > best:
                best, best_it = score, it
                torch.save(dict(model=net.state_dict(), it=it), a.ckpt + '.tmp')
                os.replace(a.ckpt + '.tmp', a.ckpt)
        if row:
            log.append(row)
            print(f'  {os.path.basename(a.run)} ' + ' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'
                                                         for k, v in row.items()), flush=True)
    if a.mode == 'student':
        torch.save(dict(model=net.state_dict(), it=iters), a.ckpt + '.tmp')
        os.replace(a.ckpt + '.tmp', a.ckpt)
        best_it = iters
    if not os.path.exists(a.ckpt):
        stop(f'no checkpoint saved in {a.run} (validation score never finite)')
    import pandas as pd
    pd.DataFrame(log).to_csv(logf, index=False)
    write_json_x(done, dict(mode=a.mode, seed=a.seed, torch_seed=seed, iters=iters, ckpt=os.path.abspath(a.ckpt),
                            ckpt_sha256=sha(a.ckpt), selected_it=best_it, best_val_score=best,
                            init_ckpt_sha256=init['ckpt_sha256'] if init else None,
                            pseudo=os.path.abspath(a.pseudo) if a.pseudo else None, n_pseudo_per_batch=n_ps,
                            n_ddr=len(dimg), n_idrid=len(pimg) if pimg is not None else 0, limit=a.limit,
                            script_sha256=sha(os.path.abspath(__file__)), core_sha256=sha(C.__file__),
                            config_sha256=sha(a.config), seconds=round(time.time() - t0, 1),
                            arch=ARCH, nnpu_priors=PRIORS,  # R6 COPY
                            mt=MT, mt_settings=dict(ema_decay=MTM.EMA_DECAY, weight=MTM.CONS_WEIGHT,  # R7 COPY
                                                    ramp_len=MTM.RAMP_LEN, ramp_div=MTM.RAMP_DIV,
                                                    noise_std=MTM.NOISE_STD, noise_clip=MTM.NOISE_CLIP)
                            if MT else None))
    print(f'[train] {a.run}: done, checkpoint it {best_it}, {time.time() - t0:.0f} s')


def infer(a, cfg):
    npz = a.metrics[:-4] + '.npz'
    info = a.metrics[:-4] + '.json'
    if os.path.exists(info):
        print(f'  skip infer {a.metrics} (done)')
        return
    for p in (a.metrics, npz):
        if os.path.exists(p):
            stop(f'partial infer output {p}; move it aside')
    if a.dump and os.path.isdir(a.dump) and os.listdir(a.dump):
        stop(f'partial dump {a.dump}; move it aside')
    os.makedirs(os.path.dirname(a.metrics), exist_ok=True)
    UNC = os.environ.get('R6_UNC_DUMP', '')  # R6 COPY
    if UNC:
        if os.path.isdir(UNC) and os.listdir(UNC):
            stop(f'partial uncertainty dump {UNC}; move it aside')
        os.makedirs(UNC, exist_ok=True)
    d, sd = load_ckpt(a.run)
    net = make_net(cfg).to(DEV)  # R6 COPY
    net.load_state_dict(sd['model'], strict=True)
    net.eval()
    stems, imgs, labs = C.load_set(a.out, 'prep', a.ds, a.split, labels=a.labelled, limit=a.limit)
    W = C.InferWriter(a.tag, d['seed'], a.ds, a.split, dump_dir=a.dump, labelled=a.labelled)
    t0 = time.time()
    for k, (s, im) in enumerate(zip(stems, imgs)):
        p = predict(net, im, bool(cfg['amp'])).cpu().numpy()
        if UNC:  # R6 COPY: flip uncertainty (A1.4)
            p4 = [p] + [fb(predict(net, np.ascontiguousarray(fi(im)), bool(cfg['amp'])).cpu().numpy())
                        for _, fi, fb in FLIPS]
            C.write_png_x(os.path.join(UNC, s + '.png'), K.unc_quant(np.stack(p4)))
        W.add(s, p, labs[k] if a.labelled else None)
    res = W.close(a.metrics, npz)
    res.update(ckpt_sha256=d['ckpt_sha256'], run=os.path.abspath(a.run), ds=a.ds, split=a.split, tag=a.tag,
               dump=os.path.abspath(a.dump) if a.dump else None, seconds=round(time.time() - t0, 1))
    write_json_x(info, res)
    ap = ' '.join(f'{l}={v:.3f}' for l, v in res['pooled_ap'].items())
    print(f'[infer] {a.tag} seed {d["seed"]} {a.ds} {a.split}: {res["n_images"]} images, p in '
          f'[{res["pmin"]:.3g}, {res["pmax"]:.3g}] {ap}')


def env(out):
    if not torch.cuda.is_available():
        stop('CUDA is not available')
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, 'env.json')
    d = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
             gpu=torch.cuda.get_device_name(0), n_gpu=torch.cuda.device_count(), numpy=np.__version__,
             python=sys.version.split()[0])
    if not os.path.exists(p):
        write_json_x(p, d)
    print('[env] ' + json.dumps(d))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'env':
        return env(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'infer'])
    ap.add_argument('out')
    ap.add_argument('config')
    ap.add_argument('--mode', choices=['teacher', 'student'])
    ap.add_argument('--seed', type=int)
    ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt')
    ap.add_argument('--init-run')
    ap.add_argument('--pseudo')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--iters', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=0)
    ap.add_argument('--ds')
    ap.add_argument('--split')
    ap.add_argument('--tag')
    ap.add_argument('--metrics')
    ap.add_argument('--labelled', action='store_true')
    ap.add_argument('--dump')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    torch.backends.cudnn.benchmark = True
    (train if a.cmd == 'train' else infer)(a, cfg)


if __name__ == '__main__':
    main()
