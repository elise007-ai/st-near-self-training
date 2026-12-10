#!/usr/bin/env python3
"""patch_r7_mt.py -- makes r1_torch_s7.py, a COPY of the pinned R6-1 trainer r1_torch_s6.py, for R7 arm st-mt
(PREREG/PREREG_R7.md §3, locked, sha256 21f66112...d7d0). The original is checked by sha256 first and never edited.
Each edit sits at an anchor that must occur exactly the stated number of times. With R7_MT unset (default) the copy
trains and infers exactly as the original; every new branch is guarded by MT.
  1. after the R6 block: R7_MT ('1' = st-mt), import copy and r7_mt
  2. pool loading: st-mt loads the pool images with labels=False and no --pseudo, and uses all-zero placeholder labels
     (pool labels are never read; the loss ignores the pool half's targets)
  3. before the optimiser: guards (student mode, no nnPU priors) and the EMA model = deep copy of the initialised
     student, parameters frozen, kept in train mode as UA-MT
  4. loss: st-mt = R1's loss on the labelled half + cons_weight(it - 1) x MSE(sigmoid student on the clean pool half,
     sigmoid EMA on the noised pool half); it - 1 is UA-MT's 0-based iter_num
  5. after sched.step(): EMA update with step it - 1 (UA-MT updates before incrementing iter_num)
  6. done.json records mt and its settings
Prints the line diff. USAGE: python -I -B patch_r7_mt.py <server/r6_1/r1_torch_s6.py> <out .py>"""
import difflib
import hashlib
import os
import sys

src, dst = sys.argv[1:3]
WANT = '9c57a374be474f3140e5e50eae6f16d209e9e748252e27ca2dcf5dab8b8a7484'
t = open(src, 'rb').read()
if hashlib.sha256(t).hexdigest() != WANT:
    sys.exit('STOP: r1_torch_s6.py is not the pinned R6-1 version')
if os.path.exists(dst):
    sys.exit(f'STOP: {dst} exists')
t = t.decode('utf-8')
E = [
    ("# ---- end R6 COPY ----\n",
     "# ---- end R6 COPY ----\n"
     "# ---- R7 COPY (patch_r7_mt.py): st-mt, Mean Teacher with UA-MT settings (PREREG_R7 §3) ----\n"
     "import copy  # noqa: E402\n"
     "import r7_mt as MTM  # noqa: E402\n"
     "MT = os.environ.get('R7_MT', '') == '1'\n"
     "# ---- end R7 COPY ----\n", 1),
    ("    if a.pseudo:\n"
     "        _, pimg, plab = C.load_set(a.out, 'prep', os.environ.get('R1_POOL_DS', 'idrid'),  # R2S3 COPY\n"
     "                                   os.environ.get('R1_POOL_SPLIT', 'train'), pseudo_dir=a.pseudo, limit=a.limit)\n",
     "    if MT and a.pseudo:  # R7 COPY\n"
     "        stop('st-mt takes no --pseudo')\n"
     "    if a.pseudo or MT:  # R7 COPY\n"
     "        _, pimg, plab = C.load_set(a.out, 'prep', os.environ.get('R1_POOL_DS', 'idrid'),  # R2S3 COPY\n"
     "                                   os.environ.get('R1_POOL_SPLIT', 'train'), labels=not MT,  # R7 COPY\n"
     "                                   pseudo_dir=a.pseudo, limit=a.limit)\n"
     "        if MT:  # R7 COPY: pool labels never read; all-zero placeholders, unused by the loss\n"
     "            plab = [np.zeros(im.shape[:2], np.uint8) for im in pimg]\n", 1),
    ("    opt = torch.optim.AdamW(net.parameters(), lr=sec['lr'], weight_decay=sec['wd'])\n",
     "    ema_net = None\n"
     "    if MT:  # R7 COPY\n"
     "        if a.mode != 'student' or PRIORS is not None:\n"
     "            stop('st-mt needs --mode student and no R6_NNPU_PRIORS')\n"
     "        ema_net = copy.deepcopy(net)\n"
     "        for q in ema_net.parameters():\n"
     "            q.requires_grad_(False)\n"
     "        ema_net.train()\n"
     "    opt = torch.optim.AdamW(net.parameters(), lr=sec['lr'], weight_decay=sec['wd'])\n", 1),
    ("        loss = step_loss(lo.float(), T, V, n_ps)  # R6 COPY\n",
     "        if MT:  # R7 COPY: st-mt loss\n"
     "            if n_ps == 0:\n"
     "                stop('st-mt needs a pool half (pseudo_share > 0)')\n"
     "            with torch.no_grad(), autocast(amp):\n"
     "                lo_e = ema_net(MTM.ema_noise_torch(X[:n_ps]))\n"
     "            loss = (loss_fn(lo[n_ps:].float(), T[n_ps:], V[n_ps:])\n"
     "                    + MTM.cons_weight(it - 1) * MTM.mt_consistency_torch(lo[:n_ps].float(), lo_e.float()))\n"
     "        else:\n"
     "            loss = step_loss(lo.float(), T, V, n_ps)  # R6 COPY\n", 1),
    ("        sched.step()\n",
     "        sched.step()\n"
     "        if MT:  # R7 COPY: EMA update, UA-MT step count\n"
     "            MTM.ema_update_torch(ema_net, net, it - 1)\n", 1),
    ("                            arch=ARCH, nnpu_priors=PRIORS))  # R6 COPY\n",
     "                            arch=ARCH, nnpu_priors=PRIORS,  # R6 COPY\n"
     "                            mt=MT, mt_settings=dict(ema_decay=MTM.EMA_DECAY, weight=MTM.CONS_WEIGHT,  # R7 COPY\n"
     "                                                    ramp_len=MTM.RAMP_LEN, ramp_div=MTM.RAMP_DIV,\n"
     "                                                    noise_std=MTM.NOISE_STD, noise_clip=MTM.NOISE_CLIP)\n"
     "                            if MT else None))\n", 1),
]
u = t
for old, new, k in E:
    if u.count(old) != k:
        sys.exit(f'STOP: anchor {old.strip()[:60]!r} found {u.count(old)} times, want {k}')
    u = u.replace(old, new)
with open(dst, 'x', encoding='utf-8', newline='\n') as f:
    f.write(u)
print(''.join(difflib.unified_diff(t.splitlines(True), u.splitlines(True), 'r1_torch_s6.py', 'r1_torch_s7.py', n=0)))
print(f'wrote {dst} sha256 {hashlib.sha256(u.encode()).hexdigest()}')
