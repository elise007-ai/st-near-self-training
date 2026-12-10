#!/usr/bin/env python3
"""r7_mt.py -- Chapter 3, R7 arm st-mt (PREREG/PREREG_R7.md, locked 2026-11-19, sha256 21f66112...d7d0, §3).
Mean Teacher with the official UA-MT code's settings and without its uncertainty mask
(github.com/yulequan/UA-MT, code/train_LA_meanteacher_certainty_unlabel.py; DOCS/LITERATURE_R7_POSITIONING.md §3):
  EMA      alpha_t = min(1 - 1/(t + 1), 0.99); ema = alpha ema + (1 - alpha) student, parameters only (as UA-MT);
           t is the 0-based step count before the update, as UA-MT's iter_num.
  weight   w(t) = 0.1 * exp(-5 (1 - clip(floor(t/150)/40, 0, 1))^2): ramp over 40 x 150 = 6000 iterations.
  noise    clamp(N(0, 0.1), -0.2, 0.2) on the EMA model's input only.
  loss     R1's loss on the labelled half + w(t) * mean squared error between sigmoid(student logits) on the clean
           pool half and sigmoid(EMA logits) on the noised pool half (EMA output detached). Sigmoid replaces UA-MT's
           softmax because the channels are multi-label; this is the only change.
The student is the model saved and evaluated (UA-MT saves the student).
No torch import at module level, so the numpy reference can be tested on a machine without torch."""
import math

import numpy as np

EMA_DECAY = 0.99
CONS_WEIGHT = 0.1
RAMP_LEN = 40.0
RAMP_DIV = 150
NOISE_STD, NOISE_CLIP = 0.1, 0.2


def sigmoid_rampup(cur, length):
    """UA-MT ramps.sigmoid_rampup: exp(-5 (1 - clip(cur/length, 0, 1))^2); 1.0 if length == 0."""
    if length == 0:
        return 1.0
    p = 1.0 - float(np.clip(cur, 0.0, length)) / length
    return float(math.exp(-5.0 * p * p))


def cons_weight(it):
    """Consistency weight at iteration it (UA-MT: get_current_consistency_weight(iter_num // 150))."""
    return CONS_WEIGHT * sigmoid_rampup(it // RAMP_DIV, RAMP_LEN)


def ema_alpha(step):
    """UA-MT update_ema_variables: alpha = min(1 - 1/(global_step + 1), alpha)."""
    return min(1.0 - 1.0 / (step + 1), EMA_DECAY)


# ---- numpy reference (self-test) ----
def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def mt_consistency_numpy(z_student, z_ema):
    """Mean squared error between sigmoid outputs over all elements."""
    return float(np.mean((_sig(np.asarray(z_student, np.float64)) - _sig(np.asarray(z_ema, np.float64))) ** 2))


def ema_update_numpy(ema, student, step):
    a = ema_alpha(step)
    return [a * e + (1.0 - a) * s for e, s in zip(ema, student)]


# ---- torch (server) ----
def mt_consistency_torch(z_student, z_ema):
    import torch
    return torch.mean((torch.sigmoid(z_student) - torch.sigmoid(z_ema.detach())) ** 2)


def ema_update_torch(ema_net, net, step):
    import torch
    a = ema_alpha(step)
    with torch.no_grad():
        for e, p in zip(ema_net.parameters(), net.parameters()):
            e.mul_(a).add_(p.detach(), alpha=1.0 - a)
    return a


def ema_noise_torch(x):
    import torch
    return x + torch.clamp(torch.randn_like(x) * NOISE_STD, -NOISE_CLIP, NOISE_CLIP)
