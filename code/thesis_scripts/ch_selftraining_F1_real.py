#!/usr/bin/env python3
"""ch_selftraining_F1_real.py -- Figure F1 of the Chapter 3 project chapter, from the REAL example returned by the
server (server/f1_example_return/f1_example_out). One IDRiD pool image (CC BY 4.0), R1 teacher seed 0, exudate
channel: the cropped image, the teacher probability map, and the st-none, st-posonly and st-near (R = 8 px) labels.
The labels are recomputed here from teacher_ex.png and checked against the returned label PNGs before plotting.
USAGE: python -I ch_selftraining_F1_real.py <f1_example_out dir> <FIGURES dir>   (outputs must not exist)"""
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

src, fd = sys.argv[1:3]
outs = [os.path.join(fd, 'ch_selftraining_F1_rules_idrid.' + e) for e in ('pdf', 'png')]
if any(os.path.exists(p) for p in outs):
    sys.exit('STOP: an output exists; nothing overwritten')
os.makedirs(fd, exist_ok=True)


def png(name):
    return np.asarray(Image.open(os.path.join(src, name)))


info = json.load(open(os.path.join(src, 'info.json')))
img = png('img.png')
q = png('teacher_ex.png').astype(np.uint8)
gt = png('gt_ex.png') > 0
pos = q >= 128
from scipy import ndimage as ndi
d = ndi.distance_transform_edt(~pos)
near = (~pos) & (d <= info['r_px'])
rec = {'label_none.png': np.where(pos, 1, 0), 'label_posonly.png': np.where(pos, 1, 2),
       'label_near.png': np.where(pos, 1, np.where(near, 2, 0))}
for name, r in rec.items():
    if not np.array_equal(png(name), r.astype(np.uint8)):
        sys.exit(f'STOP: recomputed {name} differs from the returned label')

lab_cmap = ListedColormap(['#111111', '#f2f2f2', '#d4a037'])  # 0 background, 1 foreground, 2 ignore
fig, axs = plt.subplots(1, 5, figsize=(15, 3.4))
axs[0].imshow(img)
axs[0].set_title('IDRiD pool image', fontsize=10)
axs[1].imshow(q / 255.0, cmap='viridis', vmin=0, vmax=1)
axs[1].set_title('teacher probability (EX)', fontsize=10)
axs[1].contour(gt, levels=[0.5], colors='w', linewidths=0.6)
for ax, name, t in ((axs[2], 'label_none.png', 'st-none'), (axs[3], 'label_posonly.png', 'st-posonly'),
                    (axs[4], 'label_near.png', 'st-near (R = 8 px)')):
    ax.imshow(rec[name], cmap=lab_cmap, vmin=0, vmax=2, interpolation='nearest')
    ax.set_title(t, fontsize=10)
for ax in axs:
    ax.set_xticks([])
    ax.set_yticks([])
# no title line inside the image: the chapter caption carries the counts and the colour key
print(f"IDRiD {info['stem']}: teacher-positive {info['teacher_pos']} px; st-near ignores {info['ignored_by_near']} px, "
      f"st-posonly {info['ignored_by_posonly']} px")
fig.tight_layout()
fig.savefig(outs[0])
fig.savefig(outs[1], dpi=200)
plt.close(fig)
for name in ('img.png', 'teacher_ex.png', 'gt_ex.png', 'label_none.png', 'label_posonly.png', 'label_near.png'):
    print('input ', hashlib.sha256(open(os.path.join(src, name), 'rb').read()).hexdigest()[:16], name)
for p in outs:
    print('output', hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16], p)
