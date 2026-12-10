'''Figure 5.2 of Chapter 5, Section 5.4: the three pseudo-label rules on one real IDRiD pool image.
Redraws the example returned by the server (SERVER/f1_example_return/f1_example_out): IDRiD_15 (CC BY 4.0), chosen
by a fixed rule (median exudate pixel count among the pool images holding exudates), teacher seed 0, exudate channel.
Replaces CODE/ch_selftraining_F1_real.py, which drew the same example at 15 in wide; this one is drawn at the printed
width. The labels are recomputed here from teacher_ex.png and checked against the returned label PNGs before plotting.
Panel a) is the whole image with a box; panels b) to e) show that box: the 256 px window, on a 32 px grid, that holds
the most ground-truth exudate pixels (so the 8 px band is visible at print size).
Usage: python -I ch5_fig_rules_idrid.py <f1_example_out dir> <out dir>   Writes ch5_F2_rules_idrid.pdf and .png.
Needs matplotlib, numpy, scipy and PIL in CODE/_lib (git-ignored). Refuses to overwrite. Prints sha256 of inputs
and outputs. Drawn at 455.24 pt = 6.30 in with every text at 10.5 pt (NJUST rule F18), with fit assertions.
'''
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib'))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FS = 10.5                     # F18: 5号
WIDTH_IN = 455.24 / 72.27     # \textwidth from main.log
INK, GOLD = '#0b0b0b', '#d4a037'
LAB_CMAP = ListedColormap(['#111111', '#f2f2f2', GOLD])   # 0 background, 1 foreground, 2 untaught
WIN, STEP = 256, 32
INPUTS = ('img.png', 'teacher_ex.png', 'gt_ex.png', 'label_none.png', 'label_posonly.png', 'label_near.png',
          'info.json')
OUT = 'ch5_F2_rules_idrid'


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def densest_window(mask):
    c = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = None
    for y in range(0, mask.shape[0] - WIN + 1, STEP):
        for x in range(0, mask.shape[1] - WIN + 1, STEP):
            s = c[y + WIN, x + WIN] - c[y, x + WIN] - c[y + WIN, x] + c[y, x]
            if best is None or s > best[0]:
                best = (int(s), y, x)
    return best


def main():
    src, out = sys.argv[1:3]
    outs = [os.path.join(out, OUT + '.' + e) for e in ('pdf', 'png')]
    if any(os.path.exists(p) for p in outs):
        sys.exit('STOP: an output exists; nothing overwritten')
    os.makedirs(out, exist_ok=True)

    def png(name):
        return np.asarray(Image.open(os.path.join(src, name)))

    info = json.load(open(os.path.join(src, 'info.json')))
    img = png('img.png')
    q = png('teacher_ex.png').astype(np.uint8)
    gt = png('gt_ex.png') > 0
    pos = q >= 128
    near = (~pos) & (ndi.distance_transform_edt(~pos) <= info['r_px'])
    rec = {'label_none.png': np.where(pos, 1, 0), 'label_posonly.png': np.where(pos, 1, 2),
           'label_near.png': np.where(pos, 1, np.where(near, 2, 0))}
    for name, r in rec.items():
        if not np.array_equal(png(name), r.astype(np.uint8)):
            sys.exit(f'STOP: recomputed {name} differs from the returned label')
    assert int(pos.sum()) == info['teacher_pos'] and int(gt.sum()) == info['gt_ex']
    assert int(near.sum()) == info['ignored_by_near'] and int((~pos).sum()) == info['ignored_by_posonly']

    n_win, y0, x0 = densest_window(gt)
    sl = (slice(y0, y0 + WIN), slice(x0, x0 + WIN))

    plt.rcParams.update({'font.size': FS})
    gap_in, left_in, right_in = 0.07, 0.0, 0.0
    w_in = (WIDTH_IN - left_in - right_in - 4 * gap_in) / 5
    fig_h = w_in + 0.74
    fig = plt.figure(figsize=(WIDTH_IN, fig_h))
    top = 1 - (0.02 + w_in) / fig_h                       # bottom edge of the image panels, figure units
    axs = [fig.add_axes([(left_in + i * (w_in + gap_in)) / WIDTH_IN, top, w_in / WIDTH_IN, w_in / fig_h])
           for i in range(5)]
    axs[0].imshow(img, interpolation='lanczos')
    axs[0].add_patch(Rectangle((x0, y0), WIN, WIN, fill=False, ec='white', lw=1.0))
    im = axs[1].imshow(q[sl] / 255.0, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    axs[1].contour(gt[sl].astype(float), levels=[0.5], colors='white', linewidths=0.6)
    for ax, name in zip(axs[2:], ('label_none.png', 'label_posonly.png', 'label_near.png')):
        ax.imshow(rec[name][sl], cmap=LAB_CMAP, vmin=0, vmax=2, interpolation='nearest')
    # the probability scale of panel b), as a thin bar under it
    pb = axs[1].get_position()
    cax = fig.add_axes([pb.x0 + 0.1 * pb.width, top - 0.11 / fig_h, 0.8 * pb.width, 0.06 / fig_h])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=FS, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    labels = ('a) image', 'b) teacher\nprobability (1)', 'c) plain\nself-training', 'd) st-posonly',
              'e) st-near,\nR = 8 px')
    texts = []
    for ax, lab in zip(axs, labels):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        texts.append(ax.text(0.5, -0.04, lab, transform=ax.transAxes, ha='center', va='top', fontsize=FS,
                             color=INK, linespacing=1.1))

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    # the label of b) goes under its colour bar's tick labels
    ytk = min(t.get_window_extent(rend).y0 for t in cb.ax.get_xticklabels())
    texts[1].set_transform(fig.transFigure)
    texts[1].set_position(((pb.x0 + pb.x1) / 2, (ytk - 2) / fig.bbox.y1))
    fig.canvas.draw()
    boxes = [t.get_window_extent(rend) for t in texts]
    for t in cb.ax.get_xticklabels():
        bb = t.get_window_extent(rend)
        assert pb.x0 * fig.bbox.x1 - 1 <= bb.x0 and bb.x1 <= pb.x1 * fig.bbox.x1 + 1, 'scale ticks leave panel b'
    for i, bb in enumerate(boxes):   # labels inside the figure and clear of their neighbours
        assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1 and bb.y0 >= -1, ('label off the figure', labels[i])
        if i:
            assert boxes[i - 1].x1 < bb.x0 - 2, ('labels touch', labels[i - 1], labels[i])
    assert abs(fig.get_size_inches()[0] - WIDTH_IN) < 1e-9

    for ext, meta in (('pdf', {'CreationDate': None}), ('png', {'Software': None})):
        p = os.path.join(out, OUT + '.' + ext)
        fig.savefig(p, dpi=300 if ext == 'png' else None, metadata=meta)
    plt.close(fig)
    print(f"IDRiD {info['stem']}: ground truth {info['gt_ex']} px, teacher-positive {info['teacher_pos']} px; "
          f"st-near ignores {info['ignored_by_near']} px, st-posonly {info['ignored_by_posonly']} px")
    print(f'window {WIN} px at (y {y0}, x {x0}) holds {n_win} of {int(gt.sum())} ground-truth exudate px; '
          f'in it st-near ignores {int(near[sl].sum())} px')
    print('size %.2f x %.2f in, panel %.2f in, text %.1f pt' % (WIDTH_IN, fig_h, w_in, FS))
    for name in INPUTS:
        print('input ', sha(os.path.join(src, name)), name)
    for p in outs:
        print('output', sha(p), p)


if __name__ == '__main__':
    main()
