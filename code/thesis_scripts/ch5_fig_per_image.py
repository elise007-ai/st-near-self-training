'''Figure 5.3 of Chapter 5, Section 5.6: per-image exudate AP difference on HEI-MED test, st-near minus each comparator.
28 images, mean over seeds 0-4 of the R7-V exact values (D:/chapt_3/RESULTS/r7v/r7v_per_image.csv, column ap_new),
sorted within each panel. Replaces the F2 half of CODE/ch_selftraining_F2_F3.py, which drew it at 11 in wide.
Nothing is recomputed except the seed means; the counts of images where st-near is ahead are checked against the
chapter text (22, 20, 18 and 17 of 28) before plotting.
Usage: python -I ch5_fig_per_image.py <r7v_per_image.csv> <out dir>   Writes ch5_F3_per_image_diff.pdf and .png.
Needs matplotlib in CODE/_lib (git-ignored). Refuses to overwrite. Prints sha256 of the input and outputs.
Drawn at 455.24 pt = 6.30 in with every text at 10.5 pt (NJUST rule F18), with fit assertions; panel labels a) to d)
sit below the panels.
'''
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

FS = 10.5                     # F18: 5号
WIDTH_IN = 455.24 / 72.27     # \textwidth from main.log
INK, MUTED, GRID = '#0b0b0b', '#555555', '#e1e0d9'
BLUE, ORANGE = '#2a78d6', '#eb6834'
COMPARATORS = (('teacher', 'a) vs the\nteacher'), ('st-none', 'b) vs plain\nself-training'),
               ('st-rand', 'c) vs the random-\nignore control'), ('st-mt', 'd) vs Mean\nTeacher'))
AHEAD = {'teacher': 22, 'st-none': 20, 'st-rand': 18, 'st-mt': 17}   # Section 5.6 text
OUT = 'ch5_F3_per_image_diff'


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    src, out = sys.argv[1:3]
    outs = [os.path.join(out, OUT + '.' + e) for e in ('pdf', 'png')]
    if any(os.path.exists(p) for p in outs):
        sys.exit('STOP: an output exists; nothing overwritten')
    os.makedirs(out, exist_ok=True)
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(src, encoding='utf-8')):
        d[(r['tag'], r['stem'])].append(float(r['ap_new']))
    assert all(len(v) == 5 for v in d.values()), 'expected five seeds per arm and image'
    m = {k: sum(v) / len(v) for k, v in d.items()}
    stems = sorted({k[1] for k in m})
    assert len(stems) == 28

    plt.rcParams.update({'font.size': FS, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 4, figsize=(WIDTH_IN, 2.75), sharey=True)
    difs = {}
    for ax, (t, _) in zip(axs, COMPARATORS):
        dif = sorted(m[('st-near', s)] - m[(t, s)] for s in stems)
        difs[t] = dif
        n_pos = sum(x > 0 for x in dif)
        assert n_pos == AHEAD[t], (t, n_pos, AHEAD[t])
        ax.bar(range(1, 29), dif, width=0.78, color=[BLUE if x > 0 else ORANGE for x in dif], lw=0)
        ax.axhline(0, color=INK, lw=0.7)
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(0.2, 28.8)
        ax.set_xticks([1, 14, 28])
        ax.tick_params(length=2.5, pad=2)
        print(f'{t:8s} images 28  st-near ahead {n_pos:2d}  mean {sum(dif) / 28:+.4f}  '
              f'min {dif[0]:+.4f}  max {dif[-1]:+.4f}')
    axs[0].set_ylabel('AP difference (1)')
    fig.supxlabel('Image rank within panel (1)', fontsize=FS, y=0.235)
    fig.subplots_adjust(left=0.105, right=0.980, top=0.975, bottom=0.385, wspace=0.20)

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    y_axis_label = fig._supxlabel.get_window_extent(rend).y0
    labs = []
    for ax, (_, lab) in zip(axs, COMPARATORS):
        p = ax.get_position()
        labs.append(fig.text((p.x0 + p.x1) / 2, (y_axis_label - 3) / fig.bbox.y1, lab, ha='center', va='top',
                             fontsize=FS, color=INK, linespacing=1.1))
    fig.canvas.draw()
    boxes = [t.get_window_extent(rend) for t in labs]
    for i, bb in enumerate(boxes):   # every label inside the figure and clear of its neighbour
        assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1 and bb.y0 >= -1, ('label off the figure', labs[i].get_text())
        if i:
            assert boxes[i - 1].x1 < bb.x0 - 2, ('labels touch', labs[i - 1].get_text(), labs[i].get_text())
    for a, b in zip(axs, axs[1:]):   # the last tick label of a panel stays clear of the first of the next
        right = max(t.get_window_extent(rend).x1 for t in a.get_xticklabels() if t.get_text())
        left = min(t.get_window_extent(rend).x0 for t in b.get_xticklabels() if t.get_text())
        assert right < left - 6, 'tick labels of neighbouring panels touch'
    for ax in axs:
        for t in ax.get_xticklabels() + ax.get_yticklabels() + [ax.yaxis.label]:
            if t.get_visible() and t.get_text():
                bb = t.get_window_extent(rend)
                assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1, ('text runs off the figure', t.get_text())
    assert abs(fig.get_size_inches()[0] - WIDTH_IN) < 1e-9

    for ext, meta in (('pdf', {'CreationDate': None}), ('png', {'Software': None})):
        fig.savefig(os.path.join(out, OUT + '.' + ext), dpi=300 if ext == 'png' else None, metadata=meta)
    plt.close(fig)
    print('size %.2f x %.2f in, text %.1f pt' % (WIDTH_IN, 2.75, FS))
    print('input ', sha(src), src)
    for p in outs:
        print('output', sha(p), p)


if __name__ == '__main__':
    main()
