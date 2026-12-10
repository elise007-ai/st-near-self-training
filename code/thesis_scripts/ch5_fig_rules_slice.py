'''Figure 5.1 of Chapter 5, Section 5.2: what each pseudo-label rule teaches along one line of a target image.
A schematic; no data. The probability curve, the two detected and two missed lesions and the radius are drawn to make
the rules legible, not measured.
Usage: python -I ch5_fig_rules_slice.py <out dir>   Writes ch5_F1_rules_slice.pdf and .png; prints their sha256.
Needs matplotlib in CODE/_lib (git-ignored). Refuses to overwrite.
Drawn at the text width (455.24 pt = 6.30 in) so LaTeX does not scale it, with every text at 10.5 pt (NJUST rule F18,
DOCS/NJUST_RULES.md), and the fit assertions of CODE/ch2_background_fig1.py. Panel labels a), b) sit below the panels.
'''
import hashlib
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FS = 10.5                     # F18: 5号
WIDTH_IN = 455.24 / 72.27     # \textwidth from main.log
INK, MUTED, GRID = '#0b0b0b', '#555555', '#e1e0d9'
BLUE, GOLD, LES = '#2a78d6', '#d4a037', '#cfd8e6'
FG, BG, IG = '#f2f2f2', '#111111', '#d4a037'
R = 8.0                       # the radius, in the schematic's own x units
LES_SPANS = [(14, 22), (56, 66), (24, 28), (84, 90)]   # two detected, then the near miss and the far miss
# (lesion centre, label x, label y, ha, text): detections labelled above their peak, misses beside their dip
NAMES = ((18, 18, 1.04, 'center', 'detected'), (61, 61, 1.04, 'center', 'detected'),
         (26, 30, 0.24, 'left', 'missed, near'), (87, 87, 0.24, 'center', 'missed, far'))
RULES = ('plain self-training', 'st-posonly', 'st-near')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def bump(x, c, w, h):
    return h * math.exp(-0.5 * ((x - c) / w) ** 2)


def prob(x):
    """Teacher probability: high on the two detected lesions, low on the two it misses."""
    p = 0.02 + bump(x, 18, 2.6, 0.96) + bump(x, 61, 3.4, 0.95) + bump(x, 27, 1.4, 0.06) + bump(x, 87, 1.8, 0.03)
    return min(p, 0.995)


def main():
    out = sys.argv[1]
    outs = [os.path.join(out, 'ch5_F1_rules_slice.' + e) for e in ('pdf', 'png')]
    if any(os.path.exists(p) for p in outs):
        sys.exit('STOP: an output exists; nothing overwritten')
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({'font.size': FS, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
    xs = [i * 0.125 for i in range(801)]
    fg = [x for x in xs if prob(x) >= 0.5]       # the teacher's foreground along this line
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH_IN, 3.55), sharex=True,
                            gridspec_kw={'height_ratios': [1.55, 1.0], 'hspace': 0.30})

    # a) the teacher's probability along the line, with the true lesions shaded
    ax = axs[0]
    for j, (x0, x1) in enumerate(LES_SPANS):
        ax.axvspan(x0, x1, color=LES, zorder=0, label='true lesion' if j == 0 else None)
    ax.plot(xs, [prob(x) for x in xs], color=BLUE, lw=1.4, label='teacher probability $p$')
    ax.axhline(0.5, color=MUTED, lw=0.8, ls='--', label='threshold $p = 0.5$')
    ax.set_ylim(-0.03, 1.22)
    ax.set_ylabel('Probability (1)')
    ax.set_yticks([0, 0.5, 1])
    for xc, x, y, ha, t in NAMES:
        ax.annotate(t, xy=(xc, prob(xc) + 0.02), xytext=(x, y), ha=ha, va='bottom', fontsize=FS, color=MUTED,
                    arrowprops=dict(arrowstyle='-', lw=0.7, color=MUTED, shrinkA=1, shrinkB=1))

    # b) the label each rule gives each pixel of the line
    ax = axs[1]
    dx = xs[1] - xs[0]
    for k, rule in enumerate(RULES):
        y = len(RULES) - 1 - k
        for x in xs:
            if prob(x) >= 0.5:
                c = FG
            elif rule == 'plain self-training':
                c = BG
            elif rule == 'st-posonly':
                c = IG
            else:
                c = IG if any(abs(x - x2) <= R for x2 in fg) else BG
            ax.add_patch(plt.Rectangle((x - dx / 2, y + 0.14), dx * 1.05, 0.72, color=c, lw=0))
    ax.set_yticks([i + 0.5 for i in range(len(RULES))])
    ax.set_yticklabels(list(reversed(RULES)), fontsize=FS)
    ax.set_ylim(0, len(RULES))
    ax.set_xlim(0, 100)
    ax.set_xlabel('Position along one line of the image (px)')
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(MUTED)
    # the st-near radius, drawn once on its own row
    ax.annotate('', xy=(fg[0] - R, 0.5), xytext=(fg[0], 0.5),
                arrowprops=dict(arrowstyle='<->', lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    ax.text(fg[0] - R / 2, 0.66, '$R$', ha='center', va='bottom', fontsize=FS, color=INK)
    fig.subplots_adjust(left=0.235, right=0.970, top=0.905, bottom=0.235)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    gap = 3 / 72 / fig.get_size_inches()[1]                       # 3 pt, in figure units
    # panel a): its legend sits above the plot, centred on the axes
    xa = (axs[0].get_position().x0 + axs[0].get_position().x1) / 2
    h, lab = axs[0].get_legend_handles_labels()
    leg_a = fig.legend(h, lab, loc='lower center', bbox_to_anchor=(xa, axs[0].get_position().y1 + gap), ncol=3,
                       fontsize=FS, frameon=False, handlelength=1.3, columnspacing=1.2, handletextpad=0.5,
                       borderaxespad=0, borderpad=0)
    # panel b): its legend sits under the x-axis label, and the label b) under the legend
    y = inv.transform((0, ax.xaxis.label.get_window_extent(rend).y0))[1] - gap
    leg = fig.legend(handles=[Patch(facecolor=FG, edgecolor=MUTED, lw=0.6, label='taught foreground'),
                              Patch(facecolor=BG, label='taught background'),
                              Patch(facecolor=IG, label='left untaught')],
                     loc='upper center', bbox_to_anchor=(xa, y), ncol=3, fontsize=FS, frameon=False,
                     handlelength=1.3, columnspacing=1.2, handletextpad=0.5, borderaxespad=0, borderpad=0)
    fig.canvas.draw()
    y = inv.transform((0, leg.get_window_extent(rend).y0))[1] - gap
    lab_b = fig.text(xa, y, 'b)', fontsize=FS, color=INK, ha='center', va='top')
    # panel a): the label a) sits in the gap between the two panels (its tick labels are hidden by sharex)
    y = inv.transform((0, axs[0].get_window_extent(rend).y0))[1] - gap
    lab_a = fig.text(xa, y, 'a)', fontsize=FS, color=INK, ha='center', va='top')
    fig.canvas.draw()
    assert lab_a.get_window_extent(rend).y0 > axs[1].get_window_extent(rend).y1 + 1, 'a) runs into panel b'
    assert lab_b.get_window_extent(rend).y0 >= -1, 'b) runs off the bottom of the figure'
    assert leg_a.get_window_extent(rend).y1 <= fig.bbox.y1 + 1, 'the legend of a) runs off the top'
    names = [t for t in axs[0].texts if t.get_text()]
    for t in names:   # the lesion names must not touch the legend above or each other
        bb = t.get_window_extent(rend)
        assert bb.y1 < leg_a.get_window_extent(rend).y0 - 1, ('name runs into the legend', t.get_text())
        for u in names:
            if u is not t:
                assert not bb.overlaps(u.get_window_extent(rend)), ('names overlap', t.get_text(), u.get_text())
    for t in (lab_a, lab_b, *leg.get_texts(), *leg_a.get_texts()):
        bb = t.get_window_extent(rend)
        assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1, ('text runs off the figure', t.get_text())
    for ax in axs:   # every visible text must stay inside the figure at the printed size
        for t in ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]:
            if not t.get_visible() or not t.get_text():
                continue
            bb = t.get_window_extent(rend)
            assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1, ('text runs off the figure', t.get_text())
    assert abs(fig.get_size_inches()[0] - WIDTH_IN) < 1e-9
    for ext, meta in (('pdf', {'CreationDate': None}), ('png', {'Software': None})):
        p = os.path.join(out, 'ch5_F1_rules_slice.' + ext)
        fig.savefig(p, dpi=300 if ext == 'png' else None, metadata=meta)
        print('output', sha(p), p)
    print('size %.2f x %.2f in, text %.1f pt, R = %.0f px' % (fig.get_size_inches()[0], fig.get_size_inches()[1], FS, R))
    plt.close(fig)


if __name__ == '__main__':
    main()
