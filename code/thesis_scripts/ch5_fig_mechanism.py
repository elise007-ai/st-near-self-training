'''Figure 5.5 of Chapter 5, Section 5.8: where on the HEI-MED test images st-near's predictions differ.
Recall difference at each arm's fair threshold, st-near minus the teacher, plain self-training and the random-ignore
control, with the 95 % intervals of the server-computed table (D:/chapt_3/RESULTS/r7/descriptive/r7_G_mechanism.csv,
rows with measure = recall; descriptive). Regions: exudate pixels in small (at most 64 px) and larger components,
background within 8 px of an exudate, and background farther away.
Replaces the F3 half of CODE/ch_selftraining_F2_F3.py, which drew it at 7 in wide. Nothing is recomputed; the ranges
quoted in Section 5.8 are checked against the table before plotting.
Usage: python -I ch5_fig_mechanism.py <r7_G_mechanism.csv> <out dir>   Writes ch5_F5_mechanism.pdf and .png.
Needs matplotlib in CODE/_lib (git-ignored). Refuses to overwrite. Prints sha256 of the input and outputs.
Drawn at 455.24 pt = 6.30 in with every text at 10.5 pt (NJUST rule F18), with fit assertions. One panel, so no
sub-figure label.
'''
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FS = 10.5                     # F18: 5号
WIDTH_IN = 455.24 / 72.27     # \textwidth from main.log
HEIGHT_IN = 3.3
INK, MUTED, GRID = '#0b0b0b', '#555555', '#e1e0d9'
BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#898781'
REGIONS = (('ex_small', 'exudate pixels,\nsmall components'), ('ex_large', 'exudate pixels,\nlarger components'),
           ('bg_near', 'background within\n8 px of an exudate'), ('bg_far', 'background,\nfarther away'))
COMPS = (('teacher', 'teacher', BLUE, 'o'), ('st-none', 'plain self-training', ORANGE, 'D'),
         ('st-rand', 'random-ignore control', GREY, '^'))
OFFS = (-0.22, 0.0, 0.22)
# Section 5.8: the range of the three mean differences per region, as rounded in the text
TEXT_RANGE = {'ex_small': (0.048, 0.051), 'ex_large': (0.053, 0.056), 'bg_near': (0.029, 0.035)}
OUT = 'ch5_F5_mechanism'


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    src, out = sys.argv[1:3]
    outs = [os.path.join(out, OUT + '.' + e) for e in ('pdf', 'png')]
    if any(os.path.exists(p) for p in outs):
        sys.exit('STOP: an output exists; nothing overwritten')
    os.makedirs(out, exist_ok=True)
    est = {}
    for r in csv.DictReader(open(src, encoding='utf-8')):
        if r['measure'] == 'recall':
            est[(r['region'], r['b'])] = (float(r['diff']), float(r['ci_lo']), float(r['ci_hi']), int(r['n']))
    assert len(est) == len(REGIONS) * len(COMPS)
    for reg, (lo, hi) in TEXT_RANGE.items():
        ds = [est[(reg, c)][0] for c, *_ in COMPS]
        assert (round(min(ds), 3), round(max(ds), 3)) == (lo, hi), (reg, ds)
        assert all(est[(reg, c)][1] > 0 for c, *_ in COMPS), ('an interval reaches 0', reg)
    far = [est[('bg_far', c)][0] for c, *_ in COMPS]
    assert max(abs(x) for x in far) <= 0.0001, far

    plt.rcParams.update({'font.size': FS, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(WIDTH_IN, HEIGHT_IN))
    for i, (reg, _) in enumerate(REGIONS):
        y0 = len(REGIONS) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color='#f6f5f1', lw=0, zorder=0)
        for (c, _, col, mk), dy in zip(COMPS, OFFS):
            mu, lo, hi, _n = est[(reg, c)]
            ax.plot([lo, hi], [y0 - dy] * 2, color=col, lw=1.1, solid_capstyle='butt', zorder=2)
            ax.plot(mu, y0 - dy, marker=mk, ms=4.8, color=col, mec='white', mew=0.6, ls='none', zorder=3)
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    note = ax.text(0.004, 0, 'all three means within 0.0001 of 0', ha='left', va='center', fontsize=FS,
                   color=MUTED)
    ax.set_yticks(range(len(REGIONS)))
    ax.set_yticklabels([t for _, t in reversed(REGIONS)], linespacing=1.1)
    ax.set_ylim(-0.6, len(REGIONS) - 0.4)
    ax.set_xlim(-0.01, 0.09)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Recall difference, st-near minus comparator (1)')

    fig.subplots_adjust(left=0.255, right=0.965, top=0.885, bottom=0.155)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    gap = 3 / 72 / HEIGHT_IN
    handles = [Line2D([], [], color=col, marker=mk, ms=4.8, mec='white', mew=0.6, lw=1.1, label=t)
               for _, t, col, mk in COMPS]
    pa = ax.get_position()
    leg = fig.legend(handles=handles, loc='lower center', bbox_to_anchor=((pa.x0 + pa.x1) / 2, pa.y1 + gap),
                     ncol=3, fontsize=FS, frameon=False, handlelength=1.6, columnspacing=1.4, handletextpad=0.4,
                     borderaxespad=0, borderpad=0)
    fig.canvas.draw()

    assert leg.get_window_extent(rend).y1 <= fig.bbox.y1 + 1, 'the legend runs off the top'
    assert ax.xaxis.label.get_window_extent(rend).y0 >= -1, 'the axis label runs off the bottom'
    bbs = sorted((t.get_window_extent(rend) for t in ax.get_yticklabels() if t.get_text()), key=lambda b: b.y0)
    for lo, hi in zip(bbs, bbs[1:]):
        assert lo.y1 < hi.y0 - 1, 'row labels touch'
    # the note sits right of every mark on its row
    xr = max(ax.transData.transform((est[('bg_far', c)][2], 0))[0] for c, *_ in COMPS)
    assert note.get_window_extent(rend).x0 > xr + 3, 'the note runs into the marks'
    for t in ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label] + leg.get_texts():
        if t.get_visible() and t.get_text():
            bb = t.get_window_extent(rend)
            assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1, ('text runs off the figure', t.get_text())
    assert abs(fig.get_size_inches()[0] - WIDTH_IN) < 1e-9

    for ext, meta in (('pdf', {'CreationDate': None}), ('png', {'Software': None})):
        fig.savefig(os.path.join(out, OUT + '.' + ext), dpi=300 if ext == 'png' else None, metadata=meta)
    plt.close(fig)
    for reg, _ in REGIONS:
        print(f'{reg:9s}' + '  '.join('%s %+.5f [%+.5f, %+.5f] n %d' % ((c,) + est[(reg, c)]) for c, *_ in COMPS))
    print('size %.2f x %.2f in, text %.1f pt' % (WIDTH_IN, HEIGHT_IN, FS))
    print('input ', sha(src), src)
    for p in outs:
        print('output', sha(p), p)


if __name__ == '__main__':
    main()
