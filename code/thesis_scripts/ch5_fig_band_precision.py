'''Figure 5.4 of Chapter 5, Section 5.8: where the HEI-MED gain lives, and whether it survives full precision.
a) st-near minus each comparator, per-image exudate AP on HEI-MED test, five seeds, mean with 95 % interval: exact AP
   in half precision and in full precision, and half-precision AP with every pixel below 0.001 tied or every pixel at
   or above 0.999 tied (the lower bound of Table 5.5).
b) mean number of distinct probability values at or above 0.999 per image, by arm, in half and in full precision,
   with a line at the 892 values half precision allows in that interval.
Inputs, read only: TABLES/ch_selftraining_band_ap.csv (diff rows: exact, band_lo, tie_top_lo), and
RETURNS/e5_analysis/e5_verdicts.csv (fp32 rows) and e5_report.txt (distinct counts). The half-precision exact values
of the two inputs are checked against each other before plotting.
Usage: python -I ch5_fig_band_precision.py <band_ap.csv> <e5_analysis dir> <out dir>
Writes ch5_F4_band_precision.pdf and .png. Needs matplotlib in CODE/_lib (git-ignored). Refuses to overwrite. Prints
sha256 of inputs and outputs. Drawn at 455.24 pt = 6.30 in with every text at 10.5 pt (NJUST rule F18), with fit
assertions; panel labels a), b) sit below the panels.
'''
import csv
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FS = 10.5                     # F18: 5号
WIDTH_IN = 455.24 / 72.27     # \textwidth from main.log
HEIGHT_IN = 6.2
INK, MUTED, GRID = '#0b0b0b', '#555555', '#e1e0d9'
BLUE, NAVY, ORANGE, GREY = '#2a78d6', '#0a2a5c', '#eb6834', '#898781'
NAME = {'teacher': 'teacher', 'st-none': 'plain self-training', 'st-near': 'st-near', 'st-b1': 'nnPU',
        'st-b2': 'CBST-style', 'st-b3': 'UPL-style', 'st-rand': 'random-ignore control', 'st-mt': 'Mean Teacher'}
COMPS = ('teacher', 'st-none', 'st-b1', 'st-b2', 'st-b3', 'st-rand', 'st-mt')   # Table 5.5 order
ARMS = ('st-near',) + COMPS
# (key, legend text, colour, marker); the two tied series are half precision
SERIES = (('fp16', 'exact, half precision', BLUE, 'o'), ('fp32', 'exact, full precision', NAVY, 's'),
          ('band_lo', 'half, $p$ < 0.001 tied', GREY, '^'), ('tie_top_lo', 'half, $p$ ≥ 0.999 tied', ORANGE, 'D'))
OFFS = (-0.27, -0.09, 0.09, 0.27)
HALF_LIMIT = 892              # distinct half-precision values in [0.999, 1)
OUT = 'ch5_F4_band_precision'


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    band_p, e5_dir, out = sys.argv[1:4]
    ver_p, rep_p = os.path.join(e5_dir, 'e5_verdicts.csv'), os.path.join(e5_dir, 'e5_report.txt')
    outs = [os.path.join(out, OUT + '.' + e) for e in ('pdf', 'png')]
    if any(os.path.exists(p) for p in outs):
        sys.exit('STOP: an output exists; nothing overwritten')
    os.makedirs(out, exist_ok=True)

    est = {}   # (series, comparator) -> (mean, lo, hi)
    for r in csv.DictReader(open(band_p, encoding='utf-8')):
        if r['kind'] == 'diff' and r['metric'] in ('exact', 'band_lo', 'tie_top_lo'):
            k = 'fp16' if r['metric'] == 'exact' else r['metric']
            est[(k, r['arm'])] = (float(r['value']), float(r['ci_lo']), float(r['ci_hi']))
    for r in csv.DictReader(open(ver_p, encoding='utf-8')):
        v = (float(r['mean_diff']), float(r['ci_lo']), float(r['ci_hi']))
        if r['precision'] == 'fp32':
            est[('fp32', r['comparator'])] = v
        else:   # the half-precision rerun must reproduce the band table's exact values
            assert all(abs(a - b) < 2e-6 for a, b in zip(v, est[('fp16', r['comparator'])])), r['comparator']
    assert all((s, c) in est for s, *_ in SERIES for c in COMPS)

    distinct = {}
    pat = re.compile(r'^\s+(\S+)\s+fp32 - fp16 .*fp16 ([\d.]+), fp32 ([\d.]+)\s*$')
    for line in open(rep_p, encoding='utf-8'):
        m = pat.match(line)
        if m:
            distinct[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    assert set(distinct) == set(ARMS), sorted(distinct)

    plt.rcParams.update({'font.size': FS, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH_IN, HEIGHT_IN), gridspec_kw={'height_ratios': [1.55, 1.25]})

    # a) the four estimates per comparator
    ax = axs[0]
    for i, c in enumerate(COMPS):
        y0 = len(COMPS) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color='#f6f5f1', lw=0, zorder=0)
        for (k, _, col, mk), dy in zip(SERIES, OFFS):
            mu, lo, hi = est[(k, c)]
            ax.plot([lo, hi], [y0 - dy] * 2, color=col, lw=1.1, solid_capstyle='butt', zorder=2)
            ax.plot(mu, y0 - dy, marker=mk, ms=4.6, color=col, mec='white', mew=0.6, zorder=3, ls='none')
    ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.set_yticks(range(len(COMPS)))
    ax.set_yticklabels([NAME[c] for c in reversed(COMPS)])
    ax.set_ylim(-0.6, len(COMPS) - 0.4)
    ax.set_xlim(-0.04, 0.10)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('AP difference, st-near minus comparator (1)')

    # b) distinct values at or above 0.999 per image
    ax = axs[1]
    for i, a in enumerate(ARMS):
        y0 = len(ARMS) - 1 - i
        f16, f32 = distinct[a]
        ax.plot([f16, f32], [y0, y0], color=GRID, lw=2.0, zorder=1, solid_capstyle='butt')
        ax.plot(f16, y0, marker='o', ms=4.6, color=BLUE, mec='white', mew=0.6, ls='none', zorder=3)
        ax.plot(f32, y0, marker='s', ms=4.6, color=NAVY, mec='white', mew=0.6, ls='none', zorder=3)
    ax.axvline(HALF_LIMIT, color=MUTED, lw=0.8, ls='--', zorder=0)
    note = ax.text(HALF_LIMIT - 15, len(ARMS) + 0.05, f'the most half precision allows: {HALF_LIMIT}',
                   ha='right', va='center', fontsize=FS, color=MUTED)
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([NAME[a] for a in reversed(ARMS)])
    ax.set_ylim(-0.6, len(ARMS) + 0.6)
    ax.set_xlim(0, 1400)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Mean distinct values at or above 0.999 per image (1)')

    fig.subplots_adjust(left=0.305, right=0.955, top=0.915, bottom=0.115, hspace=0.42)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    gap = 3 / 72 / HEIGHT_IN
    handles = [Line2D([], [], color=col, marker=mk, ms=4.6, mec='white', mew=0.6, lw=1.1, label=t)
               for _, t, col, mk in SERIES]
    pa = axs[0].get_position()
    leg = fig.legend(handles=handles, loc='lower center', bbox_to_anchor=((pa.x0 + pa.x1) / 2, pa.y1 + gap),
                     ncol=2, fontsize=FS, frameon=False, handlelength=1.6, columnspacing=1.4, handletextpad=0.5,
                     borderaxespad=0, borderpad=0)
    labs = []
    for ax, lab in zip(axs, ('a)', 'b)')):
        p = ax.get_position()
        y = inv.transform((0, ax.xaxis.label.get_window_extent(rend).y0))[1] - gap
        labs.append(fig.text((p.x0 + p.x1) / 2, y, lab, ha='center', va='top', fontsize=FS, color=INK))
    fig.canvas.draw()

    assert leg.get_window_extent(rend).y1 <= fig.bbox.y1 + 1, 'the legend runs off the top'
    assert labs[0].get_window_extent(rend).y0 > axs[1].get_window_extent(rend).y1 + 2, 'a) runs into panel b'
    assert labs[1].get_window_extent(rend).y0 >= -1, 'b) runs off the bottom'
    y_top_row = axs[1].transData.transform((0, len(ARMS) - 1))[1]
    assert note.get_window_extent(rend).y0 > y_top_row + 4, 'the 892 note runs into the top row of b)'
    for ax in axs:   # neighbouring row labels must not touch
        bbs = sorted((t.get_window_extent(rend) for t in ax.get_yticklabels() if t.get_text()), key=lambda b: b.y0)
        for lo, hi in zip(bbs, bbs[1:]):
            assert lo.y1 < hi.y0 - 1, 'row labels touch'
    for ax in axs:
        for t in ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label]:
            if t.get_visible() and t.get_text():
                bb = t.get_window_extent(rend)
                assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1, ('text runs off the figure', t.get_text())
    for t in (*labs, *leg.get_texts()):
        bb = t.get_window_extent(rend)
        assert bb.x0 >= -1 and bb.x1 <= fig.bbox.x1 + 1, ('text runs off the figure', t.get_text())
    assert abs(fig.get_size_inches()[0] - WIDTH_IN) < 1e-9

    for ext, meta in (('pdf', {'CreationDate': None}), ('png', {'Software': None})):
        fig.savefig(os.path.join(out, OUT + '.' + ext), dpi=300 if ext == 'png' else None, metadata=meta)
    plt.close(fig)
    for c in COMPS:
        print(f'{NAME[c]:22s}' + '  '.join('%s %+.4f [%+.4f, %+.4f]' % ((k,) + est[(k, c)]) for k, *_ in SERIES))
    for a in ARMS:
        print(f'{NAME[a]:22s} distinct >= 0.999 per image: fp16 {distinct[a][0]:.1f}, fp32 {distinct[a][1]:.1f}')
    print('size %.2f x %.2f in, text %.1f pt' % (WIDTH_IN, HEIGHT_IN, FS))
    for p in (band_p, ver_p, rep_p):
        print('input ', sha(p), p)
    for p in outs:
        print('output', sha(p), p)


if __name__ == '__main__':
    main()
