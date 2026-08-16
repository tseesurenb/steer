"""Placement figure: one row of four side-by-side panels
(figure*), x = neither -> input -> candidate -> both, y = NDCG@10 with 95% seed CIs.
The input->candidate segment is drawn in item-clock amber and thicker, so the eye lands on WHERE
the jump happens. Per-panel y-scales (dataset bases differ 20x; caption says so).
Data: tied fourway JSONs, 10 seeds.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'artifacts', 'placement')

GRAY, AMBER, DARK, INK, LINE = '#9AA3AA', '#BA7B23', '#6B4410', '#12384F', '#C9CFD4'
ROWS = ['neither', 'input_only', 'candidate_only', 'both_full']
XLAB = ['neither', 'input', 'cand.', 'both']
PANELS = [('ml-1m', 'ML-1M'), ('30m', '30Music'), ('beauty', 'Beauty$^{\\dagger}$'), ('health', 'Health')]
COLORS = [GRAY, GRAY, AMBER, DARK]

fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.78))
for ax, (ds, title) in zip(axes, PANELS):
    d = json.load(open(os.path.join(SRC, f'{ds}.json')))
    means, halfs = [], []
    for row in ROWS:
        x = np.array(d['rows'][row]['ndcg@10'])
        means.append(x.mean())
        halfs.append(2.262 * x.std(ddof=1) / np.sqrt(len(x)))
    xs = np.arange(4)
    # connecting segments: emphasize input -> candidate in amber
    ax.plot(xs[:2], means[:2], '-', color=LINE, lw=1.0, zorder=1)
    ax.plot(xs[1:3], means[1:3], '-', color=AMBER, lw=2.2, zorder=2, solid_capstyle='round')
    ax.plot(xs[2:], means[2:], '-', color=LINE, lw=1.0, zorder=1)
    for k in range(4):
        ax.errorbar(xs[k], means[k], yerr=halfs[k], fmt='o', ms=4.2, color=COLORS[k],
                    ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=3)
    ax.set_title(title, fontsize=9.5, pad=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(XLAB, fontsize=7.2, rotation=28, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='y', labelsize=7.0)
    fmt = '%.4f' if max(means) < 0.02 else '%.3f'
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter(fmt))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.margins(x=0.14)
    lo = min(np.array(means) - np.array(halfs))
    hi = max(np.array(means) + np.array(halfs))
    pad = (hi - lo) * 0.18
    ax.set_ylim(lo - pad, hi + pad)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel('NDCG@10', fontsize=8.5)
fig.tight_layout(pad=0.4, w_pad=1.2)

out = os.path.join(ROOT, 'figures', 'fig_placement.pdf')
fig.savefig(out)
print('wrote', out)
