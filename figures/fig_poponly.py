"""Popularity-only control as a figure:
per dataset, the NDCG@10 gap FROM THE BACKBONE (backbone = zero line) for three scorers:
lifetime popularity, the decayed-demand rule, and STEER's candidate side. Shows at a glance that
neither popularity nor the temporal rule alone reaches STEER.
Numbers: runs/pop_only (rules, deterministic) and the tied fourway (backbone / candidate rows).
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

GRAY, LAMBER, AMBER, INK, LINE = '#9AA3AA', '#D9A45B', '#BA7B23', '#12384F', '#C9CFD4'

# NDCG@10: backbone, lifetime pop, decayed rule, STEER candidate-only  (verified artifacts)
DATA = {
    'ML-1M':   dict(backbone=0.0718, pop=0.0732, rule=0.0834, cand=0.0883),
    '30Music': dict(backbone=0.0528, pop=0.0318, rule=0.0522, cand=0.0726),
    'Health':  dict(backbone=0.0046, pop=0.0022, rule=0.0027, cand=0.0051),
}
SCORERS = [('pop', 'lifetime popularity', GRAY),
           ('rule', 'decayed-demand rule', LAMBER),
           ('cand', "STEER candidate side", AMBER)]

fig, axes = plt.subplots(1, 3, figsize=(4.9, 1.55))
for ax, (ds, v) in zip(axes, DATA.items()):
    ax.axvline(0, color=INK, lw=1.1)
    ys = np.arange(len(SCORERS))[::-1]
    for y, (key, label, color) in zip(ys, SCORERS):
        delta = v[key] - v['backbone']
        ax.plot([0, delta], [y, y], '-', color=LINE, lw=1.0, zorder=1)
        ax.plot(delta, y, 'o', ms=5.2, color=color, zorder=3)
    ax.set_title(ds, fontsize=9.5, pad=3)
    ax.set_yticks(ys)
    if ds == 'ML-1M':
        ax.set_yticklabels([lab for _, lab, _ in SCORERS], fontsize=7.6)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis='x', labelsize=6.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    span = max(abs(v[k] - v['backbone']) for k, _, _ in SCORERS)
    ax.set_xlim(-span * 1.25, span * 1.25)
    ax.set_ylim(-0.6, len(SCORERS) - 0.4)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
axes[1].set_xlabel('NDCG@10 gap from the backbone (backbone = 0)', fontsize=8)
fig.tight_layout(pad=0.4, w_pad=0.8)

out = os.path.join(ROOT, 'figures', 'fig_poponly.pdf')
fig.savefig(out)
print('wrote', out)
