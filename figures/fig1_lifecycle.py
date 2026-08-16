"""Figure 1 (v2): why the candidate needs its own clock, drawn from real 30Music data.

Three archetypal items' weekly adoption series over the year, with the prediction boundary tau
(90% of the timeline) marked: a FADED HIT (top by lifetime count, dead at tau), a STEADY item
(high on both), and a RISER (modest lifetime count, top of recent demand at tau). The annotated
ranks are computed exactly the way the model sees them: lifetime count n_j vs decayed demand
c_j(tau) with the paper's selected 30Music window w = 7d.

Output: figures/fig1_two_clocks_data.pdf.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42   # TrueType, not Type 3 -- ACM/IEEE PDF checkers flag Type 3
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BLUE, AMBER, GRAY, INK = '#2B6FA0', '#BA7B23', '#8A949B', '#12384F'
DAY = 86400.0

path = os.path.join(ROOT, 'data', 'gold', '30m', '30m-time.txt')
raw = np.loadtxt(path, usecols=(1, 2))
I, T = raw[:, 0].astype(int), raw[:, 1]
t0, t1 = T.min(), T.max()
tau = t0 + 0.90 * (t1 - t0)

ni = I.max() + 1
n_life = np.bincount(I, minlength=ni).astype(float)            # lifetime adoptions (train log)
pre = T < tau
dt = (tau - T[pre]) / DAY
c_tau = np.zeros(ni)
np.add.at(c_tau, I[pre], np.exp(-dt / 7.0))                    # decayed demand, w = 7d

r_life = (-n_life).argsort().argsort() + 1                     # rank 1 = most popular / most in demand
r_dem = (-c_tau).argsort().argsort() + 1
active = n_life >= 200

# archetypes
cand = np.where(active & (r_life <= 30))[0]
faded = cand[np.argmax(r_dem[cand])]                           # top-30 lifetime, worst demand rank
cand = np.where(active & (r_dem <= 30))[0]
riser = cand[np.argmax(r_life[cand])]                          # top-30 demand, worst lifetime rank
cand = np.where(active & (r_life <= 30) & (r_dem <= 30))[0]
steady = cand[np.argmin(r_life[cand] + r_dem[cand])]

print(f"faded  item {faded}: lifetime #{r_life[faded]}, demand-at-tau #{r_dem[faded]}")
print(f"steady item {steady}: lifetime #{r_life[steady]}, demand-at-tau #{r_dem[steady]}")
print(f"riser  item {riser}: lifetime #{r_life[riser]}, demand-at-tau #{r_dem[riser]}")

week = 7 * DAY
edges = np.arange(t0, t1 + week, week)
centers_d = (edges[:-1] + week / 2 - t0) / DAY

fig, ax = plt.subplots(figsize=(5.1, 3.2))
tau_d = (tau - t0) / DAY
ax.axvline(tau_d, color=INK, lw=1.4, ls=(0, (5, 4)))

series = [(faded, GRAY, 'faded hit'), (steady, BLUE, 'steady'), (riser, AMBER, 'rising')]
for j, color, name in series:
    h, _ = np.histogram(T[I == j], bins=edges)
    k = np.ones(3) / 3.0                                       # light 3-week smoothing
    hs = np.convolve(h, k, mode='same')
    ax.plot(centers_d, hs, color=color, lw=2.3, solid_capstyle='round')
    tcol = {'faded hit': '#5A646B', 'steady': BLUE, 'rising': '#8F5B15'}[name]
    pos = {'faded hit': (8, 47), 'steady': (118, 76), 'rising': (206, 62)}[name]
    ax.annotate(name, pos, fontsize=10.4, color=tcol, ha='left', va='top', fontweight='bold')
    ax.annotate(f"lifetime rank #{r_life[j]}\ncurrent rank #{r_dem[j]}",
                (pos[0], pos[1] - 6), fontsize=9.3, color=tcol, ha='left', va='top',
                linespacing=1.3)

ax.set_xlim(0, (t1 - t0) / DAY)
ax.set_ylim(0, 84)
ax.annotate('prediction time τ', (tau_d - 16, 83.5), fontsize=10.8, color=INK,
            ha='right', va='top')
ax.set_xlabel('Elapsed time (days)', fontsize=12)
ax.set_ylabel('Adoptions per week', fontsize=12)
ax.tick_params(labelsize=10)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.4)

out = os.path.join(ROOT, 'figures', 'fig1_two_clocks_data.pdf')
fig.savefig(out)
print('wrote', out)
