"""Draws Fig. 3 of the paper (episodes caught against benign false alarms).

Input: figures/data/sim_curve.csv and figures/data/truck_curve.csv, the curve tables written by
notebooks/07_strong_baselines.ipynb (sections 6 and 8). The single points (J-LSM, checker,
k-sequence, interval bounds) are the deployable results of the same notebook.
Output: curve_sim.png, curve_truck.png and curve_legend.png in this folder.
"""
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif'], 'font.size': 8,
                     'axes.linewidth': 0.6, 'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
SER = [('Autoencoder (J1939DB-IDS style)', 'Autoencoder, J1939DB-IDS style', '#2a78d6', 'o', '-'),
       ('Autoencoder + session features', 'Autoencoder + session features', '#eb6834', 's', '-'),
       ('LSTM next-frame (DeepLog style)', 'LSTM next frame, DeepLog style', '#1baf7a', '^', '--'),
       ('LSTM + session features', 'LSTM + session features', '#eda100', 'v', '--'),
       ('Isolation Forest', 'Isolation Forest', '#e87ba4', 'D', ':')]
PTS = [('J-LSM (proposed)', 3, 21.0, 4, 36, '*', '#0b0b0b', 90),
       ('Hand-written checker', 1, 21.0, 287, 31, 'P', '#52514e', 38),
       ('k-sequence', 5, 14.0, 0, 29, 'X', '#6250d6', 38),
       ('Interval bounds (CANDID timing)', 1, 4.0, 14, 36, 'h', '#008300', 38)]
import os
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data') + os.sep
sim = pd.read_csv(D + 'sim_curve.csv'); trk = pd.read_csv(D + 'truck_curve.csv')
for name, df, xcol, ycol, ymax, xl, sim_ in (('curve_sim', sim, 'benign_false_alarms', 'few_frame_mean', 21, 'benign false alarms in 71.5 min (log scale)', True),
                                             ('curve_truck', trk, 'fresh_false_alarms', 'caught', 36, 'false alarms in 79.7 h of benign traffic (log scale)', False)):
    fig, ax = plt.subplots(figsize=(3.25, 2.3))
    for key, lab, c, m, ls in SER:
        g = df[df.detector == key].sort_values(xcol)
        ax.plot(g[xcol] + 0.5, g[ycol], color=c, marker=m, ms=3.2, lw=1.1, ls=ls)
    for lab, sx, sy, tx, ty, m, c, s in PTS:
        x, y = (sx, sy) if sim_ else (tx, ty)
        ax.scatter([x + 0.5], [y], marker=m, s=s, color=c, zorder=5, edgecolors='white', linewidths=0.5)
    ax.set_xscale('log'); ax.set_ylim(-1, ymax + 1.5); ax.axhline(ymax, color='#bbbab4', lw=0.6, zorder=0)
    ax.set_xlabel(xl); ax.set_ylabel(f'episodes caught (of {ymax})')
    ax.grid(alpha=0.25, lw=0.4)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, name + '.png'), dpi=300); plt.close(fig)
h = [Line2D([], [], color=c, marker=m, ms=4, lw=1.1, ls=ls, label=lab) for _, lab, c, m, ls in SER] + \
    [Line2D([], [], color=c, marker=m, ms=7 if m == '*' else 5, lw=0, label=lab) for lab, *_, m, c, s in PTS]
fig = plt.figure(figsize=(6.7, 0.55)); fig.legend(handles=h, loc='center', ncol=3, fontsize=7.5, frameon=False, columnspacing=1.2, handletextpad=0.4)
fig.savefig(os.path.join(HERE, 'curve_legend.png'), dpi=300); print('Figures written to', HERE)
