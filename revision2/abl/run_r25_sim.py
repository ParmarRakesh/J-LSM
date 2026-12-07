import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, glob, os, copy
import numpy as np, pandas as pd
import jlsm
from jlsm import LSM, alarms
BASECFG = copy.deepcopy(jlsm.CONFIG)
SD = SIM_STATES
names = sorted(os.path.basename(p)[:-len('_base.parquet')] for p in glob.glob(f'{SD}/*_base.parquet'))
BASE = {n: pd.read_parquet(f'{SD}/{n}_base.parquet') for n in names}; ST = {n: pd.read_parquet(f'{SD}/{n}_states.parquet') for n in names}
for n in names: ST[n]['t'] = BASE[n]['t'].to_numpy()[ST[n].row.to_numpy()]
def episodes(t, y):
    ta = t[y]
    if len(ta) == 0: return []
    brk = np.flatnonzero(np.diff(ta) > 1.0)
    return list(zip(np.r_[ta[0], ta[brk + 1]], np.r_[ta[brk], ta[-1]]))
sb = ST['benign_dataset']; nb = len(BASE['benign_dataset']); edges = np.linspace(0, nb, 6).astype(int)
def run(tag, beta=0.2, B=5, grid=None):
    jlsm.CONFIG.update(BASECFG); jlsm.CONFIG['inner_blocks'] = B
    if grid: jlsm.CONFIG['slack_grid'] = grid
    st, fl, fa, afa, lv = [], [], [], 0, []
    for k in range(5):
        a, b = edges[k], edges[k + 1]
        tr, te = sb[(sb.row < a) | (sb.row >= b)], sb[(sb.row >= a) & (sb.row < b)]
        m = LSM(beta).fit(tr); lv.append(f"{m.level}/{len(m.slack)}env/a{m.allowed}")
        fa.append(len(alarms(te.t.to_numpy()[m.flag(te)]))); s_ = f_ = 0
        for n in names:
            if n == 'benign_dataset': continue
            S = ST[n]; t, y = BASE[n]['t'].to_numpy(), BASE[n]['y'].to_numpy() == 1
            flag = np.zeros(len(t), bool); flag[S.row.to_numpy()] = m.flag(S)
            ev = episodes(t, y); c = sum(bool((flag & y & (t >= s) & (t <= e)).any()) for s, e in ev)
            if y.sum() >= 100: f_ += c
            else: s_ += c
            afa += sum(not any(a0 <= e + 2.0 and a1 >= s - 0.5 for s, e in ev) for a0, a1 in alarms(t[flag]))
        st.append(s_); fl.append(f_)
    return dict(setting=tag, few_frame_worst=min(st), few_frame_mean=np.mean(st), flood_worst=min(fl), benign_false_alarms=sum(fa), per_fold=fa,
                attack_file_false_alarms=afa, models=' '.join(sorted(set(lv))))
rows = [run('paper: beta 0.2, B 5, slacks 1/1.5/2/3/5')]
for B in [3, 10]: rows.append(run(f'B = {B}', B=B))
for beta in [1.1, 2.0, 5.0]: rows.append(run(f'beta = {beta}', beta=beta))
for g in ([1.0], [1.0, 2.0, 5.0], [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]): rows.append(run('slacks ' + '/'.join(f'{x:g}' for x in g), grid=g))
R = pd.DataFrame(rows); R.to_csv(f'{ABL_OUT}/J4_simulator_calibration.csv', index=False); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80); print(R.to_string())
