import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, glob, os
import numpy as np, pandas as pd
from ablation import *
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
rows, kept = [], []
for k in range(5):
    a, b = edges[k], edges[k + 1]
    tr, te = sb[(sb.row < a) | (sb.row >= b)], sb[(sb.row >= a) & (sb.row < b)]
    DET, full, cc = variants(tr)
    kept.append(dict(fold=k + 1, level=full.level, allowed=full.allowed, checker_kept=len(cc.kept), checker_dropped=[n for n in cc.rotation if n not in cc.kept]))
    for d, fn in DET.items():
        r = dict(fold=k + 1, detector=d, benign_false_alarms=len(alarms(te.t.to_numpy()[np.asarray(fn(te), bool)])), stealthy=0, flood=0, attack_file_false_alarms=0)
        for n in names:
            if n == 'benign_dataset': continue
            S = ST[n]; t, y = BASE[n]['t'].to_numpy(), BASE[n]['y'].to_numpy() == 1
            flag = np.zeros(len(t), bool); flag[S.row.to_numpy()] = np.asarray(fn(S), bool)
            ev = episodes(t, y); kd = 'flood' if y.sum() >= 100 else 'stealthy'
            r[kd] += sum(bool((flag & y & (t >= s) & (t <= e)).any()) for s, e in ev)
            al = alarms(t[flag]); r['attack_file_false_alarms'] += sum(not any(a0 <= e + 2.0 and a1 >= s - 0.5 for s, e in ev) for a0, a1 in al)
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{ABL_OUT}/H1_simulator_folds.csv', index=False)
pd.DataFrame(kept).to_csv(f'{ABL_OUT}/H1_simulator_calibration.csv', index=False)
S = R.groupby('detector', sort=False).agg(few_frame_worst=('stealthy', 'min'), few_frame_mean=('stealthy', 'mean'), flood_worst=('flood', 'min'),
        benign_false_alarms=('benign_false_alarms', 'sum'), per_fold=('benign_false_alarms', list), attack_file_false_alarms=('attack_file_false_alarms', 'sum'))
S.to_csv(f'{ABL_OUT}/H1_simulator_summary.csv'); pd.set_option('display.width', 220); print(S); print(pd.DataFrame(kept))
