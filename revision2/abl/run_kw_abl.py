import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, json
import numpy as np, pandas as pd
from ablation import *
import csu_eval as E
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
TR = E.join(pd.read_parquet(KW_PARQUET), s['gaps_over_5s'])[['t','pf','ps','sa'] + E.BYTES].sort_values('t', kind='stable').reset_index(drop=True)
t = TR.t.to_numpy(); cut = t[0] + (t[-1] - t[0]) / 3
TRN = TR[t < cut].reset_index(drop=True); TST = TR[t >= cut].reset_index(drop=True)
Sn = parse_states(TRN); Ss = parse_states(TST); H = (TST.t.max() - TST.t.min()) / 3600
DET, full, cc = variants(Sn)
print('checker dropped', [n for n in cc.rotation if n not in cc.kept], 'allowed', cc.allowed)
T2, PLAN = E.inject(TST, Ss, 42); S2 = parse_states(T2); y2 = T2.y.to_numpy() == 1; t2 = S2.t.to_numpy()
rows = []
for d, fn in DET.items():
    fa = len(alarms(Ss.t.to_numpy()[np.asarray(fn(Ss), bool)])); fl = np.asarray(fn(S2), bool)
    caught = np.array([bool((fl & y2 & (t2 >= s0 - 1e-9) & (t2 <= e + 1e-9)).any()) for s0, e in zip(PLAN.start, PLAN.end)])
    P = PLAN.assign(caught=caught)
    rows.append(dict(detector=d, benign_false_alarms=fa, episodes=int(caught.sum()), few_frame=int(P[P.frames == 1].caught.sum()), floods=int(P[P.frames > 1].caught.sum())))
R = pd.DataFrame(rows); R.to_csv(f'{ABL_OUT}/H3_kenworth.csv', index=False); print('test h', H); print(R.to_string())
