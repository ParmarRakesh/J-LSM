import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import json, sys
import pandas as pd, numpy as np
import csu_eval as E
from jlsm import parse_states, symbols, describe, alarms, LSM, CONFIG, K
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
D = pd.read_parquet(KW_PARQUET)
TR = E.join(D, s['gaps_over_5s']).sort_values('t', kind='stable').reset_index(drop=True)
t0 = TR.t.iloc[0]; TR['h'] = (TR.t - t0) / 3600
# when does SA 249 / connection mode happen
cm = TR[(TR.pf == 236) & TR.b0.isin([16, 17, 19, 255])]
print('connection-mode TP.CM by hour:', np.histogram(cm.h, bins=np.arange(0, 17, 1))[0])
rq = TR[TR.pf == 234]
print('requests by hour:', np.histogram(rq.h, bins=np.arange(0, 17, 1))[0])
print('requests by sa (top):', rq.sa.value_counts().head(8).to_dict())
print('frames from/to 249 by hour:', np.histogram(TR[(TR.sa == 249) | (TR.ps == 249)].h, bins=np.arange(0, 17, 1))[0])
cut = t0 + (TR.t.iloc[-1] - t0) / 3
trn = TR[TR.t < cut].reset_index(drop=True)
St = parse_states(trn)
blocks = np.array_split(np.arange(len(St)), 5)
for lv in ['L3', 'L0']:
    for i in range(5):
        tr = St.iloc[np.concatenate([b for j, b in enumerate(blocks) if j != i])]; te = St.iloc[blocks[i]]
        sy = symbols(te, lv); new = ~np.isin(sy, np.unique(symbols(tr, lv)))
        al = alarms(te.t.to_numpy()[new])
        print(lv, 'block', i, 'alarms', len(al), {describe(k, lv): int(v) for k, v in pd.Series(sy[new]).value_counts().head(6).items()})
