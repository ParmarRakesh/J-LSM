import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import json, sys
import pandas as pd, numpy as np
import csu_eval as E
from jlsm import parse_states, symbols, describe, alarms
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
TR = E.join(pd.read_parquet(KW_PARQUET), s['gaps_over_5s']).sort_values('t', kind='stable').reset_index(drop=True)
t0=TR.t.iloc[0]
T = TR[TR.t >= t0 + 1.1*3600].reset_index(drop=True); cut=T.t.iloc[0]+(T.t.iloc[-1]-T.t.iloc[0])/3
St = parse_states(T[T.t<cut].reset_index(drop=True))
blocks = np.array_split(np.arange(len(St)), 5)
for lv in ['L3','L0']:
  for i in range(5):
    tr = St.iloc[np.concatenate([b for j, b in enumerate(blocks) if j != i])]; te = St.iloc[blocks[i]]
    sy = symbols(te, lv); new = ~np.isin(sy, np.unique(symbols(tr, lv)))
    al = alarms(te.t.to_numpy()[new])
    print(lv, i, len(al), [(round((a-t0)/3600,2)) for a,b in al][:5], {describe(k, lv): int(v) for k, v in pd.Series(sy[new]).value_counts().head(4).items()})
