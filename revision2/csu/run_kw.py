import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import json, sys, time
import pandas as pd, numpy as np
import csu_eval as E
S = json.load(open(f'{CSU}/summary.json'))
s = [x for x in S if 'cross_country' in x['file']][0]
D = pd.read_parquet(KW_PARQUET)
TR = E.join(D, s['gaps_over_5s'])[['t', 'pf', 'ps', 'sa'] + E.BYTES + ['t_raw']].sort_values('t', kind='stable').reset_index(drop=True)
print('joined span h', (TR.t.iloc[-1] - TR.t.iloc[0]) / 3600)
t0 = time.time()
res, lsm, parts = E.evaluate('Kenworth T270 (CSU), can1', TR, None, f'{CSU_OUT}/kw')
print(time.time() - t0, 's')
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str))
