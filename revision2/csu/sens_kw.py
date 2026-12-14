import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import json, sys, copy
import pandas as pd, numpy as np
import csu_eval as E
import jlsm
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
D = pd.read_parquet(KW_PARQUET)
TR = E.join(D, s['gaps_over_5s'])[['t', 'pf', 'ps', 'sa'] + E.BYTES].sort_values('t', kind='stable').reset_index(drop=True)
rows = []
base_cfg = copy.deepcopy(jlsm.CONFIG)
def run(tag, frac, beta=0.2, B=5, start_h=0.0):
    jlsm.CONFIG.update(base_cfg); jlsm.CONFIG['inner_blocks'] = B
    E.CFG['train_fraction'] = frac; E.CFG['budget_per_hour'] = beta
    T = TR[TR.t >= TR.t.iloc[0] + start_h * 3600].reset_index(drop=True)
    res, lsm, _ = E.evaluate(tag, T, None, f'{CSU_OUT}/sens/{tag}')
    a = {r['detector']: r for r in res['attacks']}
    for d in ['J-LSM (budget 0.2/h)', 'hand-written checker']:
        r = a[d]
        rows.append(dict(setting=tag, detector=d if d != 'J-LSM (budget 0.2/h)' else f'J-LSM (beta {beta}, B {B})', train_h=res['train_hours'], test_h=res['test_hours'],
                         model=res['model'][:60] if 'J-LSM' in d else '', benign_FA=res['benign'][d]['false_alarms'],
                         FA_with_attacks=r['false_alarms_with_attacks'], detected=r['total'], few_frame=sum(int(r[k].split('/')[0]) for k in ['duplicate BAM','forged data packet','single Abort','single RTS']),
                         blocks=[b[d] for b in res['blocks']]))
for frac in [1/3, 1/2, 3/4]:
    run(f'frac{frac:.2f}', frac)
for beta in [0.1, 0.5, 1.0]:
    run(f'beta{beta}', 1/3, beta=beta)
for B in [3, 10]:
    run(f'B{B}', 1/3, B=B)
run('start_after_h1.1', 1/3, start_h=1.1)
R = pd.DataFrame(rows); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(R.to_string()); R.to_csv(f'{CSU_OUT}/kw_sensitivity.csv', index=False)
