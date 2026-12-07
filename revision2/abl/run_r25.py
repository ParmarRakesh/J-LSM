"""Revision part J (R2.5): recall and overall alarm load across calibration choices, training length and
contiguous test periods, with every model locked before the test traffic; transfer between vehicles."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, json, copy, time
import numpy as np, pandas as pd
import jlsm
from jlsm import parse_states, LSM, alarms
import csu_eval as E
OUT = ABL_OUT; pass
BASECFG = copy.deepcopy(jlsm.CONFIG)
TRN = pd.read_parquet(f'{TRUCK}/truck_frames_600.parquet'); TST = pd.read_parquet(f'{TRUCK}/truck_frames_600_1500.parquet')
H_TEST = pd.read_csv(f'{REC}/truck_files_test.csv').seconds.sum() / 3600
Sn = parse_states(TRN); Ss = parse_states(TST)
T2, PLAN = E.inject(TST, Ss, 42); S2 = parse_states(T2); y2 = T2.y.to_numpy() == 1; t2 = S2.t.to_numpy()
ev = pd.read_csv(f'{PAIRED_OUT}/G3_truck_events.csv').sort_values('episode')
def score(m, Sb, S2_, tag, **kw):
    fb = m.flag(Sb); fa = len(alarms(Sb.t.to_numpy()[fb])); fl = m.flag(S2_)
    al = alarms(t2[fl]); fwa = sum(not any(a <= e + 2 and b >= s - 0.5 for s, e in zip(PLAN.start, PLAN.end)) for a, b in al)
    c = np.array([bool((fl & y2 & (t2 >= s - 1e-9) & (t2 <= e + 1e-9)).any()) for s, e in zip(PLAN.start, PLAN.end)])
    P = PLAN.assign(caught=c, event=ev.event.to_numpy())
    return dict(setting=tag, **kw, model=m.summary()[:70], allowed=m.allowed, benign_false_alarms=fa, per_hour=round(fa / H_TEST, 3),
                false_alarms_with_attacks=fwa, detected=int(c.sum()), events=int(P.groupby('event').caught.max().sum()),
                few_frame=int(P[P.frames == 1].caught.sum()), floods=int(P[P.frames > 1].caught.sum()))
rows = []
# (1) calibration choices on the Turku truck
for beta in [0.0, 0.1, 0.2, 0.5, 1.0]:
    for B in [3, 5, 10]:
        jlsm.CONFIG.update(BASECFG); jlsm.CONFIG['inner_blocks'] = B
        rows.append(score(LSM(beta).fit(Sn), Ss, S2, 'calibration', beta=beta, B=B, train_h=round((Sn.t.max() - Sn.t.min()) / 3600, 2)))
for grid in ([1.0], [1.0, 1.5], [1.0, 2.0, 5.0], [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]):
    jlsm.CONFIG.update(BASECFG); jlsm.CONFIG['slack_grid'] = grid
    rows.append(score(LSM(0.2).fit(Sn), Ss, S2, 'slack grid ' + '/'.join(f'{g:g}' for g in grid), beta=0.2, B=5, train_h=round((Sn.t.max() - Sn.t.min()) / 3600, 2)))
jlsm.CONFIG.update(BASECFG)
# (2) training length: earliest h hours of the training traffic
t0 = TRN.t.min()
for h in [0.5, 1, 2, 3, 5, 8, 12]:
    sub = Sn[Sn.t < t0 + h * 3600]
    rows.append(score(LSM(0.2).fit(sub), Ss, S2, 'training length', beta=0.2, B=5, train_h=h))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/J1_truck_calibration_and_length.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70); print(R.drop(columns=['model']).to_string()); print(R[['setting', 'beta', 'B', 'train_h', 'model']].to_string())
# (3) contiguous periods of the test traffic, final model locked
m = LSM(0.2).fit(Sn); fl = m.flag(S2); fb = m.flag(Ss); tb = Ss.t.to_numpy()
files = pd.read_csv(f'{REC}/truck_files_test.csv'); nblk = 9
edges = np.linspace(tb.min(), tb.max() + 1e-6, nblk + 1)
blk = []
for i in range(nblk):
    lo, hi = edges[i], edges[i + 1]
    mb = (tb >= lo) & (tb < hi); m2 = (t2 >= lo) & (t2 < hi)
    inb = (PLAN.start >= lo) & (PLAN.start < hi)
    c = [bool((fl & y2 & (t2 >= s - 1e-9) & (t2 <= e + 1e-9)).any()) for s, e in zip(PLAN.start[inb], PLAN.end[inb])]
    blk.append(dict(block=i + 1, start_h=round((lo - tb.min()) / 3600, 1), end_h=round((hi - tb.min()) / 3600, 1),
                    benign_false_alarms=len(alarms(tb[fb & mb])), episodes=int(inb.sum()), caught=int(sum(c))))
Bk = pd.DataFrame(blk); Bk.to_csv(f'{OUT}/J2_truck_blocks.csv', index=False); print(Bk.to_string())
# (4) transfer between the two trucks (parser and workflow unchanged; model from the other vehicle)
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
KW = E.join(pd.read_parquet(KW_PARQUET), s['gaps_over_5s'])[['t', 'pf', 'ps', 'sa'] + E.BYTES].sort_values('t', kind='stable').reset_index(drop=True)
tk = KW.t.to_numpy(); cut = tk[0] + (tk[-1] - tk[0]) / 3
Kn = parse_states(KW[tk < cut].reset_index(drop=True)); Ks = parse_states(KW[tk >= cut].reset_index(drop=True))
mk = LSM(0.2).fit(Kn); mt = LSM(0.2).fit(Sn)
Hk = (Ks.t.max() - Ks.t.min()) / 3600
tr = [dict(model='Turku', test='Turku (79.7 h)', false_alarms=len(alarms(Ss.t.to_numpy()[mt.flag(Ss)]))),
      dict(model='Kenworth', test='Turku (79.7 h)', false_alarms=len(alarms(Ss.t.to_numpy()[mk.flag(Ss)]))),
      dict(model='Kenworth', test=f'Kenworth ({Hk:.1f} h)', false_alarms=len(alarms(Ks.t.to_numpy()[mk.flag(Ks)]))),
      dict(model='Turku', test=f'Kenworth ({Hk:.1f} h)', false_alarms=len(alarms(Ks.t.to_numpy()[mt.flag(Ks)])))]
# share of states of one truck that the other truck's allowlist knows
from jlsm import symbols
for a, b, Sa, Sb in [('Turku', 'Kenworth', Sn, Kn), ('Kenworth', 'Turku', Kn, Sn)]:
    pass
TRF = pd.DataFrame(tr); TRF.to_csv(f'{OUT}/J3_transfer.csv', index=False); print(TRF.to_string())
print('Turku L3 states:', len(np.unique(symbols(Sn, 'L3'))), 'Kenworth L3 states:', len(np.unique(symbols(Kn, 'L3'))),
      'shared:', len(np.intersect1d(np.unique(symbols(Sn, 'L3')), np.unique(symbols(Kn, 'L3')))))
