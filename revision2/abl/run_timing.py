import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, glob, os, json
import numpy as np, pandas as pd
from timing import TimingModel
from jlsm import alarms, parse_states
import csu_eval as E
OUT = ABL_OUT
# ---------- simulator, five folds
SD, TD = SIM_STATES, SIM_TP
names = sorted(os.path.basename(p)[:-len('_tp.parquet')] for p in glob.glob(f'{TD}/*_tp.parquet'))
BASE = {n: pd.read_parquet(f'{SD}/{n}_base.parquet') for n in names}; TP = {n: pd.read_parquet(f'{TD}/{n}_tp.parquet') for n in names}
def episodes(t, y):
    ta = t[y]
    if len(ta) == 0: return []
    brk = np.flatnonzero(np.diff(ta) > 1.0)
    return list(zip(np.r_[ta[0], ta[brk + 1]], np.r_[ta[brk], ta[-1]]))
tb = TP['benign_dataset']; nb = len(BASE['benign_dataset']); edges = np.linspace(0, nb, 6).astype(int)
rows = []
for k in range(5):
    a, b = edges[k], edges[k + 1]
    trm = (tb.row < a) | (tb.row >= b); tr, te = tb[trm].reset_index(drop=True), tb[~trm].reset_index(drop=True)
    seg = (tr.row >= b).astype(int).to_numpy()          # the two training parts are not contiguous
    M = TimingModel().fit(tr, seg)
    for d, fn in {'Gmiden16/Song16': M.gmiden, 'Moore17': M.moore}.items():
        r = dict(fold=k + 1, detector=d, benign_false_alarms=len(alarms(te.t.to_numpy()[fn(te)])), stealthy=0, flood=0, attack_file_false_alarms=0)
        for n in names:
            if n == 'benign_dataset': continue
            T = TP[n]; t, y = BASE[n]['t'].to_numpy(), BASE[n]['y'].to_numpy() == 1
            flag = np.zeros(len(t), bool); flag[T.row.to_numpy()] = fn(T)
            ev = episodes(t, y); kd = 'flood' if y.sum() >= 100 else 'stealthy'
            r[kd] += sum(bool((flag & y & (t >= s) & (t <= e)).any()) for s, e in ev)
            r['attack_file_false_alarms'] += sum(not any(a0 <= e + 2.0 and a1 >= s - 0.5 for s, e in ev) for a0, a1 in alarms(t[flag]))
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/I1_timing_simulator_folds.csv', index=False)
print(R.groupby('detector').agg(few_worst=('stealthy', 'min'), few_mean=('stealthy', 'mean'), flood_worst=('flood', 'min'), fa=('benign_false_alarms', 'sum'), afa=('attack_file_false_alarms', 'sum')))
# ---------- truck and Kenworth
def truck_eval(name, TRN, TST, H, out):
    M = TimingModel().fit(TRN)
    Ss = parse_states(TST); T2, PLAN = E.inject(TST, Ss, 42); y2 = T2.y.to_numpy() == 1; t2 = T2.t.to_numpy()
    res = []
    for d, fn in {'Gmiden16/Song16': M.gmiden, 'Moore17': M.moore}.items():
        fa = len(alarms(TST.t.to_numpy()[fn(TST)])); fl = fn(T2)
        caught = np.array([bool((fl & y2 & (t2 >= s - 1e-9) & (t2 <= e + 1e-9)).any()) for s, e in zip(PLAN.start, PLAN.end)])
        P = PLAN.assign(caught=caught)
        res.append(dict(data=name, detector=d, benign_false_alarms=fa, per_hour=round(fa / H, 2), detected=int(caught.sum()),
                        few_frame=int(P[P.frames == 1].caught.sum()), floods=int(P[P.frames > 1].caught.sum()),
                        **{typ: int(g.caught.sum()) for typ, g in P.groupby('type')}))
    return res
pass
rows = truck_eval('Turku', pd.read_parquet(f'{TRUCK}/truck_frames_600.parquet'), pd.read_parquet(f'{TRUCK}/truck_frames_600_1500.parquet'),
                  pd.read_csv(f'{REC}/truck_files_test.csv').seconds.sum() / 3600, OUT)
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
TR = E.join(pd.read_parquet(KW_PARQUET), s['gaps_over_5s'])[['t', 'pf', 'ps', 'sa'] + E.BYTES].sort_values('t', kind='stable').reset_index(drop=True)
t = TR.t.to_numpy(); cut = t[0] + (t[-1] - t[0]) / 3
TRN, TST = TR[t < cut].reset_index(drop=True), TR[t >= cut].reset_index(drop=True)
rows += truck_eval('Kenworth', TRN, TST, (TST.t.max() - TST.t.min()) / 3600, OUT)
R2 = pd.DataFrame(rows); R2.to_csv(f'{OUT}/I2_timing_trucks.csv', index=False); pd.set_option('display.width', 250); print(R2.to_string())
