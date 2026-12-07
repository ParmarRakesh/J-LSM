import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys
import numpy as np, pandas as pd
from ablation import *
import csu_eval as E
pass
TRN = pd.read_parquet(f'{TRUCK}/truck_frames_600.parquet'); TST = pd.read_parquet(f'{TRUCK}/truck_frames_600_1500.parquet')
H_TEST = pd.read_csv(f'{REC}/truck_files_test.csv').seconds.sum() / 3600
Sn = parse_states(TRN); Ss = parse_states(TST)
DET, full, cc = variants(Sn)
print('J-LSM', full.summary()); print('calibrated checker allowed', cc.allowed, 'dropped', [n for n in cc.rotation if n not in cc.kept], cc.rotation)
T2, PLAN = E.inject(TST, Ss, 42); S2 = parse_states(T2); y2 = T2.y.to_numpy() == 1; t2 = S2.t.to_numpy()
ref = pd.read_csv(f'{REC}/truck_insertion_plan.csv'); assert np.allclose(ref.start.to_numpy(), PLAN.start.to_numpy()), 'plan differs'
ev = pd.read_csv(f'{PAIRED_OUT}/G3_truck_events.csv').sort_values('episode')
rows = []
for d, fn in DET.items():
    fb = np.asarray(fn(Ss), bool); fa = len(alarms(Ss.t.to_numpy()[fb]))
    fl = np.asarray(fn(S2), bool); al = alarms(t2[fl])
    fwa = sum(not any(a <= e + 2.0 and b >= s - 0.5 for s, e in zip(PLAN.start, PLAN.end)) for a, b in al)
    caught = np.array([bool((fl & y2 & (t2 >= s - 1e-9) & (t2 <= e + 1e-9)).any()) for s, e in zip(PLAN.start, PLAN.end)])
    P = PLAN.assign(caught=caught, event=ev.event.to_numpy(), shared=ev.shared.to_numpy())
    r = dict(detector=d, benign_false_alarms=fa, per_hour=round(fa / H_TEST, 3), false_alarms_with_attacks=fwa, episodes=int(caught.sum()),
             events=int(P.groupby('event').caught.max().sum()), few_frame=int(P[P.frames == 1].caught.sum()), floods=int(P[P.frames > 1].caught.sum()))
    for typ, g in P.groupby('type'): r[typ] = int(g.caught.sum())
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{ABL_OUT}/H2_truck.csv', index=False); pd.set_option('display.width', 250); print('test hours', H_TEST); print(R.to_string())
