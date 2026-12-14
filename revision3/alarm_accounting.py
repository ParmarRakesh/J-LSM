"""Revision 3 (third review round, comments 4 and 5): alarm-level accounting.
(a) Simulator, J-LSM: true alarms per attack file against caught episode-fold instances (from the records of release 1.1.0).
(b) Simulator, J-LSM: the extra true alarms are Aborts that the attacked node sends 1.25 to 1.44 s after a forged RTS or CTS.
(c) Turku truck, stream with the 36 inserted attacks: alarms, true and false alarms, alarms that overlap several episodes,
    episodes and distinct events caught, for J-LSM, the hand-written checker and the calibrated checker.
Inputs: the caches listed in revision2/paths.py. Outputs: revision3/out/."""
import os, sys
R3 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(R3, '..', 'revision2'))
from paths import *            # noqa: E402  (src/, revision2/csu and revision2/abl on the path; cache locations)
import numpy as np, pandas as pd
from collections import Counter
from jlsm import parse_states, LSM, alarms, hand_limits, hand_flag, KINDS
import csu_eval as E
from ablation import CalibratedChecker
OUT = os.path.join(R3, 'out'); os.makedirs(OUT, exist_ok=True)   # set after 'from paths import *', which defines HERE

# (a)
R = pd.read_csv(f'{REC}/simulator_results_per_file.csv')
j = R[(R.detector == 'J-LSM (v3)') & (R.setting == 'deployable') & (R.kind != 'benign')]
g = j.groupby(['file', 'kind']).agg(episodes_per_fold=('episodes', 'first'), episode_fold_instances=('episodes', 'sum'), caught=('caught', 'sum'),
                                    true_alarms=('true_paper', 'sum'), alarms=('alarms', 'sum'), false_alarms=('false', 'sum'),
                                    alarms_on_several_episodes=('multi', 'sum')).reset_index()
g['extra_true_alarms'] = g.true_alarms - g.caught
g.to_csv(f'{OUT}/simulator_true_alarms_per_file_jlsm.csv', index=False)
print(g.to_string()); print(g.sum(numeric_only=True).to_dict())

# (b)
def load(n):
    b = pd.read_parquet(f'{SIM_STATES}/{n}_base.parquet'); s = pd.read_parquet(f'{SIM_STATES}/{n}_states.parquet')
    s['t'] = b.t.to_numpy()[s.row.to_numpy()]; return b, s
bb, sb = load('benign_dataset'); edges = np.linspace(0, len(bb), 6).astype(int)
rows = []
for k in range(5):
    a, b = edges[k], edges[k + 1]; m = LSM(0.2).fit(sb[(sb.row < a) | (sb.row >= b)])
    for n in ['attack3-1', 'attack3-2', 'attack3-3', 'attack3-4', 'attack6', 'attack7', 'attack13-1', 'attack13-2']:
        B, S = load(n); ta = B.t.to_numpy()[B.y.to_numpy() == 1]; fl = m.flag(S)
        for s0, e0 in alarms(S.t.to_numpy()[fl]):
            if any(s0 - 2 <= x <= e0 + 0.5 for x in ta):
                fr = S[fl & (S.t >= s0) & (S.t <= e0)]
                if not (B.y.to_numpy()[fr.row.to_numpy()] == 1).any():
                    rows.append(dict(fold=k + 1, file=n, kinds=' '.join(KINDS[x] for x in fr.kind), seconds_after_attack_frame=round(min(s0 - x for x in ta if x <= s0 + 0.5), 3)))
X = pd.DataFrame(rows); X.to_csv(f'{OUT}/simulator_extra_true_alarms_jlsm.csv', index=False)
print(len(X), 'extra true alarms;', Counter(X.kinds), 'delay', X.seconds_after_attack_frame.min(), '-', X.seconds_after_attack_frame.max())

# (c)
TRN = pd.read_parquet(f'{TRUCK}/truck_frames_600.parquet'); TST = pd.read_parquet(f'{TRUCK}/truck_frames_600_1500.parquet')
Sn = parse_states(TRN); Ss = parse_states(TST); T2, PLAN = E.inject(TST, Ss, 42); S2 = parse_states(T2)
t2 = S2.t.to_numpy(); y2 = T2.y.to_numpy() == 1
ev = pd.read_csv(f'{PAIRED_OUT}/G3_truck_events.csv').sort_values('episode')
m = LSM(0.2).fit(Sn); LIM = hand_limits(Sn); cc = CalibratedChecker(0.2).fit(Sn)
DET = {'J-LSM': m.flag, 'hand-written checker': lambda S: hand_flag(S, LIM), 'calibrated checker': cc.flag}
Bd = np.c_[PLAN.start.to_numpy(), PLAN.end.to_numpy()]
rows = []
for d, fn in DET.items():
    fl = np.asarray(fn(S2), bool); al = np.array(alarms(t2[fl]))
    M = (al[:, None, 0] <= Bd[None, :, 1] + 2.0) & (al[:, None, 1] >= Bd[None, :, 0] - 0.5)
    caught = np.array([bool((fl & y2 & (t2 >= s - 1e-9) & (t2 <= e + 1e-9)).any()) for s, e in Bd])
    evc = pd.Series(caught).groupby(ev.event.to_numpy()).max()
    rows.append(dict(detector=d, alarms=len(al), true=int(M.any(1).sum()), false=int((~M.any(1)).sum()),
                     alarms_on_several_episodes=int((M.sum(1) > 1).sum()), episodes_per_shared_alarm=' '.join(str(x) for x in M.sum(1)[M.sum(1) > 1]),
                     max_true_alarms_per_episode=int(M.sum(0).max()), episodes_caught=int(caught.sum()), events_caught=int(evc.sum())))
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/truck_alarm_accounting.csv', index=False); print(T.to_string())
