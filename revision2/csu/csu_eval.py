"""R2.1 / R2.5: the frozen J-LSM pipeline on independent heavy-vehicle recordings (CSU logs).

Everything is fixed before the data are looked at beyond counting frames:
  * code: src/jlsm.py of release 1.1.0 (unchanged), CONFIG of notebook 06 (budget 0.2/h, B = 5, slack grid, 1 s alarm gap,
    1.5 s session timeout, gaps over 5 s between recordings shortened to 5 s);
  * split: all recordings of a vehicle in time order; the earliest third of the recorded time is training traffic, the rest is test traffic
    (fixed after counting frames only: the Kenworth logs hold far fewer hours than the 94.6 h of the Turku truck);
  * attacks: the 36-episode insertion plan of notebook 06 (same types, counts, rates, seed 42), spread evenly over the test traffic;
  * scoring: as in notebook 06 (an episode is caught if one of its frames is flagged; alarms are flagged frames < 1 s apart;
    false alarms with attacks are alarms more than 0.5 s before / 2 s after every episode).
Independent contiguous periods: the test traffic is cut into consecutive blocks of about 4 hours, each scored with the locked model.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, os, json, math, glob
import numpy as np, pandas as pd
import jlsm
from jlsm import parse_states, LSM, alarms, hand_limits, hand_flag, if_matrix, K, symbols, describe
from sklearn.ensemble import IsolationForest

CFG = dict(train_fraction=1/3, block_hours=4.0, budget_per_hour=0.2, join_gap_s=5.0, random_state=42,
           n_forged_dt=10, n_dup_bam=10, n_single_rts=5, n_single_abort=5, n_request_flood=3, n_bam_flood=3,
           request_flood_hz=1000, bam_flood_hz=500, flood_seconds=5.0, attacker_sa=249, near_attack_s=(0.5, 2.0))
BYTES = [f'b{j}' for j in range(8)]


def join(D, gaps):
    """Notebook 06 rule: every silence of the bus (all frames) longer than join_gap_s, inside a log or between logs,
    is shortened to join_gap_s. gaps: list of (end of traffic, restart of traffic) in raw seconds."""
    t = D.t.to_numpy().astype(float); shift = np.zeros(len(t))
    for a, b in sorted(gaps):
        if b - a > CFG['join_gap_s']:
            shift[t >= b] += (b - a) - CFG['join_gap_s']
    D = D.copy(); D['t_raw'] = t; D['t'] = t - shift
    return D


def recorded_hours(t_all_first_last_gaps):
    first, last, gaps = t_all_first_last_gaps
    return (last - first - sum(b - a for a, b in gaps)) / 3600


def inject(TR_TEST, S_TEST, seed):
    rng = np.random.default_rng(seed)
    tt = S_TEST.t.to_numpy()
    types = (['forged data packet'] * CFG['n_forged_dt'] + ['duplicate BAM'] * CFG['n_dup_bam'] + ['single RTS'] * CFG['n_single_rts'] +
             ['single Abort'] * CFG['n_single_abort'] + ['Request flood'] * CFG['n_request_flood'] + ['BAM flood'] * CFG['n_bam_flood'])
    rng.shuffle(types)
    slots = np.linspace(tt.min(), tt.max(), len(types) + 2)[1:-1]
    kind = S_TEST.kind.to_numpy(); prog = S_TEST.sess_progress.to_numpy(); so = S_TEST.sess.to_numpy() == 1
    mid = np.flatnonzero((kind == K['DT']) & so & (prog > 0) & (prog < 0.6))
    bam_idx = np.flatnonzero(kind == K['BAM'])
    main_sa = int(TR_TEST.sa.iloc[bam_idx].mode().iloc[0]) if len(bam_idx) else 0
    typical_bam = TR_TEST.iloc[bam_idx[TR_TEST.sa.to_numpy()[bam_idx] == main_sa][0]] if len(bam_idx) else None

    def row(t, pf, ps, sa, b):
        return dict(t=float(t), pf=int(pf), ps=int(ps), sa=int(sa), **{f'b{j}': int(b[j]) for j in range(8)})
    inj, plan = [], []
    for typ, tau in zip(types, slots):
        if typ in ('forged data packet', 'duplicate BAM'):
            p = np.searchsorted(tt[mid], tau)
            if not len(mid) or p >= len(mid):
                continue
            j = mid[p]; g = TR_TEST.iloc[j]
            if typ == 'forged data packet':
                new = [row(g.t + 0.001, 235, g.ps, g.sa, [g.b0] + [0xAA] * 7)]
            else:
                prev_bam = bam_idx[(bam_idx < j) & (TR_TEST.sa.to_numpy()[bam_idx] == g.sa)]
                src = TR_TEST.iloc[prev_bam[-1]] if len(prev_bam) else typical_bam
                new = [row(g.t + 0.001, 236, 255, g.sa, [src[c] for c in BYTES])]
        elif typ == 'single RTS':
            new = [row(tau, 236, 0, CFG['attacker_sa'], [16, 20, 0, 3, 255, 0xEC, 0xFE, 0])]
        elif typ == 'single Abort':
            new = [row(tau, 236, 0, CFG['attacker_sa'], [255, 1, 255, 255, 255, 0xEC, 0xFE, 0])]
        elif typ == 'Request flood':
            n = int(CFG['request_flood_hz'] * CFG['flood_seconds'])
            new = [row(tau + i / CFG['request_flood_hz'], 234, 255, CFG['attacker_sa'], [0xEC, 0xFE, 0, 255, 255, 255, 255, 255]) for i in range(n)]
        else:
            n = int(CFG['bam_flood_hz'] * CFG['flood_seconds'])
            new = [row(tau + i / CFG['bam_flood_hz'], 236, 255, main_sa, [typical_bam[c] for c in BYTES]) for i in range(n)]
        plan.append(dict(type=typ, start=new[0]['t'], end=new[-1]['t'], frames=len(new)))
        inj += new
    PLAN = pd.DataFrame(plan)
    A = pd.DataFrame(inj); A['y'] = 1
    T2 = pd.concat([TR_TEST[['t', 'pf', 'ps', 'sa'] + BYTES].assign(y=0), A], ignore_index=True).sort_values('t', kind='stable').reset_index(drop=True)
    return T2, PLAN


def evaluate(name, TR, recorded_h_total, out_dir):
    """TR: transport frames of one network, joined (t), time order."""
    os.makedirs(out_dir, exist_ok=True)
    t = TR.t.to_numpy()
    cut = t[0] + CFG['train_fraction'] * (t[-1] - t[0])
    TR_TRAIN = TR[t < cut].reset_index(drop=True); TR_TEST = TR[t >= cut].reset_index(drop=True)
    H_TRAIN = (TR_TRAIN.t.max() - TR_TRAIN.t.min()) / 3600; H_TEST = (TR_TEST.t.max() - TR_TEST.t.min()) / 3600
    S_TRAIN = parse_states(TR_TRAIN); S_TEST = parse_states(TR_TEST)
    lsm = LSM(CFG['budget_per_hour']).fit(S_TRAIN); lsm0 = LSM(0.0).fit(S_TRAIN)
    LIM = hand_limits(S_TRAIN)
    ifo = IsolationForest(n_estimators=200, random_state=CFG['random_state'], n_jobs=-1).fit(if_matrix(S_TRAIN))
    IF_THR = float(ifo.score_samples(if_matrix(S_TRAIN)).min())
    DET = {'J-LSM (budget 0.2/h)': lsm.flag, 'J-LSM (zero budget)': lsm0.flag,
           'hand-written checker': lambda S: hand_flag(S, LIM),
           'Isolation Forest': lambda S: ifo.score_samples(if_matrix(S)) < IF_THR}
    res = dict(network=name, train_hours=round(H_TRAIN, 2), test_hours=round(H_TEST, 2), train_frames=len(TR_TRAIN), test_frames=len(TR_TEST),
               model=lsm.summary(), model_zero=lsm0.summary(), rotation_report=lsm.report)
    tt = S_TEST.t.to_numpy()
    fa = {}
    for d, fn in DET.items():
        fl = np.asarray(fn(S_TEST), bool); al = alarms(tt[fl])
        fa[d] = dict(flagged_frames=int(fl.sum()), false_alarms=len(al), per_hour=round(len(al) / max(H_TEST, 1e-9), 3),
                     alarm_times_h=[round((a - TR.t.iloc[0]) / 3600, 2) for a, _ in al[:50]])
    res['benign'] = fa
    # what fired (J-LSM)
    res['jlsm_conditions_benign'] = {k: dict(frames=int(v.sum()), alarms=len(alarms(tt[v]))) for k, v in lsm.parts(S_TEST).items() if v.any()}
    unseen = ~np.isin(symbols(S_TEST, lsm.level), lsm.allow_set) if lsm.use_allow else np.zeros(len(S_TEST), bool)
    res['unseen_states_benign'] = {describe(s, lsm.level): int(c) for s, c in pd.Series(symbols(S_TEST, lsm.level)[unseen]).value_counts().items()} if lsm.use_allow else {}
    # contiguous blocks of the test traffic, model locked
    nb = max(1, int(round(H_TEST / CFG['block_hours'])))
    edges = np.linspace(tt.min(), tt.max() + 1e-6, nb + 1)
    blocks = []
    for i in range(nb):
        m = (tt >= edges[i]) & (tt < edges[i + 1])
        h = (edges[i + 1] - edges[i]) / 3600
        r = dict(block=i + 1, hours=round(h, 2), frames=int(m.sum()))
        for d, fn in DET.items():
            fl = np.asarray(fn(S_TEST), bool) & m
            r[d] = len(alarms(tt[fl]))
        blocks.append(r)
    res['blocks'] = blocks
    # inserted attacks
    T2, PLAN = inject(TR_TEST, S_TEST, CFG['random_state'])
    S2 = parse_states(T2); y2 = T2.y.to_numpy() == 1; t2 = S2.t.to_numpy()
    lo, hi = CFG['near_attack_s']
    rows = []
    for d, fn in DET.items():
        fl = np.asarray(fn(S2), bool); al = alarms(t2[fl])
        false_al = sum(not any(a <= e + hi and b >= s - lo for s, e in zip(PLAN.start, PLAN.end)) for a, b in al)
        r = dict(detector=d, false_alarms_with_attacks=false_al)
        for typ, g in PLAN.groupby('type'):
            r[typ] = f"{sum(bool((fl & y2 & (t2 >= s - 1e-9) & (t2 <= e + 1e-9)).any()) for s, e in zip(g.start, g.end))}/{len(g)}"
        r['total'] = sum(int(v.split('/')[0]) for k, v in r.items() if k != 'detector' and isinstance(v, str))
        rows.append(r)
    res['attacks'] = rows
    res['episodes'] = len(PLAN)
    PLAN.to_csv(f'{out_dir}/insertion_plan.csv', index=False)
    json.dump(res, open(f'{out_dir}/result.json', 'w'), indent=1, default=str)
    return res, lsm, (TR_TRAIN, TR_TEST, S_TRAIN, S_TEST)
