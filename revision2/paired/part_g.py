"""Revision part G (R2.2): paired results by trace and attack family with uncertainty; truck episodes that share an
insertion instant merged or excluded. Inputs: results/08_revision/records of release 1.1.0. Output: rev/g/out/*.csv"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import itertools, json, os
import numpy as np, pandas as pd
from scipy.stats import beta, binomtest
pass
OUT = PAIRED_OUT
rng = np.random.default_rng(42); NB = 10000

def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi

SHORT = {'J-LSM (v3)': 'J-LSM', 'hand-written checker': 'Checker', 'Autoencoder (J1939DB-IDS style)': 'Autoencoder',
         'Autoencoder + session features': 'Autoencoder + s', 'LSTM next-frame (DeepLog style)': 'LSTM',
         'LSTM + session features': 'LSTM + s', 'k-sequence of identifiers': 'k-sequence',
         'Interval bounds per identifier': 'Interval bounds', 'Isolation Forest': 'Isolation Forest'}
ORDER = list(SHORT)

# ---------------- simulator ----------------
FAM = {'attack3-1': 'duplicate RTS', 'attack3-2': 'duplicate RTS', 'attack3-3': 'duplicate RTS', 'attack3-4': 'duplicate RTS',
       'attack6': 'CTS out of range', 'attack7': 'CTS out of range', 'attack13-1': 'forged TP.DT', 'attack13-2': 'forged TP.DT',
       'attack1': 'Request flood', 'attack4': 'CTS flood', 'attack5': 'CTS flood', 'attack9': 'EndOfMsgAck flood',
       'attack10': 'Abort flood', 'attack11': 'BAM flood', 'attack12': 'RTS flood'}
D = pd.read_csv(f'{REC}/simulator_results_per_file.csv')
D = D[D.file.isin(FAM)].copy(); D['family'] = D.file.map(FAM)
rows = []
for setting in ['deployable', 'matched']:
    X = D[D.setting == setting]
    # per detector x family: caught over 5 folds, worst fold
    for det in ORDER:
        g = X[X.detector == det]
        for fam, h in g.groupby('family', sort=False):
            per_fold = h.groupby('fold').caught.sum(); n = int(h.groupby('fold').episodes.sum().iloc[0])
            rows.append(dict(setting=setting, detector=SHORT[det], family=fam, kind=h.kind.iloc[0], files=h.file.nunique(), episodes=n,
                             mean_caught=round(per_fold.mean(), 2), worst_fold=int(per_fold.min())))
SF = pd.DataFrame(rows); SF.to_csv(f'{OUT}/G1_simulator_by_family.csv', index=False)

# cluster bootstrap over the 8 few-frame files: detection rate (mean over folds) and paired difference to J-LSM
few = D[D.kind == 'stealthy']
files = sorted(few.file.unique())
res = []
for setting in ['deployable', 'matched']:
    X = few[few.setting == setting]
    rate = {}  # per detector: per file (caught mean over folds, episodes); J-LSM always from its deployable threshold
    dets = [d for d in ORDER if (X.detector == d).any()]
    rate['J-LSM (v3)'] = few[(few.setting == 'deployable') & (few.detector == 'J-LSM (v3)')].groupby('file').agg(caught=('caught', 'mean'), episodes=('episodes', 'first')).reindex(files)
    for det in dets:
        g = X[X.detector == det].groupby('file').agg(caught=('caught', 'mean'), episodes=('episodes', 'first')).reindex(files)
        rate[det] = g
    ep = rate[ORDER[0]].episodes.to_numpy()
    idx = rng.integers(0, len(files), size=(NB, len(files)))
    J = rate['J-LSM (v3)'].caught.to_numpy()
    for det in (['J-LSM (v3)'] + dets if setting == 'matched' else dets):
        c = rate[det].caught.to_numpy()
        r = c.sum() / ep.sum()
        boot = c[idx].sum(1) / ep[idx].sum(1)
        diff = (J - c) / 1.0
        bdiff = (J[idx] - c[idx]).sum(1) / ep[idx].sum(1)
        # exact one-sided sign-flip test over files of the per-file difference in caught episodes (mean over folds)
        dv = J - c
        obs = dv.sum(); flips = np.array(list(itertools.product([1, -1], repeat=len(dv))))
        p = float(((flips * np.abs(dv)).sum(1) >= obs - 1e-12).mean()) if det != 'J-LSM (v3)' else np.nan
        res.append(dict(setting=setting, detector=SHORT[det], caught_mean=round(c.sum(), 1), episodes=int(ep.sum()), rate=round(r, 3),
                        rate_ci_lo=round(np.percentile(boot, 2.5), 3), rate_ci_hi=round(np.percentile(boot, 97.5), 3),
                        diff_vs_jlsm=round(dv.sum() / ep.sum(), 3) if det != 'J-LSM (v3)' else np.nan,
                        diff_ci_lo=round(np.percentile(bdiff, 2.5), 3) if det != 'J-LSM (v3)' else np.nan,
                        diff_ci_hi=round(np.percentile(bdiff, 97.5), 3) if det != 'J-LSM (v3)' else np.nan,
                        files_jlsm_better=int((dv > 1e-9).sum()), files_equal=int((np.abs(dv) <= 1e-9).sum()), files_worse=int((dv < -1e-9).sum()),
                        p_signflip=round(p, 4) if det != 'J-LSM (v3)' else np.nan))
SU = pd.DataFrame(res); SU.to_csv(f'{OUT}/G2_simulator_uncertainty.csv', index=False)
jl = SU[(SU.setting == 'deployable') & (SU.detector == 'J-LSM')].iloc[0]
SIM_CP = dict(episodes_21=cp(21, 21), files_8=cp(8, 8), families_3=cp(3, 3))

# ---------------- truck ----------------
P = pd.read_csv(f'{REC}/truck_insertion_plan.csv'); P['episode'] = np.arange(1, len(P) + 1)
T = pd.read_csv(f'{REC}/truck_results_per_episode.csv')
# events: episodes whose insertion instants are within 1 s of each other share an event
P = P.sort_values('start').reset_index(drop=True)
ev, k, last = [], 0, None
for s in P.start:
    if last is None or s - last > 1.0: k += 1
    ev.append(k); last = s
P['event'] = ev
P['shared'] = P.groupby('event').episode.transform('size') > 1
P.sort_values('episode').to_csv(f'{OUT}/G3_truck_events.csv', index=False)
T = T.merge(P[['episode', 'event', 'shared', 'start_h']], on='episode')
rows = []
blocks = np.floor(P.set_index('episode').start_h / (P.start_h.max() + 1e-6) * 10).astype(int)  # 10 contiguous time blocks
for det in ORDER:
    g = T[T.detector == det]
    a = g.caught.sum(); n = len(g)
    e = g.groupby('event').caught.max(); b = g[~g.shared]
    r = dict(detector=SHORT[det], episodes=f'{a}/{n}', events=f'{int(e.sum())}/{len(e)}', isolated=f'{int(b.caught.sum())}/{len(b)}')
    for typ, h in g.groupby('type'):
        r[typ] = f'{int(h.caught.sum())}/{len(h)}'
    rows.append(r)
TT = pd.DataFrame(rows); TT.to_csv(f'{OUT}/G4_truck_by_family.csv', index=False)
# paired: J-LSM vs each detector on events; exact McNemar (binomial on discordant events); block bootstrap over 10 time blocks
J = T[T.detector == 'J-LSM (v3)'].groupby('event').caught.max()
evb = P.groupby('event').start_h.min(); evblock = np.floor(evb / (P.start_h.max() + 1e-6) * 10).astype(int)
pr = []
for det in ORDER[1:]:
    C = T[T.detector == det].groupby('event').caught.max().reindex(J.index)
    b10 = int((J & ~C).sum()); b01 = int((~J & C).sum())
    p = binomtest(b10, b10 + b01, 0.5, alternative='greater').pvalue if b10 + b01 else 1.0
    d = (J.astype(int) - C.astype(int))
    bl = sorted(evblock.unique()); boot = []
    for _ in range(NB):
        pick = rng.choice(bl, size=len(bl), replace=True)
        sel = np.concatenate([np.flatnonzero(evblock.to_numpy() == q) for q in pick])
        boot.append(d.to_numpy()[sel].mean() if len(sel) else 0)
    pr.append(dict(detector=SHORT[det], jlsm_only=b10, other_only=b01, p_mcnemar=round(p, 5), diff=round(d.mean(), 3),
                   diff_ci_lo=round(np.percentile(boot, 2.5), 3), diff_ci_hi=round(np.percentile(boot, 97.5), 3)))
TP = pd.DataFrame(pr); TP.to_csv(f'{OUT}/G5_truck_paired.csv', index=False)
TR_CP = dict(episodes_36=cp(36, 36), events_27=cp(int(J.sum()), len(J)), isolated=cp(int((~P.shared).sum()), int((~P.shared).sum())))
json.dump(dict(simulator_cp=SIM_CP, truck_cp=TR_CP, n_events=int(P.event.nunique()), n_shared_episodes=int(P.shared.sum()),
               shared_events=P[P.shared].groupby('event').agg(start_h=('start_h', 'first'), episodes=('episode', list), types=('type', list)).reset_index().to_dict('records')),
          open(f'{OUT}/G_summary.json', 'w'), indent=1, default=str)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(SF[SF.setting == 'deployable'].pivot(index='detector', columns='family', values='worst_fold').reindex([SHORT[d] for d in ORDER]))
print(SU.to_string()); print(TT.to_string()); print(TP.to_string()); print(json.dumps(json.load(open(f'{OUT}/G_summary.json')), indent=0)[:2500])
