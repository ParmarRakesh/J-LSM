import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import json, sys
import pandas as pd, numpy as np
import csu_eval as E
import jlsm
from jlsm import parse_states, LSM, symbols, alarms
S = json.load(open(f'{CSU}/summary.json')); s = [x for x in S if 'cross_country' in x['file']][0]
TR = E.join(pd.read_parquet(KW_PARQUET), s['gaps_over_5s'])[['t','pf','ps','sa']+E.BYTES].sort_values('t', kind='stable').reset_index(drop=True); TR=TR[TR.t>=TR.t.iloc[0]+1.1*3600].reset_index(drop=True)
t=TR.t.to_numpy(); cut=t[0]+(t[-1]-t[0])/3
TRN=TR[t<cut].reset_index(drop=True); TST=TR[t>=cut].reset_index(drop=True)
Sn=parse_states(TRN); Ss=parse_states(TST)
T2,PLAN=E.inject(TST,Ss,42); S2=parse_states(T2); y2=T2.y.to_numpy()==1; t2=S2.t.to_numpy()
ROWS=[]
for lv in ['L3','L2','L1','L0']:
    m=LSM(0.2).fit(Sn); m.level=lv; m.use_allow=True; m.allow_set=np.unique(symbols(Sn,lv))
    fb=m.flag(Ss); fa=len(alarms(Ss.t.to_numpy()[fb]))
    fl=m.flag(S2); al=alarms(t2[fl])
    fwa=sum(not any(a<=e+2 and b>=s_-0.5 for s_,e in zip(PLAN.start,PLAN.end)) for a,b in al)
    det={typ:sum(bool((fl&y2&(t2>=s_-1e-9)&(t2<=e+1e-9)).any()) for s_,e in zip(g.start,g.end)) for typ,g in PLAN.groupby('type')}
    ROWS.append(dict(level=lv,states=len(m.allow_set),benign_FA=fa,FA_with_attacks=fwa,detected=sum(det.values()),few_frame=det['duplicate BAM']+det['forged data packet']+det['single Abort']+det['single RTS'],**det))
    print(lv, 'states',len(m.allow_set),'benign FA',fa,'FA with attacks',fwa,'detected',sum(det.values()),det)

pd.DataFrame(ROWS).to_csv(f'{CSU_OUT}/kw_forced_' + ('after_h1.1' if 'forced2' in __file__ else 'full') + '.csv', index=False)
