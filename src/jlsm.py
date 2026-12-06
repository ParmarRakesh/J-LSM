"""J-LSM: learned session model for the SAE J1939 transport protocol.

The code below is copied verbatim from the definition cell of notebooks/06_jlsm_v3_budget_and_truck_attacks.ipynb,
which produced the results of the paper; only this header and the CONFIG block were added so that it can be imported.

Input: a pandas DataFrame of transport frames (Request, TP.CM, TP.DT: PF 234, 236, 235) in time order, with columns
t (seconds), pf, ps, sa and b0..b7 (data bytes, 255 when missing).

    S_train = parse_states(T_train)          # one description per frame (Supplementary Section S2)
    model = LSM(budget_per_hour=0.2).fit(S_train)
    flags = model.flag(parse_states(T_test))  # True = flagged frame
    alarms(T_test.t.to_numpy()[flags])       # flagged frames less than 1 s apart form one alarm
"""
import math
from collections import deque, Counter
import numpy as np
import pandas as pd

CONFIG = dict(budget_per_hour=0.2, inner_blocks=5, slack_grid=[1.0, 1.5, 2.0, 3.0, 5.0], alarm_gap_s=1.0,
              session_timeout_s=1.5, join_gap_s=5.0)

KINDS = ['REQ', 'RTS', 'CTS', 'EOMA', 'BAM', 'ABORT', 'DT', 'CM_OTHER', 'NONE']
K = {k: i for i, k in enumerate(KINDS)}
CTRL_KIND = {16: K['RTS'], 17: K['CTS'], 19: K['EOMA'], 32: K['BAM'], 255: K['ABORT']}
NUM = ['rts_pkt_resid', 'size_lt9', 'cts_hold', 'cts_next_delta', 'cts_oor', 'eoma_remaining', 'eoma_mismatch',
       'dt_seq_delta', 'dt_seq_oor', 'dt_gap_ratio', 'rts_gap', 'pair_tpcm_1s', 'pair_same_ctrl_1s',
       'sa_request_1s', 'sa_same_request_1s', 'open_sessions', 'sess_progress']

def _clip(v, lim=5):
    return max(-lim, min(lim, v))

def parse_states(T, timeout=CONFIG['session_timeout_s']):
    # T: transport frames only (t, pf, ps, sa, b0..b7) in time order. One state per frame.
    n = len(T)
    t = T['t'].to_numpy(); pf = T['pf'].to_numpy(); ps = T['ps'].to_numpy(); sa = T['sa'].to_numpy()
    Bm = T[[f'b{j}' for j in range(8)]].to_numpy().astype(int)
    kind = np.zeros(n, np.int8); sess_open = np.zeros(n, np.int8); prev = np.full(n, K['NONE'], np.int8)
    F = {k: np.zeros(n, np.float32) for k in NUM}
    for k in ('dt_gap_ratio', 'rts_gap', 'sess_progress'):
        F[k][:] = -1
    sess, last_rts, recent_cm, recent_req, typ_gap, last_kind = {}, {}, {}, {}, {}, {}
    for j in range(n):
        ti, p, d, s, b = t[j], pf[j], ps[j], sa[j], Bm[j]
        if sess:
            for key in [k for k, v in sess.items() if ti - v['last'] > timeout]:
                del sess[key]
        F['open_sessions'][j] = len(sess)
        if p == 234:
            kind[j] = K['REQ']
            pgn = int(b[0]) | int(b[1]) << 8 | int(b[2]) << 16
            q, cnt = recent_req.setdefault(s, (deque(), {}))
            while q and ti - q[0][0] > 1.0:
                cnt[q.popleft()[1]] -= 1
            F['sa_request_1s'][j] = len(q); F['sa_same_request_1s'][j] = cnt.get(pgn, 0)
            q.append((ti, pgn)); cnt[pgn] = cnt.get(pgn, 0) + 1
            continue
        pair = (min(s, d), max(s, d))
        lk = last_kind.get(pair)
        if lk is not None and ti - lk[0] <= timeout:
            prev[j] = lk[1]
        if p == 236:
            c = int(b[0]); kd = CTRL_KIND.get(c, K['CM_OTHER'])
            kind[j] = kd; last_kind[pair] = (ti, kd)
            q, cnt = recent_cm.setdefault(pair, (deque(), {}))
            while q and ti - q[0][0] > 1.0:
                cnt[q.popleft()[1]] -= 1
            F['pair_tpcm_1s'][j] = len(q); F['pair_same_ctrl_1s'][j] = cnt.get(c, 0)
            q.append((ti, c)); cnt[c] = cnt.get(c, 0) + 1
            if kd in (K['RTS'], K['BAM']):
                key = (s, d); size, pk = int(b[1]) | int(b[2]) << 8, int(b[3])
                F['rts_pkt_resid'][j] = _clip(pk - math.ceil(size / 7)); F['size_lt9'][j] = float(size < 9)
                if key in last_rts:
                    F['rts_gap'][j] = ti - last_rts[key]
                last_rts[key] = ti
                st = sess.get(key)
                if st is not None:
                    sess_open[j] = 1; st['last'] = ti
                else:
                    sess[key] = dict(start=ti, last=ti, size=size, pk=pk, nxt=1, n=0, last_dt=None, bam=kd == K['BAM'])
                continue
            key = (d, s); st = sess.get(key)
            if kd == K['ABORT'] and st is None:
                key = (s, d); st = sess.get(key)
            if st is not None:
                sess_open[j] = 1; F['sess_progress'][j] = st['n'] / max(st['pk'], 1)
            if kd == K['CTS']:
                npk, nxt = int(b[1]), int(b[2])
                if st is not None:
                    if npk == 0:
                        F['cts_hold'][j] = 1
                    else:
                        F['cts_oor'][j] = float(nxt > st['pk'] or nxt + npk - 1 > st['pk'] or nxt < 1)
                        F['cts_next_delta'][j] = _clip(nxt - st['nxt'])
                    st['last'] = ti
            elif kd == K['EOMA']:
                if st is not None:
                    size, pk = int(b[1]) | int(b[2]) << 8, int(b[3])
                    F['eoma_remaining'][j] = _clip(st['pk'] - st['n'], 50); F['eoma_mismatch'][j] = float(size != st['size'] or pk != st['pk'])
                    del sess[key]
            elif kd == K['ABORT']:
                if st is not None:
                    del sess[key]
            continue
        kind[j] = K['DT']; last_kind[pair] = (ti, K['DT'])
        key = (s, d); st = sess.get(key); seq = int(b[0])
        if st is None:
            continue
        sess_open[j] = 1; F['sess_progress'][j] = st['n'] / max(st['pk'], 1)
        F['dt_seq_delta'][j] = _clip(seq - st['nxt']); F['dt_seq_oor'][j] = float(seq > st['pk'] or seq < 1)
        if st['last_dt'] is not None:
            gap = ti - st['last_dt']; g = typ_gap.get(s)
            if g is not None and g > 0:
                F['dt_gap_ratio'][j] = min(gap / g, 100.0)
            typ_gap[s] = gap if g is None else 0.9 * g + 0.1 * gap
        st['last_dt'] = ti; st['last'] = ti
        if seq == st['nxt']:
            st['nxt'] += 1; st['n'] += 1
        if st['bam'] and st['n'] >= st['pk']:
            del sess[key]
    out = pd.DataFrame(F)
    out.insert(0, 'prev', prev); out.insert(0, 'sess', sess_open); out.insert(0, 'kind', kind)
    out.insert(0, 't', t); out.insert(0, 'row', np.arange(n))
    return out

def alarms(tf):
    if len(tf) == 0:
        return []
    brk = np.flatnonzero(np.diff(tf) > CONFIG['alarm_gap_s'])
    return list(zip(np.r_[tf[0], tf[brk + 1]], np.r_[tf[brk], tf[-1]]))

def _sgn(a):
    return np.sign(a).astype(int)

def field_code(S):
    k = S.kind.to_numpy(); so = S.sess.to_numpy() == 1
    c = np.zeros(len(S), int)
    m = (k == K['RTS']) | (k == K['BAM'])
    c[m] = (_sgn(S.rts_pkt_resid.to_numpy()[m]) + 1) * 2 + S.size_lt9.to_numpy()[m].astype(int) + 1
    m = (k == K['CTS']) & so
    c[m] = 10 + S.cts_hold.to_numpy()[m].astype(int) * 6 + (_sgn(S.cts_next_delta.to_numpy()[m]) + 1) * 2 + S.cts_oor.to_numpy()[m].astype(int)
    m = (k == K['EOMA']) & so
    c[m] = 30 + (S.eoma_remaining.to_numpy()[m] > 0).astype(int) * 2 + S.eoma_mismatch.to_numpy()[m].astype(int)
    m = (k == K['DT']) & so
    c[m] = 40 + (_sgn(S.dt_seq_delta.to_numpy()[m]) + 1) * 2 + S.dt_seq_oor.to_numpy()[m].astype(int)
    return c

LEVELS = {'L3': ('kind', 'sess', 'prev', 'fc'), 'L2': ('kind', 'sess', 'fc'), 'L1': ('kind', 'sess', 'prev'), 'L0': ('kind', 'sess')}
MULT = {'kind': 1, 'sess': 100, 'prev': 1000, 'fc': 100000}

def symbols(S, level):
    cols = dict(kind=S.kind.to_numpy().astype(np.int64), sess=S.sess.to_numpy().astype(np.int64),
                prev=S.prev.to_numpy().astype(np.int64), fc=field_code(S).astype(np.int64))
    return sum(cols[c] * MULT[c] for c in LEVELS[level])

def describe(sym, level):
    d = {}
    for c in reversed(LEVELS[level]):
        d[c] = int(sym // MULT[c]); sym = sym % MULT[c]
    s = f"{KINDS[d['kind']]}, session {'open' if d['sess'] else 'not open'}"
    if 'prev' in d: s += f", after {KINDS[d['prev']]}"
    if 'fc' in d:   s += f", fields {d['fc']}"
    return s

CM_KINDS = [K[k] for k in ('RTS', 'CTS', 'EOMA', 'BAM', 'ABORT', 'CM_OTHER')]
ENVELOPES = [('sa_request_1s', [K['REQ']], 'hi'), ('sa_same_request_1s', [K['REQ']], 'hi'),
             ('pair_tpcm_1s', CM_KINDS, 'hi'), ('pair_same_ctrl_1s', CM_KINDS, 'hi'),
             ('rts_gap', [K['RTS'], K['BAM']], 'lo'), ('dt_gap_ratio', [K['DT']], 'lo'), ('dt_gap_ratio', [K['DT']], 'hi'),
             ('open_sessions', list(range(len(KINDS) - 1)), 'hi')]
COUNT_FEATS = {'sa_request_1s', 'sa_same_request_1s', 'pair_tpcm_1s', 'pair_same_ctrl_1s', 'open_sessions'}
ENV_NAMES = sorted({f"{f} {'above' if s == 'hi' else 'below'} benign range" for f, _, s in ENVELOPES})

def env_fit(S):
    E = {}
    for f, kinds, side in ENVELOPES:
        for k in kinds:
            v = S.loc[S.kind == k, f].to_numpy()
            if f not in COUNT_FEATS:
                v = v[v >= 0]
            if len(v):
                E[(f, k, side)] = float(v.max() if side == 'hi' else v.min())
    return E

def env_flags(S, E, slack):
    k = S.kind.to_numpy(); out = {}
    for (f, kk, side), ext in E.items():
        name = f"{f} {'above' if side == 'hi' else 'below'} benign range"
        if name not in slack:
            continue
        v = S[f].to_numpy(); m = (k == kk)
        if f not in COUNT_FEATS:
            m &= v >= 0
        hit = m & ((v > ext * slack[name]) if side == 'hi' else (v < ext / slack[name]))
        out[name] = out.get(name, np.zeros(len(S), bool)) | hit
    return out

class LSM:
    # budget_per_hour = 0 reproduces version 2 (a state description or limit must be silent in the rotation).
    # With a budget, it may raise up to budget_per_hour x training hours alarms in the rotation and still be kept.
    def __init__(self, budget_per_hour=0.0):
        self.budget = budget_per_hour
    def fit(self, S):
        S = S.sort_values('row')
        self.allowed = int(math.floor(self.budget * (S.t.max() - S.t.min()) / 3600 + 1e-9))
        blocks = np.array_split(np.arange(len(S)), CONFIG['inner_blocks'])
        parts = [(S.iloc[np.concatenate([b for j, b in enumerate(blocks) if j != i])], S.iloc[blocks[i]]) for i in range(len(blocks))]
        self.level, self.report = None, {}
        for lv in LEVELS:
            ev = sum(len(alarms(te.t.to_numpy()[~np.isin(symbols(te, lv), np.unique(symbols(tr, lv)))])) for tr, te in parts)
            self.report[f"allowlist {lv}"] = ev
            if ev <= self.allowed and self.level is None:
                self.level = lv
        self.use_allow = self.level is not None
        fits = [(env_fit(tr), te) for tr, te in parts]
        self.slack = {}
        for nm in ENV_NAMES:
            for sl in CONFIG['slack_grid']:
                ev = sum(len(alarms(te.t.to_numpy()[env_flags(te, E, {nm: sl}).get(nm, np.zeros(len(te), bool))])) for E, te in fits)
                if ev <= self.allowed:
                    self.slack[nm] = sl
                    break
        if self.use_allow:
            self.allow_set = np.unique(symbols(S, self.level))
        self.E = env_fit(S)
        return self
    def parts(self, S):
        P = {}
        if self.use_allow:
            P['state never seen in benign traffic'] = ~np.isin(symbols(S, self.level), self.allow_set)
        P.update(env_flags(S, self.E, self.slack))
        return P
    def flag(self, S):
        P = self.parts(S)
        return np.logical_or.reduce(list(P.values())) if P else np.zeros(len(S), bool)
    def summary(self):
        return f"level {self.level or 'none'} ({len(self.allow_set) if self.use_allow else 0} states), allowed rotation alarms {self.allowed}, slacks " + \
               ", ".join(f"{k.replace(' benign range', '')}={v}" for k, v in self.slack.items()) + \
               (f"; dropped: {[n.replace(' benign range', '') for n in ENV_NAMES if n not in self.slack]}" if len(self.slack) < len(ENV_NAMES) else "")

SPEC = ['RTS while session open', 'BAM while session open', 'RTS/BAM packet count does not fit size', 'CTS with no session', 'CTS outside message',
        'CTS not the expected packet', 'EndOfMsgAck with no session', 'EndOfMsgAck before all packets', 'EndOfMsgAck size/count mismatch',
        'Abort with no session', 'data packet with no session', 'data packet number outside message']
def spec_parts(S):
    k = S.kind.to_numpy(); so = S.sess.to_numpy() == 1; g = lambda c: S[c].to_numpy()
    rb = (k == K['RTS']) | (k == K['BAM']); cts = (k == K['CTS']) & so & (g('cts_hold') == 0)
    P = [(k == K['RTS']) & so, (k == K['BAM']) & so, rb & ((g('rts_pkt_resid') != 0) | (g('size_lt9') > 0)),
         (k == K['CTS']) & ~so, cts & (g('cts_oor') > 0), cts & (g('cts_next_delta') != 0),
         (k == K['EOMA']) & ~so, (k == K['EOMA']) & so & (g('eoma_remaining') > 0), (k == K['EOMA']) & so & (g('eoma_mismatch') > 0),
         (k == K['ABORT']) & ~so, (k == K['DT']) & ~so, (k == K['DT']) & so & (g('dt_seq_oor') > 0)]
    return dict(zip(SPEC, P))

def hand_limits(S):
    L = {f: float(S[f].max()) if len(S) else 0.0 for f in ('pair_tpcm_1s', 'pair_same_ctrl_1s', 'sa_request_1s', 'sa_same_request_1s')}
    r = S.loc[S.dt_gap_ratio >= 0, 'dt_gap_ratio']
    L['dt_gap_ratio_min'] = 0.5 * float(r.min()) if len(r) else 0.0
    return L

def hand_flag(S, limits):
    P = list(spec_parts(S).values()) + [S[f].to_numpy() > limits[f] for f in ('pair_tpcm_1s', 'pair_same_ctrl_1s', 'sa_request_1s', 'sa_same_request_1s')]
    r = S['dt_gap_ratio'].to_numpy()
    P.append((r >= 0) & (r < limits['dt_gap_ratio_min']))
    return np.logical_or.reduce(P)

def if_matrix(S):
    X = np.zeros((len(S), len(KINDS) + 2 + len(NUM)), np.float32)
    X[np.arange(len(S)), S.kind.to_numpy()] = 1
    X[:, len(KINDS)] = S.sess.to_numpy(); X[:, len(KINDS) + 1] = S.prev.to_numpy()
    X[:, len(KINDS) + 2:] = S[NUM].to_numpy()
    return X
