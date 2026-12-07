"""Revision part H (R2.3): component ablation under the main protocols, and a protocol-aware comparator
(the hand-written J1939-21 rule set, each rule kept only if the label-free rotation calibration on benign
training traffic allows it). Every fitted quantity comes from benign training traffic only."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import sys, glob, os, math, json
import numpy as np, pandas as pd
import jlsm
from jlsm import (parse_states, LSM, alarms, symbols, env_fit, env_flags, ENV_NAMES, spec_parts, hand_limits, hand_flag, CONFIG, K)

RULES_RATE = ('pair_tpcm_1s', 'pair_same_ctrl_1s', 'sa_request_1s', 'sa_same_request_1s')

def checker_parts(S, L):
    P = dict(spec_parts(S))
    for f in RULES_RATE:
        P[f'{f} above training maximum'] = S[f].to_numpy() > L[f]
    r = S['dt_gap_ratio'].to_numpy(); P['data-packet gap below half the training minimum'] = (r >= 0) & (r < L['dt_gap_ratio_min'])
    return P

class CalibratedChecker:
    """Hand-written checker; a rule is kept only if, rotated over B blocks of the benign training traffic
    (limits refitted on the other blocks), it raises at most floor(beta x training hours) alarms."""
    def __init__(self, budget_per_hour=0.2):
        self.budget = budget_per_hour
    def fit(self, S):
        S = S.sort_values('row')
        self.allowed = int(math.floor(self.budget * (S.t.max() - S.t.min()) / 3600 + 1e-9))
        blocks = np.array_split(np.arange(len(S)), CONFIG['inner_blocks'])
        ev = {}
        for i in range(len(blocks)):
            tr = S.iloc[np.concatenate([b for j, b in enumerate(blocks) if j != i])]; te = S.iloc[blocks[i]]
            for name, m in checker_parts(te, hand_limits(tr)).items():
                ev[name] = ev.get(name, 0) + len(alarms(te.t.to_numpy()[m]))
        self.rotation = ev
        self.kept = [n for n, v in ev.items() if v <= self.allowed]
        self.L = hand_limits(S)
        return self
    def flag(self, S):
        P = checker_parts(S, self.L)
        return np.logical_or.reduce([P[n] for n in self.kept]) if self.kept else np.zeros(len(S), bool)

def variants(S_train):
    """All detectors fitted on benign training states only."""
    full = LSM(0.2).fit(S_train)
    allow_only = lambda S: (~np.isin(symbols(S, full.level), full.allow_set)) if full.use_allow else np.zeros(len(S), bool)
    env_only = lambda S: (np.logical_or.reduce(list(env_flags(S, full.E, full.slack).values())) if full.slack else np.zeros(len(S), bool))
    # no calibration: most detailed level and every envelope at slack 1
    L3set = np.unique(symbols(S_train, 'L3')); E = env_fit(S_train); sl1 = {n: 1.0 for n in ENV_NAMES}
    def uncal(S):
        m = ~np.isin(symbols(S, 'L3'), L3set)
        f = env_flags(S, E, sl1)
        return m | (np.logical_or.reduce(list(f.values())) if f else False)
    LIM = hand_limits(S_train); cc = CalibratedChecker(0.2).fit(S_train)
    return {'J-LSM (full)': full.flag, 'Allowlist only': allow_only, 'Envelopes only': env_only,
            'J-LSM without calibration (L3, slack 1)': uncal,
            'Hand-written checker': lambda S: hand_flag(S, LIM), 'Calibrated checker': cc.flag}, full, cc
