"""Timing-based detectors from the reproducible comparison of Pollicino, Stabili and Marchetti (ACM TCPS 2024),
re-implemented on the transport-frame stream. The identifier is the 29-bit J1939 identifier without priority
(PF, PS, SA). Everything is learned from benign training traffic; frames of identifiers absent from training are
not scored, as in the published detectors.
  Gmiden16 / Song16 (injection rule): alarm when the gap to the previous frame of the same identifier is below
    half the learned cycle time ct (mean benign gap, rounded to 1 ms).
  Moore17: alarm when |gap - ct| exceeds 0.15 ct + m (m = largest benign |gap - ct|) for three consecutive frames."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from paths import *
import numpy as np, pandas as pd

def ident(T):
    return (T.pf.to_numpy().astype(np.int64) << 16) | (T.ps.to_numpy().astype(np.int64) << 8) | T.sa.to_numpy().astype(np.int64)

def gaps(T, segments=None):
    """gap to the previous frame of the same identifier; NaN for the first frame of an identifier (per segment)."""
    t = T.t.to_numpy(); i = ident(T); g = np.full(len(T), np.nan)
    seg = np.zeros(len(T), int) if segments is None else segments
    key = pd.Series(i).astype(str) + '_' + pd.Series(seg).astype(str)
    df = pd.DataFrame({'k': key, 't': t}); df['g'] = df.groupby('k').t.diff()
    return df.g.to_numpy(), i

class TimingModel:
    def fit(self, T, segments=None):
        g, i = gaps(T, segments)
        d = pd.DataFrame({'i': i, 'g': g}).dropna()
        ct = d.groupby('i').g.mean().round(3).clip(lower=0.001)
        d['dev'] = (d.g - d.i.map(ct)).abs()
        self.ct = ct.to_dict(); self.m = d.groupby('i').dev.max().to_dict()
        return self
    def gmiden(self, T):
        g, i = gaps(T); ct = pd.Series(i).map(self.ct).to_numpy()
        return np.nan_to_num(g < ct / 2, nan=0).astype(bool) & ~np.isnan(ct)
    def moore(self, T):
        g, i = gaps(T); ct = pd.Series(i).map(self.ct).to_numpy(); m = pd.Series(i).map(self.m).to_numpy()
        out = (np.abs(g - ct) > 0.15 * ct + m) & ~np.isnan(g) & ~np.isnan(ct)
        # three consecutive out-of-range gaps of the same identifier
        flag = np.zeros(len(T), bool); run = {}
        for j in range(len(T)):
            if np.isnan(ct[j]) or np.isnan(g[j]): continue
            r = run.get(i[j], 0) + 1 if out[j] else 0; run[i[j]] = r
            flag[j] = r >= 3
        return flag
