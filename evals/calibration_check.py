"""Out-of-sample test of the final calibrator (2026-11-03).

The last calibration layer (v3.PlattByH, written by `v3 recalibrate`) is fitted on the held-out
val rows, so any reliability table computed on those same rows with the production calibrators
is in-sample. This module scores calibrated probabilities the calibrator never saw, four ways:

  raw        the trajectory before the final Platt (every earlier layer is fitted off val)
  insample   the production calibrator, fitted on all of val (what the sheet uses; NOT a test)
  crossfit   PlattByH refitted K times by player fold; each row calibrated by a fit that excluded
             its player
  temporal   PlattByH fitted on snaps <= split_year only, scored on later snaps

Each is run through the same running max across horizons that the sheet uses. Reported per
event and horizon: n, positives, mean predicted vs observed, calibration intercept and slope
(logistic regression of the outcome on logit p; ideal 0 and 1), Brier and expected calibration
error over the reliability buckets, plus the bucket tables themselves.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from prospects.model.joint import H_MAX, realized_by_h

EDGES = [0, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, 1.001]
BUCKETS = ["0-5%", "5-10%", "10-20%", "20-30%", "30-40%", "40-50%",
           "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def summary(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    out = {"n": len(y), "pos": int(y.sum()), "mean_pred": float(p.mean()), "obs": float(y.mean()),
           "ratio": float(p.mean() / y.mean()) if y.sum() else np.nan,
           "brier": float(np.mean((p - y) ** 2)), "intercept": np.nan, "slope": np.nan}
    if 0 < y.sum() < len(y):
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        out["intercept"], out["slope"] = float(lr.intercept_[0]), float(lr.coef_[0, 0])
    b = pd.cut(p, EDGES, labels=BUCKETS)
    g = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b", observed=True)
    out["ece"] = float((g.size() * (g.p.mean() - g.y.mean()).abs()).sum() / len(y))
    return out


def buckets(p, y, min_n=15) -> list[dict]:
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, int)})
    d["b"] = pd.cut(d.p, EDGES, labels=BUCKETS)
    rows = []
    for b in BUCKETS:
        s = d[d.b == b]
        if len(s) >= min_n:
            rows.append({"bucket": b, "n": len(s), "avg_pred": float(s.p.mean()),
                         "actual": float(s.y.mean()), "diff": float(s.y.mean() - s.p.mean())})
    return rows


def _stack(pre, ev, mask_rows, h_max):
    """(p, h, y, row index) over resolved, eligible (row, h) pairs among mask_rows."""
    yf = pre["years_fwd"].to_numpy()
    el = (pre[f"eligible_{ev}"] == 1).to_numpy() if f"eligible_{ev}" in pre.columns \
        else np.ones(len(pre), bool)
    P, H, Y, R = [], [], [], []
    for h in range(1, h_max + 1):
        m = (yf >= h) & el & mask_rows
        if not m.any():
            continue
        P.append(pre.loc[m, f"xp_{ev}_h{h}"].to_numpy(float))
        H.append(np.full(int(m.sum()), h))
        Y.append(np.asarray(realized_by_h(pre[m], ev, h), dtype=int))
        R.append(np.where(m)[0])
    return np.concatenate(P), np.concatenate(H), np.concatenate(Y), np.concatenate(R)


def _apply(cal, pre, ev, rows, h_max):
    """Calibrated, running-max trajectory for the given rows."""
    M = np.column_stack([cal.predict(pre[f"xp_{ev}_h{h}"].to_numpy(float)[rows], np.full(len(rows), h))
                         for h in range(1, h_max + 1)])
    return np.maximum.accumulate(M, axis=1)


def check(pre: pd.DataFrame, final: pd.DataFrame, events, folds: int = 5, split_year: int = 2014,
          min_snap: int = 2008, fit_min_snap: int = 2008, report_h=(1, 2, 3, 4, 5, 6)):
    """pre: val trajectory before the final Platt; final: the same rows with the production
    calibrators applied. The refits use the production fitting window (snaps >= fit_min_snap).
    Returns (summary rows, bucket rows)."""
    from prospects.model.v3 import PlattByH
    h_max = max(h for h in range(1, H_MAX + 1) if f"xp_{events[0]}_h{h}" in pre.columns)
    n = len(pre)
    fold = np.array([zlib.crc32(str(p).encode()) % folds for p in pre["player_id"]])
    snap = pre["snap_year"].to_numpy()
    yf = pre["years_fwd"].to_numpy()
    srows, brows = [], []
    for ev in events:
        traj = {"raw": np.maximum.accumulate(np.column_stack(
                    [pre[f"xp_{ev}_h{h}"].to_numpy(float) for h in range(1, h_max + 1)]), axis=1),
                "insample": np.column_stack([final[f"xp_{ev}_h{h}"].to_numpy(float)
                                             for h in range(1, h_max + 1)])}
        cf = np.full((n, h_max), np.nan)
        for f in range(folds):
            p, h, y, _ = _stack(pre, ev, (fold != f) & (snap >= fit_min_snap), h_max)
            cal = PlattByH().fit(p, h, y)
            rows = np.where(fold == f)[0]
            cf[rows] = _apply(cal, pre, ev, rows, h_max)
        traj["crossfit"] = cf
        tp = np.full((n, h_max), np.nan)
        p, h, y, _ = _stack(pre, ev, (snap <= split_year) & (snap >= fit_min_snap), h_max)
        cal = PlattByH().fit(p, h, y)
        rows = np.where(snap > split_year)[0]
        tp[rows] = _apply(cal, pre, ev, rows, h_max)
        traj["temporal"] = tp
        el = (pre[f"eligible_{ev}"] == 1).to_numpy() if f"eligible_{ev}" in pre.columns else np.ones(n, bool)
        for hh in report_h:
            if hh > h_max:
                continue
            y_all = np.asarray(realized_by_h(pre, ev, hh), dtype=int)
            for scheme, M in traj.items():
                # temporal is scored only on the later snaps; the rest on the usual 2008+ slice
                m = (yf >= hh) & el & (snap >= min_snap) & np.isfinite(M[:, hh - 1])
                if scheme == "temporal":
                    m &= snap > split_year
                if m.sum() < 50 or y_all[m].sum() == 0:
                    continue
                base = {"event": ev, "h": hh, "scheme": scheme}
                srows.append({**base, **summary(M[m, hh - 1], y_all[m])})
                brows += [{**base, **r} for r in buckets(M[m, hh - 1], y_all[m])]
    return srows, brows
