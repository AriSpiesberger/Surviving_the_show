"""Leak gate for a candidate feature file keyed (player_id, snap_year) (2026-11-02).

A feature leaks if WHETHER it exists, beyond what is already known at the snapshot, tells you the
outcome. On pre-debut player-snaps (snap <= 2022 so 3-year debut is resolved):

  1. presence and mean by eventual debut within 3 years, per column
  2. presence-only test: AUC for deb3 from (level, season, pitcher) alone vs (level, season, pitcher)
     + the feature's isna() flags, 3-fold by player. The lift must be ~0.
  3. for context, the lift from the values themselves (the thing we hope is real)

    python tools/features/leak_check_extra.py reference/skill/features.csv --prefix pd_ bb_ df_ r5_
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
LV = {"RK": 1, "A-": 2, "A": 3, "A+": 4, "AA": 5, "AAA": 6}


def auc_cv(X, y, groups):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(3).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.08, random_state=0).fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--prefix", nargs="*", default=[])
    a = ap.parse_args()
    f = pd.read_csv(a.csv)
    cols = [c for c in f.columns if c not in ("player_id", "snap_year") and (not a.prefix or c.startswith(tuple(a.prefix)))]
    con = sqlite3.connect(f"file:{ROOT / 'prospects_snapshot.db'}?mode=ro", uri=True)
    oc = pd.read_sql("SELECT player_id, mlb_debut_year d FROM career_outcomes", con)
    # the model's universe: players with a prospects row (season_stats also holds ~7k orphan player-seasons)
    base = pd.read_sql("SELECT s.player_id, s.season_year snap_year, s.level, s.org, s.pa, s.ip FROM season_stats s "
                       "JOIN prospects p USING(player_id) WHERE s.level NOT IN ('MLB','NCAA-D1')", con)
    tp = pd.read_csv(ROOT / "reference" / "transactions" / "team_parents.csv").drop_duplicates(["season", "abbr", "level"])
    base = base.merge(tp.rename(columns={"season": "snap_year", "abbr": "org"})[["snap_year", "org", "level", "parent"]],
                      on=["snap_year", "org", "level"], how="left")
    base["affiliated"] = base.parent.between(108, 158).astype(float)
    base["lv"] = base.level.map(LV)
    base = base.groupby(["player_id", "snap_year"]).agg(lv=("lv", "max"), pa=("pa", "sum"), ip=("ip", "sum"),
                                                        affiliated=("affiliated", "max")).reset_index()
    base["log_pa"], base["log_ip"] = np.log1p(base.pa.fillna(0)), np.log1p(base.ip.fillna(0))
    base["pitcher"] = (3 * base.ip.fillna(0) > base.pa.fillna(0)).astype(float)
    x = base.merge(oc, on="player_id", how="left").merge(f[["player_id", "snap_year"] + cols], on=["player_id", "snap_year"], how="left")
    x = x[(x.d.isna() | (x.d > x.snap_year)) & (x.snap_year.between(2005, 2022))].reset_index(drop=True)
    y = (x.d.notna() & (x.d <= x.snap_year + 3)).to_numpy().astype(int)
    print(f"pre-debut player-snaps {len(x):,}, deb3 rate {y.mean():.3f}")
    rows = []
    for c in cols:
        pr = x.groupby(y)[c].apply(lambda s: s.notna().mean())
        mu = x.groupby(y)[c].mean()
        rows.append({"col": c, "present_never": pr.get(0), "present_deb3": pr.get(1), "gap": pr.get(1) - pr.get(0),
                     "mean_never": mu.get(0), "mean_deb3": mu.get(1)})
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    # control = what the model already knows at the snapshot: level, season, role, playing time, MLB affiliation
    ctrl = x[["lv", "snap_year", "pitcher", "log_pa", "log_ip", "affiliated"]]
    g = x.player_id.to_numpy()
    a0 = auc_cv(ctrl, y, g)
    a1 = auc_cv(pd.concat([ctrl, x[cols].isna().astype(float).add_suffix("_na")], axis=1), y, g)
    a2 = auc_cv(pd.concat([ctrl, x[cols]], axis=1), y, g)
    print(f"\nAUC level+season+role {a0:.4f} | + presence flags {a1:.4f} (lift {a1 - a0:+.4f}) | + values {a2:.4f} (lift {a2 - a0:+.4f})")
    print("PASS" if (a1 - a0) < 0.003 and t.gap.abs().max() < 0.05 else "CHECK: presence carries information")


if __name__ == "__main__":
    main()
