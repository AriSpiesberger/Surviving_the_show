"""Frozen-forward test: the full calibrated pipeline, trained blind to later outcomes (2026-11-03).

evals/build_frozen_forward.sh trains every stage (hazards, joint layer, v3, final calibrator) with
PROSPECT_MAX_OBS_YEAR=<origin>, so no label after the origin season is ever seen, then scores the
origin-season snapshot exactly the way the sheet scores the current one. This module grades those
frozen probabilities against what actually happened afterwards (today's career_outcomes):

  * every event at h = 1..(last season - origin): AP, AUC, mean predicted vs observed, calibration
    intercept and slope, Brier, ECE, and the reliability buckets
  * three populations: everyone scored at the origin; new entrants (entered in the last three
    seasons, so almost nothing of their careers was in training); and the buy sheet the frozen
    pipeline would have published (P(debut <= 3y) >= 0.60 plus the sheet's universe filters)

    python -m evals.frozen_forward --origin 2019 --snap-long runs/ff2019/scored/snap2019_long.csv \
        --xgb runs/ff2019/models/v3.pkl --calibrators runs/ff2019/models/calibrators_v3.pkl \
        --sheet runs/ff2019/buy_lists/final.csv --out-dir runs/ff2019/evaluation_forward

Caveats it cannot remove: the model recipe (features, components, hyperparameters, feature
selection) was chosen on validation data that spans later years, so this freezes the fitted
pipeline, not the research that produced it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from prospects import config
from evals.calibration_check import buckets, summary
from prospects.model.joint import EVENTS, H_MAX, realized_by_h
from prospects.model.joint2 import apply_calibrators_frame, load_calibrators, score_trajectory


def grade(df, ev, h, pop):
    col = f"xp_{ev}_h{h}"
    el = (df[f"eligible_{ev}"] == 1) if f"eligible_{ev}" in df.columns else pd.Series(True, index=df.index)
    d = df[el & df[col].notna()]
    if len(d) < 30:
        return None, []
    y = np.asarray(realized_by_h(d, ev, h), dtype=int)
    p = d[col].to_numpy(float)
    row = {"population": pop, "event": ev, "h": h, **summary(p, y)}
    row["ap"] = float(average_precision_score(y, p)) if y.sum() else np.nan
    row["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan
    row["ap_lift"] = row["ap"] / y.mean() if y.sum() else np.nan
    return row, [{"population": pop, "event": ev, "h": h, **b} for b in buckets(p, y, min_n=10)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origin", type=int, required=True)
    ap.add_argument("--snap-long", required=True)
    ap.add_argument("--xgb", required=True)
    ap.add_argument("--calibrators", required=True)
    ap.add_argument("--sheet", default=None, help="the frozen pipeline's buy sheet at the origin")
    ap.add_argument("--db", default=str(config.model_db()))
    ap.add_argument("--last-season", type=int, default=2025, help="last fully observed outcome season")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.snap_long, low_memory=False)
    df = df[df.snap_year == a.origin]
    from prospects.buylist.build import _add_feats, _join_current_level, _join_prospect_meta
    df = _join_current_level(_join_prospect_meta(_add_feats(df, a.db), a.db), a.db)   # as the sheet does
    df, _ = score_trajectory(a.xgb, df, a.db)
    df = apply_calibrators_frame(df, load_calibrators(a.calibrators))   # the sheet's calculation
    df["years_fwd"] = a.last_season - a.origin
    print(f"[forward] origin {a.origin}: {len(df):,} players scored, outcomes through {a.last_season}")

    pops = {"all": df, "new_entrants": df[df.entry_year >= a.origin - 2]}
    if a.sheet:
        ids = set(pd.read_csv(a.sheet, usecols=["player_id"]).player_id)
        pops["sheet"] = df[df.player_id.isin(ids)]
    h_last = min(H_MAX, a.last_season - a.origin)
    srows, brows = [], []
    for pop, d in pops.items():
        for ev in EVENTS:
            for h in range(1, h_last + 1):
                if f"xp_{ev}_h{h}" not in d.columns:
                    continue
                r, b = grade(d, ev, h, pop)
                if r:
                    srows.append(r)
                    brows += b
    s = pd.DataFrame(srows)
    s.to_csv(out / "forward_summary.csv", index=False)
    pd.DataFrame(brows).to_csv(out / "forward_reliability.csv", index=False)
    if a.sheet and "sheet" in pops:
        sh = pops["sheet"]
        y3 = np.asarray(realized_by_h(sh, "MLB_DEBUT", 3), dtype=int)
        head = {"origin": a.origin, "n_sheet": len(sh), "sheet_mean_p_debut_3y": float(sh["xp_MLB_DEBUT_h3"].mean()),
                "sheet_debut_3y_rate": float(y3.mean()) if len(sh) else None}
    else:
        head = {"origin": a.origin}
    head["n_scored"] = len(df)
    (out / "forward_headline.json").write_text(json.dumps(head, indent=2))
    pd.set_option("display.width", 200)
    show = s[s.h.isin([1, 3, h_last])][["population", "event", "h", "n", "pos", "ap", "auc", "mean_pred", "obs",
                                         "ratio", "intercept", "slope", "ece"]]
    print(show.round(3).to_string(index=False))
    print(json.dumps(head, indent=2))


if __name__ == "__main__":
    main()
