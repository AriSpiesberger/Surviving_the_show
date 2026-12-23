"""Regenerate the v2.0b validation tables using HONEST inputs.

Inputs:
  val_long: results/training/v2.0b_oof_val_long.csv
            (val pids scored by hazards_full trained on the 90% universe
             excluding val — honest at hazard layer)
  XGB:      models/joint_xgb_v2.0b_oof.pkl
            (trained on OOF-stacked rows where each row came from a
             leave-one-out hazards model — honest at XGB layer)

For each event in {TOP_100_PROSPECT, MLB_DEBUT, ESTABLISHED_MLB,
STAR_PLUS_ELITE} we build:

  per_bucket_validation.csv      one row per (bucket × event)
  per_yip_validation.csv         one row per (snap_offset × event)
  per_level_validation.csv       one row per (current_level × event)
  headline.json                  weighted-AP + per-event APs at threshold 0.5

All cells emit: n, pos, base_rate, auc, ap, ap_lift, plus threshold-0.5
precision/recall/F1/accuracy + tp/fp/tn/fn for the buy-list cutoff view.

Usage:
    python -m evals.run
"""
from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score, brier_score_loss, roc_auc_score,
)


from prospects.model.joint import (  # noqa: E402
    EVENTS, H_MAX, PUBLISH_H, predict_trajectory, prep_base, realized_by_h,
)

from prospects import config
from prospects.config import REPO_ROOT
EVENT_WEIGHTS = {"TOP_100_PROSPECT": 1.0, "MLB_DEBUT": 2.0,
                 "ESTABLISHED_MLB": 1.0, "STAR_PLUS_ELITE": 1.0}

_RUN = config.run()
VAL_LONG = _RUN.oof_val_long
XGB_PKL = _RUN.joint_xgb
DB = config.model_db()
OUT_DIR = _RUN.evaluation
SCOUT_PATH = config.SCOUTING_GRADES


def _attach_scout_fv(df: pd.DataFrame) -> pd.DataFrame:
    """Attach point-in-time FanGraphs FV as-of the snapshot (latest grade with
    season <= snap_year, backward merge_asof by player_id — no lookahead).
    Adds a `scout_fv` column; unscouted rows get NaN. Mirrors the join in
    xgb_summary_ablation.py."""
    s = pd.read_csv(SCOUT_PATH, low_memory=False)
    s = (s.sort_values(["player_id", "season", "source"])
           .drop_duplicates(["player_id", "season"], keep="first")
           [["player_id", "season", "fv"]].sort_values("season"))
    m = pd.merge_asof(df.sort_values("snap_year"), s,
                      left_on="snap_year", right_on="season",
                      by="player_id", direction="backward")
    m["scout_fv"] = m["fv"]
    return m.drop(columns=["season", "fv"], errors="ignore")


def _score_metric(sub: pd.DataFrame, event: str, score_col: str,
                  scorer: str, horizon: int) -> dict:
    """Ranking metrics (AUC/AP/lift/spearman) for one slice ranked by
    `score_col` against realized_by_h. Rows with a missing score are dropped,
    so the MODEL and FV scorers are compared on the SAME scouted population
    when called with the scouted subset. Threshold/calibration cells are
    omitted (FV is a 20-80 grade, not a probability)."""
    y_col = f"rby_{event}"
    elig_col = f"eligible_{event}"
    if score_col not in sub.columns or y_col not in sub.columns:
        return {}
    if elig_col in sub.columns:
        sub = sub[sub[elig_col] == 1]
    sub = sub[sub[score_col].notna()]
    n = len(sub)
    if n == 0:
        return {}
    y = sub[y_col].astype(int).values
    p = sub[score_col].astype(float).values
    pos = int(y.sum())
    base = float(y.mean())
    auc = float(roc_auc_score(y, p)) if 0 < pos < n else float("nan")
    ap = float(average_precision_score(y, p)) if pos > 0 else float("nan")
    ap_lift = (ap / base if base > 0 else float("nan")) if ap == ap \
        else float("nan")
    if 0 < pos < n and p.std() > 0:
        rho, _ = spearmanr(p, y)
        spearman_rho = float(rho)
    else:
        spearman_rho = float("nan")
    return {
        "event": event, "scorer": scorer, "horizon": horizon,
        "n": n, "pos": pos, "base_rate": base,
        "auc": auc, "ap": ap, "ap_lift": ap_lift,
        "spearman_rho": spearman_rho,
    }


def _join_current_level(df: pd.DataFrame, db: str) -> pd.DataFrame:
    ranks = {"RK": 0, "A-": 1, "A": 2, "A+": 3,
             "AA": 4, "AAA": 5, "MLB": 6}
    labels = {v: k for k, v in ranks.items()}
    c = sqlite3.connect(db)
    s = pd.read_sql(
        "SELECT player_id, season_year, level FROM season_stats", c)
    c.close()
    s = s.dropna(subset=["season_year"])
    s["season_year"] = s["season_year"].astype(int)
    s["rank"] = s["level"].astype(str).str.upper().map(ranks)
    s = s.dropna(subset=["rank"])
    s["rank"] = s["rank"].astype(int)
    hi = (s.groupby(["player_id", "season_year"])["rank"].max()
            .rename("cur_rank").reset_index())
    df = df.merge(hi, left_on=["player_id", "snap_year"],
                   right_on=["player_id", "season_year"], how="left")
    df["cur_level"] = df["cur_rank"].map(labels).fillna("NONE")
    return df.drop(columns=["season_year", "cur_rank"], errors="ignore")


def _metric_row(sub: pd.DataFrame, event: str, group_name: str,
                 group_val, threshold: float = 0.5, horizon: int = PUBLISH_H) -> dict:
    # Conditional model: score = refined cumulative P(event by snap+h); label =
    # realized_by_h (event fired within h years). The caller restricts `sub` to
    # rows resolved at this horizon (years_fwd >= h) so negatives are trustworthy.
    p_col = f"xp_{event}_h{horizon}"
    y_col = f"rby_{event}"
    elig_col = f"eligible_{event}"
    if p_col not in sub.columns or y_col not in sub.columns:
        return {}
    if elig_col in sub.columns:
        sub = sub[sub[elig_col] == 1]
    n = len(sub)
    if n == 0:
        return {}
    y = sub[y_col].astype(int).values
    p = sub[p_col].astype(float).values
    pos = int(y.sum())
    base = float(y.mean())
    auc = (float(roc_auc_score(y, p))
           if 0 < pos < n else float("nan"))
    ap = float(average_precision_score(y, p)) if pos > 0 else float("nan")
    ap_lift = (ap / base if base > 0 else float("nan")) if ap == ap \
               else float("nan")
    # Spearman rank correlation between scores and outcomes
    if 0 < pos < n and p.std() > 0:
        rho, rho_p = spearmanr(p, y)
        spearman_rho = float(rho)
        spearman_p = float(rho_p)
    else:
        spearman_rho = float("nan"); spearman_p = float("nan")
    # Threshold metrics at user-specified cutoff
    thr = float(threshold)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else float("nan")) \
         if precision == precision and recall == recall else float("nan")
    accuracy = (tp + tn) / n if n else float("nan")
    # Calibration: Brier + mean-predicted vs observed (calib_ratio ~ 1.0 = well
    # calibrated; >1 over-predicts, <1 under-predicts).
    brier = float(brier_score_loss(y, p)) if n else float("nan")
    mean_pred = float(p.mean()) if n else float("nan")
    calib_ratio = (mean_pred / base) if base > 0 else float("nan")
    return {
        "event": event,
        group_name: group_val,
        "horizon": horizon,
        "n": n, "pos": pos, "base_rate": base,
        "auc": auc, "ap": ap, "ap_lift": ap_lift,
        "brier": brier, "mean_pred": mean_pred, "calib_ratio": calib_ratio,
        "spearman_rho": spearman_rho, "spearman_p": spearman_p,
        "threshold": thr,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": f1, "accuracy": accuracy,
        "predicted_positives": int(pred.sum()),
    }


def _bucket_of(row) -> str:
    if int(row.get("is_international") or 0) == 1:
        return "IFA"
    rnd = row.get("draft_round")
    try:
        rnd = int(rnd)
    except Exception:
        # not international + no draft round -> domestic UDFA, unless drafted
        # with an unknown round.
        return "UDFA" if row.get("draft_year") in (None, "") else "R10+"
    if rnd == 1:
        return "R1"
    if 2 <= rnd <= 3:
        return "R2-R3"
    if 4 <= rnd <= 10:
        return "R4-R10"
    return "R10+"


def _write_table(rows: list[dict], path: Path):
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    print(f"  wrote {path.name}: {len(df)} rows")


def _add_rby(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Stamp the cumulative-by-horizon labels rby_<event> = realized within
    `horizon` years of the snap, for the resolved evaluation slice."""
    df = df.copy()
    for ev in EVENTS:
        df[f"rby_{ev}"] = realized_by_h(df, ev, horizon)
    return df


def main():
    global XGB_PKL, OUT_DIR, VAL_LONG
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-entry", type=int, default=2020)
    ap.add_argument("--threshold", type=float, default=0.50,
                    help="Score cutoff for the confusion-matrix view. "
                         "0.60 is the production buy-list cutoff.")
    ap.add_argument("--val-long", default=str(VAL_LONG))
    ap.add_argument("--xgb", default=str(XGB_PKL),
                    help="Conditional joint XGB to evaluate (v2.1c scaler "
                         "bundle or v2.2 bag bundle — auto-dispatched).")
    ap.add_argument("--calibrators", default=None,
                    help="Optional calibrator bundle. When set, every "
                         "xp_<event>_h{h} column is calibrated before metrics "
                         "(raw kept as *_raw), so the tables describe the "
                         "deployable probabilities. Supports both the legacy "
                         "per-(event,h) format and the v2.2 h/yip-covariate "
                         "format.")
    ap.add_argument("--out-dir", default=str(OUT_DIR),
                    help="Directory for the per-* CSVs + headline.json.")
    ap.add_argument("--tag", default=None,
                    help="Convenience: evaluate the tagged model produced by "
                         "run_v2_0b_oof --tag (sets --val-long, --xgb, and "
                         "--out-dir to the tagged variants unless explicitly "
                         "overridden).")
    ap.add_argument("--eval-horizon", type=int, default=PUBLISH_H,
                    help="Horizon h for the headline/stratified tables: score "
                         "xp_<event>_h{h} vs realized-within-h, on rows resolved "
                         "at h (years_fwd >= h). Default = publish horizon (6).")
    ap.add_argument("--fv-ablation", action="store_true",
                    help="Also emit fv_ablation.csv: per-event MODEL ranking "
                         "(AP/AUC) vs a scout_fv-only ranker on the same "
                         "resolved/eligible slice — how much the model beats "
                         "just using the FanGraphs FV grade.")
    args = ap.parse_args()
    H = args.eval_horizon

    if args.tag:
        # Point every default at runs/<tag>/ unless the user overrode it.
        tagged = config.run(args.tag)
        if args.val_long == str(VAL_LONG):
            args.val_long = str(tagged.oof_val_long)
        if args.xgb == str(XGB_PKL):
            args.xgb = str(tagged.joint_xgb)
        if args.out_dir == str(OUT_DIR):
            args.out_dir = str(tagged.evaluation)
    XGB_PKL = Path(args.xgb)
    OUT_DIR = Path(args.out_dir)
    VAL_LONG = Path(args.val_long)

    print(f"Loading {Path(args.val_long).name}...")
    df = pd.read_csv(args.val_long)
    print(f"  {len(df):,} rows, {df.player_id.nunique():,} pids")

    df = prep_base(df, str(DB), max_entry=args.max_entry)
    print(f"  after entry<={args.max_entry}: {len(df):,} rows")

    print(f"Scoring conditional trajectory with {XGB_PKL.name}...")
    from prospects.model.joint2 import (
        apply_calibrators_frame, load_calibrators, score_trajectory,
    )
    df, _bundle = score_trajectory(XGB_PKL, df, str(DB))
    honest = None
    if args.calibrators:
        print(f"Calibrating with {Path(args.calibrators).name}...")
        cb = load_calibrators(args.calibrators)
        scored = df
        df = apply_calibrators_frame(scored, cb)
        # The final Platt (v3 recalibrate) is fitted on these same val rows, so test it on rows
        # it never saw: player cross-fit and earlier-cohorts-only (calibration_check).
        recal_evs = [e for e, c in cb["calibrators"].items() if type(c).__name__ == "PlattByH"]
        if recal_evs:
            from evals.calibration_check import check
            pre = apply_calibrators_frame(
                scored, dict(cb, calibrators={e: c for e, c in cb["calibrators"].items() if e not in recal_evs}))
            honest = check(pre, df, recal_evs, fit_min_snap=int(cb.get("v3_recal_min_snap", 2008)))
            del pre

    print(f"Joining current level...")
    df = _join_current_level(df, str(DB))
    df["bucket"] = df.apply(_bucket_of, axis=1)

    if args.fv_ablation:
        if SCOUT_PATH.exists():
            df = _attach_scout_fv(df)
            print(f"  attached scout_fv (point-in-time): "
                  f"{int(df['scout_fv'].notna().sum()):,} of {len(df):,} rows "
                  f"scouted")
        else:
            print(f"  WARNING: {SCOUT_PATH} missing — skipping FV ablation")
            args.fv_ablation = False

    # Headline / stratified tables: evaluate at the publish horizon on the
    # RESOLVED slice (>= H forward years), so negatives are trustworthy.
    resolved = df[df["years_fwd"] >= H].copy()
    resolved = _add_rby(resolved, H)
    print(f"\nEval horizon h={H}: {len(resolved):,} resolved rows "
          f"(>= {H} fwd yrs) of {len(df):,}")

    # ---- per-bucket ----
    print(f"\n=== per-bucket (h={H}) ===")
    bucket_rows = []
    for ev in EVENTS:
        for b in ["ALL", "R1", "R2-R3", "R4-R10", "R10+", "IFA"]:
            sub = resolved if b == "ALL" else resolved[resolved["bucket"] == b]
            row = _metric_row(sub, ev, "bucket", b, args.threshold, H)
            if row:
                bucket_rows.append(row)
    _write_table(bucket_rows, OUT_DIR / "per_bucket_validation.csv")

    # ---- per-yip / snap_offset ----
    print(f"\n=== per-yip (h={H}) ===")
    yip_rows = []
    for ev in EVENTS:
        for off in sorted(resolved["snap_offset"].unique()):
            sub = resolved[resolved["snap_offset"] == int(off)]
            row = _metric_row(sub, ev, "snap_offset", int(off),
                              args.threshold, H)
            if row:
                yip_rows.append(row)
    _write_table(yip_rows, OUT_DIR / "per_yip_validation.csv")

    # ---- per-level ----
    print(f"\n=== per-level (h={H}) ===")
    level_rows = []
    for ev in EVENTS:
        for lvl in ["ALL", "RK", "A-", "A", "A+", "AA", "AAA", "NONE"]:
            sub = resolved if lvl == "ALL" else resolved[resolved["cur_level"] == lvl]
            row = _metric_row(sub, ev, "cur_level", lvl, args.threshold, H)
            if row:
                level_rows.append(row)
    _write_table(level_rows, OUT_DIR / "per_level_validation.csv")

    # (walkforward.csv was dropped 2026-11-03: it was this per-yip table under a misleading name,
    # not a test on a later cohort; see evals.frozen_forward for that)

    # ---- per_horizon.csv: the trajectory-quality curve. For each h, evaluate
    # xp_<event>_h{h} vs realized-within-h on the rows resolved at that h. ----
    print(f"\n=== per-horizon trajectory (h=1..{H_MAX}) ===")
    horizon_rows = []
    for h in range(1, H_MAX + 1):
        sub_h = _add_rby(df[df["years_fwd"] >= h].copy(), h)
        for ev in EVENTS:
            row = _metric_row(sub_h, ev, "horizon_eval", h, args.threshold, h)
            if row:
                horizon_rows.append(row)
    _write_table(horizon_rows, OUT_DIR / "per_horizon.csv")

    # ---- reliability.csv: THE calibration view — probability buckets vs
    # realized rates, per event at the buy (h=3) and publish (h=6) horizons,
    # on the deployment-era slice (2008+ snaps; pre-2008 is a different data
    # regime the calibrators deliberately ignore). A sheet probability is
    # trustworthy iff its bucket's actual rate matches it here. ----
    print(f"\n=== reliability buckets (2008+ snaps) ===")
    edges = [0, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, 1.001]
    blabels = ["0-5%", "5-10%", "10-20%", "20-30%", "30-40%", "40-50%",
               "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    rel_rows = []
    for ev in EVENTS:
        for h in (3, 6):
            col = f"xp_{ev}_h{h}"
            if col not in df.columns:
                continue
            d = df[(df["years_fwd"] >= h) & (df["snap_year"] >= 2008)]
            if f"eligible_{ev}" in d.columns:
                d = d[d[f"eligible_{ev}"] == 1]
            d = d[d[col].notna()].copy()
            d["_y"] = realized_by_h(d, ev, h)
            d["_b"] = pd.cut(d[col].astype(float), edges, labels=blabels)
            for b in blabels:
                s = d[d["_b"] == b]
                if len(s) < 15:
                    continue
                ap_ = float(s[col].mean())
                ac = float(s["_y"].mean())
                rel_rows.append({
                    "event": ev, "h": h, "bucket": b, "n": len(s),
                    "avg_pred": ap_, "actual": ac, "diff": ac - ap_,
                })
    if honest is None:
        _write_table(rel_rows, OUT_DIR / "reliability.csv")
    else:
        # reliability.csv = the cross-fitted calibrator (out of sample); the production
        # calibrator on its own fitting rows is kept beside it for contrast only
        _write_table(rel_rows, OUT_DIR / "reliability_insample.csv")
        srows, brows = honest
        _write_table(srows, OUT_DIR / "calibration_summary.csv")
        _write_table(brows, OUT_DIR / "reliability_by_scheme.csv")
        cf = [{k: v for k, v in r.items() if k != "scheme"} for r in brows
              if r["scheme"] == "crossfit" and r["h"] in (3, 6)]
        _write_table(cf, OUT_DIR / "reliability.csv")
        print("\n=== out-of-sample calibration (h3/h6): ratio, intercept, slope, ECE ===")
        for r in srows:
            if r["h"] in (3, 6):
                print(f"  {r['event']:<18} h{r['h']} {r['scheme']:<9} n={r['n']:>6} ratio {r['ratio']:.2f} "
                      f"int {r['intercept']:+.2f} slope {r['slope']:.2f} ece {r['ece']:.4f}")

    # ---- headline.json ----
    weighted_ap = 0.0
    total_w = 0.0
    overall = []
    for ev in EVENTS:
        r = next((b for b in bucket_rows
                   if b["event"] == ev and b["bucket"] == "ALL"), None)
        if r and r["ap"] == r["ap"]:
            w = EVENT_WEIGHTS[ev]
            weighted_ap += w * r["ap"]
            total_w += w
            overall.append({"event": ev, "ap": r["ap"],
                              "auc": r["auc"], "ap_lift": r["ap_lift"]})
    wap = weighted_ap / total_w if total_w else 0.0
    headline = {
        "model": str(XGB_PKL),
        "val_long": str(VAL_LONG),
        "eval_horizon": H,
        "weighted_ap": wap,
        "per_event": overall,
    }
    (OUT_DIR / "headline.json").write_text(
        json.dumps(headline, indent=2))
    print(f"\nWeighted-AP @ h={H}: {wap:.4f}")
    for r in overall:
        print(f"  {r['event']:<22} AP={r['ap']:.3f}  lift={r['ap_lift']:.1f}x  "
              f"AUC={r['auc']:.3f}")

    # ---- FV-only ablation: model vs scout_fv on the SCOUTED subset (apples-
    # to-apples — both scorers ranked over the same players that have an FV). ----
    if args.fv_ablation:
        scouted = resolved[resolved["scout_fv"].notna()].copy()
        print(f"\n=== FV-only ablation (h={H}, ALL bucket, scouted subset "
              f"n={len(scouted):,}) ===")
        abl_rows = []
        for ev in EVENTS:
            # model + FV both scored on the SAME scouted slice
            mr = _score_metric(scouted, ev, f"xp_{ev}_h{H}", "model", H)
            fr = _score_metric(scouted, ev, "scout_fv", "FV_only", H)
            # model on the FULL resolved population, for context
            mfull = _metric_row(resolved, ev, "bucket", "ALL",
                                args.threshold, H)
            if not mr or not fr:
                continue
            abl_rows.append({
                "event": ev, "horizon": H, "n_scouted": mr["n"],
                "pos_scouted": mr["pos"], "base_rate_scouted": mr["base_rate"],
                "model_ap": mr["ap"], "fv_ap": fr["ap"],
                "ap_ratio_model_over_fv": (mr["ap"] / fr["ap"]
                                           if fr["ap"] else float("nan")),
                "model_auc": mr["auc"], "fv_auc": fr["auc"],
                "model_spearman": mr["spearman_rho"],
                "fv_spearman": fr["spearman_rho"],
                "model_ap_full_pop": (mfull or {}).get("ap"),
            })
            print(f"  {ev:<22} AP: model={mr['ap']:.3f} vs FV={fr['ap']:.3f}  "
                  f"AUC: model={mr['auc']:.3f} vs FV={fr['auc']:.3f}")
        _write_table(abl_rows, OUT_DIR / "fv_ablation.csv")


if __name__ == "__main__":
    main()
