"""In-season trajectory and L/R features from reference/milb_splits (fetch_milb_splits.py), 2026-11-01.

Keyed (player_id, snap_year); every number comes from the complete season snap_year, like the panel.
Rates are level-adjusted: player rate minus the pooled rate of that (season, level, H/P).

  tr_*  trajectory: first part of the season vs the last two active months, promotion timing, top-level
        share and performance, months active and gaps, pitcher role / workload drift
  pl_*  platoon, snap season + the season before: same-hand vs opposite-hand performance and exposure

Below MIN_VOL a rate is NaN. No presence flags: never-debuted AAA rows are ~7% uncovered (debuted ~0%),
so a missingness signal would be outcome-biased; see the presence check in the screening script.

    python tools/features/build_milb_split_features.py
"""
from __future__ import annotations

import glob
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
IN = REPO / "reference" / "milb_splits"
MIN_VOL = 30


def load(name):
    return pd.concat([pd.read_csv(f).assign(y=int(f[-8:-4])) for f in glob.glob(str(IN / f"{name}_*.csv"))
                      if os.path.getsize(f) > 2], ignore_index=True)


def add_num(d):
    """numerators of the rates; pitching rows have no 2B/3B, so no wOBA against"""
    one = d.h - d.d - d.t - d.hr
    d["woba_n"] = .69 * d.bb + .72 * d.hbp + .89 * one + 1.27 * d.d + 1.62 * d.t + 2.1 * d.hr
    d["iso_n"] = d.d + 2 * d.t + 3 * d.hr
    d["vol"] = np.where(d.grp == "h", d.pa, d.bf)
    d["kbb_n"] = d.so - d.bb
    d["hr9_n"] = d.hr
    return d


NUMS = {"h": ["woba_n", "iso_n", "so", "bb"], "p": ["kbb_n", "so", "bb", "hr9_n", "er"]}


def adjust(d):
    """rate minus pooled (season, level, grp) rate, expressed as a numerator shift so rows aggregate"""
    base = d.groupby(["y", "sid", "grp"])[sorted(set(NUMS["h"] + NUMS["p"])) + ["vol"]].sum()
    for c in set(NUMS["h"] + NUMS["p"]):
        rate = (base[c] / base.vol.replace(0, np.nan)).rename("r")
        d[f"{c}_adj"] = d[c] - d[["y", "sid", "grp"]].join(rate, on=["y", "sid", "grp"]).r * d.vol
    return d


def rates(g, prefix, cols):
    v = g["vol"].astype(float)
    out = pd.DataFrame(index=g.index)
    for c in cols:
        out[f"{prefix}{c.replace('_n', '')}"] = np.where(v >= MIN_VOL, g[f"{c}_adj"] / v.replace(0, np.nan), np.nan)
    return out


def trajectory(m):
    m = m.copy()
    m["month"] = m.key.astype(int)
    keys = ["mlbam", "y", "grp"]
    last = m.groupby(keys).month.transform("max")
    m["late"] = m.month >= last - 1
    frames = []
    for grp, cols in NUMS.items():
        d = m[m.grp == grp]
        sums = [f"{c}_adj" for c in cols] + ["vol", "g", "gs", "outs"]
        early = d[~d.late].groupby(keys)[sums].sum()
        late = d[d.late].groupby(keys)[sums].sum()
        r_e, r_l = rates(early, "e_", cols), rates(late, "l_", cols)
        t = r_l.join(r_e, how="outer")
        for c in cols:
            nm = c.replace("_n", "")
            t[f"d_{nm}"] = t[f"l_{nm}"] - t[f"e_{nm}"]
        t["late_share"] = late.vol / (late.vol.reindex(t.index).fillna(0) + early.vol.reindex(t.index).fillna(0)).replace(0, np.nan)
        if grp == "p":
            t["outs_per_g_late"] = late.outs / late.g.replace(0, np.nan)
            t["outs_per_g_early"] = early.outs / early.g.replace(0, np.nan)
            t["d_outs_per_g"] = t.outs_per_g_late - t.outs_per_g_early
            t["gs_share_late"] = late.gs / late.g.replace(0, np.nan)
            t["d_gs_share"] = t.gs_share_late - early.gs / early.g.replace(0, np.nan)
        # top level of the season: lower sid = higher level
        top = d.groupby(keys).sid.min().rename("top_sid")
        dt = d.join(top, on=keys)
        at_top = dt[dt.sid == dt.top_sid]
        tt = at_top.groupby(keys)[sums].sum()
        t = t.join(rates(tt, "top_", cols), how="left")
        t["top_first_month"] = at_top.groupby(keys).month.min()
        t["top_share"] = tt.vol / d.groupby(keys).vol.sum().replace(0, np.nan)
        t["top_months"] = at_top.groupby(keys).month.nunique()
        t["n_levels"] = d.groupby(keys).sid.nunique()
        act = d[d.vol > 0].groupby(keys).month
        t["n_months"] = act.nunique()
        t["last_month"] = act.max()
        t["gap_months"] = act.max() - act.min() + 1 - act.nunique()
        t.columns = [f"tr_{grp}_{c}" for c in t.columns]
        frames.append(t.reset_index().drop(columns="grp"))
    return frames[0].merge(frames[1], on=["mlbam", "y"], how="outer")


def platoon(pl, hand):
    pl = pl.join(hand, on="mlbam")
    # same-hand: batter vs a like-handed pitcher (vl = vs LHP), pitcher vs a like-handed batter
    side = np.where(pl.grp == "h", pl.bats, pl.throws)
    same = ((pl.key == "vl") & (side == "L")) | ((pl.key == "vr") & (side == "R"))
    pl = pl[side != "S"].assign(hand_side=np.where(same[side != "S"], "same", "opp"))
    frames = []
    for grp, cols in NUMS.items():
        d = pl[pl.grp == grp]
        a = d.groupby(["mlbam", "y", "hand_side"])[[f"{c}_adj" for c in cols] + ["vol"]].sum().reset_index()
        one = {}
        for hs, g in a.groupby("hand_side"):
            g = g.drop(columns="hand_side").set_index(["mlbam", "y"]).sort_index()
            one[hs] = g
        ix = one["same"].index.union(one["opp"].index)
        ys = pd.DataFrame(index=ix)
        for hs, g in one.items():
            g = g.reindex(ix).fillna(0.0)
            # snap season + the season before, for sample
            pv = g.reset_index().assign(y=lambda x: x.y + 1).set_index(["mlbam", "y"]).reindex(ix).fillna(0.0)
            w = g + pv
            for c in cols:
                ys[f"{hs}_{c.replace('_n', '')}"] = np.where(w.vol >= MIN_VOL, w[f"{c}_adj"] / w.vol.replace(0, np.nan), np.nan)
            ys[f"{hs}_vol"] = w.vol
        for c in cols:
            nm = c.replace("_n", "")
            ys[f"gap_{nm}"] = ys[f"opp_{nm}"] - ys[f"same_{nm}"]
        ys["same_share"] = ys.same_vol / (ys.same_vol + ys.opp_vol).replace(0, np.nan)
        ys = ys.drop(columns=["same_vol", "opp_vol"])
        ys.columns = [f"pl_{grp}_{c}" for c in ys.columns]
        frames.append(ys.reset_index())
    return frames[0].merge(frames[1], on=["mlbam", "y"], how="outer")


def main():
    people = pd.read_csv(REPO / "reference" / "mlb_people" / "people.csv")
    hand = people.set_index("mlbam")[["bats", "throws"]]
    m = adjust(add_num(load("month")))
    p = adjust(add_num(load("platoon")))
    tr = trajectory(m)
    pl = platoon(p, hand)
    con = sqlite3.connect(f"file:{REPO / 'prospects.db'}?mode=ro", uri=True)
    ids = pd.read_sql("SELECT player_id, mlbam_id FROM prospects WHERE mlbam_id IS NOT NULL", con)
    con.close()
    ids["mlbam"] = pd.to_numeric(ids.mlbam_id, errors="coerce")
    out = tr.merge(pl, on=["mlbam", "y"], how="outer").merge(ids[["player_id", "mlbam"]], on="mlbam")
    out = out.rename(columns={"y": "snap_year"}).drop(columns="mlbam")
    keep = ["player_id", "snap_year"] + [c for c in out.columns if c.startswith(("tr_", "pl_"))]
    out[keep].round(5).to_csv(IN / "features.csv", index=False)
    print(f"{len(out):,} rows, {len(keep) - 2} features -> {IN / 'features.csv'}")
    print(out[[c for c in keep[2:]]].notna().mean().round(2).describe())


if __name__ == "__main__":
    main()
