"""Skill and roster-clock features, built to carry no outcome information (2026-11-02).

  pd_*  plate discipline from pitch counts: hitters swing%, whiff% (misses per swing), swinging-
        strike%, pitches per PA; pitchers swinging-strike%, whiff%, strike%, pitches per batter
  bb_*  batted-ball mix: ground-ball, line-drive, fly-ball, pop-up shares of balls in play
  df_*  defensive value from that season's fielding: share of innings at C / SS / CF, premium share,
        number of positions played, move down the defensive spectrum since the first pro season
  r5_*  Rule 5 clock: seasons until the club must add him to the 40-man or expose him

LEAK RULES (the user: "NO DATA LEAKAGE"):
  * Pitch counts are undercounted for ~half the team-seasons, and validity clears by level and era
    (pitch_validity.py). A value that exists only where data is valid would encode "high level, recent
    season". So pd_* is never blanked by validity: every rate is a PERCENTILE AMONG TEAMMATES in the same
    (level, season, org) cell. Undercounting is a cell-level scale error; within a cell the ranking is
    meaningful when the data is clean and noise when it is not. Noise carries no outcome.
  * bb_* is a percentile within (level, season, league).
  * Inputs are only season-dated stats and fields present for everyone: draft year, first pro season,
    birth date. No signing bonus, servicetime, current position, or current height/weight.
  * Every column is checked for presence and mean by eventual debut before it is screened.

    python tools/features/build_skill_features.py  ->  reference/skill/features.csv
"""
from __future__ import annotations

import glob
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PREM = {"C", "SS", "CF"}
SPECTRUM = {"C": 6, "SS": 5, "CF": 4, "2B": 3, "3B": 3, "LF": 2, "RF": 2, "OF": 2, "1B": 1, "DH": 0}


def pct_in(df, val, cell, w, min_w):
    """weighted-in-cell percentile of `val` among qualifying rows (w >= min_w); others get NaN"""
    q = df[w] >= min_w
    out = pd.Series(np.nan, index=df.index)
    out[q] = df[q].groupby(cell)[val].rank(pct=True)
    return out


def season_rows(con):
    return pd.read_sql("""SELECT player_id, season_year y, level, org, league_id, pa, ip, p_batters_faced bf,
        pitches_seen, total_swings, swings_and_misses,
        ground_outs, ground_hits, fly_outs, fly_hits, line_outs, line_hits, pop_outs, pop_hits,
        p_pitches, p_strikes, p_total_swings, p_swings_and_misses,
        p_ground_outs, p_ground_hits, p_fly_outs, p_fly_hits, p_line_outs, p_line_hits, p_pop_outs, p_pop_hits
        FROM season_stats WHERE level NOT IN ('MLB', 'NCAA-D1') AND season_year >= 2005""", con)


def plate_and_batted(s):
    s = s.copy()
    for c in s.columns[7:]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    s["pa"], s["ip"] = s.pa.fillna(0), s.ip.fillna(0)
    d = lambda a, b: a / b.where(b > 0)
    # hitters
    s["h_swing"] = d(s.total_swings, s.pitches_seen)
    s["h_whiff"] = d(s.swings_and_misses, s.total_swings)
    s["h_swstr"] = d(s.swings_and_misses, s.pitches_seen)
    s["h_ppa"] = d(s.pitches_seen, s.pa)
    bip = s[["ground_outs", "ground_hits", "fly_outs", "fly_hits", "line_outs", "line_hits", "pop_outs", "pop_hits"]].sum(axis=1, min_count=1)
    s["h_gb"], s["h_ld"] = d(s.ground_outs + s.ground_hits, bip), d(s.line_outs + s.line_hits, bip)
    s["h_fb"], s["h_pu"] = d(s.fly_outs + s.fly_hits, bip), d(s.pop_outs + s.pop_hits, bip)
    # pitchers
    s["p_swstr"] = d(s.p_swings_and_misses, s.p_pitches)
    s["p_whiff"] = d(s.p_swings_and_misses, s.p_total_swings)
    s["p_strike"] = d(s.p_strikes, s.p_pitches)
    s["p_ppbf"] = d(s.p_pitches, s.bf)
    pbip = s[["p_ground_outs", "p_ground_hits", "p_fly_outs", "p_fly_hits", "p_line_outs", "p_line_hits", "p_pop_outs", "p_pop_hits"]].sum(axis=1, min_count=1)
    s["p_gb"], s["p_ld"] = d(s.p_ground_outs + s.p_ground_hits, pbip), d(s.p_line_outs + s.p_line_hits, pbip)
    s["p_fb"], s["p_pu"] = d(s.p_fly_outs + s.p_fly_hits, pbip), d(s.p_pop_outs + s.p_pop_hits, pbip)
    team = ["level", "y", "org"]
    league = ["level", "y", "league_id"]
    out = {}
    for c in ("h_swing", "h_whiff", "h_swstr", "h_ppa"):
        out[f"pd_{c}"] = (pct_in(s, c, team, "pa", 50), "pa")
    for c in ("p_swstr", "p_whiff", "p_strike", "p_ppbf"):
        out[f"pd_{c}"] = (pct_in(s, c, team, "ip", 15), "ip")
    for c in ("h_gb", "h_ld", "h_fb", "h_pu"):
        out[f"bb_{c}"] = (pct_in(s, c, league, "pa", 50), "pa")
    for c in ("p_gb", "p_ld", "p_fb", "p_pu"):
        out[f"bb_{c}"] = (pct_in(s, c, league, "ip", 15), "ip")
    rows = s[["player_id", "y", "pa", "ip"]].copy()
    for k, (v, _) in out.items():
        rows[k] = v
    # one row per player-season: playing-time weighted mean of the per-stint percentiles
    def agg(g):
        r = {}
        for k, (_, w) in out.items():
            m = g[k].notna() & (g[w] > 0)
            r[k] = np.average(g.loc[m, k], weights=g.loc[m, w]) if m.any() else np.nan
        return pd.Series(r)
    return rows.groupby(["player_id", "y"]).apply(agg, include_groups=False).reset_index()


def defense(con):
    fl = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "reference" / "fielding" / "milb_*.csv"))])
    fl = fl[fl.pos.notna() & (fl.pos != "P")]
    fl["w"] = fl.outs.where(fl.outs > 0, fl.games * 9)
    per = fl.groupby(["mlbam", "season", "pos"]).w.sum().reset_index()
    tot = per.groupby(["mlbam", "season"]).w.transform("sum")
    per["sh"] = per.w / tot
    g = per.groupby(["mlbam", "season"])
    d = pd.DataFrame({
        "df_c": g.apply(lambda x: x.loc[x.pos == "C", "sh"].sum(), include_groups=False),
        "df_ss": g.apply(lambda x: x.loc[x.pos == "SS", "sh"].sum(), include_groups=False),
        "df_cf": g.apply(lambda x: x.loc[x.pos == "CF", "sh"].sum(), include_groups=False),
        "df_npos": g.apply(lambda x: float((x.sh >= 0.10).sum()), include_groups=False),
        "df_spectrum": g.apply(lambda x: np.average(x.pos.map(SPECTRUM).fillna(2), weights=x.sh), include_groups=False),
    }).reset_index()
    d["df_premium"] = d.df_c + d.df_ss + d.df_cf
    d = d.sort_values(["mlbam", "season"])
    first = d.groupby("mlbam").df_spectrum.transform("first")
    d["df_spectrum_slide"] = d.df_spectrum - first          # < 0: moved toward 1B/DH since the first season
    ids = pd.read_sql("SELECT player_id, mlbam_id FROM prospects WHERE mlbam_id IS NOT NULL", con)
    ids["mlbam"] = pd.to_numeric(ids.mlbam_id, errors="coerce")
    return d.merge(ids[["player_id", "mlbam"]], on="mlbam").drop(columns=["mlbam"]).rename(columns={"season": "y"})


def rule5(con):
    p = pd.read_sql("SELECT player_id, birth_date, draft_year FROM prospects", con)
    first = pd.read_sql("SELECT player_id, MIN(season_year) first FROM season_stats WHERE level NOT IN ('MLB','NCAA-D1') "
                        "GROUP BY player_id", con)
    p = p.merge(first, on="player_id", how="inner")
    p["sign_year"] = p.draft_year.where(p.draft_year.notna(), p["first"])
    p["sign_year"] = p[["sign_year", "first"]].min(axis=1)
    bd = pd.to_datetime(p.birth_date, errors="coerce")
    p["age_sign"] = (pd.to_datetime(p.sign_year.astype("Int64").astype(str) + "-06-05", errors="coerce") - bd).dt.days / 365.25
    young = p.age_sign < 19
    # 2006 CBA: 18-and-under signees get 5 seasons, 19+ get 4; before it, 4 and 3
    p["r5_year"] = p.sign_year + np.where(p.sign_year >= 2007, np.where(young, 5, 4), np.where(young, 4, 3))
    p.loc[p.age_sign.isna(), "r5_year"] = np.nan
    snaps = pd.MultiIndex.from_product([p.player_id, range(1988, 2027)], names=["player_id", "y"]).to_frame(index=False)
    snaps = snaps.merge(p[["player_id", "first", "r5_year"]], on="player_id")
    snaps = snaps[snaps.y >= snaps["first"]]
    snaps["r5_years_left"] = snaps.r5_year - snaps.y            # 0: must be protected this winter
    snaps["r5_this_winter"] = (snaps.r5_years_left == 0).astype(float).where(snaps.r5_year.notna())
    snaps["r5_exposed"] = (snaps.r5_years_left < 0).astype(float).where(snaps.r5_year.notna())
    return snaps[["player_id", "y", "r5_years_left", "r5_this_winter", "r5_exposed"]]


def main():
    con = sqlite3.connect(f"file:{ROOT / 'prospects_snapshot.db'}?mode=ro", uri=True)
    s = season_rows(con)
    pb = plate_and_batted(s)
    print(f"[skill] plate/batted rows {len(pb):,}", flush=True)
    dfe = defense(con)
    print(f"[skill] defense rows {len(dfe):,}", flush=True)
    r5 = rule5(con)
    print(f"[skill] rule5 rows {len(r5):,}", flush=True)
    f = r5.merge(pb, on=["player_id", "y"], how="outer").merge(dfe, on=["player_id", "y"], how="left")
    f = f.rename(columns={"y": "snap_year"})
    dest = ROOT / "reference" / "skill"
    dest.mkdir(exist_ok=True)
    f.to_csv(dest / "features.csv", index=False)
    print(f"[skill] wrote {len(f):,} rows; coverage " + ", ".join(f"{c} {v:.0%}" for c, v in f.notna().mean().items() if c[:3] in ("pd_", "bb_", "df_", "r5_")), flush=True)


if __name__ == "__main__":
    main()
