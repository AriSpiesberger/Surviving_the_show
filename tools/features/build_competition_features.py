"""Positional competition: who is above and below a prospect at his position in his organization
(2026-11-02, user: "the relative quality above and below the player at his position").

For player p at snapshot S (end of season S), parent org O (most MiLB volume in S), top level L and
position group G:

  MLB depth at G, club O, season S (league-wide /stats, every MLB player, fetch_fielding.py)
    cmp_mlb_young_share   share of O's MLB playing time at G taken by players aged <= 27
    cmp_mlb_top_age       age of the player with the most playing time at G
    cmp_mlb_top_rel       that player's OPS (hitters) / -ERA (pitchers) relative to the league
    cmp_mlb_q_rel         playing-time-weighted OPS / -ERA at G relative to the league
    cmp_mlb_n_reg         players holding >= 1/3 (OF: 1/9, SP: 1/8, RP: 1/14) of the time at G
  Org prospects at G, season S (not yet debuted, excluding p; preseason-S org ranks, best source)
    cmp_n_above           at a higher level than L
    cmp_n_above_ranked    ... and org-ranked
    cmp_best_rank_above   best org rank among them (40 = none ranked)
    cmp_n_same_better     at L, ranked ahead of p
    cmp_n_below_better    below L, ranked ahead of p (pressure from behind)
    cmp_pos_rank          1 + org players at G ranked ahead of p, any level
    cmp_n_top100_g        org players at G on a preseason-S Top-100

Position groups are season-dated: hitters from that season's MiLB fielding (most outs at a
position; DH only when nothing else), pitchers from that season's stats (pitcher if 3*IP > PA; SP if
games started >= half of games). season_stats.primary_position is NOT used: it is the position at
pull time stamped on every season. Org ranks: rankings_history rows with as_of in season S or earlier
(the S+1 preseason lists come after the snapshot). Nothing dated after S is read.

    python tools/features/build_competition_features.py  ->  reference/competition/features.csv
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "reference" / "fielding"
LV = {"RK": 1, "A-": 2, "A": 3, "A+": 4, "AA": 5, "AAA": 6}
POS = {"C": "C", "1B": "1B", "DH": "1B", "2B": "2B", "3B": "3B", "SS": "SS", "LF": "OF", "CF": "OF", "RF": "OF", "OF": "OF"}
REG = {"C": 1 / 3, "1B": 1 / 3, "2B": 1 / 3, "3B": 1 / 3, "SS": 1 / 3, "OF": 1 / 9, "SP": 1 / 8, "RP": 1 / 14}


def mlb_depth() -> pd.DataFrame:
    """one row per (season, team_id, group): depth-chart summary at that position"""
    fl = pd.read_csv(F / "mlb_fielding.csv")
    hi = pd.read_csv(F / "mlb_hitting.csv")
    pi = pd.read_csv(F / "mlb_pitching.csv")
    for c in ("ops",):
        hi[c] = pd.to_numeric(hi[c], errors="coerce")
    pi["era"] = pd.to_numeric(pi.era, errors="coerce")
    # hitters: defensive outs at the position (DH: 27 outs per game played there)
    fl["grp"] = fl.pos.map(POS)
    fl = fl[fl.grp.notna()].copy()
    fl["w"] = np.where(fl.pos == "DH", fl.games * 27, fl.outs)
    ops = hi.groupby(["season", "mlbam"]).apply(lambda g: np.average(g.ops.fillna(0), weights=g.pa.clip(lower=1)),
                                                include_groups=False).rename("ops")
    lg_ops = hi[hi.pa >= 50].groupby("season").apply(lambda g: np.average(g.ops, weights=g.pa), include_groups=False)
    h = fl.groupby(["season", "team_id", "grp", "mlbam"]).agg(w=("w", "sum"), age=("age", "max")).reset_index()
    h = h.join(ops, on=["season", "mlbam"])
    h["q"] = h.ops - h.season.map(lg_ops)
    # pitchers: starters (outs in starts approx by gs share) and relievers
    pi["sp_share"] = (pi.gs / pi.g.clip(lower=1)).clip(0, 1)
    sp = pi.assign(grp="SP", w=pi.outs * pi.sp_share)
    rp = pi.assign(grp="RP", w=pi.outs * (1 - pi.sp_share))
    lg_era = pi[pi.outs >= 60].groupby("season").apply(lambda g: np.average(g.era, weights=g.outs), include_groups=False)
    p = pd.concat([sp, rp])
    p = p[p.w > 0]
    p["q"] = -(p.era - p.season.map(lg_era))
    p = p[["season", "team_id", "grp", "mlbam", "w", "age", "q"]]
    allp = pd.concat([h[["season", "team_id", "grp", "mlbam", "w", "age", "q"]], p])
    allp = allp[allp.w > 0]

    def summ(g):
        tot = g.w.sum()
        top = g.loc[g.w.idxmax()]
        qm = g.q.notna()
        return pd.Series({
            "cmp_mlb_young_share": g.loc[g.age <= 27, "w"].sum() / tot,
            "cmp_mlb_top_age": top.age,
            "cmp_mlb_top_rel": top.q,
            "cmp_mlb_q_rel": np.average(g.q[qm], weights=g.w[qm]) if qm.any() else np.nan,
            "cmp_mlb_n_reg": float((g.w / tot >= REG[g.name[2]]).sum()),
            "_players": g.mlbam.tolist()})
    return allp.groupby(["season", "team_id", "grp"]).apply(summ, include_groups=False).reset_index()


def prospect_seasons(con) -> pd.DataFrame:
    """one row per (player, season): parent org, top level, season-dated position group"""
    ss = pd.read_sql("SELECT s.player_id, s.season_year y, s.level, s.org, s.pa, s.ip, s.p_games g, s.p_games_started gs, "
                     "p.mlbam_id FROM season_stats s JOIN prospects p USING(player_id) WHERE s.level != 'MLB' AND s.level != 'NCAA-D1'", con)
    ss["mlbam"] = pd.to_numeric(ss.mlbam_id, errors="coerce")
    tp = pd.read_csv(ROOT / "reference" / "transactions" / "team_parents.csv").drop_duplicates(["season", "abbr", "level"])
    ss = ss.merge(tp.rename(columns={"season": "y", "abbr": "org"})[["y", "org", "level", "parent"]], on=["y", "org", "level"], how="left")
    ss["lv"] = ss.level.map(LV)
    ss["vol"] = ss.pa.fillna(0) + 3 * ss.ip.fillna(0)
    agg = ss.groupby(["player_id", "y"]).agg(mlbam=("mlbam", "first"), L=("lv", "max"), pa=("pa", "sum"), ip=("ip", "sum"),
                                             g=("g", "sum"), gs=("gs", "sum")).reset_index()
    prim = ss.sort_values("vol").groupby(["player_id", "y"]).tail(1)[["player_id", "y", "parent"]]
    agg = agg.merge(prim, on=["player_id", "y"])
    pitcher = 3 * agg.ip.fillna(0) > agg.pa.fillna(0)
    agg["grp"] = np.where(pitcher, np.where(agg.gs >= 0.5 * agg.g.clip(lower=1), "SP", "RP"), None)
    # hitters: that season's MiLB fielding
    fl = pd.concat([pd.read_csv(f) for f in sorted(F.glob("milb_*.csv"))])
    fl["grp"] = fl.pos.map(POS)
    fl = fl[fl.grp.notna()].copy()
    fl["w"] = np.where(fl.pos == "DH", fl.games * 0.01, fl.outs + fl.games)   # DH only wins when nothing else
    pos = fl.groupby(["mlbam", "season", "grp"]).w.sum().reset_index().sort_values("w").groupby(["mlbam", "season"]).tail(1)
    agg = agg.merge(pos.rename(columns={"season": "y", "grp": "hgrp"})[["mlbam", "y", "hgrp"]], on=["mlbam", "y"], how="left")
    agg["grp"] = agg.grp.where(pitcher, agg.hgrp)
    return agg.drop(columns=["hgrp"])


def org_ranks(con) -> pd.DataFrame:
    """best org rank per (player, season S) from lists dated in season S or earlier that year"""
    r = pd.read_sql("SELECT player_id, as_of, overall_rank, org_rank FROM rankings_history", con)
    r["as_of"] = pd.to_datetime(r.as_of, errors="coerce")
    r["y"] = r.as_of.dt.year
    return r.groupby(["player_id", "y"]).agg(org_rank=("org_rank", "min"), ovr=("overall_rank", "min")).reset_index()


def main():
    con = sqlite3.connect(f"file:{ROOT / 'prospects_snapshot.db'}?mode=ro", uri=True)
    ps = prospect_seasons(con)
    oc = pd.read_sql("SELECT player_id, mlb_debut_year debut FROM career_outcomes", con)
    rk = org_ranks(con)
    ps = ps.merge(oc, on="player_id", how="left").merge(rk, on=["player_id", "y"], how="left")
    ps["rank"] = ps.org_rank.fillna(40)
    # only MLB-affiliated organizations (team ids 108-158): the pre-2021 AAA Mexican League and other
    # non-affiliated "parents" have no depth chart, and a missing-pattern tied to them would be a proxy
    ps.loc[~ps.parent.between(108, 158), "parent"] = np.nan
    print(f"[cmp] {len(ps):,} player-seasons; parent {ps.parent.notna().mean():.1%}; group {ps.grp.notna().mean():.1%}; "
          f"org-ranked {ps.org_rank.notna().mean():.1%}", flush=True)
    dep = mlb_depth()
    out = []
    for (y, par, g), grp in ps.dropna(subset=["parent", "grp"]).groupby(["y", "parent", "grp"]):
        pre = grp[grp.debut.isna() | (grp.debut > y)]
        L, R = pre.L.to_numpy(), pre["rank"].to_numpy()
        top100 = float((pre.ovr <= 100).sum())
        for _, r in grp.iterrows():
            me = pre.player_id.to_numpy() == r.player_id
            Lo, Ro = L[~me], R[~me]
            above = Lo > r.L
            out.append({"player_id": r.player_id, "snap_year": int(y), "parent": int(par), "grp": g,
                        "cmp_n_above": float(above.sum()),
                        "cmp_n_above_ranked": float((above & (Ro < 40)).sum()),
                        "cmp_best_rank_above": float(Ro[above].min()) if above.any() else 40.0,
                        "cmp_n_same_better": float(((Lo == r.L) & (Ro < r["rank"])).sum()),
                        "cmp_n_below_better": float(((Lo < r.L) & (Ro < r["rank"])).sum()),
                        "cmp_pos_rank": 1.0 + float((Ro < r["rank"]).sum()),
                        "cmp_n_top100_g": top100 - float(r.ovr <= 100 if pd.notna(r.ovr) else 0)})
    c = pd.DataFrame(out)
    d = dep.rename(columns={"season": "snap_year", "team_id": "parent"})
    c = c.merge(d, on=["snap_year", "parent", "grp"], how="left")
    # the player's own MLB time never counts as competition: recompute nothing, just flag it
    mlbam = ps.set_index(["player_id", "y"]).mlbam
    own = [m in (pl if isinstance(pl, list) else []) for m, pl in
           zip(c.set_index(["player_id", "snap_year"]).index.map(mlbam), c._players)]
    c["cmp_self_in_mlb"] = np.array(own, dtype=float)
    for col in ("cmp_mlb_young_share", "cmp_mlb_top_age", "cmp_mlb_top_rel", "cmp_mlb_q_rel", "cmp_mlb_n_reg"):
        c.loc[c.cmp_self_in_mlb == 1, col] = np.nan     # he is part of that depth chart: leave it out
    c = c.drop(columns=["_players", "parent"])
    c["cmp_grp"] = c.grp.map({"C": 0, "1B": 1, "2B": 2, "3B": 3, "SS": 4, "OF": 5, "SP": 6, "RP": 7}).astype(float)
    c = c.drop(columns=["grp", "cmp_self_in_mlb"])   # pre-debut rows are always 0; post-debut it only restates the debut
    dest = ROOT / "reference" / "competition"
    dest.mkdir(exist_ok=True)
    c.to_csv(dest / "features.csv", index=False)
    print(f"[cmp] wrote {len(c):,} rows; coverage: " + ", ".join(f"{k} {v:.0%}" for k, v in c.notna().mean().items() if k.startswith("cmp_")), flush=True)


if __name__ == "__main__":
    main()
