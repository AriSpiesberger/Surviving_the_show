"""Rebuild the MLB career labels from the MLB Stats API (2026-11-01).

outcomes.pull_outcomes reads Lahman through pybaseball, whose copy stops at 2021, so every
established / All-Star / award event of 2022+ was missing: Bobby Witt Jr., Gunnar Henderson, Paul
Skenes and every other recent star sat in training and validation as "never established, never an
All-Star". This recomputes those labels with the same rules (core/labels.py) from data keyed by
mlbam id, for all years:

    reference/mlb_people/mlb_by_year.csv   tools/fetch_mlb_people.py
    reference/mlb_awards/awards_api.csv    All-Star (ALAS/NLAS), MVP, Cy Young, Rookie of the Year

Parity with Lahman over 2006-2021: established 98.9% same year (the rest are Lahman id misses such
as Frankie Montas, or SH not counted in its PA), first All-Star 98%. mlb_debut_year stays with the
Chadwick register: it agrees with the API on all but 7 of 7,589 and has no postseason-only debuts.
Rookie of the Year / MVP / Cy Young of a season are announced in November, so that season's awards
may lag its All-Star selections. Idempotent.

    python -m prospects.data.backfills.outcomes_api --db prospects_x.db [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sqlite3

import numpy as np
import pandas as pd

from prospects import config
from prospects.core.labels import ALL_STAR_MULTIPLE, ESTABLISHED_MLB_IP, ESTABLISHED_MLB_PA, ESTABLISHED_SUSTAINED_SEASONS
from prospects.core.schema import CareerEvent

REF = config.REFERENCE_DIR
ASG = ("ALAS", "NLAS")
SUSTAINED_PA, SUSTAINED_IP = 100, 20


def established_year(y: pd.DataFrame) -> pd.Series:
    """First season crossing cumulative PA, cumulative IP, or the n-th meaningful MLB season."""
    y = y.sort_values(["mlbam", "season"]).copy()
    y["ip"] = y.outs / 3.0
    g = y.groupby("mlbam")
    meaningful = (y.pa >= SUSTAINED_PA) | (y.ip >= SUSTAINED_IP)
    hit = (g.pa.cumsum() >= ESTABLISHED_MLB_PA) | (g.ip.cumsum() >= ESTABLISHED_MLB_IP) \
        | (meaningful.groupby(y.mlbam).cumsum() >= ESTABLISHED_SUSTAINED_SEASONS)
    return y[hit].groupby("mlbam").season.min()


def build_table() -> pd.DataFrame:
    y = pd.read_csv(REF / "mlb_people" / "mlb_by_year.csv")
    a = pd.read_csv(REF / "mlb_awards" / "awards_api.csv").dropna(subset=["mlbam"])
    a["mlbam"] = a.mlbam.astype(int)
    asg = a[a.award.isin(ASG)].drop_duplicates(["season", "mlbam"]).sort_values("season")
    aw = a[~a.award.isin(ASG)]
    t = y.groupby("mlbam").agg(career_pa=("pa", "sum"), career_outs=("outs", "sum"),
                               final_mlb_year=("season", "max"))
    t["career_ip"] = t.career_outs / 3.0
    t["year_established_mlb"] = established_year(y)
    t = t.join(asg.groupby("mlbam").season.min().rename("year_all_star_once"), how="outer")
    t = t.join(asg.groupby("mlbam").season.nth(ALL_STAR_MULTIPLE - 1).pipe(
        lambda s: asg.loc[s.index].set_index("mlbam").season).rename("year_all_star_three"), how="left")
    t = t.join(asg.groupby("mlbam").size().rename("all_star_selections"), how="left")
    t = t.join(aw.groupby("mlbam").season.min().rename("year_major_award"), how="left")
    for col, key in (("mvp_count", "MVP"), ("cy_young_count", "CY"), ("roy_count", "ROY")):
        t = t.join(aw[aw.award.str.endswith(key)].groupby("mlbam").size().rename(col), how="left")
        t[col] = t[col].fillna(0).astype(int)
    t["all_star_selections"] = t.all_star_selections.fillna(0).astype(int)
    return t


def apply(db_path: str, dry_run: bool = False, verbose: bool = True) -> dict:
    t = build_table()
    con = sqlite3.connect(db_path)
    co = pd.read_sql("SELECT o.player_id, p.mlbam_id, o.mlb_debut_year, o.year_established_mlb, o.year_all_star_once, "
                     "o.year_all_star_three, o.year_major_award, o.events_json FROM career_outcomes o "
                     "JOIN prospects p USING(player_id)", con)
    co["mlbam"] = pd.to_numeric(co.mlbam_id, errors="coerce")
    lab = ["year_established_mlb", "year_all_star_once", "year_all_star_three", "year_major_award"]
    # only players who debuted are relabelled: the career rows of everyone else stay empty
    deb = co[co.mlb_debut_year.notna() & co.mlbam.notna()].copy()
    deb = deb.merge(t, left_on="mlbam", right_index=True, how="left", suffixes=("_old", ""))
    stats = {}
    for c in lab:
        o, n = deb[f"{c}_old"], deb[c]
        stats[c] = {"gained": int((o.isna() & n.notna()).sum()), "lost": int((o.notna() & n.isna()).sum()),
                    "moved": int(((o != n) & o.notna() & n.notna()).sum())}
    if verbose:
        print(f"[outcomes_api] {len(deb):,} debuted players; label changes {stats}")
    if dry_run:
        con.close()
        return stats

    def num(v, cast=int):
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else cast(v)

    rows = []
    for r in deb.itertuples(index=False):
        est, as1, as3, aw = (num(r.year_established_mlb), num(r.year_all_star_once),
                             num(r.year_all_star_three), num(r.year_major_award))
        ev = json.loads(r.events_json) if r.events_json else {}
        ev[str(int(CareerEvent.ESTABLISHED_MLB))] = est is not None
        ev[str(int(CareerEvent.ALL_STAR_ONCE))] = as1 is not None
        ev[str(int(CareerEvent.ALL_STAR_THREE_PLUS))] = as3 is not None
        ev[str(int(CareerEvent.MAJOR_AWARD))] = aw is not None
        rows.append((est, as1, as3, aw, num(r.career_pa) or 0, num(r.career_ip, float) or 0.0,
                     num(r.all_star_selections) or 0, num(r.mvp_count) or 0, num(r.cy_young_count) or 0,
                     num(r.roy_count) or 0, num(r.final_mlb_year), json.dumps(ev), r.player_id))
    with con:
        con.executemany("UPDATE career_outcomes SET year_established_mlb=?, year_all_star_once=?, year_all_star_three=?, "
                        "year_major_award=?, career_pa=?, career_ip=?, all_star_selections=?, mvp_count=?, cy_young_count=?, "
                        "roy_count=?, final_mlb_year=?, events_json=? WHERE player_id=?", rows)
    con.close()
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    apply(a.db, a.dry_run)


if __name__ == "__main__":
    main()
