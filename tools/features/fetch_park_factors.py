"""Minor-league park factors from team home/road splits, MLB Stats API (2026-11-02).

For every affiliated team-season: runs, hits, HR, K, BB and PA, scored and allowed, home and away.
A park's factor is the home rate over the road rate of both teams combined, pooled over the
seasons y-1..y+1 only while the team played in the SAME venue and league (parks move, are
rebuilt, and leagues were realigned in 2021), and shrunk toward 1 by games. Keyed by
(season_year, org abbreviation, league_id) like season_stats.

    reference/park_factors/splits.csv     raw team-season home/away lines
    reference/park_factors/factors.csv    pf_runs, pf_hr, pf_h, pf_so, pf_bb per team-season

    python tools/features/fetch_park_factors.py [--start 1988] [--end 2026]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reference" / "park_factors"
API = "https://statsapi.mlb.com/api/v1"
SPORTS = {11: "AAA", 12: "AA", 13: "A+", 14: "A", 15: "A-", 16: "RK"}
SHRINK_G = 150   # games of league-average park added to each team's pooled sample


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == 3:
                return {}
            time.sleep(3 * (attempt + 1))


def team_season(args):
    t, season, sid = args
    rows = []
    for grp in ("hitting", "pitching"):
        d = get(f"{API}/teams/{t['id']}/stats?stats=statSplits&sitCodes=h,a&group={grp}&season={season}&sportId={sid}")
        for s in (d.get("stats") or [{}])[0].get("splits", []):
            st = s["stat"]
            rows.append(dict(season_year=season, level=SPORTS[sid], team_id=t["id"], org=t.get("abbreviation"),
                             league_id=(t.get("league") or {}).get("id"),
                             venue_id=(t.get("venue") or {}).get("id"), side=grp, venue=s["split"]["code"],
                             g=st.get("gamesPlayed") or 0, r=st.get("runs") or 0, h=st.get("hits") or 0,
                             hr=st.get("homeRuns") or 0, so=st.get("strikeOuts") or 0, bb=st.get("baseOnBalls") or 0,
                             pa=st.get("plateAppearances") or st.get("battersFaced") or 0))
    return rows


def factors(raw: pd.DataFrame) -> pd.DataFrame:
    # both teams' events in the park: own hitting + own pitching, per venue
    agg = raw.groupby(["season_year", "level", "team_id", "org", "league_id", "venue_id", "venue"])[["r", "h", "hr", "so", "bb", "pa"]].sum()
    g = raw[raw.side == "hitting"].groupby(["season_year", "level", "team_id", "org", "league_id", "venue_id", "venue"]).g.sum()
    agg = agg.join(g).reset_index()
    h = agg[agg.venue == "h"].drop(columns="venue").set_index(["season_year", "level", "team_id", "org", "league_id", "venue_id"])
    a = agg[agg.venue == "a"].drop(columns="venue").set_index(["season_year", "level", "team_id", "org", "league_id", "venue_id"])
    t = h.join(a, lsuffix="_h", rsuffix="_a", how="inner").reset_index()
    t = t[(t.g_h > 0) & (t.g_a > 0)]
    out = t[["season_year", "level", "team_id", "org", "league_id", "venue_id"]].copy()
    for v in ["r", "h", "hr", "so", "bb"]:
        # pool y-1..y+1 of the same team in the same venue and league, then shrink toward 1 by games
        per = "g" if v == "r" else "pa"
        num, den = f"{v}_h", f"{v}_a"
        tt = t.set_index(["team_id", "season_year"])
        rows = []
        for (tid, y), r0 in tt.iterrows():
            ks = [(tid, k) for k in (y - 1, y, y + 1) if (tid, k) in tt.index
                  and tt.loc[(tid, k), "venue_id"] == r0.venue_id and tt.loc[(tid, k), "league_id"] == r0.league_id]
            w = tt.loc[ks]
            rh, ra = w[num].sum() / w[f"{per}_h"].sum(), w[den].sum() / w[f"{per}_a"].sum()
            pf = rh / ra if ra > 0 else np.nan
            n = w.g_h.sum()
            rows.append((pf * n + SHRINK_G) / (n + SHRINK_G) if pf == pf else np.nan)
        out[f"pf_{'runs' if v == 'r' else v}"] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=1988)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for season in range(a.start, a.end + 1):
        for sid in SPORTS:
            for t in get(f"{API}/teams?sportId={sid}&season={season}").get("teams", []):
                jobs.append((t, season, sid))
    print(f"[pf] {len(jobs):,} team-seasons", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(team_season, jobs) for r in rs]
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "splits.csv", index=False)
    f = factors(raw)
    f.to_csv(OUT / "factors.csv", index=False)
    print(f"[pf] {len(f):,} team-season factors; by level:\n{f.groupby('level').pf_runs.describe().round(3).to_string()}")
    print(f.groupby(f.season_year // 5 * 5).size().to_string())


if __name__ == "__main__":
    main()
