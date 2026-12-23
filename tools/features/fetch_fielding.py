"""Season-dated positions and MLB depth charts from the MLB Stats API (2026-11-02).

season_stats.primary_position is the API's primaryPositionAbbrev at pull time, i.e. the player's
position when the data was pulled, stamped on every past season. A position switch (SS -> P, C -> 1B)
would leak backwards, so position features must come from what the player actually played that season.

    reference/fielding/milb_<sid>.csv   mlbam, season, sid, pos, games, gs, innings
                                        (prospects' games by position, per season and level,
                                         bulk /people?hydrate=stats(group=[fielding],type=[yearByYear]))
    reference/fielding/mlb_fielding.csv season, team_id, mlbam, pos, age, games, gs, innings
    reference/fielding/mlb_hitting.csv  season, team_id, mlbam, age, pa, ops, obp, slg
    reference/fielding/mlb_pitching.csv season, team_id, mlbam, age, gs, g, outs, era, so, bb, hr
                                        (every MLB player, league-wide /stats?playerPool=ALL)

    python tools/features/fetch_fielding.py [--start 2005] [--end 2026] [--skip-milb]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reference" / "fielding"
SID = {"AAA": 11, "AA": 12, "A+": 13, "A": 14, "A-": 15, "RK": 16}


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r)
        except Exception:
            time.sleep(3 * (attempt + 1))
    return {}


def ip_to_outs(ip):
    whole, _, frac = str(ip or 0).partition(".")
    return int(float(whole or 0)) * 3 + int(frac[:1] or 0)


def milb_fielding(ids, sid, y0, y1):
    rows = []

    def one(chunk):
        j = get(f"https://statsapi.mlb.com/api/v1/people?personIds={','.join(map(str, chunk))}"
                f"&hydrate=stats(group=[fielding],type=[yearByYear],sportId={sid})")
        out = []
        for p in j.get("people", []):
            for st in p.get("stats", []):
                for s in st.get("splits", []):
                    yr = int(str(s.get("season") or 0)[:4])   # "2018.1" = a second stint that season
                    if y0 <= yr <= y1:
                        t = s.get("stat", {})
                        out.append((p["id"], yr, sid, (s.get("position") or {}).get("abbreviation"),
                                    t.get("games", 0), t.get("gamesStarted", 0), ip_to_outs(t.get("innings"))))
        return out
    chunks = [ids[i:i + 150] for i in range(0, len(ids), 150)]
    with ThreadPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(one, chunks)):
            rows += r
            if k % 100 == 0:
                print(f"  sid {sid}: {k}/{len(chunks)} chunks, {len(rows):,} rows", flush=True)
    return pd.DataFrame(rows, columns=["mlbam", "season", "sid", "pos", "games", "gs", "outs"])


def mlb_league(group, y0, y1):
    rows = []
    for y in range(y0, y1 + 1):
        j = get(f"https://statsapi.mlb.com/api/v1/stats?stats=season&group={group}&sportId=1&season={y}"
                f"&playerPool=ALL&limit=5000")
        for st in j.get("stats", []):
            for s in st.get("splits", []):
                t, base = s.get("stat", {}), {"season": y, "team_id": (s.get("team") or {}).get("id"),
                                              "mlbam": (s.get("player") or {}).get("id"), "age": s.get("stat", {}).get("age")}
                if group == "fielding":
                    rows.append({**base, "pos": (s.get("position") or {}).get("abbreviation"), "games": t.get("games", 0),
                                 "gs": t.get("gamesStarted", 0), "outs": ip_to_outs(t.get("innings"))})
                elif group == "hitting":
                    rows.append({**base, "pa": t.get("plateAppearances", 0), "ops": t.get("ops"), "obp": t.get("obp"),
                                 "slg": t.get("slg")})
                else:
                    rows.append({**base, "gs": t.get("gamesStarted", 0), "g": t.get("gamesPlayed", 0),
                                 "outs": ip_to_outs(t.get("inningsPitched")), "era": t.get("era"), "so": t.get("strikeOuts", 0),
                                 "bb": t.get("baseOnBalls", 0), "hr": t.get("homeRuns", 0)})
        print(f"  mlb {group} {y}: {len(rows):,} rows so far", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2005)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--skip-milb", action="store_true")
    ap.add_argument("--skip-mlb", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for g in ([] if a.skip_mlb else ["fielding", "hitting", "pitching"]):
        d = mlb_league(g, a.start, a.end)
        d.to_csv(OUT / f"mlb_{g}.csv", index=False)
        print(f"[fielding] mlb_{g}.csv {len(d):,} rows", flush=True)
    if a.skip_milb:
        return
    con = sqlite3.connect(f"file:{REPO / 'prospects_snapshot.db'}?mode=ro", uri=True)
    ids = pd.read_sql("SELECT DISTINCT p.mlbam_id FROM prospects p JOIN season_stats s USING(player_id) "
                      f"WHERE s.season_year >= {a.start} AND s.level != 'MLB' AND p.mlbam_id IS NOT NULL", con)
    ids = sorted(pd.to_numeric(ids.mlbam_id, errors="coerce").dropna().astype(int).unique())
    print(f"[fielding] {len(ids):,} prospects with MiLB seasons since {a.start}", flush=True)
    for lv, sid in SID.items():
        d = milb_fielding(ids, sid, a.start, a.end)
        d.to_csv(OUT / f"milb_{sid}.csv", index=False)
        print(f"[fielding] milb_{sid}.csv ({lv}) {len(d):,} rows", flush=True)


if __name__ == "__main__":
    main()
