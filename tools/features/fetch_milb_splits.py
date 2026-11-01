"""MiLB monthly lines and L/R splits from the MLB Stats API's bulk /people hydrate (2026-11-01).

The September audit assumed in-season detail needed ~200k per-player calls. /people takes many ids
per call and hydrates stats, so a season-level costs a few requests. Coverage audit, 2026-11-01:
complete for 2006+ at every level for debuted and never-debuted players alike, except AAA
never-debuted at 90-95% (consumers must handle that gap, see build_milb_split_features); nothing
before 2006. Rows carry no future information: they are complete-season lines of `season`.

    reference/milb_splits/month_<year>.csv    mlbam, sid, grp, month, counts
    reference/milb_splits/platoon_<year>.csv  mlbam, sid, grp, code (vl/vr), counts

    python tools/features/fetch_milb_splits.py [--start 2006] [--end 2026]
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
OUT = REPO / "reference" / "milb_splits"
SID = {"AAA": 11, "AA": 12, "A+": 13, "A": 14, "A-": 15, "RK": 16}
FIELDS = {"hitting": ("plateAppearances", "atBats", "hits", "doubles", "triples", "homeRuns", "baseOnBalls",
                      "hitByPitch", "strikeOuts", "sacFlies", "gamesPlayed"),
          "pitching": ("battersFaced", "inningsPitched", "hits", "homeRuns", "baseOnBalls", "hitBatsmen",
                       "strikeOuts", "earnedRuns", "gamesPlayed", "gamesStarted")}
COLS = ["pa", "ab", "h", "d", "t", "hr", "bb", "hbp", "so", "sf", "g", "bf", "outs", "er", "gs"]


def ip_to_outs(ip):
    whole, _, frac = str(ip or 0).partition(".")
    return int(whole or 0) * 3 + int(frac or 0)


def row(grp, st):
    r = dict.fromkeys(COLS, 0)
    if grp == "hitting":
        r.update(pa=st.get("plateAppearances", 0), ab=st.get("atBats", 0), h=st.get("hits", 0), d=st.get("doubles", 0),
                 t=st.get("triples", 0), hr=st.get("homeRuns", 0), bb=st.get("baseOnBalls", 0),
                 hbp=st.get("hitByPitch", 0), so=st.get("strikeOuts", 0), sf=st.get("sacFlies", 0),
                 g=st.get("gamesPlayed", 0))
    else:
        r.update(bf=st.get("battersFaced", 0), outs=ip_to_outs(st.get("inningsPitched")), h=st.get("hits", 0),
                 hr=st.get("homeRuns", 0), bb=st.get("baseOnBalls", 0), hbp=st.get("hitBatsmen", 0),
                 so=st.get("strikeOuts", 0), er=st.get("earnedRuns", 0), g=st.get("gamesPlayed", 0),
                 gs=st.get("gamesStarted", 0))
    return r


def fetch(ids, y, sid, typ):
    extra = ",sitCodes=[vl,vr]" if typ == "statSplits" else ""
    url = (f"https://statsapi.mlb.com/api/v1/people?personIds={','.join(map(str, ids))}"
           f"&hydrate=stats(group=[hitting,pitching],type=[{typ}],season={y},sportId={sid}{extra})")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                people = json.load(r).get("people", [])
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    out = []
    for p in people:
        for b in p.get("stats", []):
            grp = (b.get("group") or {}).get("displayName")
            for sp in b.get("splits", []):
                if (sp.get("sport") or {}).get("id") != sid:
                    continue
                key = sp.get("month") if typ == "byMonth" else (sp.get("split") or {}).get("code")
                if key is None or "team" in sp and "numTeams" in sp.get("stat", {}):
                    continue
                out.append({"mlbam": p["id"], "sid": sid, "grp": grp[0], "key": key, "team": (sp.get("team") or {}).get("id"),
                            **row(grp, sp.get("stat", {}))})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(REPO / "prospects.db"))
    ap.add_argument("--start", type=int, default=2006)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    s = pd.read_sql("SELECT DISTINCT s.season_year y, s.level, p.mlbam_id FROM season_stats s JOIN prospects p USING(player_id) "
                    f"WHERE s.season_year BETWEEN {a.start} AND {a.end} AND s.level IN ('AAA','AA','A+','A','A-','RK') "
                    "AND p.mlbam_id IS NOT NULL", con)
    con.close()
    s["mlbam"] = pd.to_numeric(s.mlbam_id, errors="coerce")
    s = s.dropna(subset=["mlbam"])
    for y in range(a.end, a.start - 1, -1):
        for typ, name in (("byMonth", "month"), ("statSplits", "platoon")):
            f = OUT / f"{name}_{y}.csv"
            if f.exists():
                continue
            jobs = []
            for lv, g in s[s.y == y].groupby("level"):
                ids = sorted(g.mlbam.astype(int).unique())
                jobs += [(ids[i:i + a.batch], y, SID[lv], typ) for i in range(0, len(ids), a.batch)]
            t0 = time.time()
            with ThreadPoolExecutor(a.workers) as ex:
                res = list(ex.map(lambda j: fetch(*j), jobs))
            d = pd.DataFrame([r for part in res for r in part])
            tmp = f.with_suffix(".tmp")
            d.to_csv(tmp, index=False)
            tmp.replace(f)
            print(f"{y} {name}: {len(jobs)} calls, {len(d):,} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
