"""Authoritative player facts from the MLB Stats API, keyed by mlbam id (2026-11-01).

career_outcomes was built from Lahman via pybaseball, whose copy stops at 2021, and season_stats'
MLB rows carry namesake welds. This pulls, for every mlbam id in the DB:

    reference/mlb_people/people.csv        debut date, last played, birth date, bio, draft year
    reference/mlb_people/mlb_by_year.csv   MLB-only yearly PA / IP / outs per player (sportId=1)

The bulk /people endpoint takes many ids per call, so the whole DB is a few hundred requests.

    python tools/fetch_mlb_people.py [--db prospects.db]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reference" / "mlb_people"
API = "https://statsapi.mlb.com/api/v1/people"


def get(ids, hydrate=None):
    q = {"personIds": ",".join(str(i) for i in ids)}
    if hydrate:
        q["hydrate"] = hydrate
    url = API + "?" + urllib.parse.urlencode(q, safe=",()[]=")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r).get("people", [])
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    return []


def ip_to_outs(ip):
    if ip in (None, ""):
        return 0
    whole, _, frac = str(ip).partition(".")
    return int(whole or 0) * 3 + int(frac or 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(REPO / "prospects.db"))
    ap.add_argument("--batch", type=int, default=150)
    ap.add_argument("--stats-batch", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    ids = sorted({int(x) for (x,) in con.execute("SELECT mlbam_id FROM prospects WHERE mlbam_id IS NOT NULL")
                  if str(x).lstrip("-").isdigit() and int(x) > 0})
    con.close()
    print(f"[people] {len(ids):,} ids", flush=True)

    rows = []
    for i in range(0, len(ids), a.batch):
        for p in get(ids[i:i + a.batch]):
            rows.append({"mlbam": p.get("id"), "name": p.get("fullName"), "debut_date": p.get("mlbDebutDate"),
                         "last_played": p.get("lastPlayedDate"), "birth_date": p.get("birthDate"),
                         "height": p.get("height"), "weight": p.get("weight"),
                         "bats": (p.get("batSide") or {}).get("code"), "throws": (p.get("pitchHand") or {}).get("code"),
                         "pos": (p.get("primaryPosition") or {}).get("abbreviation"),
                         "draft_year": p.get("draftYear"), "birth_country": p.get("birthCountry")})
        if (i // a.batch) % 40 == 0:
            print(f"[people] {i:,}/{len(ids):,}", flush=True)
        time.sleep(0.1)
    people = pd.DataFrame(rows).drop_duplicates("mlbam")
    people.to_csv(OUT / "people.csv", index=False)
    deb = people[people.debut_date.notna()].mlbam.astype(int).tolist()
    print(f"[people] {len(people):,} returned, {len(deb):,} with an MLB debut", flush=True)

    h = "stats(group=[hitting,pitching],type=[yearByYear],sportId=1)"
    by = []
    for i in range(0, len(deb), a.stats_batch):
        for p in get(deb[i:i + a.stats_batch], h):
            for block in p.get("stats", []):
                grp = (block.get("group") or {}).get("displayName")
                splits = block.get("splits", [])
                # a traded player's season has one split per team PLUS a team-less total: never both
                totals = {sp["season"] for sp in splits if "team" not in sp}
                for sp in splits:
                    if "team" in sp and sp["season"] in totals:
                        continue
                    st = sp.get("stat", {})
                    if grp == "hitting":
                        by.append((p["id"], int(sp["season"]), int(st.get("plateAppearances") or 0), 0, 0))
                    elif grp == "pitching":
                        by.append((p["id"], int(sp["season"]), 0, ip_to_outs(st.get("inningsPitched")),
                                   int(st.get("battersFaced") or 0)))
        if (i // a.stats_batch) % 20 == 0:
            print(f"[by-year] {i:,}/{len(deb):,}", flush=True)
        time.sleep(0.1)
    d = pd.DataFrame(by, columns=["mlbam", "season", "pa", "outs", "bf"])
    d = d.groupby(["mlbam", "season"], as_index=False).sum()
    d.to_csv(OUT / "mlb_by_year.csv", index=False)
    print(f"[by-year] {len(d):,} player-seasons, {d.mlbam.nunique():,} players, seasons {d.season.min()}-{d.season.max()}")


if __name__ == "__main__":
    main()
