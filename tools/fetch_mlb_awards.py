"""All-Star selections and major awards from the MLB Stats API, keyed by mlbam id (2026-11-01).

Input of prospects.data.backfills.outcomes_api. Rookie of the Year / MVP / Cy Young of a season are
announced in November, so the newest season may hold All-Star rows only. Refuses to overwrite the
file with fewer rows than it already has: a failed or partial pull must not erase labels.

    reference/mlb_awards/awards_api.csv

    python tools/fetch_mlb_awards.py [--start 1975] [--end 2026]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reference" / "mlb_awards" / "awards_api.csv"
AWARDS = ("ALAS", "NLAS", "ALMVP", "NLMVP", "ALCY", "NLCY", "ALROY", "NLROY")
API = "https://statsapi.mlb.com/api/v1/awards/{}/recipients?season={}"


def get(award, season):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(API.format(award, season), timeout=60) as r:
                return json.load(r).get("awards", [])
        except urllib.error.HTTPError as e:
            if e.code == 404:   # the API answers 404 for a season with no recipients
                return []
            if attempt == 3:
                raise
        except Exception:
            if attempt == 3:
                raise
        time.sleep(5 * (attempt + 1))
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=1975)
    ap.add_argument("--end", type=int, default=datetime.now().year)
    a = ap.parse_args()
    rows = []
    for award in AWARDS:
        for season in range(a.start, a.end + 1):
            for r in get(award, season):
                p = r.get("player") or {}
                rows.append((season, award, p.get("id"), p.get("nameFirstLast"), r.get("date")))
            time.sleep(0.05)
    d = pd.DataFrame(rows, columns=["season", "award", "mlbam", "name", "date"])
    if OUT.exists() and len(d) < len(pd.read_csv(OUT)):
        print(f"[awards] FATAL: {len(d):,} rows is fewer than the {len(pd.read_csv(OUT)):,} on disk; keeping the file")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False)
    print(f"[awards] {len(d):,} rows")
    print(d.groupby("award").season.agg(["min", "max", "count"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
