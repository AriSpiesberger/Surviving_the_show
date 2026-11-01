"""
prospects/data/pull.py
======================================

Orchestrator for the historical data pull. Run this once to bootstrap the
classifier's training corpus.

Recommended sequence:
    1. Diagnostics (verify each source works)
    2. Draft data 2005-2024 from pybaseball (defines our player universe)
    3. MLB outcomes for those players (training labels)
    4. MiLB stats by year-level (training features)
    5. NCAA stats for college draftees (extra training features)

Each phase is independent. If one fails, others still work.

Usage:
    prospects-pull                    # the full pull, packaged as one command
    python -m prospects.data.pull     # same thing (phase defaults to "all")

    # or run a single phase:
    python -m prospects.data.pull --phase diagnostics
    python -m prospects.data.pull --phase draft --start 2005 --end 2024
    python -m prospects.data.pull --phase outcomes
    python -m prospects.data.pull --phase milb --start 2005 --end 2024
    python -m prospects.data.pull --phase ncaa
    python -m prospects.data.pull --phase all  # full pull (explicit)

Database path defaults to ./prospects.db. Override with --db.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

from prospects.core.storage import ProspectDB


def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def phase_diagnostics() -> None:
    banner("PHASE: DIAGNOSTICS")
    print("Checking each data source can be reached and returns data we expect...")

    try:
        from prospects.data.sources.pybaseball import quick_diagnostic as pyb_diag
        print("\n--- pybaseball ---")
        pyb_diag(verbose=True)
    except ImportError as e:
        print(f"pybaseball not installed: {e}")

    try:
        from prospects.data.sources.milb import quick_diagnostic as milb_diag
        print("\n--- MLB Stats API (MiLB) ---")
        milb_diag(verbose=True)
    except Exception as e:
        print(f"milb_stats failed: {e}")

    try:
        from prospects.data.sources.ncaa import quick_diagnostic as ncaa_diag
        print("\n--- ncaa_bbStats ---")
        ncaa_diag(verbose=True)
    except Exception as e:
        print(f"ncaa_loader failed: {e}")


def phase_draft(db: ProspectDB, start: int, end: int) -> None:
    banner(f"PHASE: DRAFT DATA {start}-{end}")
    # Primary path: MLB Stats API draft as the mlbam spine, aligned injectively
    # with the ncaa_bbStats cache (player_id scheme) and the baseballcube xref
    # (birthdate/bonus). This is what stamps prospects.mlbam_id, which outcomes
    # and milb match on — without it every player is labeled "never reached MLB".
    try:
        from prospects.data.sources.draft_align import pull_draft_aligned
        pull_draft_aligned(db, start_year=start, end_year=end, verbose=True,
                           report_path="logs/pull_sidecars/draft_align_audit.csv")
    except FileNotFoundError as e:
        # No cache (ncaa_bbStats not installed): fall back to cache-less paths.
        print(f"[draft] aligned pull unavailable ({e}); trying pybaseball scrape")
        from prospects.data.sources.pybaseball import pull_draft_data
        pull_draft_data(db, start_year=start, end_year=end, verbose=True)
    print(f"\nDraft pull complete. Total prospects in DB: {db.count_prospects()}")


def phase_outcomes(db: ProspectDB) -> None:
    banner("PHASE: CAREER OUTCOMES (training labels)")
    from prospects.data.backfills import outcomes_api
    from prospects.data.sources.outcomes import pull_outcomes
    pull_outcomes(db, verbose=True)
    # pull_outcomes reads Lahman, which stops at 2021: put the 2022+ careers back
    outcomes_api.apply(str(db.db_path))
    print(f"\nOutcomes pull complete. Total outcomes in DB: {db.count_outcomes()}")


def phase_milb(db: ProspectDB, start: int, end: int, levels: list = None) -> None:
    banner(f"PHASE: MILB STATS {start}-{end}")
    from prospects.data.sources.milb import (
        MILB_CSV_PATH, _CsvAppender, pull_milb_season,
    )
    if levels is None:
        # Must match deploy/daily_data.py LEVELS. The old 4-level default is
        # why RK and A- sat at 0% advanced-stat coverage: `--phase all` ran
        # "everything" and silently skipped the largest level in the database.
        # WIN (winter ball) is deliberately EXCLUDED. It is not part of the
        # affiliate development ladder, LEVEL_RANK has no entry for it (so it
        # scores 0 - below rookie ball), and pulling it shifted the entry year
        # of 320 existing prospects, moving snap_offset for all of them.
        levels = ["MLB", "AAA", "AA", "A+", "A", "A-", "RK"]
    stat_types = ["batting", "pitching"]
    total = 0
    appender = _CsvAppender(MILB_CSV_PATH)
    print(f"[milb] teeing rows to {MILB_CSV_PATH}")
    try:
        for year in range(start, end + 1):
            for level in levels:
                for stat_type in stat_types:
                    try:
                        n = pull_milb_season(
                            db, season=year, level=level, stats_type=stat_type,
                            verbose=True, csv_appender=appender,
                        )
                        total += n
                        appender.flush()
                    except Exception as e:
                        print(f"[milb] {year} {level} {stat_type} FAILED: {e}")
                    time.sleep(1.0)
    finally:
        appender.close()
    print(f"\nMiLB pull complete. {total} player-season-level records.")
    print(f"Total season_stats rows in DB: {db.count_season_stats()}")
    print(f"CSV sidecar: {MILB_CSV_PATH}")


def phase_ncaa(db: ProspectDB) -> None:
    banner("PHASE: NCAA COLLEGE STATS")
    from prospects.data.sources.ncaa import pull_college_stats_for_player

    # Find all college-drafted players and look up their college stats
    prospects = db.all_prospects()
    college_picks = [
        p for p in prospects
        if not p.get("is_international") and (p.get("origin") or "").strip()
    ]
    print(f"Looking up college stats for {len(college_picks)} college draftees...")

    total = 0
    for i, p in enumerate(college_picks):
        try:
            n = pull_college_stats_for_player(
                db,
                player_id=p["player_id"],
                player_name=p["name"],
                school_substr=p.get("origin"),
                verbose=False,
            )
            total += n
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(college_picks)} processed, {total} season records")
        except Exception as e:
            pass

    print(f"\nNCAA pull complete. {total} college season records added.")


def _enable_permissive_ifa() -> None:
    """Turn on IFA discovery in the milb pull: any mlbam id seen in affiliated-
    ball rosters that isn't already a prospect becomes an is_international=1
    `ifa_<mlbam>` stub. This is the portable IFA source — the MLB Stats API
    rosters cover ~all affiliated IFAs, where the xref covers only ~46%.
    """
    from prospects.data.sources import milb as _milb
    _milb.PERMISSIVE_IFA_MODE = True
    print("[milb] permissive IFA mode ON — unknown mlbam_ids captured as IFA stubs")


def phase_rankings(db_path: str) -> None:
    banner("PHASE: RANKINGS (global top-100 + inter-team org_rank)")
    # Load baseballcube rankings into rankings_history. Runs BEFORE outcomes so
    # year_top_100 / year_top_25 labels populate; also feeds org_rank features.
    from prospects.data.sources.rankings import load_rankings
    load_rankings(db_path, verbose=True)


def phase_dedup(db_path: str) -> None:
    banner("PHASE: DEDUP (one prospect row per mlbam)")
    # Re-drafted players get one row per draft slot (same mlbam). Pick a
    # canonical row, reassign season_stats/outcomes/rankings FKs, delete losers
    # -> injective mlbam. Runs LAST, after all data + labels are loaded.
    from prospects.data.backfills.dedup_prospects import dedup
    dedup(db_path, dry_run=False)


def phase_ifa(db_path: str) -> None:
    banner("PHASE: IFA CLASSIFY + ENRICH")
    # Permissive milb discovery mints `ifa_<mlbam>` stubs for every non-drafted
    # player in affiliated ball. Classify each against the MLB people API into
    # drafted / domestic-UDFA / international and fill origin, age, physicals.
    from prospects.data.backfills.ifa_backfill import run_backfill
    stats = run_backfill(db_path, all_rows=True, apply=True)
    print(f"\nIFA classify/enrich complete: {stats}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["diagnostics", "draft", "rankings", "outcomes", "milb",
                 "mlb_seasons", "ncaa", "ifa", "dedup", "all"],
        default="all",
        help="Which pull phase to run (default: all — the full pull).",
    )
    parser.add_argument("--start", type=int, default=2005, help="Start year")
    parser.add_argument("--end", type=int, default=datetime.now().year,
                        help="End year (default: current year, so the pull is "
                             "current-season by default — NOT a stale hardcode)")
    parser.add_argument("--db", default="prospects.db", help="SQLite path")
    parser.add_argument(
        "--levels", nargs="+", default=None,
        help="MiLB levels for the milb phase (default: AAA AA A+ A)",
    )
    parser.add_argument(
        "--permissive-ifa", action="store_true",
        help="During milb phase, also capture unknown players as IFA stubs.",
    )
    args = parser.parse_args()

    print(f"Run started: {datetime.utcnow().isoformat()}")
    print(f"DB path: {args.db}")
    print(f"Phase: {args.phase}")

    if args.phase == "diagnostics":
        phase_diagnostics()
        return

    db = ProspectDB(args.db)

    if args.phase == "draft":
        phase_draft(db, args.start, args.end)
    elif args.phase == "rankings":
        phase_rankings(args.db)
    elif args.phase == "dedup":
        phase_dedup(args.db)
    elif args.phase == "outcomes":
        phase_outcomes(db)
    elif args.phase == "milb":
        if args.permissive_ifa:
            _enable_permissive_ifa()
        phase_milb(db, args.start, args.end, levels=args.levels)
    elif args.phase == "ifa":
        phase_ifa(args.db)
    elif args.phase == "mlb_seasons":
        banner("PHASE: MLB SEASONS (from Lahman)")
        from prospects.data.backfills.mlb_lahman_seasons import pull_mlb_seasons_from_lahman
        pull_mlb_seasons_from_lahman(db, verbose=True)
        print(f"\nMLB seasons complete. Total season_stats rows: {db.count_season_stats()}")
    elif args.phase == "ncaa":
        phase_ncaa(db)
    elif args.phase == "all":
        phase_diagnostics()
        phase_draft(db, args.start, args.end)
        phase_rankings(args.db)           # load rankings BEFORE outcomes (top_100 labels)
        phase_outcomes(db)
        _enable_permissive_ifa()          # capture IFAs from affiliated rosters
        phase_milb(db, args.start, args.end)
        try:                              # classify + enrich the IFA bucket
            phase_ifa(args.db)            # fail-soft: don't waste the milb pull
        except Exception as e:
            print(f"[ifa] classify/enrich FAILED ({type(e).__name__}: {e}); "
                  f"continuing. Re-run later with: python -m prospects.data.pull "
                  f"--phase ifa --db {args.db}")
        from prospects.data.backfills.mlb_lahman_seasons import pull_mlb_seasons_from_lahman
        pull_mlb_seasons_from_lahman(db, verbose=True)
        phase_ncaa(db)
        phase_dedup(args.db)              # collapse re-draft dupes LAST (injective mlbam)

    banner("FINAL STATS")
    print(f"  prospects:     {db.count_prospects():>8}")
    print(f"  season_stats:  {db.count_season_stats():>8}")
    print(f"  outcomes:      {db.count_outcomes():>8}")


if __name__ == "__main__":
    main()
