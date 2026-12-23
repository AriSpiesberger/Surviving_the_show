"""Forward archive: what we knew and what we predicted, dated, from 2026-11 on.

Two things cannot be rebuilt later. The MLB API returns a season's final line, not what a
player's line looked like on a given day. And a prediction only counts as out-of-sample if
it was written down before the outcome. This module keeps both, under archive/forward/:

  stats/<season>/<YYYY-MM-DD>.csv.gz   that season's season_stats rows as of the day
                                       (daily, after daily_data; skipped when unchanged)
  sheets/<YYYY-MM-DD>/                 all_scored, final and the snap long the sheet was
                                       scored from, plus manifest.json naming the model
                                       files (sha256), git commit and DB time (weekly)

Every write is fail-soft for the caller: an archive error never fails the pull or the sheet.

Usage:
    python -m prospects.deploy.forward_archive stats  --season 2026
    python -m prospects.deploy.forward_archive sheets --season 2026
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from prospects import config
from prospects.config import REPO_ROOT

ARCHIVE = Path(os.environ.get("FORWARD_ARCHIVE_DIR", REPO_ROOT / "archive" / "forward"))
MODEL_FILES = ("v3.5.pkl", "calibrators_v3.5.pkl", "v3.pkl", "calibrators_v3.pkl",
               "joint_xgb_v2.5.pkl", "calibrators_v2.5.pkl")


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def archive_stats(db: Path, season: int, day: str | None = None) -> Path | None:
    """Write season_stats for `season` as of today. Rows are sorted so the bytes depend only
    on the data; when they match the last snapshot nothing is written (the off-season)."""
    import pandas as pd
    con = sqlite3.connect(db)
    try:
        df = pd.read_sql("SELECT * FROM season_stats WHERE season_year = ?", con, params=(season,))
    finally:
        con.close()
    df = df.sort_values(["player_id", "level", "org"], kind="stable").reset_index(drop=True)
    body = df.to_csv(index=False).encode()
    digest = hashlib.sha256(body).hexdigest()
    out_dir = ARCHIVE / "stats" / str(season)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = out_dir / "index.json"
    seen = json.loads(index.read_text()) if index.exists() else {}
    last = seen[max(seen)] if seen else None
    if last == digest:
        print(f"[forward_archive] stats {season}: unchanged since {max(seen)}, not written")
        return None
    day = day or _today()
    out = out_dir / f"{day}.csv.gz"
    with gzip.open(out, "wb", compresslevel=6) as fh:
        fh.write(body)
    seen[day] = digest
    index.write_text(json.dumps(seen, indent=1, sort_keys=True))
    print(f"[forward_archive] stats {season}: {len(df):,} rows -> {out}")
    return out


def archive_sheets(season: int, run=None, day: str | None = None) -> Path:
    """Copy the scored population, the sheet and its inputs, with a manifest saying which model
    produced them. Re-running the same day overwrites that day's folder."""
    run = run or config.run()
    day = day or _today()
    out = ARCHIVE / "sheets" / day
    out.mkdir(parents=True, exist_ok=True)
    files = {"all_scored.csv": run.buy_list_all, "final.csv": run.buy_list_final,
             f"snap{season}_long.csv": run.snap_long(season)}
    copied = {}
    for name, src in files.items():
        src = Path(src)
        if not src.exists():
            print(f"[forward_archive] WARN: {src} missing, not archived")
            continue
        with open(src, "rb") as fi, gzip.open(out / f"{name}.gz", "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo)
        copied[name] = {"source": str(src), "sha256": _sha256(src),
                        "modified": datetime.fromtimestamp(src.stat().st_mtime).isoformat()}
    models = {m: {"sha256": _sha256(run.models / m),
                  "modified": datetime.fromtimestamp((run.models / m).stat().st_mtime).isoformat()}
              for m in MODEL_FILES if (run.models / m).exists()}
    db = REPO_ROOT / "prospects_snapshot.db"
    manifest = {
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "season": season,
        "git_head": _git_head(),
        "files": copied,
        "models": models,
        "snapshot_db_modified": (datetime.fromtimestamp(db.stat().st_mtime).isoformat()
                                 if db.exists() else None),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[forward_archive] sheets: {len(copied)} files + manifest -> {out}")
    return out


def safe(fn, *a, **kw):
    """Run an archive step for a caller that must not fail because of it."""
    try:
        return fn(*a, **kw)
    except Exception as e:
        print(f"[forward_archive] WARN: {fn.__name__} failed: {type(e).__name__}: {e}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["stats", "sheets"])
    ap.add_argument("--season", type=int, default=datetime.now().year)
    ap.add_argument("--db", default=os.environ.get("PROSPECT_DB", str(REPO_ROOT / "prospects.db")))
    a = ap.parse_args()
    if a.what == "stats":
        archive_stats(Path(a.db), a.season)
    else:
        archive_sheets(a.season)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
