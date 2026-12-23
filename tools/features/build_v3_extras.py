"""The production v3 extra-feature file (2026-11-02; production since 2026-11-04).

Joins the MiLB month/platoon columns the v3 debut and established heads use
(prospects.deploy.v3_sidebyside.CUR_COLS) with the screened skill features (pd_ / bb_ / df_).
Missing skill values get a value that carries no presence signal: pd_ and bb_ are within-cell
percentiles, so 0.5; df_ get the column median.

    python tools/features/build_skill_features.py   # -> reference/skill/features_screen.csv
    python tools/features/build_v3_extras.py        # -> reference/v3_extras/features_v3g.csv + v3g_cols.txt

Rerun both when a new season's stats land; the weekly retrain reads these files as they are.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from prospects.deploy.v3_sidebyside import CUR_COLS  # noqa: E402

KEY = ["player_id", "snap_year"]


def main():
    m = pd.read_csv(ROOT / "reference/milb_splits/features.csv", usecols=KEY + list(CUR_COLS))
    s = pd.read_csv(ROOT / "reference/skill/features_screen.csv")
    win = [c for c in s.columns if c[:3] in ("pd_", "bb_", "df_")]
    s = s[KEY + win]
    f = m.merge(s, on=KEY, how="outer")
    for c in win:
        f[c] = f[c].fillna(0.5 if c[:3] in ("pd_", "bb_") else s[c].median())
    out = ROOT / "reference/v3_extras"
    out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out / "features_v3g.csv", index=False)
    (out / "v3g_cols.txt").write_text("\n".join(win) + "\n")
    print(f.shape, len(win))


if __name__ == "__main__":
    main()
