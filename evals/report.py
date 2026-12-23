"""Regenerate the evaluation report (README.md + detail pages) from the CSVs in an evaluation dir.

Static prose is templated here; every TABLE is rebuilt from the latest CSVs (per_bucket / per_yip /
per_level / per_horizon / reliability / calibration_summary, and the frozen-forward files when a
forward dir is given) + headline.json, so the pages never drift from the numbers.

    python -m evals.report                                   # runs/current/evaluation_v3
    python -m evals.report --in-dir runs/v3h/evaluation_v3 \\
        --forward-dir runs/ff2019/evaluation_forward
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from prospects import config
_RUN = config.run()
EV = _RUN.root / "evaluation_v3"

EVENTS = ["TOP_100_PROSPECT", "MLB_DEBUT", "ESTABLISHED_MLB", "STAR_PLUS_ELITE"]
BUCKET_ORDER = ["ALL", "R1", "R2-R3", "R4-R10", "R10+", "IFA"]
LEVEL_ORDER = ["ALL", "RK", "A-", "A", "A+", "AA", "AAA", "NONE"]
COLS = "| {grp} | {n} | {pos} | {base:.2f}% | {auc} | {ap} | {lift} | {sp} | {prec} | {rec} | {f1} | {tp} | {fp} | {fn} |"
HDR = ("| {g} | n | pos | base% | AUC | AP | AP_lift | spearman | precision "
       "| recall | F1 | TP | FP | FN |\n"
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
SCHEMES = {"crossfit": "cross-fit by player (out of sample)",
           "temporal": "fitted on snaps ≤ 2014, scored on later snaps",
           "insample": "production calibrator on its own fitting rows (not a test)",
           "raw": "before the final calibrator"}


def _row(r, grp):
    empty = int(r["pos"]) == 0
    f3 = lambda v: "—" if (empty or pd.isna(v)) else f"{v:.3f}"
    return COLS.format(
        grp=grp, n=int(r["n"]), pos=int(r["pos"]), base=r["base_rate"] * 100,
        auc=f3(r["auc"]), ap=f3(r["ap"]),
        lift="—" if empty or pd.isna(r["ap_lift"]) else f"{r['ap_lift']:.1f}×",
        sp=f3(r["spearman_rho"]),
        prec=f"{r['precision']:.3f}" if int(r["predicted_positives"]) > 0 else "—",
        rec="—" if empty else f"{r['recall']:.3f}",
        f1="—" if (empty or pd.isna(r["f1"]) or r["f1"] == 0) else f"{r['f1']:.3f}",
        tp=int(r["tp"]), fp=int(r["fp"]), fn=int(r["fn"]))


def _section(df, group_col, order, label):
    out = []
    for ev in EVENTS:
        sub = df[df.event == ev]
        rows = []
        keys = order if order else sorted(sub[group_col].unique())
        for k in keys:
            cell = sub[sub[group_col] == k]
            if not cell.empty:
                rows.append(_row(cell.iloc[0], str(k)))
        if rows:
            out.append(f"\n#### {ev}\n\n{HDR.format(g=label)}\n" + "\n".join(rows))
    return "\n".join(out)


def _bucket_table(sub):
    rows = ["| predicted | n | avg pred | actual | diff |", "|---|---:|---:|---:|---:|"]
    for _, r in sub.iterrows():
        rows.append(f"| {r['bucket']} | {int(r['n']):,} | {r['avg_pred']*100:.1f}% | "
                    f"{r['actual']*100:.1f}% | {r['diff']*100:+.1f}% |")
    return "\n".join(rows)


def _reliability(df):
    """Probability-bucket tables: a sheet probability is trustworthy iff its bucket's realized
    rate matches it."""
    if df is None or df.empty:
        return "\n(reliability.csv missing — rerun evaluation.run)"
    out = []
    for ev in EVENTS:
        for h in sorted(df[df.event == ev]["h"].unique()):
            sub = df[(df.event == ev) & (df.h == h)]
            if not sub.empty:
                out.append(f"\n#### {ev} — P(within {int(h)}y)\n\n" + _bucket_table(sub))
    return "\n".join(out)


def _calibration_summary(df):
    """Per event and horizon: each calibration scheme's ratio, intercept, slope, ECE, Brier."""
    if df is None or df.empty:
        return "\n(calibration_summary.csv missing — rerun evaluation.run with a recalibrated bundle)"
    hdr = ("| scheme | h | n | pos | mean pred | observed | pred ÷ obs | intercept | slope | ECE | Brier |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out = []
    for ev in EVENTS:
        sub = df[(df.event == ev) & (df.h.isin([1, 3, 6]))]
        if sub.empty:
            continue
        rows = [hdr]
        for sc in SCHEMES:
            for _, r in sub[sub.scheme == sc].sort_values("h").iterrows():
                rows.append(f"| {sc} | {int(r['h'])} | {int(r['n']):,} | {int(r['pos']):,} | "
                            f"{r['mean_pred']*100:.2f}% | {r['obs']*100:.2f}% | {r['ratio']:.2f} | "
                            f"{r['intercept']:+.2f} | {r['slope']:.2f} | {r['ece']:.4f} | {r['brier']:.4f} |")
        out.append(f"\n#### {ev}\n\n" + "\n".join(rows))
    return "\n".join(out)


def _per_horizon(df):
    """Trajectory-quality table: AP/AUC/Brier/calibration by event x horizon h,
    each row evaluated on the slice resolved at that h (years_fwd >= h)."""
    hdr = ("| h | n | pos | base% | AUC | AP | AP_lift | Brier | calib |\n"
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out = []
    for ev in EVENTS:
        sub = df[df.event == ev].sort_values("horizon")
        if sub.empty:
            continue
        rows = [hdr]
        for _, r in sub.iterrows():
            calib = "—" if pd.isna(r["calib_ratio"]) else f"{r['calib_ratio']:.2f}"
            rows.append(
                f"| {int(r['horizon'])} | {int(r['n'])} | {int(r['pos'])} | "
                f"{r['base_rate']*100:.2f}% | {r['auc']:.3f} | {r['ap']:.3f} | "
                f"{r['ap_lift']:.1f}× | {r['brier']:.4f} | {calib} |")
        out.append(f"\n#### {ev}\n\n" + "\n".join(rows))
    return "\n".join(out)


def _forward(fdir):
    """The frozen-forward pages: the whole calibrated pipeline trained blind to later outcomes,
    graded on what happened after the origin season."""
    if fdir is None or not (fdir / "forward_summary.csv").exists():
        return ("\nNo frozen-forward run attached. Build one with `evals/build_frozen_forward.sh <origin>` "
                "and pass `--forward-dir runs/ff<origin>/evaluation_forward`.")
    s = pd.read_csv(fdir / "forward_summary.csv")
    b = pd.read_csv(fdir / "forward_reliability.csv") if (fdir / "forward_reliability.csv").exists() else None
    head = json.loads((fdir / "forward_headline.json").read_text())
    o = head["origin"]
    lines = [f"Origin **{o}**: every stage trained with outcomes observed through {o} only, then the {o} "
             f"snapshot scored exactly as the sheet scores today's ({head.get('n_scored', 0):,} players). "
             "Graded against what happened through 2025."]
    if head.get("n_sheet") is not None:
        lines.append(f"\nThe sheet the frozen pipeline would have published in {o} (P(debut ≤ 3y) ≥ 0.60): "
                     f"**{head['n_sheet']} players**, mean printed P(debut ≤ 3y) "
                     f"**{head['sheet_mean_p_debut_3y']:.3f}**, realized **{head['sheet_debut_3y_rate']:.3f}**.")
    hdr = ("| population | h | n | pos | AP | AUC | mean pred | observed | pred ÷ obs | intercept | slope | ECE |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ev in EVENTS:
        sub = s[s.event == ev].sort_values(["population", "h"])
        if sub.empty:
            continue
        rows = [hdr]
        for _, r in sub.iterrows():
            f = lambda v, k=3: "—" if pd.isna(v) else f"{v:.{k}f}"
            rows.append(f"| {r['population']} | {int(r['h'])} | {int(r['n']):,} | {int(r['pos']):,} | "
                        f"{f(r['ap'])} | {f(r['auc'])} | {r['mean_pred']*100:.1f}% | {r['obs']*100:.1f}% | "
                        f"{f(r['ratio'], 2)} | {f(r['intercept'], 2)} | {f(r['slope'], 2)} | {r['ece']:.4f} |")
        lines.append(f"\n#### {ev}\n\n" + "\n".join(rows))
    if b is not None and not b.empty:
        lines.append("\n### Reliability, all players scored at the origin")
        for ev in EVENTS:
            for h in (3, 6):
                sub = b[(b.population == "all") & (b.event == ev) & (b.h == h)]
                if not sub.empty:
                    lines.append(f"\n#### {ev} — P(within {h}y)\n\n" + _bucket_table(sub))
    return "\n".join(lines)


# Detail pages beside the README: file -> (page title, the report's H2 sections it holds).
PAGES = {
    "notes.md": ("Evaluation notes and corrections", None),
    "stack.md": ("Stack", ["Stack"]),
    "reliability.md": ("Calibration and reliability", ["Calibration"]),
    "forward.md": ("Frozen-forward test", ["Frozen-forward"]),
    "trajectory.md": ("Per-horizon trajectory", ["Per-horizon"]),
    "slices.md": ("Per-bucket, per-yip and per-level metrics", ["Per-bucket", "Per-yip", "Per-level"]),
    "reference.md": ("Glossary and reproduction", ["Statistics glossary", "Reproducing"]),
}


def _write_pages(md: str, out: Path) -> None:
    """Split the rendered report: a short README (headline + index) and one page per topic."""
    head, *rest = re.split(r"(?m)^(?=## )", md)
    sections = {s.split("\n", 1)[0][3:]: s.rstrip() + "\n" for s in rest}
    title, intro, *notes = head.strip().split("\n\n")

    def pick(prefix):
        return next(s for name, s in sections.items() if name.startswith(prefix))

    index = "\n".join(f"- [{page}]({name})" for name, (page, _) in PAGES.items())
    out.write_text(f"{title}\n\n{intro}\n\n{pick('Headline')}\n## Details\n\n{index}\n", encoding="utf-8")
    for name, (page, wanted) in PAGES.items():
        body = "\n\n".join(notes) + "\n" if wanted is None else "\n".join(pick(w) for w in wanted)
        (out.parent / name).write_text(f"# {page}\n\n{body}", encoding="utf-8")


NOTES = """**Corrections from the 2026-11-03 review.** An outside review of the code found six problems.
All six were confirmed and fixed; the numbers on these pages come from the rebuilt pipeline.

1. *Established / star labels stopped in 2021.* They were built from Lahman, which ends in 2021,
   while follow-up was treated as observed through 2025, so 2022–25 outcomes counted as negatives
   (Witt, Henderson, Carroll were "never established"). Labels are now rebuilt from the MLB Stats
   API with the same rules (`data/backfills/outcomes_api.py`; 757 established and 190 first
   All-Star outcomes gained, 98.9% agreement with Lahman on 2006–21). Debut was never affected.
2. *Outcome-dependent risk sets for slow events.* For established, All-Star and award events, the
   hazard labellers (`hazards/landmark.py`, `hazards/survival.py`) dropped final-observed-year
   negatives for players too early in their careers but kept the positives. That cell is now
   censored whatever the outcome.
3. *Annual hazards forced to rise with horizon.* The `haz` component's GBM reused the
   cumulative-probability models' +1 constraint on the horizon. Only cumulative probabilities must
   rise; the annual hazard is now unconstrained, and the cumulative curve is monotone through
   1 − ∏(1 − q).
4. *Final calibrator fitted and evaluated on the same rows.* The last Platt step is fitted on the
   held-out validation rows, so the old reliability tables were in-sample. Evaluation now tests it
   out of sample (cross-fit by player, and fitted on earlier cohorts only), and it is now fitted on
   2008+ snaps like every other calibrator: fitted on every era it had run 5–16% hot on 2008+ snaps.
5. *The buy list skipped the monotone step.* Evaluation calibrated the whole trajectory and took a
   running maximum across horizons; the sheet calibrated each horizon separately. The sheet now
   reads the same trajectory. (No published row had crossed horizons; 6-year values moved ≤ 0.002.)
6. *`walkforward.csv` was not a walk-forward test.* It was the per-years-in-pro table under another
   name and is no longer written. The real test is the frozen-forward build on the forward page.

**What the frozen-forward test showed (origin 2019, 2026-11-03).** Trained with nothing observed
after 2019 and graded on 2020–25:

- *The buy rule holds.* The 235 players the frozen pipeline would have listed in 2019 were printed
  at P(debut ≤ 3y) 0.749 and 72.3% debuted (ratio 1.03; 1.01–1.05 at 3–6 years). Debut buckets at
  60% and above match within ±5 points.
- *Ranking holds on a later cohort.* Debut AP 0.634 / 0.632 at 3 / 6 years (AUC 0.95 / 0.92), at
  least as good as the held-out validation, and similar for new entrants (0.641 / 0.621).
- *Levels below the cutoff run hot.* Across everyone scored, debut is 1.15× / 1.24× predicted over
  observed at 3 / 6 years and 1.5× at 1 year (2020 had no MiLB season); the 20–50% buckets read
  5–13 points high. Top-100 runs 1.3–1.7× hot, star+ 1.4× at 6 years.
- *Ceiling events are hot on the sheet.* For sheet players, P(established) runs 1.2–1.7× and star+
  1.2–1.9× hot. Treat those columns as rankings, not rates.

Within the validation era, the out-of-sample calibration is close to perfect; the gap is era drift.
One origin is one draw, and 2020 sits inside its window.

**SPLIT-LEAK CORRECTION (2026-09-05).** `val_pids.txt` regenerated on Sep 1 while `stage_partition`
reused older fold lists, so 90% of "held-out" val players were inside training for every
evaluation Sep 1–5. `stage_partition` now hard-verifies zero val overlap.

**LABEL-LEAK CORRECTION (2026-09-17).** `scout_servicetime` (service time as of the scrape date,
stamped on every past season) and signing-bonus *presence* (on file for 9% of never-debuted
2005–16 draftees vs 60% of debuted) leaked the debut label and were cut; debut AP at 3 years fell
0.593 → 0.525. The rule since: a field is usable only where its coverage does not depend on the
outcome. `evals/leak_audit.py` re-runs the model-free checks and gates the weekly sheet.

**Later leak findings.** MLB API height/weight are current listings, not dated (debuted players
average 209 lb vs 188), so `bio_` features are banned (2026-11-02). Season positions come from that
season's fielding, never `season_stats.primary_position`, which is the position at pull time.

**Older era-shift bound (2026-09-19, `exp_walkforward_h`).** Training on everything known at origin
Y and scoring the entry-(Y, Y+6] cohort at Y+6: AP 0.634 / 0.645 at the 2016 / 2012 origins with
levels ~1.2× hot, and the 2020 snapshot (no MiLB season) under-predicted 3–4× by every model.
That harness predates the label and censoring fixes and did not include the v3 layer or the final
calibrator; the frozen-forward page supersedes it."""


def main():
    global EV
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=str(EV), help="Directory of per_* CSVs + headline.json to render.")
    ap.add_argument("--out", default=None, help="Output README path (default: <in-dir>/README.md).")
    ap.add_argument("--forward-dir", default=None, help="frozen-forward output (forward_summary.csv etc.)")
    ap.add_argument("--tag", default=None, help="Convenience: render runs/<tag>/evaluation_v3.")
    ap.add_argument("--label", default=None, help="model name for the title (default from headline.json)")
    args = ap.parse_args()
    if args.tag and args.in_dir == str(EV):
        args.in_dir = str(config.run(args.tag).root / "evaluation_v3")
    EV = Path(args.in_dir)
    out = Path(args.out) if args.out else EV / "README.md"
    fdir = Path(args.forward_dir) if args.forward_dir else None

    read = lambda n: pd.read_csv(EV / n) if (EV / n).exists() else None
    reliability, calsum = read("reliability.csv"), read("calibration_summary.csv")
    bucket, yip, level = read("per_bucket_validation.csv"), read("per_yip_validation.csv"), read("per_level_validation.csv")
    horizon = read("per_horizon.csv")
    head = json.loads((EV / "headline.json").read_text())
    H = int(head.get("eval_horizon", 6))
    model = Path(str(head.get("model", "v3.pkl")).replace("\\", "/"))
    label = args.label or model.stem
    is_v3 = model.stem.startswith("v3")
    oos = calsum is not None and not calsum.empty

    hl = ["| Event | n | base% | AP | lift | AUC | spearman | precision | recall | F1 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ev in EVENTS:
        r = bucket[(bucket.event == ev) & (bucket.bucket == "ALL")].iloc[0]
        prec = f"{r['precision']:.3f}" if int(r["predicted_positives"]) > 0 else "—"
        f1 = "—" if (pd.isna(r["f1"]) or r["f1"] == 0) else f"{r['f1']:.3f}"
        hl.append(f"| {ev} | {int(r['n'])} | {r['base_rate']*100:.2f}% | "
                  f"**{r['ap']:.3f}** | {r['ap_lift']:.1f}× | {r['auc']:.3f} | "
                  f"{r['spearman_rho']:.3f} | {prec} | {r['recall']:.3f} | {f1} |")
    hl.append(f"| **weighted-AP** | | | **{head['weighted_ap']:.3f}** | | | | | | |")
    h3 = horizon[horizon.horizon == 3].set_index("event")["ap"] if horizon is not None else {}
    ap3 = ", ".join(f"{ev} {h3[ev]:.3f}" for ev in EVENTS if ev in h3)

    if is_v3:
        intro = (f"Metrics for `{model.as_posix()}`, scored on the 15% validation players excluded from "
                 "every training stage (`model/train/make_split`, seed 42; drafted ≤ 2020 plus "
                 "international signees whose first season is ≤ 2020). The published sheet is scored by "
                 "v3.5, the same recipe refit on every player, so v3.5 has no held-out score of its own "
                 "and this is its report card.")
        stack = """| Layer | Model | Trained on |
|---|---|---|
| Hazards | `hazards.pkl`, per-fold `fold[0-5]_hazards.pkl` (`model/hazards/landmark.py`) | Discrete-time survival per event on landmark rows; per-fold OOF for stacking, val excluded. Slow-event censoring is outcome-independent (2026-11-03). |
| Joint layer | `joint_xgb_v2.4.pkl` (fit split) / `v2.5` (all players) (`model/joint2.py`) | Cumulative P(event by snap + h) for h = 1..10 from hazard curves + 160 raw panel features; monotone in h; HYip2 calibrators fit on cross-fitted predictions, snaps ≥ 2008. |
| v3 components | `v3.pkl` / `v3.5.pkl` (`model/v3.py`) | Per-event equal-weight blends of calibrated components: debut = base + v3 + nhaz; top-100 = base + haz; established = base + v3 + cond + haz + nhaz; star+ = cond + haz + nhaz. `haz` = annual-hazard GBM (no horizon constraint), `nhaz` = neural hazard net, `cond` = P(debut) × P(event given debut). Encoder logits are stacked out of fold. |
| Final calibrator | `PlattByH` inside `calibrators_v3*.pkl` (`v3 recalibrate`) | One monotone Platt per event and horizon, fitted on the held-out v3's validation predictions, snaps ≥ 2008. Tested out of sample on the calibration page. |
| Monotone step | `joint2.apply_calibrators_frame` | Calibrate every horizon, then a running max across h. Evaluation and the sheet use this same function. |

**Buy list (`buylist/build.py`).** Players whose own calibrated P(debut ≤ 3y) is at least 0.60, read
off the calibrated, monotone trajectory; ceiling events at h = 6; `time_to_debut` is the median of
the calibrated debut CDF. Universe: active, not yet in MLB, not a current top-100 pick, years in pro
≤ 3 for players aged 23+ (IFAs included)."""
    else:
        intro = (f"Metrics for the base stack `{model.as_posix()}` (hazards + joint layer), scored on the 15% "
                 "validation players. The published sheet blends this stack with further components; see "
                 "[`../v3.5`](../v3.5).")
        stack = ("The base stack: landmark hazards (`model/hazards/landmark.py`) feeding the joint layer "
                 "(`model/joint2.py`), calibrated by HYip2 maps fitted on cross-fitted predictions, snaps ≥ 2008.")

    rel_note = ("Each table below scores calibrated probabilities the final calibrator never saw: it is "
                "refitted five times by player fold and every row is calibrated by a fit that excluded "
                "its player. `reliability_insample.csv` keeps the old in-sample view for contrast only."
                if oos else "These buckets use the production calibrators on validation rows.")
    md = f"""# Held-out validation — {label}

{intro} AP at 3 years: {ap3}.

{NOTES}

## Stack

{stack}

## Headline (ALL bucket, h={H}, threshold = 0.60)

{chr(10).join(hl)}

(MLB_DEBUT 2× weight, others 1×, per-event eligibility filters. Scores =
`xp_<event>_h{H}` vs realized-within-{H}y, on rows resolved at h={H}.)

## Calibration — out of sample

The final calibrator is fitted on the validation rows, so it is tested on rows it did not see, four
ways: {"; ".join(f"`{k}` = {v}" for k, v in SCHEMES.items())}. Calibration intercept and slope come
from a logistic regression of the outcome on logit p (ideal 0 and 1); ECE is the bucket-weighted
gap between printed and realized rates. Slice: snaps ≥ 2008, rows resolved at h.
{_calibration_summary(calsum)}

### Reliability buckets (cross-fit calibrator, 2008+ snaps)

{rel_note} `diff` ≈ 0 means calibrated; positive means the printed number is a floor.
{_reliability(reliability)}

## Frozen-forward test
{_forward(fdir)}

## Per-horizon trajectory (h=1..10, resolved at each h)
{_per_horizon(horizon)}

## Per-bucket (h={H}, threshold = 0.60)
{_section(bucket, "bucket", BUCKET_ORDER, "bucket")}

## Per-yip (h={H}, threshold = 0.60)
{_section(yip, "snap_offset", list(range(11)), "yip")}

## Per-level (h={H}, threshold = 0.60)
{_section(level, "cur_level", LEVEL_ORDER, "level")}

## Statistics glossary

| Metric | Meaning |
|---|---|
| `ap` | Average Precision = AU-PR. Headline rare-event metric. |
| `ap_lift` | `ap / base_rate` — how many × random the ranking is. |
| `auc` | Area under ROC. Insensitive to class imbalance. |
| `brier` | Mean squared error of the probability. Lower = better calibrated. |
| `calib`, pred ÷ obs | Mean-predicted ÷ observed rate. 1.0 = calibrated in the large. |
| intercept, slope | Logistic recalibration of the outcome on logit p. 0 and 1 = calibrated; slope < 1 = too extreme. |
| ECE | Expected calibration error over the probability buckets. |
| `spearman_rho` | Rank correlation between score and realized 0/1. |
| `precision/recall/f1` | At threshold 0.60. `—` = undefined (no predicted positives / no positives). |
| `bucket` | Draft pedigree: R1, R2-R3, R4-R10, R10+ (rounds 11+), IFA. |
| `snap_offset` (yip) | Years since entry. |
| `cur_level` | Player's level at snapshot: RK/A-/A/A+/AA/AAA/NONE. |

## Reproducing

```bash
# candidate build: every stage from the OOF folds to the sheet, isolated in runs/<tag>
bash models/v3.5/build.sh
# frozen-forward test: the same recipe trained blind after <origin>, graded on what happened next
bash evals/build_frozen_forward.sh 2019
# validation tables (incl. the out-of-sample calibration check) and this report
python -m evals.run --xgb runs/<tag>/models/v3.pkl \\
    --calibrators runs/<tag>/models/calibrators_v3.pkl --threshold 0.6 --out-dir runs/<tag>/evaluation_v3
python -m evals.report --in-dir runs/<tag>/evaluation_v3 \\
    --forward-dir runs/ff2019/evaluation_forward
```
"""
    _write_pages(md, out)
    print(f"Wrote {out} + {len(PAGES)} detail pages ({len(md):,} chars)")
    print(f"weighted-AP = {head['weighted_ap']:.4f}")


if __name__ == "__main__":
    main()
