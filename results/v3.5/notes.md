# Evaluation notes and corrections

**Corrections from the 2026-11-03 review.** An outside review of the code found six problems.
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
calibrator; the frozen-forward page supersedes it.
