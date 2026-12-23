# Runbook

## Scheduled jobs

`ops/run_job.ps1` runs each job. It loads `.env`, sets local paths and logs to
`logs/<job>_<date>.log`.

| Task | When | Module |
|---|---|---|
| `SurvivingShow_daily_data` | Daily 00:30 | `prospects.deploy.daily_data`: current-season stats |
| `SurvivingShow_weekly_score` | Monday 05:00 | `prospects.deploy.weekly_score --skip-retrain`: rescore with the current models, buy list |
| `SurvivingShow_daily_prices` | Daily 09:00 | `prospects.deploy.daily_prices`: eBay prices |
| `SurvivingShow_daily_digest` | Daily 10:00 | `prospects.deploy.alerts`: email digest |

```powershell
# Register or update all four tasks (safe to repeat)
powershell -ExecutionPolicy Bypass -File ops\register_tasks.ps1

# Inspect, pause, resume, or run one now
Get-ScheduledTask -TaskName 'SurvivingShow_*'
Disable-ScheduledTask -TaskName 'SurvivingShow_weekly_score'
Enable-ScheduledTask -TaskName 'SurvivingShow_weekly_score'
Start-ScheduledTask -TaskName 'SurvivingShow_daily_digest'
```

## The weekly retrain

The scheduled job skips retraining, because a full retrain takes longer than its time limit. Start one
by hand with `python -m prospects.deploy.weekly_score --season <year>`. It copies `prospects.db` over
`prospects_snapshot.db`, then runs:

1. Stage A: panel rebuild, landmark hazards and timing
2. Split, OOF folds, production hazards and the production joint model
3. v2.4 (held-out) and v2.5 (all players) joint layers
4. v3 held-out and v3.5 full builds with the production recipe (`PROD_SPEC`, `NHAZ_NETS` and the
   extra features in `prospects/deploy/v3_sidebyside.py`), recalibration on snaps from 2008 on,
   the evaluation sheet (`runs/current/evaluation_v3`, with the 2019 frozen-forward page attached)
   and thresholds. The extra-feature files in `reference/v3_extras/` are static: rebuild them
   (`tools/features/build_skill_features.py`, then `build_v3_extras.py`) when a new season's stats land
5. `evals/leak_audit.py`, which stops the run if any check fails
6. The v2.5 fallback sheet, then the published v3.5 sheet

The joint-layer step writes to `runs/experiments/exp_cdf_timing5/` and `promote_v22` reads from
there, so that folder is part of the live pipeline. Never delete it.

Run the leak audit by hand after any data refresh or feature change:

```bash
python evals/leak_audit.py
```

## Manual runs

Rebuild the buy list from existing artifacts with the published v3.5 model:

```bash
python -m prospects.deploy.weekly_score --season 2026 --skip-retrain --buylist-only
```

A bare `prospects.buylist.build` defaults to the older OOF bundle, not v3.5.

Run the whole pipeline, or part of it:

```bash
python -m prospects.refresh --dry-run        # print the plan
python -m prospects.refresh --from oof       # resume after a failure
python -m prospects.refresh --only buylist   # one step
```

## Testing a candidate

```bash
python -m prospects.refresh --tag cand --from split
```

Results land in `runs/cand/`. Compare `runs/cand/evaluation_v3/headline.json` with
`runs/current/evaluation_v3/headline.json`. To compare two bundles on identical rows, use
`evals/paired.py`.

A self-contained candidate build (every stage from the OOF folds to the sheet, resumable, isolated
in `runs/<tag>`, started behind the RAM gate):

```bash
python ops/when_resources_allow.py -- bash models/v3.5/build.sh
```

Before trusting a candidate's printed probabilities, run the frozen-forward test: the same recipe
trained with outcomes observed only through an origin season, scoring that season's snapshot like
the sheet, graded on what happened next.

```bash
python ops/when_resources_allow.py -- bash evals/build_frozen_forward.sh 2019
python -m evals.report --in-dir runs/<tag>/evaluation_v3 --forward-dir runs/ff2019/evaluation_forward
```

The report's calibration page tests the final calibrator out of sample; `reliability.csv` is the
cross-fit view, and `reliability_insample.csv` is shown only for contrast.

## Promoting a candidate

1. Back up the old run: `cp -rp runs/current runs/backups/current_pre_<name>_<date>`.
2. Copy the candidate's files over `runs/current`, leaving out its private database and its
   `scratch/done_*` markers. Files only the old run had (the Stage A bundles, buy-list history)
   stay.
3. The v3 bundles store their base model's path, and `evaluation_v3/headline.json` stores the
   model path. Both say `runs/<tag>/...`; repoint them to `runs/current/...` (the 2026-11-04
   promotion did this with a short pickle rewrite and `sed`).
4. If the recipe changed, update `PROD_SPEC` / `NHAZ_NETS` / the extras in
   `prospects/deploy/v3_sidebyside.py`. Otherwise Monday's retrain rebuilds the old recipe.
5. Run `python evals/leak_audit.py`, rebuild the sheet with
   `weekly_score --skip-retrain --buylist-only`, and check that it matches the candidate's.
6. Publish the final report to `results/` with `python -m evals.publish`, and update the
   [model card](../models/README.md).

## Data refreshes

```bash
python -m prospects.deploy.daily_data       # current-season stats into prospects.db
python -m prospects.data.pull --phase all   # full historical pull
```

Routine refreshes only need recent years. Do a full backfill only when columns or the schema
change.

## Moving files safely

Before moving or deleting anything, search for readers of that exact file, including paths built in
code. Experiment folders, `runs/current/scratch/` and pickled module paths are all read by
production. The [architecture page](model/architecture.md) lists the module constraints.
