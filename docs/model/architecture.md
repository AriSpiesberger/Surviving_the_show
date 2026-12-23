# Architecture

Data moves through `prospects/` in this order, and [`evals/`](../../evals/README.md) scores the models:

```
data/ -> features/ -> model/ -> buylist/ -> deploy/
```

## Events

| Event | Definition |
|---|---|
| `TOP_100_PROSPECT` | Ever ranked in a Pipeline or Baseball America top 100 |
| `MLB_DEBUT` | Any MLB game |
| `ESTABLISHED_MLB` | 500+ career PA or 200+ career IP |
| `STAR_PLUS_ELITE` | An All-Star selection or major award |

Debut comes from the Chadwick register; established, All-Star and award labels are rebuilt from the
MLB Stats API (`data/backfills/outcomes_api.py`). Until 2026-11 they came from Lahman, which ends in
2021, so later outcomes counted as negatives.

Labels are right-censored, so each player snapshot and horizon is scored only once the outcome is
known. In the hazard labellers, a slow event's final observed year is censored for players too
early in their careers to reach it, whatever the outcome: censoring only the negatives would leave
an outcome-dependent risk set.

## The stack

**1. Landmark hazards** (`model/hazards/`). A discrete-time survival model per event. It produces a
per-year hazard curve for each player snapshot. The only monotone constraint is on the scouting FV
grade; nothing forces the hazard to rise or fall with the horizon.

**2. Joint XGBoost** (`model/joint.py`, `model/joint2.py`). Takes the hazard curves, raw panel
features and the horizon `h` as inputs, and returns the cumulative P(event by snapshot + h). It is
monotone in `h`. This layer is v2.4 when trained on the fit split and v2.5 when trained on all
players.

**3. v3 components** (`model/v3.py`). Each event is published as an equal-weight blend of calibrated
components:

| Event | Components |
|---|---|
| `MLB_DEBUT` | `base`, `v3`, `nhaz` |
| `TOP_100_PROSPECT` | `base`, `haz` |
| `ESTABLISHED_MLB` | `base`, `v3`, `cond`, `haz`, `nhaz` ×2 |
| `STAR_PLUS_ELITE` | `cond`, `haz`, `nhaz` |

- `base`: the joint XGBoost trajectory
- `v3`: a per-event GBM over panel features and sequence-encoder logits
- `cond`: v3 debut probability times P(event given debut)
- `haz`: a discrete-time hazard GBM. It predicts the annual hazard with no constraint on the
  horizon (until 2026-11-03 it reused the cumulative models' rising-with-h constraint, which is wrong
  for a hazard); the cumulative probability is 1 − ∏(1 − q) and rises by construction
- `nhaz`: a neural hazard network with a transformer trunk (three nets averaged; listed twice for
  established, which doubles its weight in the blend)

The `v3` and `haz` heads for debut and established also see the MiLB month-by-month and platoon
features (`reference/milb_splits`). The debut heads alone see the screened plate-discipline,
batted-ball and defensive features (`reference/v3_extras/features_v3g.csv`, columns in
`v3g_cols.txt`, built by `tools/features/build_skill_features.py` then `build_v3_extras.py`). The recipe lives in
`prospects/deploy/v3_sidebyside.py` (`PROD_SPEC`, `NHAZ_NETS`, `extra_args`).

The sequence encoder is a transformer over a player's season rows and rank tokens. Its output is
stacked honestly: training rows get logits from an encoder that never saw that player.

**4. Calibration** (`model/v3.py` `recalibrate`, `model/joint2.py`). Every component is calibrated on
cross-fitted predictions of the training rows. A final monotone Platt per event and horizon
(`PlattByH`) is then fitted on the held-out v3's validation predictions, snaps ≥ 2008 only, and
written into both calibrator files. Because it is fitted on the validation rows, evaluation tests it
out of sample (`evals/calibration_check.py`: cross-fit by player, and fitted on earlier cohorts
only). `joint2.apply_calibrators_frame` calibrates every horizon and takes a running max across h;
evaluation and the sheet both use it, so they print the same numbers.

**5. Buy list** (`buylist/build.py`). Keeps players whose own P(debut within 3 years) is at least
0.60, read off the calibrated trajectory, then joins market prices.

## Evaluation

| Test | What it measures | Where |
|---|---|---|
| Held-out validation | Ranking (AP, AUC) of `v3.pkl` on the 15% val players | `evals/run.py` → `evaluation_v3/` |
| Out-of-sample calibration | The final calibrator on rows it never saw (cross-fit by player; fitted ≤ 2014, scored later) | `evals/calibration_check.py` → `calibration_summary.csv`, `reliability.csv` |
| Frozen-forward | The whole calibrated pipeline trained blind after an origin season, scoring that season's snapshot like the sheet and graded on what happened next | `evals/build_frozen_forward.sh`, `evals/frozen_forward.py` |
| Paired comparison | Two bundles on identical rows with a player bootstrap | `evals/paired.py` |

`evals/report.py` renders all of it into the evaluation pages.

**Frozen-forward result, origin 2019** (`runs/ff2019`, v3h recipe). The sheet rule's 235 players
were printed at P(debut ≤ 3y) 0.749 and 72.3% debuted; debut ranking held (AP 0.634 at 3 years, AUC
0.95). Below the 0.60 cutoff debut probabilities ran 1.15× (3 years) to 1.24× (6 years) hot, and
for sheet players P(established) and P(star+) ran 1.2–1.9× hot. Within the validation era the
cross-fitted calibrator is at 1.00 for every event, so the gap is era drift: read the ceiling
columns as rankings.

## Held-out and full builds

| Bundle | Trained on | Used for |
|---|---|---|
| `v3.pkl` | Fit split (v2.4 base) | Metrics and thresholds |
| `v3.5.pkl` | All players (v2.5 base) | Scoring the published sheet |

v3.5 has no held-out score of its own, because it trains on every player. `v3.pkl` is its report
card.

## Production `exp_*` modules

Eleven modules in `model/train/` keep their experiment names because the retrain and `v3.py` import
them. The main ones are `exp_cdf_timing5` (the joint-layer build), `exp_seq_c` and `exp_seq_d` (the
encoders) and `exp_nhaz` (the neural hazard). Experiments that production does not use live in
[`research/model_experiments`](../../research/model_experiments).

## Runs

A run is one pass of the pipeline under a tag. `prospects.config.RunPaths` defines every artifact
path for a tag, and `runs/current/` is the live run. Set `--tag <name>` or `RUN_TAG=<name>` to write
to `runs/<name>/` instead.

Pickled bundles reference `prospects.model.{v3,joint2,calibration}` and `prospects.core.schema`, so
moving those modules breaks loading existing models.
