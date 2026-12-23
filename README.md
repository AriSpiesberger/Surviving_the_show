# Surviving the Show

Predicts which minor-league baseball prospects will reach MLB milestones, then turns those
probabilities into a buy list for Bowman 1st Chrome autographs.

## The model

**v3.5** estimates the probability of four career events at every horizon from 1 to 10 years. Each
event is a blend of gradient-boosted, hazard and sequence-encoder components, trained on draft
classes from 1988 onward plus international signees.

Results for players the model never trained on, measured by average precision (AP; higher is
better), from [`results/v3.5`](results/v3.5/README.md):

| Event | AP at 3 years | AP at 6 years |
|---|---:|---:|
| MLB debut | 0.578 | 0.607 |
| Top-100 prospect | 0.538 | 0.503 |
| Established MLB player | 0.321 | 0.410 |
| Star or elite | 0.139 | 0.203 |

The buy list keeps players with at least a 60% chance of debuting within three years. To test that
rule, the whole pipeline was retrained using only what was known in 2019. It would have listed 235
players at an average 74.9% chance of debuting within three years, and 72.3% did. The established
and star probabilities ran too high in the same test, so treat those as rankings. The
[results page](results/README.md) has the details and caveats.

## Repository layout

| Folder | Contents |
|---|---|
| [`models/`](models/README.md) | A card per model version: what it is, how it is built |
| [`evals/`](evals/README.md) | Evaluation code: metrics, calibration, frozen-forward test, leak audit |
| [`results/`](results/README.md) | Published evaluation reports by version |
| [`prospects/`](prospects/README.md) | The Python package: data, features, model code, buy list, deployment |
| [`tools/`](tools) | Hand-run scripts for scraping and feature building |
| [`research/`](research) | Card-market backtests and retired model experiments |
| [`reference/`](reference) | Checked-in inputs: scouting boards, rankings, price snapshots |
| [`runs/`](runs) | Local model runs and trained weights, not in git |
| [`portfolio/`](portfolio) | Card holdings and alert state |
| [`ops/`](ops) | Windows Task Scheduler jobs |
| [`docs/`](docs) | Architecture, runbook and data notes |
| [`tests/`](tests) | pytest suite |

## Getting started

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
cp .env.example .env    # add eBay and SendGrid credentials
```

The databases and trained models are too large for git, so a fresh clone starts without them. Build
the database first, then train:

```bash
prospects-pull                      # download the full history (slow)
prospects-refresh --dry-run         # preview the full retrain
prospects-refresh                   # train, evaluate and build the buy list
```

If you already have the artifacts and a scored snapshot, rebuild only the buy list:

```bash
python -m prospects.deploy.weekly_score --season 2026 --skip-retrain --buylist-only
```

Use this rather than a bare `prospects.buylist.build`, which defaults to an older bundle. The sheet
is written to `runs/current/buy_lists/final.csv`.

## Documentation

- [Results](results/README.md): how each version performs
- [Architecture](docs/model/architecture.md): how the model works, stage by stage
- [Runbook](docs/runbook.md): retraining, promoting a run, scheduled jobs
- [Data](docs/data/README.md): sources, databases and known defects
- [Card-market findings](research/card_market/README.md): which trades clear costs
- [Model experiments](research/model_experiments/README.md): what was tried and what shipped
