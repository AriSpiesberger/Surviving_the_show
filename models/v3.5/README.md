# v3.5

The published model. For each player it estimates the probability of four career events within 1 to
10 years. [Results](../../results/v3.5/README.md).

| | |
|---|---|
| Predicts | MLB debut, top-100 ranking, established MLB player, star or elite |
| Trained on | Draft classes from 1988 onward plus international signees |
| Used for | The buy list: players with P(debut within 3 years) of at least 60% |
| Code | `prospects/model/v3.py` |
| Held-out version | `v3.pkl`, the same recipe without the held-out players |

## Components

Each event is an equal-weight blend of calibrated models:

| Event | Components |
|---|---|
| MLB debut | `base`, `v3`, `nhaz` |
| Top-100 prospect | `base`, `haz` |
| Established MLB player | `base`, `v3`, `cond`, `haz` |
| Star or elite | `cond`, `haz` |

- `base`: the [v2.5 base layer](../v2.4/README.md)
- `v3`: gradient boosting over player features and a transformer's reading of the season history
- `cond`: P(debut) times P(event given debut)
- `haz`: a year-by-year gradient-boosted hazard model
- `nhaz`: a year-by-year neural hazard model

## Files

Local only, in `runs/current/models/`:

| File | Contents |
|---|---|
| `v3.5.pkl`, `calibrators_v3.5.pkl` | Published model |
| `v3.pkl`, `calibrators_v3.pkl` | Held-out version |

## Build

The [weekly retrain](../../docs/runbook.md#the-weekly-retrain) builds every version in order. To
rebuild only v3 and v3.5 on top of an existing base layer:

```bash
python -m prospects.deploy.v3_sidebyside
```

## Limits

- Established and star labels stop at 2021, so later stars were training negatives.
- Calibration was fitted on the held-out players, so reported calibration is in-sample.
