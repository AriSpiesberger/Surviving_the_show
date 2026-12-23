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
| In production since | 2026-11-04 (built as candidate `v3h`) |

## Components

Each event is a blend of calibrated models, equally weighted unless noted:

| Event | Components |
|---|---|
| MLB debut | `base`, `v3`, `nhaz` |
| Top-100 prospect | `base`, `haz` |
| Established MLB player | `base`, `v3`, `cond`, `haz`, `nhaz` (double weight) |
| Star or elite | `cond`, `haz`, `nhaz` |

- `base`: the [v2.5 base layer](../v2.4/README.md)
- `v3`: gradient boosting over player features and a transformer's reading of the season history
- `cond`: P(debut) times P(event given debut)
- `haz`: a year-by-year gradient-boosted hazard model
- `nhaz`: a year-by-year neural hazard model, averaged over three networks

Debut and established also use month-by-month and left/right split features. Debut alone adds
plate-discipline, batted-ball and defensive features.

## Files

Local only, in `runs/current/models/`:

| File | Contents |
|---|---|
| `v3.5.pkl`, `calibrators_v3.5.pkl` | Published model |
| `v3.pkl`, `calibrators_v3.pkl` | Held-out version |

## Build

[`build.sh`](build.sh) builds everything from scratch into `runs/v3h/`, without touching production.
It takes hours, skips finished steps on a re-run, and needs the databases and feature files:

```bash
python ops/when_resources_allow.py -- bash models/v3.5/build.sh
```

The [full retrain](../../docs/runbook.md#the-weekly-retrain) uses the same recipe.

## Limits

- Established and star probabilities ran 1.2 to 1.9 times too high for listed players in the
  [2019 blind test](../../results/v3.5/forward.md). Use them to rank players.
- That test covers one year, and its window includes 2020, which had no minor-league season.
