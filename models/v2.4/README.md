# v2.4 and v2.5

The base layer that v3 and v3.5 build on. v2.4 is trained without the held-out players; v2.5 is the
same recipe trained on everyone. [v2.4 results](../../results/v2.4/README.md).

| | |
|---|---|
| Stage 1 | A survival model per event gives each player a year-by-year hazard curve |
| Stage 2 | A 5-seed bag of XGBoost models combines those curves with raw features and the horizon |
| Calibration | One logistic map per event, fitted on cross-fitted training predictions |
| Code | `prospects/model/hazards/`, `prospects/model/joint2.py`, `prospects/model/train/exp_cdf_timing5.py` |

## Files

Local only, in `runs/current/models/`: `joint_xgb_v2.4.pkl`, `calibrators_v2.4.pkl`,
`joint_xgb_v2.5.pkl`, `calibrators_v2.5.pkl` and `hazards.pkl`.

## Build

Built by the [weekly retrain](../../docs/runbook.md#the-weekly-retrain). The full recipe and the
history of corrections are in the [stack](../../results/v2.4/stack.md) and
[notes](../../results/v2.4/notes.md) pages.
