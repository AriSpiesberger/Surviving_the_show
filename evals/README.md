# evals

Code that measures the models. The published numbers are in [`results/`](../results/README.md).

| Module | Question it answers |
|---|---|
| `run.py` | How well does a model rank and calibrate on held-out players? Writes the metric tables |
| `calibration_check.py` | Do printed probabilities match reality for players the calibrator never saw? |
| `frozen_forward.py` | Would the model have worked in the past? Grades a pipeline trained blind after a chosen season |
| `build_frozen_forward.sh` | Trains that blind pipeline |
| `report.py` | Turns the metric tables into readable pages |
| `paired.py` | Is model A better than model B on identical players? Uses a paired bootstrap |
| `leak_audit.py` | Does any feature or promoted model leak the outcome? The weekly retrain stops if it fails |
| `publish.py` | Copies a finished report from `runs/` into `results/` |

## Evaluate a model

Run from the repo root. The models and data are local, so a fresh clone has to train first.

```bash
python -m evals.run --xgb runs/current/models/v3.pkl \
    --calibrators runs/current/models/calibrators_v3.pkl --threshold 0.6 \
    --out-dir runs/current/evaluation_v3
python -m evals.report
python evals/leak_audit.py
```

Evaluations write to `runs/`, which git ignores. When a report is final, publish it:

```bash
python -m evals.publish --version v3.5
```

## How models are scored

- **Held-out players.** 15% of players are kept out of training entirely, split by player.
- **Resolved outcomes only.** A prediction for *h* years ahead is scored only once *h* years have passed.
- **Average precision (AP)** is the main metric because the events are rare. Weighted AP counts the
  debut twice.
