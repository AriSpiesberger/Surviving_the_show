# Glossary and reproduction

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
python -m evals.run --xgb runs/<tag>/models/v3.pkl \
    --calibrators runs/<tag>/models/calibrators_v3.pkl --threshold 0.6 --out-dir runs/<tag>/evaluation_v3
python -m evals.report --in-dir runs/<tag>/evaluation_v3 \
    --forward-dir runs/ff2019/evaluation_forward
```
