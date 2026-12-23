# results

Published evaluation reports, one folder per model version. Everything here is final; work in
progress stays in `runs/`, outside git.

| Version | Role | Report |
|---|---|---|
| **v3.5** | Published model, scores the buy list | [Report](v3.5/README.md) |
| v2.4 | Base layer inside v3.5 | [Report](v2.4/README.md) |

## Comparison

Average precision on the same held-out players. Higher is better.

| Event | v2.4, 3 years | v3.5, 3 years | v2.4, 6 years | v3.5, 6 years |
|---|---:|---:|---:|---:|
| MLB debut | 0.558 | **0.574** | 0.591 | **0.603** |
| Top-100 prospect | 0.521 | **0.527** | 0.487 | **0.496** |
| Established MLB player | 0.288 | **0.326** | 0.363 | **0.393** |
| Star or elite | 0.057 | **0.141** | 0.139 | **0.236** |
| Weighted (debut counts twice) | | | 0.434 | **0.466** |

## Read these with care

- **v3.5 trains on every player**, so it has no held-out score. Its numbers come from `v3.pkl`, the
  same recipe trained without the held-out players.
- **v3.5 calibration looks better than it is.** Its final calibrator was fitted on these same
  held-out players, so the reliability tables and calibration ratios are in-sample. Ranking metrics
  (AP, AUC) are not affected, because the calibrator keeps players in the same order.
- **Established and star labels stop at 2021.** Players who reached those milestones later count as
  misses. See [known gaps](../docs/data/known-gaps.md).
- **Star or elite is a small sample:** 44 positive cases at 3 years and 153 at 6 years.

## Other results

- [Card-market findings](../research/card_market/README.md): which trades clear costs
- [Model experiments](../research/model_experiments/README.md): what was tried and what shipped
