# Stack

## Stack

| Layer | Model | Trained on |
|---|---|---|
| Hazards | `hazards.pkl`, per-fold `fold[0-5]_hazards.pkl` (`model/hazards/landmark.py`) | Discrete-time survival per event on landmark rows; per-fold OOF for stacking, val excluded. Slow-event censoring is outcome-independent (2026-11-03). |
| Joint layer | `joint_xgb_v2.4.pkl` (fit split) / `v2.5` (all players) (`model/joint2.py`) | Cumulative P(event by snap + h) for h = 1..10 from hazard curves + 160 raw panel features; monotone in h; HYip2 calibrators fit on cross-fitted predictions, snaps ≥ 2008. |
| v3 components | `v3.pkl` / `v3.5.pkl` (`model/v3.py`) | Per-event equal-weight blends of calibrated components: debut = base + v3 + nhaz; top-100 = base + haz; established = base + v3 + cond + haz + nhaz; star+ = cond + haz + nhaz. `haz` = annual-hazard GBM (no horizon constraint), `nhaz` = neural hazard net, `cond` = P(debut) × P(event given debut). Encoder logits are stacked out of fold. |
| Final calibrator | `PlattByH` inside `calibrators_v3*.pkl` (`v3 recalibrate`) | One monotone Platt per event and horizon, fitted on the held-out v3's validation predictions, snaps ≥ 2008. Tested out of sample on the calibration page. |
| Monotone step | `joint2.apply_calibrators_frame` | Calibrate every horizon, then a running max across h. Evaluation and the sheet use this same function. |

**Buy list (`buylist/build.py`).** Players whose own calibrated P(debut ≤ 3y) is at least 0.60, read
off the calibrated, monotone trajectory; ceiling events at h = 6; `time_to_debut` is the median of
the calibrated debut CDF. Universe: active, not yet in MLB, not a current top-100 pick, years in pro
≤ 3 for players aged 23+ (IFAs included).
