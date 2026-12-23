# prospects.model

Training and scoring code. For what each version is, see the [model cards](../../models/README.md).

| Path | Purpose |
|---|---|
| `v3.py` | v3 / v3.5: builds, calibrates and scores the per-event blends |
| `joint2.py` | v2.4 / v2.5: scores the base layer and applies calibrators |
| `joint.py` | Event list, feature order and horizon constants shared by every layer |
| `calibration.py` | Calibrator classes |
| `thresholds.py` | Debut cutoffs by years in pro |
| `hazards/` | Year-by-year survival models |
| `pipelines/` | Multi-step training runs: `stage_a`, `oof` and `prod` |
| `train/` | One module per trained artifact |

## `exp_*` files in `train/`

These began as experiments and are now part of the production code:

| Module | Production role |
|---|---|
| `exp_cdf_timing5` | Trains the v2.4 / v2.5 base layer |
| `exp_cdf_timing`, `2`, `3`, `4` | Features and helpers used by `exp_cdf_timing5` |
| `exp_hazard_hp` | Named hazard settings for `hazards.py` |
| `exp_seq_c`, `exp_seq_d` | Sequence encoders |
| `exp_nhaz` | Neural hazard model |
| `exp_macro_bc`, `exp_walkforward2` | Feature sets and training helpers used by the modules above |

Retired experiments are in [`research/model_experiments`](../../research/model_experiments).

## Before moving a module

Saved models load by import path. Moving `v3`, `joint2`, `calibration` or `prospects.core.schema`
breaks every existing model file.
