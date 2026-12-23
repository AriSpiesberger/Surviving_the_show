# Held-out validation — v3.5 (v3h recipe)

Metrics for `runs/current/models/v3.pkl`, scored on the 15% validation players excluded from every training stage (`model/train/make_split`, seed 42; drafted ≤ 2020 plus international signees whose first season is ≤ 2020). The published sheet is scored by v3.5, the same recipe refit on every player, so v3.5 has no held-out score of its own and this is its report card. AP at 3 years: TOP_100_PROSPECT 0.538, MLB_DEBUT 0.578, ESTABLISHED_MLB 0.321, STAR_PLUS_ELITE 0.139.

## Headline (ALL bucket, h=6, threshold = 0.60)

| Event | n | base% | AP | lift | AUC | spearman | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TOP_100_PROSPECT | 35144 | 1.10% | **0.503** | 45.7× | 0.971 | 0.170 | 0.752 | 0.227 | 0.349 |
| MLB_DEBUT | 35392 | 8.53% | **0.607** | 7.1× | 0.933 | 0.419 | 0.769 | 0.286 | 0.417 |
| ESTABLISHED_MLB | 35392 | 3.24% | **0.410** | 12.7× | 0.939 | 0.269 | 0.713 | 0.111 | 0.192 |
| STAR_PLUS_ELITE | 35392 | 0.53% | **0.203** | 38.3× | 0.953 | 0.114 | — | 0.000 | — |
| **weighted-AP** | | | **0.466** | | | | | | |

(MLB_DEBUT 2× weight, others 1×, per-event eligibility filters. Scores =
`xp_<event>_h6` vs realized-within-6y, on rows resolved at h=6.)

## Details

- [Evaluation notes and corrections](notes.md)
- [Stack](stack.md)
- [Calibration and reliability](reliability.md)
- [Frozen-forward test](forward.md)
- [Per-horizon trajectory](trajectory.md)
- [Per-bucket, per-yip and per-level metrics](slices.md)
- [Glossary and reproduction](reference.md)
