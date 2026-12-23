# results

Published evaluation reports, one folder per model version. Everything here is final; work in
progress stays in `runs/`, outside git.

| Version | Role | Report |
|---|---|---|
| **v3.5** | Published model, scores the buy list | [Report](v3.5/README.md) |
| v2.4 | Base layer inside v3.5 | [Report](v2.4/README.md) |

## Comparison

Average precision on the same held-out players and the same corrected labels. Higher is better.

| Event | Previous v3.5, 3 years | v3.5, 3 years | Previous v3.5, 6 years | v3.5, 6 years |
|---|---:|---:|---:|---:|
| MLB debut | 0.574 | **0.578** | 0.603 | **0.607** |
| Established MLB player | 0.291 | **0.321** | 0.383 | **0.410** |

The debut gain and the 6-year established gain are statistically significant (paired bootstrap).
"Previous v3.5" is the build that v3.5 replaced on 2026-11-04.

## Read these with care

- **v3.5 trains on every player**, so it has no held-out score. Its numbers come from `v3.pkl`, the
  same recipe trained without the held-out players.
- **Don't compare v2.4 with v3.5 directly.** The v2.4 report predates the 2026-11 label fix, so its
  established and star numbers count players who reached those milestones after 2021 as misses.
- **The buy rule held up in a blind test.** Trained only on what was known in 2019, the model would
  have listed 235 players at an average 74.9% chance of debuting within three years; 72.3% did. This
  is [one test year](v3.5/forward.md).
- **Other probabilities ran high in that test:** debut chances across all players by 1.15 times at 3
  years, and established and star chances for listed players by 1.2 to 1.9 times. Use them to rank
  players, not as exact odds.
- **Star or elite is a small sample:** 51 positive cases at 3 years and 187 at 6 years.

## Other results

- [Card-market findings](../research/card_market/README.md): which trades clear costs
- [Model experiments](../research/model_experiments/README.md): what was tried and what shipped
