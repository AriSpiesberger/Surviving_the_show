# models

One page per model version: what it is, how it is built and where its files live. The code is in
[`prospects/model/`](../prospects/model/README.md).

| Version | Status | Card | Results |
|---|---|---|---|
| **v3.5** | Published, scores the buy list | [Card](v3.5/README.md) | [Report](../results/v3.5/README.md) |
| v2.4 / v2.5 | Base layer inside v3 / v3.5 | [Card](v2.4/README.md) | [Report](../results/v2.4/README.md) |

Trained weights are too large for git. A retrain writes them to `runs/current/models/`.

## Why versions come in pairs

Each recipe is trained twice:

| | Trained without held-out players | Trained on every player |
|---|---|---|
| Base layer | v2.4 | v2.5 |
| Final model | v3 | v3.5 |
| Used for | Honest metrics | Scoring the buy list |
