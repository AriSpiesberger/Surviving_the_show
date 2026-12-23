# prospects.features

Turns a player's history into model inputs. Every feature uses only what was known at the snapshot
date. [More on the feature panel](../../docs/model/features.md).

| Path | Purpose |
|---|---|
| `scouting.py` | Main feature builder; owns the feature list |
| `windowed.py` | Features as of a chosen year |
| `grades.py` | FanGraphs and Trouble-With-The-Curve scouting grades |
| `advanced.py` | Sabermetric rates from raw counts |
| `percentiles.py` | Percentile ranks within a level and season |
| `depth.py` | Organization depth charts |
| `partial.py`, `prorate.py` | Handling of in-progress seasons |
| `pedigree_rules.py` | Which draft and bonus fields are safe to use |
| `selection.py` | Feature selection |
| `panel/` | Builds and caches the full training table |

After adding a feature, run `python evals/leak_audit.py`.
