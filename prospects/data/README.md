# prospects.data

Downloads and repairs the player database. [Data docs](../../docs/data/README.md) cover the databases,
sources and known defects.

| Path | Purpose |
|---|---|
| `pull.py` | Full historical download, also available as `prospects-pull` |
| `sources/` | One module per external source |
| `backfills/` | One-off scripts that repair or fill in existing rows |

Backfills write to a database. Read a script's docstring before running it.
