# tools

Hand-run scripts. Run them from the repo root. Read a script's docstring first: some have no
`--help` and start writing files straight away. The leak audit is in [`evals/`](../evals/README.md).

`fetch_mlb_awards.py` and `fetch_mlb_people.py` download the MLB data behind the career labels.

## scouting/

| Script | Purpose |
|---|---|
| `scrape_fangraphs_board.py` | Scrape FanGraphs Board season snapshots |
| `fetch_fangraphs_board_browser.py` | Fetch the board through Chrome when Cloudflare blocks plain HTTP |
| `build_fg_crosswalk.py` | Map FanGraphs IDs to player IDs |
| `build_scouting_grades.py` | Build the point-in-time grades file |
| `build_scout_text_emb.py` | Embed scouting report text (tested, not adopted) |

## features/

| Script | Purpose |
|---|---|
| `fetch_transactions.py` | Cache MLB and MiLB transactions |
| `build_tx_features.py` | Transaction features |
| `build_award_features.py` | MiLB honours features |
| `build_org_features.py` | Parent-organization development features |
| `build_showcase_features.py` | Futures Game and winter-league features |
| `fetch_milb_splits.py`, `build_milb_split_features.py` | MiLB monthly and left/right splits, and the features from them |
| `fetch_fielding.py`, `fetch_park_factors.py` | Fielding lines and park factors |
| `build_skill_features.py`, `build_v3_extras.py` | v3.5's extra features; run in this order |
| `build_competition_features.py` | Depth at a prospect's position (tested, not in production) |
| `leak_check_extra.py` | Leak check for a new feature file |
| `build_twins.py` | Synthetic twin players (tested, not adopted) |

## history/

| Script | Purpose |
|---|---|
| `build_pre2005_ext.py` | Add pre-2005 draft classes and their MiLB seasons |
| `build_pre2005_context.py` | League-context percentiles for those seasons |
| `fetch_statscrew_gaps.py` | Fill pre-1993 league holes from StatsCrew |

## market/

| Script | Purpose |
|---|---|
| `check_ebay_auth.py` | Test eBay credentials |
| `check_ebay_quota.py` | Show API rate-limit usage |
| `fetch_prices.py` | Query eBay prices for a list of top players |
