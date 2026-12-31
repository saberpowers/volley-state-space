# Volley State Space

A Bayesian state-space model for predicting volleyball match outcomes.

> **Under construction.** This README describes the planned workflow. The commands and weekly predictions are not yet available.

## Weekly predictions

Predictions for all upcoming matches are updated weekly and published as GitHub releases. Each release includes three CSV files.

- `match.csv` — The match results and schedule used to fit the model and generate predictions.
- `prediction_match.csv` — Match outcome predictions.
- `prediction_set.csv` — Set outcome predictions.

Both prediction files begin with the first six columns of [`match.csv`](#using-your-own-data) (`match_id`, `season`, `date`, `home`, `away`, `is_neutral_site`). All predictions are averaged across posterior draws.

### Match predictions

`prediction_match.csv` contains one row per upcoming match, sorted by `date` and `match_id`. Match scores are reported from the home team's perspective.

| Column | Description |
|---|---|
| `home_win_prob` | Probability of a home win |
| `away_win_prob` | Probability of an away win |
| `prob_3_0` | Probability of a 3–0 result |
| `prob_3_1` | Probability of a 3–1 result |
| `prob_3_2` | Probability of a 3–2 result |
| `prob_2_3` | Probability of a 2–3 result |
| `prob_1_3` | Probability of a 1–3 result |
| `prob_0_3` | Probability of a 0–3 result |

### Set predictions

`prediction_set.csv` contains two rows per upcoming match, sorted by `date`, `match_id`, and `target_score` (descending). Each set is considered in isolation, assuming a two-point margin of victory and an equal probability of either team serving first.

| Column | Description |
|---|---|
| `target_score` | Target score (25 or 15) |
| `home_win_prob` | Probability of a home team set win |
| `away_win_prob` | Probability of an away team set win |
| `expected_length` | Expected number of rallies |
| `expected_score_differential` | Expected home points minus away points |
| `expected_sideouts` | Expected total number of side-outs by both teams |

## Installation

Install [uv](https://docs.astral.sh/uv/) and clone this repository. From the repository root, run

```bash
uv sync --locked
```

## Acquiring data

To download data for all available Major League Volleyball (MLV) seasons and build `match.csv`, run

```bash
uv run python src/acquire_data.py --league mlv --output input/mlv/match.csv
```

Analogous commands should work for League One Volleyball (`lovb`) and Athletes Unlimited Pro Volleyball ('aupvb').

## Reproducing results

To reproduce an MLV release, check out its Git tag and save the release's `match.csv` as `input/mlv/match.csv`. From the repository root, run

```bash
uv run python src/fit_model.py \
    --matches input/mlv/match.csv \
    --output output/mlv/
uv run python src/predict.py \
    --matches input/mlv/match.csv \
    --posterior output/mlv/posterior.nc \
    --output output/mlv/
```

`fit_model.py` saves posterior samples in `posterior.nc`. `predict.py` reads the schedule from `--matches` and the samples from `--posterior`, then writes both prediction files to the directory specified by `--output`.

## Using your own data

Supply a CSV file with one row per match.

| Column | Type | Description |
|---|---|---|
| `match_id` | String | Unique match identifier |
| `season` | Integer | Season identifier |
| `date` | Date | Match date (`YYYY-MM-DD`) |
| `home` | String | Home team identifier |
| `away` | String | Away team identifier |
| `is_neutral_site` | Boolean | `true` for a neutral venue, `false` otherwise |
| `home_serves_total` | Integer | Total serves by the home team |
| `home_serve_points` | Integer | Points won by the home team on serve |
| `away_serves_total` | Integer | Total serves by the away team |
| `away_serve_points` | Integer | Points won by the away team on serve |

Use consistent team identifiers across seasons. Include service errors in serve totals. For upcoming matches, leave the four service statistics blank.

```csv
match_id,season,date,home,away,is_neutral_site,home_serves_total,home_serve_points,away_serves_total,away_serve_points
1,2026,2026-01-10,A,B,false,74,30,63,18
2,2026,2026-01-18,A,D,true,,,,
```

If your CSV is at `input/my_league/match.csv`, run these commands from the repository root.

```bash
uv run python src/fit_model.py \
    --matches input/my_league/match.csv \
    --output output/my_league/
uv run python src/predict.py \
    --matches input/my_league/match.csv \
    --posterior output/my_league/posterior.nc \
    --output output/my_league/
```

## Model specification

[A state-space model for volleyball side-out and serve-point rates](docs/whitepaper.qmd)
