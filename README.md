# Volley State Space

A Bayesian state-space model for predicting volleyball match outcomes.

> **Under construction.** This README describes the planned workflow. The commands and weekly predictions are not yet available.

## Weekly predictions

Predictions for all upcoming matches are updated weekly and published as GitHub releases. Each release includes three CSV files.

- **`match.csv`** — The match results and schedule used to fit the model and generate these predictions.
- **`prediction_match.csv`** — The probability of each possible match score (3–0, 3–1, 3–2, 2–3, 1–3, 0–3), from the home team's perspective.
- **`prediction_set.csv`** — Each team's expected number of points won and lost on serve and in serve-receive, for sets to 25 and 15.

Set predictions assume a two-point margin of victory and an equal probability of either team serving first. Each set is considered in isolation.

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
uv run python src/fit_model.py --input input/mlv/match.csv --output output/mlv/
uv run python src/predict_match.py --input input/mlv/match.csv --output output/mlv/
```

`fit_model.py` saves posterior samples in the output directory. `predict_match.py` reads those samples and the schedule in the input CSV, then writes both prediction files to the same output directory.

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
uv run python src/fit_model.py --input input/my_league/match.csv --output output/my_league/
uv run python src/predict_match.py --input input/my_league/match.csv --output output/my_league/
```

## Model specification

[A state-space model for volleyball side-out and serve-point rates](docs/whitepaper.qmd)
