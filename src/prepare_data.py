from pathlib import Path

import polars as pl


def read_matches(path: Path) -> pl.DataFrame:
    return pl.read_csv(
        path,
        schema_overrides={
            "match_id": pl.String,
            "season": pl.Int64,
            "date": pl.Date,
            "home": pl.String,
            "away": pl.String,
            "is_neutral_site": pl.Boolean,
            "home_serves_total": pl.Int64,
            "home_serve_points": pl.Int64,
            "away_serves_total": pl.Int64,
            "away_serve_points": pl.Int64,
        },
    )
