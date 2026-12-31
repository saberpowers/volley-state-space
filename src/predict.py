import argparse
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from predict_match import SET_SEQUENCES_BY_SCORE, build_prediction_rows
from predict_sideouts import predict_sideouts


def predict_schedule(
    schedule: pl.DataFrame,
    sideout_probabilities: xr.Dataset,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    match_rows = []
    set_rows = []
    for match in schedule.iter_rows(named=True):
        sideouts = sideout_probabilities.sel(match_id=match["match_id"])
        match_row, set_rows_for_match = build_prediction_rows(
            home_sideout=sideouts["home_sideout"].values,
            away_sideout=sideouts["away_sideout"].values,
        )
        match_rows.append(match | match_row)
        set_rows.extend(match | row for row in set_rows_for_match)

    win_schema = {"home_win_prob": pl.Float64, "away_win_prob": pl.Float64}
    match_schema = {
        **schedule.schema,
        **win_schema,
        **{f"prob_{score.replace('-', '_')}": pl.Float64 for score in SET_SEQUENCES_BY_SCORE},
    }
    set_schema = {
        **schedule.schema,
        "target_score": pl.Int64,
        **win_schema,
        "expected_length": pl.Float64,
        "expected_score_differential": pl.Float64,
        "expected_sideouts": pl.Float64,
    }
    return pl.DataFrame(match_rows, schema=match_schema), pl.DataFrame(set_rows, schema=set_schema)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--posterior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    schedule, sideout_probabilities = predict_sideouts(
        match_path=args.matches,
        posterior_path=args.posterior,
        rng=np.random.default_rng(317),
    )
    match_predictions, set_predictions = predict_schedule(
        schedule=schedule,
        sideout_probabilities=sideout_probabilities,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    match_predictions.write_csv(args.output / "prediction_match.csv")
    set_predictions.write_csv(args.output / "prediction_set.csv")


if __name__ == "__main__":
    main()
