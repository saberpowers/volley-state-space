import numpy as np
import polars as pl
import xarray as xr

from predict_set import build_set_prediction_row, predict_set


SET_SEQUENCES_BY_SCORE = {
    "3-0": ("HHH",),
    "3-1": ("HHAH", "HAHH", "AHHH"),
    "3-2": ("HHAAH", "HAHAH", "HAAHH", "AHHAH", "AHAHH", "AAHHH"),
    "2-3": ("HHAAA", "HAHAA", "HAAHA", "AHHAA", "AHAHA", "AAHHA"),
    "1-3": ("HAAA", "AHAA", "AAHA"),
    "0-3": ("AAA",),
}


def predict_match_given_initial_server(set_win_prob: np.ndarray) -> np.ndarray:
    score_prob = np.zeros((len(set_win_prob), len(SET_SEQUENCES_BY_SCORE)))
    for i, sequences in enumerate(SET_SEQUENCES_BY_SCORE.values()):
        for sequence in sequences:
            sequence_prob = np.ones(len(set_win_prob))
            for k, winner in enumerate(sequence):
                winner_index = 0 if winner == "H" else 1
                sequence_prob *= set_win_prob[:, k, winner_index]
            score_prob[:, i] += sequence_prob
    return score_prob


def predict_match(
    win_prob_25_home_first: xr.DataArray,
    win_prob_25_away_first: xr.DataArray,
    win_prob_15_home_first: xr.DataArray,
    win_prob_15_away_first: xr.DataArray,
) -> xr.DataArray:
    home_first = win_prob_25_home_first
    away_first = win_prob_25_away_first
    fifth_set = (win_prob_15_home_first + win_prob_15_away_first) / 2

    sets_home_first = np.stack((home_first, away_first, home_first, away_first, fifth_set), axis=1)
    sets_away_first = np.stack((away_first, home_first, away_first, home_first, fifth_set), axis=1)
    score_prob = (
        predict_match_given_initial_server(sets_home_first)
        + predict_match_given_initial_server(sets_away_first)
    ) / 2

    return xr.DataArray(
        score_prob,
        dims=("draw", "match_score"),
        coords={"match_score": list(SET_SEQUENCES_BY_SCORE)},
        name="match_score_probability",
    )


def build_match_prediction_row(match_prediction: xr.DataArray) -> dict[str, float]:
    summary = match_prediction.mean("draw")

    return {
        "home_win_prob": summary.sel(match_score=["3-0", "3-1", "3-2"]).sum().item(),
        "away_win_prob": summary.sel(match_score=["2-3", "1-3", "0-3"]).sum().item(),
        "prob_3_0": summary.sel(match_score="3-0").item(),
        "prob_3_1": summary.sel(match_score="3-1").item(),
        "prob_3_2": summary.sel(match_score="3-2").item(),
        "prob_2_3": summary.sel(match_score="2-3").item(),
        "prob_1_3": summary.sel(match_score="1-3").item(),
        "prob_0_3": summary.sel(match_score="0-3").item(),
    }


def build_prediction_rows(
    home_sideout: np.ndarray,
    away_sideout: np.ndarray,
) -> tuple[dict[str, float], list[dict[str, int | float]]]:
    target_scores = (25, 15)
    set_predictions = {
        (target_score, initial_server): predict_set(
            home_sideout=home_sideout,
            away_sideout=away_sideout,
            target_score=target_score,
            is_home_serving_first=initial_server == "home",
        )
        for target_score in target_scores
        for initial_server in ("home", "away")
    }

    match_prediction = predict_match(
        win_prob_25_home_first=set_predictions[25, "home"]["win_probability"],
        win_prob_25_away_first=set_predictions[25, "away"]["win_probability"],
        win_prob_15_home_first=set_predictions[15, "home"]["win_probability"],
        win_prob_15_away_first=set_predictions[15, "away"]["win_probability"],
    )
    set_rows = [
        build_set_prediction_row(
            target_score=target_score,
            set_prediction_home_first=set_predictions[target_score, "home"],
            set_prediction_away_first=set_predictions[target_score, "away"],
        )
        for target_score in target_scores
    ]
    return build_match_prediction_row(match_prediction), set_rows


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
