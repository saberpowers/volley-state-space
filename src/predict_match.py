import numpy as np
import xarray as xr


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
