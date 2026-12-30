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


def build_transition_matrix(
    home_sideout: np.ndarray,
    away_sideout: np.ndarray,
) -> np.ndarray:
    # low-precision inputs can result in probabilities that sum > 1
    home_sideout = np.asarray(home_sideout, dtype=np.float64)
    away_sideout = np.asarray(away_sideout, dtype=np.float64)

    home_serve = np.stack((1 - away_sideout, away_sideout), axis=1)
    away_serve = np.stack((home_sideout, 1 - home_sideout), axis=1)
    return np.stack((home_serve, away_serve), axis=1)


def predict_before_deuce(
    transition: np.ndarray,
    target_score: int,
    is_home_serving_first: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n = target_score
    f = np.zeros((len(transition), n + 1, n + 1, 2))
    f[:, 0, 0] = (1, 0) if is_home_serving_first else (0, 1)

    for a in range(n):
        for b in range(n):
            if a == b == n - 1:
                continue
            home, away = np.vecmat(f[:, a, b], transition).T
            f[:, a + 1, b, 0] = home
            f[:, a, b + 1, 1] = away

    home_win = f[:, n, : n - 1, 0]
    away_win = f[:, : n - 1, n, 1]
    joint_prob = np.stack((home_win, away_win), axis=-1)
    deuce_prob = f[:, n - 1, n - 1].copy()
    return joint_prob, deuce_prob


def predict_deuce(
    transition: np.ndarray,
    deuce_prob: np.ndarray,
    max_deuce_pairs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    identity = np.eye(2)
    q = transition @ (transition * (1 - identity))
    r = transition @ (transition * identity)

    joint_prob = np.empty((len(transition), max_deuce_pairs, 2))
    remaining = deuce_prob
    for k in range(max_deuce_pairs):
        joint_prob[:, k] = np.vecmat(remaining, r)
        remaining = np.vecmat(remaining, q)

    fundamental = np.linalg.inv(identity - q)
    tail_win_prob = np.vecmat(remaining, fundamental @ r)
    expected_deuce_rallies = 2 * np.vecmat(deuce_prob, fundamental).sum(axis=1)
    return joint_prob, tail_win_prob, expected_deuce_rallies


def summarize_set(
    target_score: int,
    joint_prob_before_deuce: np.ndarray,
    joint_prob_after_deuce: np.ndarray,
    tail_win_prob: np.ndarray,
    expected_deuce_rallies: np.ndarray,
) -> xr.Dataset:
    n = target_score
    lengths_before_deuce = np.arange(n, 2 * n - 1)
    lengths_after_deuce = 2 * (n + np.arange(joint_prob_after_deuce.shape[1]))
    lengths = np.concatenate((lengths_before_deuce, lengths_after_deuce))

    joint_prob = np.concatenate((joint_prob_before_deuce, joint_prob_after_deuce), axis=1)
    length_prob = joint_prob.sum(axis=2)
    win_prob = joint_prob.sum(axis=1) + tail_win_prob

    expected_length = (
        joint_prob_before_deuce.sum(axis=2) @ lengths_before_deuce
        + (2 * n - 2) * (joint_prob_after_deuce.sum(axis=1) + tail_win_prob).sum(axis=1)
        + expected_deuce_rallies
    )

    joint_prob_by_margin = joint_prob_before_deuce.copy()   # corresponds to margin = n, ..., 2
    # all wins after deuce correspond to margin = 2 (the last value in the margin dimension)
    joint_prob_by_margin[:, -1] += joint_prob_after_deuce.sum(axis=1) + tail_win_prob
    diffs = np.concatenate((np.arange(-n, -1), np.arange(2, n + 1)))
    diff_prob = np.concatenate(
        (joint_prob_by_margin[:, :, 1], joint_prob_by_margin[:, ::-1, 0]),
        axis=1
    )

    return xr.Dataset(
        data_vars={
            "joint_probability": (("draw", "length", "winner"), joint_prob),
            "tail_win_probability": (("draw", "winner"), tail_win_prob),
            "win_probability": (("draw", "winner"), win_prob),
            "expected_length": ("draw", expected_length),
            "length_probability": (("draw", "length"), length_prob),
            "score_differential_probability": (("draw", "score_differential"), diff_prob),
        },
        coords={
            "winner": ["home", "away"],
            "length": lengths,
            "score_differential": diffs,
        },
    )


def predict_set(
    home_sideout: np.ndarray,
    away_sideout: np.ndarray,
    target_score: int,
    is_home_serving_first: bool,
    max_deuce_pairs: int = 15,
) -> xr.Dataset:
    transition = build_transition_matrix(home_sideout=home_sideout, away_sideout=away_sideout)
    joint_prob_before_deuce, deuce_prob = predict_before_deuce(
        transition=transition,
        target_score=target_score,
        is_home_serving_first=is_home_serving_first,
    )
    joint_prob_after_deuce, tail_win_prob, expected_deuce_rallies = predict_deuce(
        transition=transition,
        deuce_prob=deuce_prob,
        max_deuce_pairs=max_deuce_pairs,
    )

    return summarize_set(
        target_score=target_score,
        joint_prob_before_deuce=joint_prob_before_deuce,
        joint_prob_after_deuce=joint_prob_after_deuce,
        tail_win_prob=tail_win_prob,
        expected_deuce_rallies=expected_deuce_rallies,
    )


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
