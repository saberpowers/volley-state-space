import numpy as np
import xarray as xr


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
    expected_diff = diff_prob @ diffs

    return xr.Dataset(
        data_vars={
            "joint_probability": (("draw", "length", "winner"), joint_prob),
            "tail_win_probability": (("draw", "winner"), tail_win_prob),
            "win_probability": (("draw", "winner"), win_prob),
            "expected_length": ("draw", expected_length),
            "expected_score_differential": ("draw", expected_diff),
            "length_probability": (("draw", "length"), length_prob),
            "score_differential_probability": (("draw", "score_differential"), diff_prob),
        },
        coords={
            "winner": ["home", "away"],
            "length": lengths,
            "score_differential": diffs,
        },
    )


def calculate_expected_sideouts(
    home_sideout: np.ndarray,
    away_sideout: np.ndarray,
    is_home_serving_first: bool,
    set_prediction: xr.Dataset,
) -> xr.DataArray:
    expected_length = set_prediction["expected_length"]
    expected_diff = set_prediction["expected_score_differential"]
    home_win_prob = set_prediction["win_probability"].sel(winner="home", drop=True)

    expected_home_points = (expected_length + expected_diff) / 2
    expected_home_serves = expected_home_points + int(is_home_serving_first) - home_win_prob
    expected_away_serves = expected_length - expected_home_serves

    return expected_home_serves * away_sideout + expected_away_serves * home_sideout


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

    set_prediction = summarize_set(
        target_score=target_score,
        joint_prob_before_deuce=joint_prob_before_deuce,
        joint_prob_after_deuce=joint_prob_after_deuce,
        tail_win_prob=tail_win_prob,
        expected_deuce_rallies=expected_deuce_rallies,
    )
    set_prediction["expected_sideouts"] = calculate_expected_sideouts(
        home_sideout=home_sideout,
        away_sideout=away_sideout,
        is_home_serving_first=is_home_serving_first,
        set_prediction=set_prediction,
    )
    return set_prediction


def build_set_prediction_row(
    target_score: int,
    set_prediction_home_first: xr.Dataset,
    set_prediction_away_first: xr.Dataset,
) -> dict[str, int | float]:
    variables = [
        "win_probability",
        "expected_length",
        "expected_score_differential",
        "expected_sideouts",
    ]
    summary = (
        (set_prediction_home_first[variables] + set_prediction_away_first[variables]) / 2
    ).mean("draw")

    return {
        "target_score": target_score,
        "home_win_prob": summary["win_probability"].sel(winner="home").item(),
        "away_win_prob": summary["win_probability"].sel(winner="away").item(),
        "expected_length": summary["expected_length"].item(),
        "expected_score_differential": summary["expected_score_differential"].item(),
        "expected_sideouts": summary["expected_sideouts"].item(),
    }
