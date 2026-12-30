import numpy as np


def build_transition_matrix(
    home_sideout: np.ndarray,
    away_sideout: np.ndarray,
) -> np.ndarray:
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
    joint = np.stack((home_win, away_win), axis=-1)
    deuce = f[:, n - 1, n - 1].copy()
    return joint, deuce
