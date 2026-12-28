import polars as pl
import pymc as pm
import pytensor
import pytensor.tensor as pt

from prepare_data import ModelData


def define_state_prior(
    name: str,
    sigma: pt.TensorVariable,
    is_offseason: list[bool],
) -> pt.TensorVariable:
    rho_within = pm.Beta(f"rho_{name}_within", alpha=10, beta=1)
    rho_between = pm.Beta(f"rho_{name}_between", alpha=2, beta=2)

    dims = ("team", "week")
    z = pm.Normal(f"{name}_z", dims=dims)
    rho = pt.where(is_offseason, rho_between, rho_within)
    rho = pt.concatenate([[0.0], rho])

    states = pytensor.scan(
        fn=lambda r, noise, previous: r * previous + pt.sqrt(1 - r**2) * noise,
        sequences=[rho, z.T],
        outputs_info=pt.zeros_like(z[:, 0]),
        return_updates=False,
    )
    return pm.Deterministic(name, sigma * states.T, dims=dims)


def define_likelihood(
    matches: pl.DataFrame,
    mu: pt.TensorVariable,
    h: pt.TensorVariable,
    theta: pt.TensorVariable,
    delta: pt.TensorVariable,
) -> None:
    home_idx = matches["home_idx"].to_numpy()
    away_idx = matches["away_idx"].to_numpy()
    week_idx = matches["week_idx"].to_numpy()
    is_neutral_site = matches["is_neutral_site"].to_numpy()

    home_advantage = pt.where(is_neutral_site, 0, h[home_idx])

    baseline = mu + delta[home_idx, week_idx] + delta[away_idx, week_idx]
    advantage = theta[home_idx, week_idx] - theta[away_idx, week_idx] + home_advantage

    home_serve_logit = -baseline + advantage
    away_serve_logit = -baseline - advantage

    for side, serve_logit in (("home", home_serve_logit), ("away", away_serve_logit)):
        pm.Binomial(
            f"{side}_serve_points",
            n=matches[f"{side}_serves_total"].to_numpy(),
            logit_p=serve_logit,
            observed=matches[f"{side}_serve_points"].to_numpy(),
            dims="match",
        )


def build_model(data: ModelData) -> pm.Model:
    coords = {
        "team": data.team_ids,
        "week": range(len(data.is_offseason) + 1),
        "match": range(data.matches.height),
    }

    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", mu=0.4, sigma=0.2)

        mu_h = pm.Normal("mu_h", mu=0, sigma=0.05)
        sigma_h = pm.HalfNormal("sigma_h", sigma=0.05)
        h_z = pm.Normal("h_z", dims="team")
        h = pm.Deterministic("h", mu_h + sigma_h * h_z, dims="team")

        sigma_theta = pm.HalfNormal("sigma_theta", sigma=0.15)
        sigma_delta = pm.HalfNormal("sigma_delta", sigma=sigma_theta / 2)

        theta = define_state_prior(name="theta", sigma=sigma_theta, is_offseason=data.is_offseason)
        delta = define_state_prior(name="delta", sigma=sigma_delta, is_offseason=data.is_offseason)

        define_likelihood(matches=data.matches, mu=mu, h=h, theta=theta, delta=delta)

    return model
