import pymc as pm

from prepare_data import ModelData


def build_model(data: ModelData) -> pm.Model:
    coords = {
        "team": data.team_ids,
        "week": range(len(data.is_offseason) + 1),
        "match": range(data.matches.height),
    }

    with pm.Model(coords=coords) as model:
        pm.Normal("mu", mu=0.4, sigma=0.2)

        mu_h = pm.Normal("mu_h", mu=0, sigma=0.05)
        sigma_h = pm.HalfNormal("sigma_h", sigma=0.05)
        pm.Normal("h", mu=mu_h, sigma=sigma_h, dims="team")

        sigma_theta = pm.HalfNormal("sigma_theta", sigma=0.15)
        pm.HalfNormal("sigma_delta", sigma=sigma_theta / 2)

        pm.Beta("rho_theta_within", alpha=10, beta=1)
        pm.Beta("rho_delta_within", alpha=10, beta=1)
        pm.Beta("rho_theta_between", alpha=2, beta=2)
        pm.Beta("rho_delta_between", alpha=2, beta=2)

    return model
