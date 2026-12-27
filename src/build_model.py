import pymc as pm
import pytensor
import pytensor.tensor as pt

from prepare_data import ModelData


def build_states(
    name: str,
    sigma: pt.TensorVariable,
    rho_within: pt.TensorVariable,
    rho_between: pt.TensorVariable,
    is_offseason: list[bool],
) -> pt.TensorVariable:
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

        for skill in ("theta", "delta"):
            build_states(
                name=skill,
                sigma=model[f"sigma_{skill}"],
                rho_within=model[f"rho_{skill}_within"],
                rho_between=model[f"rho_{skill}_between"],
                is_offseason=data.is_offseason,
            )

    return model
