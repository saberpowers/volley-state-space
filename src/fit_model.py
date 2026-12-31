import argparse
from pathlib import Path

import pymc as pm
import xarray as xr

from build_model import build_model
from prepare_data import ModelData, prepare_data


def fit_model(data: ModelData) -> xr.DataTree:
    with build_model(data):
        return pm.sample(
            draws=1_000,
            tune=1_000,
            chains=4,
            target_accept=0.9,
            random_seed=317,
            progressbar=False,
        )


def save_posterior(result: xr.DataTree, data: ModelData, path: Path) -> None:
    variables = [
        "mu", "h", "theta", "delta",
        "sigma_theta", "sigma_delta",
        "rho_theta_within", "rho_theta_between",
        "rho_delta_within", "rho_delta_between",
    ]
    posterior = result.posterior.to_dataset()[variables].isel(week=-1, drop=True)
    posterior.attrs = {
        "last_season": data.last_season,
        "last_week_start": data.last_week_start.isoformat(),
    }
    posterior.to_netcdf(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = prepare_data(args.matches)
    result = fit_model(data)

    args.output.mkdir(parents=True, exist_ok=True)
    save_posterior(result=result, data=data, path=args.output / "posterior.nc")


if __name__ == "__main__":
    main()
