from pathlib import Path

import numpy as np
import xarray as xr


def load_posterior(path: Path) -> xr.Dataset:
    return (
        xr.load_dataset(path)
        .rename(draw="iteration")
        .stack(draw=("chain", "iteration"))
        .transpose("draw", "team")
    )


def predict_strengths(
    posterior: xr.Dataset,
    is_offseason: list[bool],
    rng: np.random.Generator,
) -> xr.Dataset:
    weeks = [posterior[["theta", "delta"]]]

    for is_between_seasons in is_offseason:
        transition = "between" if is_between_seasons else "within"
        week = {}

        for name in ("theta", "delta"):
            previous = weeks[-1][name]
            rho = posterior[f"rho_{name}_{transition}"]
            sigma = posterior[f"sigma_{name}"]
            z = xr.DataArray(rng.standard_normal(previous.shape), dims=previous.dims)
            week[name] = rho * previous + sigma * np.sqrt(1 - rho**2) * z

        weeks.append(xr.Dataset(week))

    return xr.concat(weeks, dim="week").transpose("draw", "team", "week")
