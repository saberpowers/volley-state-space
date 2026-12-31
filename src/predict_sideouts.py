from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from prepare_data import prepare_schedule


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


def calculate_sideout_probabilities(
    schedule: pl.DataFrame,
    posterior: xr.Dataset,
    strengths: xr.Dataset,
) -> xr.Dataset:
    home_id = xr.DataArray(schedule["home"], dims="match_id")
    away_id = xr.DataArray(schedule["away"], dims="match_id")
    week_idx = xr.DataArray(schedule["week_idx"], dims="match_id")
    is_neutral_site = xr.DataArray(schedule["is_neutral_site"], dims="match_id")

    home = strengths.sel(team=home_id, week=week_idx)
    away = strengths.sel(team=away_id, week=week_idx)
    home_advantage = posterior["h"].sel(team=home_id).where(~is_neutral_site, 0)

    baseline = posterior["mu"] + home["delta"] + away["delta"]
    advantage = home["theta"] - away["theta"] + home_advantage

    logits = xr.Dataset(
        {
            "home_sideout": baseline + advantage,
            "away_sideout": baseline - advantage,
        },
        coords={"match_id": schedule["match_id"]},
    ).reset_coords(drop=True)

    return 1 / (1 + np.exp(-logits))


def predict_sideouts(
    match_path: Path,
    posterior_path: Path,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, xr.Dataset]:
    posterior = load_posterior(posterior_path)
    schedule, is_offseason = prepare_schedule(
        path=match_path,
        last_season=int(posterior.attrs["last_season"]),
        last_week_start=date.fromisoformat(posterior.attrs["last_week_start"]),
    )
    strengths = predict_strengths(
        posterior=posterior,
        is_offseason=is_offseason,
        rng=rng,
    )
    sideout_probabilities = calculate_sideout_probabilities(
        schedule=schedule,
        posterior=posterior,
        strengths=strengths,
    )
    return schedule.drop("week_idx"), sideout_probabilities
