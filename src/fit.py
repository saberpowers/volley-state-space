import pymc as pm
import xarray as xr

from build_model import build_model
from prepare_data import ModelData


def fit(data: ModelData) -> xr.DataTree:
    with build_model(data):
        return pm.sample(
            draws=1_000,
            tune=1_000,
            chains=4,
            target_accept=0.9,
            random_seed=317,
            progressbar=False,
        )
