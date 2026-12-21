"""Generate MFLES components, model selections and validation scores using StatsForecast."""

from __future__ import annotations

import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from statsforecast import models
from statsforecast.mfles import default_configs

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"


def reference(name: str, series: dict) -> dict:
    """Expose the search objective and separate the extrapolated trend on the output scale."""
    season, h = series["season"], series["h"]
    options = {"test_size": h} if name == "AutoMFLES" else {}
    estimator = getattr(models, name)(season_length=season, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        model = estimator.fit(np.array(series["y"]))
        pred = model.predict(h)["mean"]
    state = model.model_["model"]
    trend = state.predicted_trend
    if state.const is not None:
        trend = np.exp(trend)
    else:
        trend = state.mean + state.std * trend
    output = dict(
        series=series["series"],
        model=name,
        version=version("statsforecast"),
        pred=pred.tolist(),
        fitted=model.predict_in_sample()["fitted"].tolist(),
        trend=trend.tolist(),
        seasonal=(pred - trend).tolist(),
    )
    if name == "AutoMFLES":
        configs = default_configs(season)
        scores = getattr(state, "metrics", [])
        best = np.argmin(scores) if len(scores) else 0
        config = configs[best]
        label = f"weighted={int(config['seasonality_weights'])},smooth={int(config['smoother'])}"
        ma = config["ma"]
        label += f",ma={ma if ma is not None else 'default'},seasonal={int(config['seasonal_period'] is not None)}"
        output.update(selected=label, score=float(scores[best]) if len(scores) else None)
    return output


def main() -> None:
    """Use the same histories and split horizons as the other advanced statistical models."""
    cases = pl.read_parquet(DATA / "advanced.parquet").unique("series").sort("series")
    records = [
        reference(name, row)
        for row in cases.iter_rows(named=True)
        for name in ("MFLES", "AutoMFLES")
    ]
    pl.DataFrame(records, infer_schema_length=None).write_parquet(DATA / "mfles.parquet")


if __name__ == "__main__":
    main()
