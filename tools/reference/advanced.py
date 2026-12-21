"""Generate forecasts and selection criteria using StatsForecast in the reference environment."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from statsforecast import models

from zukunft import datasets

DATA = Path(__file__).resolve().parents[2] / "tests/reference/data"
FAMILIES = (
    "Theta",
    "OptimizedTheta",
    "DynamicTheta",
    "DynamicOptimizedTheta",
    "AutoTheta",
    "AutoCES",
    "Holt",
    "HoltWinters",
    "AutoETS",
)


@cache
def _holdout(key: str) -> tuple[int, np.ndarray]:
    collection, group, id_ = key.split("_", maxsplit=2)
    data = getattr(datasets, collection)(group)
    holdout = data.test.filter(pl.col("id") == id_).sort("time")["y"].to_numpy()
    if len(holdout) != data.h:
        raise ValueError(f"{key} expected {data.h} observations in the holdout")
    return data.season, holdout


def competitions(panel: Mapping[str, np.ndarray]) -> dict[str, tuple[int, np.ndarray]]:
    """Reuse only the held-out vectors across independent reference fits."""
    return {key: _holdout(key) for key in panel if key.startswith(("m3_", "m4_"))}


def _reference(name: str, y: np.ndarray, season: int, h: int) -> dict:
    estimator = getattr(models, name)(season_length=season)
    fit = estimator.fit(y)
    state = fit.model_
    result = fit.predict(h, level=[50, 80, 95])
    forecast = np.asarray(result["mean"])
    if not np.isfinite(forecast).all():
        raise ValueError("nonfinite reference forecast")
    return {
        "selected": state.get("modeltype", state.get("seasontype", state.get("method"))),
        "loglik": state.get("loglik"),
        "aic": state.get("aic"),
        "aicc": state.get("aicc"),
        "mse": state.get("mse"),
        "lower": np.asarray(result["lo-80"], dtype=float).tolist(),
        "upper": np.asarray(result["hi-80"], dtype=float).tolist(),
        "lower50": np.asarray(result["lo-50"], dtype=float).tolist(),
        "upper50": np.asarray(result["hi-50"], dtype=float).tolist(),
        "lower95": np.asarray(result["lo-95"], dtype=float).tolist(),
        "upper95": np.asarray(result["hi-95"], dtype=float).tolist(),
        "pred": forecast.tolist(),
    }


def advanced(panel: Mapping[str, np.ndarray]) -> None:
    holdouts = competitions(panel)
    records = []
    for name in FAMILIES:
        for key, y in panel.items():
            season, target = holdouts.get(key, (4, None))
            h = 8 if target is None else len(target)
            record = dict(
                series=key,
                model=name,
                season=season,
                h=h,
                y=y.tolist(),
                target=None if target is None else target.tolist(),
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    record.update(_reference(name, y, season, h))
            except (NotImplementedError, ValueError) as e:
                if str(e) not in {"tiny datasets", "Nonseasonal data"}:
                    raise
                record["unsupported"] = f"{type(e).__name__}: {e}"
            records.append(record)
    pl.DataFrame(records, infer_schema_length=None).write_parquet(DATA / "advanced.parquet")


def mstl(panel: Mapping[str, np.ndarray]) -> None:
    """Capture single- and multi-period MSTL trend and seasonal forecasts."""
    records = []
    holdouts = competitions(panel)
    for key, y in panel.items():
        p, target = holdouts.get(key, (4, None))
        if p == 1:
            continue
        h = 8 if target is None else len(target)
        for periods in [[p], [p, p + 3]]:
            if max(periods) > len(y):
                continue
            try:
                fit = models.MSTL(season_length=periods).fit(y)
            except NotImplementedError as e:
                if str(e) != "tiny datasets":
                    raise
                continue
            result = fit.predict(h, level=[80])
            trend = fit.trend_forecaster.predict(h)["mean"]
            series = fit.model_.filter(like="seasonal")
            cycle = np.sum(
                [np.resize(series.values[-length:, i], h) for i, length in enumerate(periods)],
                axis=0,
            )
            records.append(
                dict(
                    series=key,
                    periods=periods,
                    y=y.tolist(),
                    trend=trend.tolist(),
                    seasonal=cycle.tolist(),
                    pred=result["mean"].tolist(),
                    lower=result["lo-80"].tolist(),
                    upper=result["hi-80"].tolist(),
                )
            )
    pl.DataFrame(records).write_parquet(DATA / "mstl.parquet")


if __name__ == "__main__":
    source = pl.read_parquet(DATA / "statistical.parquet").filter(pl.col("model") == "Naive")
    panel = {row["series"]: np.array(row["y"]) for row in source.iter_rows(named=True)}
    advanced(panel)
    mstl(panel)
