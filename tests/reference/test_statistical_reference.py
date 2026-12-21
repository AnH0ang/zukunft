"""Golden values generated with statsforecast by tools/reference/generate.py."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft import models as m

DATA = Path(__file__).with_name("data")

MODELS = {
    "Naive": m.Naive(),
    "SeasonalNaive": m.SeasonalNaive(season=4),
    "RandomWalkWithDrift": m.RandomWalkWithDrift(),
    "HistoricAverage": m.HistoricAverage(),
    "WindowAverage": m.WindowAverage(window=3),
    "SeasonalWindowAverage": m.SeasonalWindowAverage(season=4, window=2),
    "SimpleExponentialSmoothing": m.SimpleExponentialSmoothing(alpha=0.4),
    "SeasonalExponentialSmoothing": m.SeasonalExponentialSmoothing(season=4, alpha=0.4),
    "SESOptimized": m.SimpleExponentialSmoothing(),
    "SeasonalSESOptimized": m.SeasonalExponentialSmoothing(season=4),
    "Croston": m.Croston(),
    "CrostonSBA": m.Croston(method="sba"),
    "CrostonOptimized": m.Croston(method="optimized"),
    "TSB": m.TSB(alpha_d=0.2, alpha_p=0.4),
    "ADIDA": m.ADIDA(),
    "IMAPA": m.IMAPA(),
}


@pytest.mark.parametrize("name", MODELS)
def test_statsforecast(name: str) -> None:
    table = (
        pl.read_parquet(DATA / "statistical.parquet").filter(pl.col("model") == name).sort("series")
    )
    df = (
        table.select("series", "y")
        .explode("y")
        .with_columns(t=pl.int_range(pl.len()).over("series"))
    )
    future = (
        table.select("series", "pred")
        .explode("pred")
        .with_columns(t=pl.int_range(pl.len()).over("series"))
    )
    model = MODELS[name]
    state = model.fit_frame(df, ["series"], "t", "y")
    intervals = table["lower"].null_count() == 0
    pred = model.predict_frame(
        state, future.drop("pred"), ["series"], "t", [0.1, 0.9] if intervals else None
    )
    np.testing.assert_allclose(pred["pred"], future["pred"], rtol=1e-8, atol=0.0)
    if table["fitted"].null_count() == 0:
        actual = state["fitted"].explode().to_numpy()
        expected = table["fitted"].explode().to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)
    if table["alpha"].null_count() == 0:
        np.testing.assert_allclose(state["params"].explode(), table["alpha"].explode(), rtol=1e-8)
    if name in ("SESOptimized", "SeasonalSESOptimized"):
        # StatsForecast reports the fitted values for SES. Evaluate their
        # Gaussian likelihood on precisely the non-initialization rows.
        for (history, fitted), actual in zip(
            table.select("y", "fitted").iter_rows(), state["loglik"], strict=True
        ):
            errors = np.asarray(history) - fitted
            errors = errors[np.isfinite(errors)]
            if not np.any(errors):
                assert actual is None
            else:
                variance = np.mean(errors**2)
                likelihood = -0.5 * len(errors) * (np.log(2 * np.pi * variance) + 1)
                assert actual >= likelihood - abs(likelihood) * 1e-6
    if intervals:
        np.testing.assert_allclose(pred["q0.1"], table["lower"].explode(), rtol=1e-3)
        np.testing.assert_allclose(pred["q0.9"], table["upper"].explode(), rtol=1e-3)


@pytest.mark.parametrize("name", ["SeasonalNaive", "SeasonalSESOptimized", "CrostonOptimized"])
def test_statsforecast_trailing_nulls(name: str) -> None:
    """The first prediction follows the last observed target in each series."""
    table = pl.read_parquet(DATA / "statistical.parquet").filter(model=name).sort("series")
    frame = (
        table.select("series", pl.col("y").list.concat(pl.lit([None] * 8)))
        .explode("y")
        .with_columns(t=pl.int_range(pl.len()).over("series"))
        .sample(fraction=1, shuffle=True, seed=82)
    )
    panel = zk.Panel(frame, keys="series", time="t", target="y", freq="1i", cutoff="series")
    forecast = zk.Forecaster({name: MODELS[name]}).forecast(panel, 8)
    starts = forecast.group_by("series", maintain_order=True).agg(pl.col("t").min())
    assert starts["t"].to_list() == table["y"].list.len().to_list()
    np.testing.assert_allclose(forecast["pred"], table["pred"].explode(), rtol=1e-8, atol=0)


@pytest.mark.parametrize("i", range(16))
def test_fixed_order_arima(i: int) -> None:
    ref = pl.read_parquet(DATA / "arima.parquet").row(i, named=True)
    values = (
        pl.DataFrame({"y": ref["y"], "x": ref["x"]})
        .with_row_index("t")
        .with_columns(series=pl.lit(1))
    )
    model = m.ARIMA(
        order=tuple(ref["order"]), known=["x"] if ref["known"] else [], method=ref["method"]
    )
    state = model.fit_frame(values, ["series"], "t", "y")
    future = values.drop("y").head(len(ref["pred"]))
    pred = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])
    np.testing.assert_allclose(pred["q0.1"], ref["lower"], rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(pred["q0.9"], ref["upper"], rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(pred["pred"], ref["pred"], rtol=1e-4)
    for col in ("params", "coefficients", "loglik", "aic"):
        np.testing.assert_allclose(state[col][0], ref[col], rtol=1e-4)
