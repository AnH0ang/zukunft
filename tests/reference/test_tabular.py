"""Compare the feature and estimator boundaries to MLForecast golden data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk

DATA = Path(__file__).with_name("data")
ID = ["unique_id", "ds"]


def sample_panel() -> tuple[zk.Panel, pl.DataFrame]:
    expected = pl.read_parquet(DATA / "mlforecast_features.parquet").sort(ID)
    rows = expected.select(*ID, "y").sample(fraction=1, shuffle=True, seed=12)
    return zk.Panel(rows, keys="unique_id", time="ds", target="y", freq="1i"), expected


def make_features(direct: bool = False) -> list[pl.Expr]:
    lag = zk.lag("y", 1)
    return [
        lag.alias("lag1"),
        *([] if direct else [zk.lag("y", 7).alias("lag7")]),
        (lag.cum_sum() / lag.cum_count()).alias("expanding_mean"),
        lag.rolling_mean(7).alias("rolling_mean_lag1_window_size7"),
        lag.rolling_std(7).alias("rolling_std_lag1_window_size7"),
    ]


def test_mlforecast_features() -> None:
    panel, expected = sample_panel()
    actual = panel.featurize(make_features()).sort(ID).collect()
    for feature in make_features():
        name = feature.meta.output_name()
        np.testing.assert_allclose(
            actual[name],
            expected[name + "_lag1" if name == "expanding_mean" else name],
            rtol=1e-10,
            atol=0.0,
            equal_nan=True,
        )


@pytest.mark.parametrize("method", ["standard", "minmax", "diff"])
def test_mlforecast_transforms(method: str) -> None:
    panel, expected = sample_panel()
    stage = (
        zk.transforms.diff(7) if method == "diff" else zk.transforms.scale(method, by=panel.keys)
    )
    scaled, _ = zk.transforms.fit_transforms([stage], panel)
    actual = scaled.frame.select(*ID, "y").sort(ID).collect()
    np.testing.assert_allclose(actual["y"], expected[method], rtol=1e-10, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("strategy", ["Recursive", "Direct"])
def test_mlforecast_lightgbm(strategy: str) -> None:
    backend = pytest.importorskip("lightgbm")
    config = json.loads((DATA / "mlforecast_manifest.json").read_text())
    estimator = backend.LGBMRegressor(**config["params"])
    panel, _ = sample_panel()
    model = getattr(zk.models, strategy)(estimator, features=make_features(strategy == "Direct"))
    actual = zk.Forecaster({strategy: model}).forecast(panel, config["h"]).sort(ID)
    expected = (
        pl.read_parquet(DATA / "mlforecast_predictions.parquet")
        .filter(pl.col("model") == strategy)
        .sort(ID)
    )
    assert actual.select(ID).equals(expected.select(ID))
    np.testing.assert_allclose(actual["pred"], expected["pred"], rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("method", ["distribution", "error"])
def test_mlforecast_conformal(method: str) -> None:
    config = json.loads((DATA / "mlforecast_manifest.json").read_text())["conformal"]
    panel, _ = sample_panel()
    method_spec = zk.uncertainty.conformal(cv=config["windows"], by="unique_id", method=method)
    fc = zk.Forecaster({"last": zk.models.Naive()}, uncertainty=method_spec)
    quantiles = zk.interval(*(level / 100 for level in config["levels"]))
    fit = fc.fit(panel, config["h"], quantiles=quantiles)
    scores = fit.state["conformal"].sort(ID)
    reference = pl.read_parquet(DATA / "mlforecast_residuals.parquet").sort(ID)
    assert scores.select(*ID, "cutoff").equals(reference.select(*ID, "cutoff"))
    np.testing.assert_allclose(scores["error"], reference["error"], rtol=1e-10, atol=0)
    expected = (
        pl.read_parquet(DATA / "mlforecast_conformal.parquet")
        .filter(pl.col("method") == method)
        .sort(ID)
    )
    actual = fit.predict().sort(ID)
    assert actual.select(ID).equals(expected.select(ID))
    np.testing.assert_allclose(actual["pred"], expected["pred"], rtol=1e-8, atol=0)
    for level in config["levels"]:
        lower, upper = zk.interval(level / 100)
        for q, side in ((lower, "lo"), (upper, "hi")):
            np.testing.assert_allclose(
                actual[f"q{q}"], expected[f"pred-{side}-{level}"], rtol=1e-8, atol=0
            )


class Capture:
    def fit(self, X, y):
        self.X = X
        self.y = y
        self.future = []

    def predict(self, X):
        self.future.append(X.copy())
        return X[:, 1]


def benchmark_panel(h):
    history, _ = sample_panel()
    grid = history.extend(h)
    calendar = (pl.col("ds") % 7).cast(pl.Float64)
    return grid.replace(frame=grid.frame.with_columns(calendar=calendar), known="calendar").as_of(
        99
    )


first = zk.lag("y", 1)
rolling = first.rolling_mean(7).alias("rolling_mean_7")


@pytest.mark.parametrize(
    "model",
    [
        zk.models.Recursive(Capture(), features=[zk.lags("y", 1, 2), rolling], lookback=7),
        # MLForecast fixes both lags at the forecast origin for every direct horizon.
        zk.models.Direct(Capture(), features=[first, first.shift(1).alias("lag2"), rolling]),
    ],
)
def test_m4_daily_benchmark_inputs_all_horizons(model) -> None:
    h = json.loads((DATA / "mlforecast_manifest.json").read_text())["benchmark"]["h"]
    panel = benchmark_panel(h)
    expected = pl.read_parquet(DATA / "mlforecast_inputs.parquet").filter(mode=type(model).__name__)

    fitted = model.fit(panel, h)
    fitted.predict(panel, h)

    assert expected.height == len(fitted.models)
    for row in expected.iter_rows(named=True):
        learner = fitted.models[row["step"], ()].point
        np.testing.assert_array_equal(learner.X, row["train"])
        np.testing.assert_array_equal(learner.y, row["target"])
        np.testing.assert_array_equal(np.concatenate(learner.future), row["future"])
