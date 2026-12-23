"""Time feature construction, tabular forecasts and transform inversion on daily panels."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import zukunft as zk


@pytest.mark.benchmark(group="featurize")
@pytest.mark.parametrize("plan", ["windows", "mixed", "scaled-lags"])
def test_feature_plan(benchmark, panel, plan):
    lag = zk.lag("y", 1)
    step = 1
    if plan == "windows":
        features = [zk.window(lag.mean().alias(f"mean{n}"), n) for n in (3, 7, 28)]
        column = "mean7"
        expected = pl.col("y").shift(1).rolling_mean(7, min_samples=1)
    elif plan == "mixed":
        features = [
            zk.lags("y", 1, 7, 14, 28),
            zk.window([lag.mean().alias("mean"), lag.std().alias("std")], 14),
            zk.history(lag.mean().alias("history")),
            zk.across(lag.mean().alias("market")),
            (pl.col("mean") - pl.col("history")).alias("delta"),
        ]
        column = "delta"
        prev = pl.col("y").shift(1)
        expected = prev.rolling_mean(14, min_samples=1) - prev.mean()
    else:
        features = zk.lags("y", 1, 2, 3, 7, 14, 21, 28, 56)
        step = 7
        column = "y_lag14"
        y = pl.col("y")
        expected = y.shift(14) / y.shift(step).abs().rolling_mean(28, min_samples=1)

    reference = panel.frame.select(expected.over("id").alias(column)).collect()
    if plan == "scaled-lags":
        panel = zk.transforms.plan_transforms([zk.transforms.scale("mean_abs", window=28)], panel)
    result = benchmark(lambda: panel.featurize(features, step=step).collect())
    assert_series_equal(result[column], reference[column])


class _LastValue:
    """Copy the first feature so that estimator cost stays small and predictions are testable."""

    def fit(self, X, y):
        self.outputs = y.shape[1] if y.ndim == 2 else 1

    def predict(self, X):
        return np.repeat(X[:, :1], self.outputs, axis=1)


def _features():
    return [
        zk.lags("y", 1, 7, 14, 28),
        (zk.lag("y", 1) - zk.lag("y", 7)).alias("delta"),
        zk.fourier("time", 7, 2),
    ]


def _check_last(result, daily):
    assert_frame_equal(result.select("id", "time"), daily.test.select("id", "time"))
    last = daily.train.frame.drop_nulls("y").group_by("id").last().sort("id").collect()
    np.testing.assert_allclose(result["pred"], np.repeat(last["y"].to_numpy(), daily.h))


@pytest.mark.benchmark(group="tabular")
@pytest.mark.parametrize("strategy", ["Direct", "Recursive", "MultiOutput"])
def test_tabular_forecast(benchmark, daily, strategy):
    model = getattr(zk.models, strategy)(
        _LastValue(), features=_features(), transforms=[zk.transforms.scale(by="id")], dtype=float
    )
    fc = zk.Forecaster({"model": model})
    result = benchmark(fc.forecast, daily.train, h=daily.h)
    _check_last(result, daily)


@pytest.mark.benchmark(group="invert")
@pytest.mark.parametrize("method", ["difference", "rolling-scale"])
def test_invert_transform(benchmark, daily, method):
    stage = (
        zk.transforms.diff(7)
        if method == "difference"
        else zk.transforms.scale("mean_abs", window=28)
    )
    _, state = zk.transforms.fit_transforms([stage], daily.train)
    pred = daily.test.select("id", "time", pl.lit(1.0).alias("pred"))
    result = benchmark(zk.transforms.invert_transforms, [stage], pred, state, daily.train)
    assert_frame_equal(result.select("id", "time"), pred.select("id", "time"))
    n_series = daily.test["id"].n_unique()
    history = (
        daily.train.frame.drop_nulls("y").select("y").collect().to_numpy().reshape(n_series, -1)
    )
    if method == "difference":
        expected = np.hstack([history[:, -7:] + 1, history[:, -7:] + 2])
    else:
        expected = np.repeat(np.abs(history[:, -28:]).mean(axis=1), daily.h)
    np.testing.assert_allclose(result["pred"], expected.ravel())


@pytest.mark.benchmark(group="predict")
def test_recursive_window_prediction(benchmark, daily):
    lag = zk.lag("y", 1)
    model = zk.models.Recursive(
        _LastValue(),
        features=[lag, zk.window([lag.mean().alias("mean"), lag.max().alias("peak")], 7)],
        dtype=float,
    )
    fitted = model.fit(daily.train, daily.h)
    result = benchmark(fitted.predict, daily.train, daily.h)
    _check_last(result, daily)


@pytest.mark.benchmark(group="encode")
def test_one_hot(benchmark, panel):
    from zukunft.models.tabular.estimators import Encoder

    rows = panel.frame.select(
        (pl.col("time").dt.ordinal_day() % 32).cast(pl.String).alias("day"), "y"
    ).collect()
    model = zk.models.Direct(_LastValue())
    encoder = Encoder.fit(rows, ("day", "y"), model)
    X, unseen = benchmark(encoder.encode, rows)
    assert X.shape == (rows.height, 33)
    np.testing.assert_array_equal(X[:, :-1].sum(axis=1), 1)
    np.testing.assert_allclose(X[:, -1], rows["y"])
    assert unseen.sum() == 0


@pytest.mark.benchmark(group="transform")
def test_transform_pipeline(benchmark, daily):
    stages = [zk.transforms.log1p(), zk.transforms.diff(7), zk.transforms.scale(by="id")]

    def fit_and_apply():
        scaled, _ = zk.transforms.fit_transforms(stages, daily.train)
        return scaled.frame.collect()

    result = benchmark(fit_and_apply)
    stats = result.group_by("id").agg(pl.col("y").mean(), pl.col("y").std(ddof=0).alias("std"))
    np.testing.assert_allclose(stats["y"], 0, atol=1e-12)
    np.testing.assert_allclose(stats["std"], 1)


@pytest.mark.benchmark(group="tabular-lightgbm")
@pytest.mark.parametrize("strategy", ["Direct", "Recursive"])
def test_tabular_lightgbm(benchmark, strategy):
    backend = pytest.importorskip("lightgbm")
    daily = zk.datasets.synthetic(n_series=100, length=365, h=14, seed=82)
    regressor = backend.LGBMRegressor(
        n_estimators=100, random_state=82, n_jobs=1, verbosity=-1, force_col_wise=True
    )
    model = getattr(zk.models, strategy)(
        regressor,
        features=[*_features(), zk.lag("y", 1).rolling_mean(7).alias("week")],
        transforms=[zk.transforms.scale(by="id")],
        **({"block": 7} if strategy == "Direct" else {}),
    )
    fc = zk.Forecaster({"model": model})
    result = benchmark(fc.forecast, daily.train, h=daily.h)
    assert_frame_equal(result.select("id", "time"), daily.test.select("id", "time"))
    assert result["pred"].is_finite().all(ignore_nulls=False)
