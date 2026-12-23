"""Time feature construction, tabular forecasts and transform inversion on daily panels."""

import numpy as np
import polars as pl
import pytest
from numpy.lib.stride_tricks import sliding_window_view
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


@pytest.mark.benchmark(group="featurize")
def test_shuffled_clamped_lags(benchmark, panel):
    rows = panel.frame.collect().sample(fraction=1, shuffle=True, seed=82)
    shuffled = panel.replace(frame=rows)
    distances = range(1, 33)
    features = zk.lags("y", *distances)
    result = benchmark(lambda: shuffled.featurize(features, step=14).collect())

    # Lags 1 through 14 all read the same row at this forecast origin.
    expected = panel.frame.select(
        "id",
        "time",
        *(pl.col("y").shift(max(k, 14)).over("id").alias(f"y_lag{k}") for k in distances),
    ).collect()
    assert_frame_equal(result, expected)


class _LastValue:
    """Copy the first feature so that estimator cost stays small and predictions are testable."""

    def fit(self, X, y):
        self.outputs = y.shape[1] if y.ndim == 2 else 1

    def predict(self, X):
        return np.repeat(X[:, :1], self.outputs, axis=1)


class _FeatureMean:
    """Make every input affect the forecast without timing estimator training."""

    def fit(self, X, y):
        pass

    def predict(self, X):
        return X.mean(axis=1)


def _features():
    return [
        zk.lags("y", 1, 7, 14, 28),
        (zk.lag("y", 1) - zk.lag("y", 7)).alias("delta"),
        zk.fourier("time", 7, 2),
    ]


def _history(daily):
    # The seeded panels have equal-length series sorted by id and time.
    n_series = daily.test["id"].n_unique()
    y = daily.train.frame.select("y").drop_nulls().collect()["y"]
    return y.to_numpy().reshape(n_series, -1)


def _check_predictions(result, daily, expected):
    assert_frame_equal(result.select("id", "time"), daily.test.select("id", "time"))
    np.testing.assert_allclose(result["pred"], expected.ravel())


@pytest.mark.benchmark(group="tabular")
@pytest.mark.parametrize("strategy", ["Direct", "Recursive", "MultiOutput"])
def test_tabular_forecast(benchmark, daily, strategy):
    model = getattr(zk.models, strategy)(
        _LastValue(), features=_features(), transforms=[zk.transforms.scale(by="id")], dtype=float
    )
    fc = zk.Forecaster({"model": model})
    result = benchmark(fc.forecast, daily.train, h=daily.h)
    _check_predictions(result, daily, np.repeat(_history(daily)[:, -1], daily.h))


@pytest.fixture
def direct(daily):
    # The weekly mean is invariant across all 14 models. Lag 1 changes with the step.
    week = zk.window(zk.lag("y", daily.h).mean().alias("week"), 7)
    return zk.models.Direct(_FeatureMean(), features=[week, zk.lag("y", 1)], dtype=float)


def _check_direct(result, daily):
    history = _history(daily)
    weeks = sliding_window_view(history, 7, axis=1)[:, -daily.h :]
    _check_predictions(result, daily, (weeks.mean(axis=2) + history[:, -1:]) / 2)


@pytest.mark.benchmark(group="fit")
def test_direct_shared_fit(benchmark, daily, direct):
    fitted = benchmark(direct.fit, daily.train, daily.h)
    _check_direct(fitted.predict(daily.train, daily.h), daily)


@pytest.mark.benchmark(group="predict")
def test_direct_cached_prediction(benchmark, daily, direct):
    fitted = direct.fit(daily.train, daily.h)
    result = benchmark(fitted.predict, daily.train, daily.h)
    _check_direct(result, daily)


@pytest.mark.benchmark(group="training-frame")
def test_multioutput_training_frame(benchmark, daily):
    # Wide lags on a composite key exercise the compact series IDs used for shifts.
    rows = daily.train.frame.select(
        (pl.col("id") // 10).alias("store"), (pl.col("id") % 10).alias("item"), "time", "y"
    ).collect()
    panel = daily.train.replace(frame=rows, keys=["store", "item"])
    lags = range(1, 33)
    model = zk.models.MultiOutput(_LastValue(), features=zk.lags("y", *lags))
    result = benchmark(lambda: model.training_frame(panel, h=daily.h).collect())

    # Read each row in chronological order, from the oldest lag to the last label.
    columns = [f"y_lag{k}" for k in reversed(lags)] + model.targets(panel, daily.h)
    width = len(lags) + daily.h
    expected = sliding_window_view(_history(daily), width, axis=1)
    np.testing.assert_array_equal(result.select(columns).to_numpy(), expected.reshape(-1, width))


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
    history = _history(daily)
    if method == "difference":
        expected = np.hstack([history[:, -7:] + 1, history[:, -7:] + 2])
    else:
        expected = np.repeat(np.abs(history[:, -28:]).mean(axis=1), daily.h)
    np.testing.assert_allclose(result["pred"], expected.ravel())


@pytest.mark.benchmark(group="invert")
def test_invert_pipeline(benchmark, daily):
    stages = [
        zk.transforms.log1p(),
        zk.transforms.diff(7),
        zk.transforms.scale("mean_abs", window=28),
    ]
    _, state = zk.transforms.fit_transforms(stages, daily.train)
    # Transform the holdout in NumPy using only training changes for the divisor.
    history = _history(daily)
    actual = daily.test["y"].to_numpy().reshape(-1, daily.h)
    values = np.log1p(np.hstack([history, actual]))
    changes = values[:, 7:] - values[:, :-7]
    scale = np.abs(changes[:, -daily.h - 28 : -daily.h]).mean(axis=1, keepdims=True)
    pred = daily.test.select("id", "time").with_columns(
        pl.Series("pred", (changes[:, -daily.h :] / scale).ravel())
    )
    result = benchmark(zk.transforms.invert_transforms, stages, pred, state, daily.train)
    _check_predictions(result, daily, actual)


@pytest.mark.benchmark(group="predict")
def test_recursive_lag_prediction(benchmark, daily):
    model = zk.models.Recursive(
        _FeatureMean(), features=zk.lags("y", *range(1, 29)), lookback=28, dtype=float
    )
    fitted = model.fit(daily.train, daily.h)
    result = benchmark(fitted.predict, daily.train, daily.h)
    tail = _history(daily)[:, -28:]
    for _ in range(daily.h):
        tail = np.column_stack([tail, tail[:, -28:].mean(axis=1)])
    _check_predictions(result, daily, tail[:, 28:])


@pytest.mark.benchmark(group="predict")
def test_recursive_window_prediction(benchmark, daily):
    lag = zk.lag("y", 1)
    model = zk.models.Recursive(
        _FeatureMean(),
        features=[lag, zk.window([lag.mean().alias("mean"), lag.max().alias("peak")], 7)],
        dtype=float,
    )
    fitted = model.fit(daily.train, daily.h)
    result = benchmark(fitted.predict, daily.train, daily.h)
    tail = _history(daily)[:, -7:]
    for _ in range(daily.h):
        week = tail[:, -7:]
        forecast = (week[:, -1] + week.mean(axis=1) + week.max(axis=1)) / 3
        tail = np.column_stack([tail, forecast])
    _check_predictions(result, daily, tail[:, 7:])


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
