"""Measure feature and transform overhead separately from expensive estimators."""

import polars as pl
import pytest

import zukunft as zk


@pytest.fixture(params=[10, 1000], ids=["10-series", "1000-series"])
def data(request):
    return zk.datasets.synthetic(n_series=request.param, length=365, h=14, seed=82)


@pytest.mark.parametrize("plan", ["windows", "mixed_scopes", "scaled_lags"])
def test_feature_plan(measure, data, plan):
    panel = data.train
    lag = zk.lag("y", 1)
    step = 1
    if plan == "windows":
        features = [zk.window(lag.mean().alias(f"mean{n}"), n) for n in (3, 7, 28)]
    elif plan == "mixed_scopes":
        features = [
            zk.lags("y", 1, 7, 14, 28),
            zk.window([lag.mean().alias("mean"), lag.std().alias("std")], 14),
            zk.history(lag.mean().alias("history")),
            zk.across(lag.mean().alias("market")),
            (pl.col("mean") - pl.col("history")).alias("delta"),
        ]
    else:
        panel = zk.transforms.plan_transforms([zk.transforms.scale("mean_abs", window=28)], panel)
        features = zk.lags("y", 1, 2, 3, 7, 14, 21, 28, 56)
        step = 7

    result = measure(lambda: panel.featurize(features, step=step).collect())

    assert len(result) == len(data.test) // data.h * 365


def _features():
    return [
        zk.lags("y", 1, 7, 14, 28),
        (zk.lag("y", 1) - zk.lag("y", 7)).alias("delta"),
        zk.fourier("time", 7, 2),
    ]


@pytest.mark.parametrize("strategy", ["Direct", "Recursive", "MultiOutput"])
def test_tabular_forecast(measure, data, strategy):
    from sklearn.dummy import DummyRegressor

    model = getattr(zk.models, strategy)(
        DummyRegressor(), features=_features(), transforms=[zk.transforms.scale(by="id")]
    )
    fc = zk.Forecaster({"model": model})

    result = measure(fc.forecast, data.train, h=data.h)

    assert len(result) == len(data.test)


@pytest.mark.parametrize("strategy", ["Direct", "Recursive"])
def test_tabular_lightgbm(measure, strategy):
    from lightgbm import LGBMRegressor

    data = zk.datasets.synthetic(n_series=100, length=365, h=14, seed=82)
    estimator = LGBMRegressor(
        n_estimators=100, random_state=82, n_jobs=1, verbosity=-1, force_col_wise=True
    )
    options = {"block": 7} if strategy == "Direct" else {}
    model = getattr(zk.models, strategy)(
        estimator,
        features=[*_features(), zk.lag("y", 1).rolling_mean(7).alias("ma")],
        transforms=[zk.transforms.scale(by="id")],
        **options,
    )
    fc = zk.Forecaster({"model": model})

    result = measure(fc.forecast, data.train, h=data.h)

    assert len(result) == len(data.test)


@pytest.mark.parametrize("transform", ["difference", "rolling", "insample_difference"])
def test_invert_transform(measure, transform):
    insample = transform == "insample_difference"
    data = zk.datasets.synthetic(n_series=256 if insample else 1000, length=365, h=28, seed=82)
    stage = (
        zk.transforms.scale("mean_abs", window=28)
        if transform == "rolling"
        else zk.transforms.diff(7)
    )
    stages = [stage]
    fitted, state = zk.transforms.fit_transforms(stages, data.train)
    if insample:
        pred = fitted.frame.select("id", "time", pl.col("y").alias("pred")).collect()
    else:
        pred = data.test.select("id", "time", pl.lit(1.0).alias("pred"))

    result = measure(zk.transforms.invert_transforms, stages, pred, state, data.train)

    assert result.shape == pred.shape
