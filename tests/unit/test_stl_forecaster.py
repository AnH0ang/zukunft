"""Component model settings and integration for STLForecaster."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.fixture
def stl_panel():
    t = np.arange(60)
    values = np.sqrt(t) + np.sin(t) + np.random.default_rng(42).normal(size=len(t))
    rows = pl.DataFrame({"id": "a", "t": t, "y": values, "x": np.sqrt(t)})
    return zk.Panel(rows, keys="id", time="t", target="y", known="x", freq="1i").as_of(55)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"season": 1}, "season"),
        ({"seasonal": 4}, "seasonal"),
        ({"inner_iter": 0}, "inner_iter"),
        ({"outer_iter": -1}, "outer_iter"),
        ({"inner_iter": True}, "inner_iter"),
        ({"forecaster_seasonal": "last"}, "Statistical"),
        ({"forecaster_trend": zk.models.Naive(transforms=[zk.transforms.diff()])}, "transforms"),
    ],
)
def test_stl_forecaster_validates_components(kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        zk.models.STLForecaster(**kwargs)


def test_stl_forecaster_recombines_each_component_and_uses_known_values(stl_panel):
    trend = zk.models.PolynomialTrend(degree=0, known="x")
    model = zk.models.STLForecaster(
        season=4,
        forecaster_trend=trend,
        forecaster_seasonal=zk.models.Constant(5.0),
        forecaster_resid=zk.models.Constant(-2.0),
    )
    spec = zk.Forecaster({"stl": model})
    result = spec.fit(stl_panel, 4)
    baseline = result.predict()["pred"].to_numpy()
    changed = stl_panel.replace(
        frame=stl_panel.frame.with_columns(
            x=pl.when(pl.col("t") == 57).then(50.0).otherwise(pl.col("x"))
        )
    )
    effect = result.predict(data=changed)["pred"].to_numpy() - baseline
    np.testing.assert_allclose(effect[[0, 2, 3]], 0.0, atol=1e-10)
    assert abs(effect[1]) > 1
    zero = model.replace(forecaster_seasonal=zk.models.Constant(0.0))
    without_season = zk.Forecaster({"stl": zero}).forecast(stl_panel, h=4)
    np.testing.assert_allclose(baseline - without_season["pred"].to_numpy(), 5.0)


def test_stl_forecaster_conformal_intervals(stl_panel):
    model = zk.models.STLForecaster(4)
    native = zk.Forecaster({"stl": model})
    with pytest.raises(ValueError, match="conformal"):
        native.forecast(stl_panel, h=2, quantiles=[0.25, 0.75])
    calibrated = native.replace(uncertainty=zk.uncertainty.conformal(cv=5))
    result = calibrated.forecast(stl_panel, h=2, quantiles=[0.25, 0.75])
    np.testing.assert_allclose(result["pred"], native.forecast(stl_panel, h=2)["pred"])
    assert (result["q0.25"] <= result["q0.75"]).all()
