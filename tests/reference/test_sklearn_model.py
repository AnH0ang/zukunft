"""Per-series exogenous regression as in StatsForecast SklearnModel and sktime YfromX."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


class LeastSquares:
    def fit(self, x, y):
        assert len(y) == 12
        self.beta = np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0]
        return self

    def predict(self, x):
        return x @ self.beta[:-1] + self.beta[-1]


def panel():
    t = np.tile(np.arange(16), 2)
    a = np.repeat([2, -3], 16)
    x = t % 5
    rows = pl.DataFrame({"id": a, "t": t, "x": x, "y": a * x + 1.0})
    return zk.Panel(rows.reverse(), keys="id", time="t", target="y", known="x", freq="1i").as_of(11)


def test_one_estimator_per_series(tmp_path):
    p = panel()
    template = LeastSquares()
    fit = zk.Forecaster({"m": zk.models.SklearnModel(template, known="x")}).fit(p, 2)
    assert not hasattr(template, "beta")
    assert fit.insample().height == 24
    pred = fit.predict(h=4).sort("id", "t")
    np.testing.assert_allclose(pred["pred"], [-5, -8, -11, 1, 5, 7, 9, 1])
    future = pl.col("t") > 11
    revised = p.replace(
        frame=p.frame.with_columns(
            x=pl.when(future).then(7).otherwise("x"), y=pl.when(future).then(1000).otherwise("y")
        )
    )
    np.testing.assert_allclose(
        fit.predict(data=revised).sort("id", "t")["pred"], [-20, -20, 15, 15]
    )
    fit.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).predict(), fit.predict())


def test_sklearn_model_requires_regression_and_covariates():
    with pytest.raises(ValueError, match="known input"):
        zk.models.SklearnModel(LeastSquares())
    with pytest.raises(TypeError, match="fit and predict"):
        zk.models.SklearnModel(object(), known="x")


def test_sklearn_ridge_with_calibration():
    linear = pytest.importorskip("sklearn.linear_model")
    model = zk.models.SklearnModel(linear.Ridge(alpha=1), known="x")
    fc = zk.Forecaster({"m": model}, uncertainty=zk.uncertainty.conformal(cv=2))
    pred = fc.forecast(panel(), h=2, quantiles=[0.25, 0.75]).sort("id", "t")
    x = np.arange(12) % 5
    for i, slope in enumerate((-3, 2)):
        beta = slope * np.sum((x - x.mean()) ** 2) / (1 + np.sum((x - x.mean()) ** 2))
        expected = 1 + slope * x.mean() + beta * (np.array([2, 3]) - x.mean())
        np.testing.assert_allclose(pred["pred"][2 * i : 2 * i + 2], expected)
    assert (pred["q0.25"] < pred["q0.75"]).all()
