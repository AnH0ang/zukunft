"""Check window model settings and input roles."""

import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(
    "model,kwargs,error",
    [
        (zk.models.SARIMAX, {"order": (1, 0)}, "3 nonnegative"),
        (zk.models.SARIMAX, {"seasonal_order": (1, 0, 0, 0)}, "period"),
        (zk.models.ARDL, {"lags": 1.5}, "integer"),
        (zk.models.DynamicFactor, {"factor_order": True}, "integer"),
        (zk.models.UnobservedComponents, {"seasonal": 0}, "integer"),
        (zk.models.STLForecast, {"season": 2.5}, "integer"),
        (zk.models.ARDL, {"causal": True}, "order"),
        (zk.models.ARDL, {"order": 2}, "known"),
        (zk.models.VARMAX, {"order": (0, 0)}, "positive"),
        (zk.models.Sktime, {"forecaster": object()}, "forecaster"),
    ],
)
def test_bad_configuration(model, kwargs, error):
    with pytest.raises((ValueError, TypeError), match=error):
        model(**kwargs)


def test_window_model_input_checks():
    frame = pl.DataFrame({"id": "a", "t": range(5), "y": range(5), "x": "text"})
    p = zk.Panel(frame, keys="id", time="t", target="y", freq="1i", known="x")
    model = zk.models.SARIMAX()
    with pytest.raises(ValueError, match=r"panel\.known"):
        model.replace(known="absent").inputs(p)
    with pytest.raises(ValueError, match="numeric"):
        model.replace(known="x").inputs(p)
    with pytest.raises(ValueError, match="finite target"):
        zk.Forecaster({"m": model}).fit(
            p.replace(frame=frame.with_columns(y=pl.lit(float("inf")))), 2
        )


def test_standalone_fit_checks_roles_and_rejects_flagged_history():
    p = zk.datasets.synthetic(n_series=2, length=20, h=2).train
    observed = p.replace(frame=p.frame.with_columns(x=pl.col("y")), observed="x")
    with pytest.raises(ValueError, match=r"panel\.known"):
        zk.models.ARDL(known="x").fit(observed, 2)
    for model in (zk.models.SARIMAX(), zk.models.VARMAX()):
        fc = zk.Forecaster(
            {"m": model}, preprocessing=[zk.preprocessing.censor(when=pl.col("y") > 0)]
        )
        with pytest.raises(ValueError, match="unflagged"):
            fc.fit(p, 2)


@pytest.mark.parametrize("shape", [(2, 3), (6,)])
def test_wrong_shape_cannot_reassign_the_series(shape):
    import numpy as np

    from zukunft.models.window import Window

    dates = pl.Series("time", [1, 2, 3])
    window = Window(pl.DataFrame({"id": ["a", "b"]}), dates, np.ones((3, 2)), None)
    with pytest.raises(ValueError, match="shape"):
        window.rows(dates, {"pred": np.ones(shape)})


@pytest.mark.parametrize(
    "settings,error",
    [
        ({"return_params": True}, "Unknown fit options"),
        ({"maxiter": True}, "maxiter"),
        ({"maxiter": 0}, "maxiter"),
        ({"tol": float("nan")}, "tol"),
        ({"tol": False}, "tol"),
    ],
)
def test_native_optimizer_settings(settings, error):
    panel = zk.datasets.synthetic(n_series=1, length=20, h=2).train
    with pytest.raises(ValueError, match=error):
        zk.Forecaster({"m": zk.models.SARIMAX(fit_kwargs=settings)}).fit(panel, 2)


def test_iteration_limit_reports_unconverged_fit():
    panel = zk.datasets.synthetic(n_series=1, length=24, h=2).train
    model = zk.models.SARIMAX(order=(1, 0, 1), fit_kwargs={"maxiter": 1})
    with pytest.warns(RuntimeWarning, match="before convergence"):
        pred = zk.Forecaster({"m": model}).forecast(panel, 2)
    assert pred["pred"].is_finite().all()


def test_invalid_filter_candidates_are_rejected():
    import numpy as np

    from zukunft.models.statespace.base import stationary_covariance
    from zukunft.models.window import Window

    with pytest.raises(ValueError, match="stable transition"):
        stationary_covariance(np.eye(1), np.eye(1))

    dates = pl.Series("time", [1, 2, 3])
    window = Window(pl.DataFrame({"id": ["a"]}), dates, np.ones(3), None)
    model = zk.models.SARIMAX(order=(0, 0, 0))
    # A zero innovation variance is invalid. The optimizer must be able to move on.
    assert model.loss(np.array([0.0]), window) > 1e20
    assert model.loss(np.array([1.0]), window) < 2.0
