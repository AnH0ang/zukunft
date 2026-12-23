"""Forecasts and 80% intervals from statsmodels 0.15.0 and sktime 1.3.0."""

from datetime import date

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def series():
    rng = np.random.default_rng(42)
    t = np.arange(44)
    x = np.sin(t * 0.47)
    y = [rng.normal(size=len(t)) + x + i for i in range(2)]
    frame = pl.DataFrame(
        {
            "id": np.repeat(["a", "b"], len(t)),
            "t": np.tile(t, 2),
            "x": np.tile(x, 2),
            "y": np.concatenate(y),
        }
    ).sample(fraction=1, shuffle=True, seed=2)
    return zk.Panel(frame, keys="id", time="t", target="y", known="x", freq="1i").as_of(39)


# statsmodels.tsa.api, trained on the first 40 rows, get_prediction(40, 42).
@pytest.mark.parametrize(
    "model, point, lower",
    [
        (
            zk.models.ARDL(2, 1, known="x"),
            [0.58960656, 0.615500447, 0.927584913],
            [-0.381983526, -0.357837567, -0.083286141],
        ),
        (
            zk.models.SARIMAX(known="x"),
            [-0.061879633, 0.393114536, 0.748070169],
            [-1.107244144, -0.652514243, -0.297558744],
        ),
        (
            zk.models.UnobservedComponents(known="x"),
            [-0.009367686, 0.430990107, 0.786185805],
            [-1.080298369, -0.639940576, -0.284744879],
        ),
        (
            zk.models.STLForecast(season=4, known="x"),
            [-0.564179159, -0.338171912, 0.813406032],
            [-1.32879577, -1.120396564, 0.030370718],
        ),
        (
            zk.models.VARMAX(known="x"),
            [-0.087478074, 0.433434049, 0.77759211, 0.888512332, 1.346032063, 1.812451645],
            [-1.124176279, -0.609692585, -0.265701565, 0.004675568, 0.449631951, 0.915957668],
        ),
        (
            # The default optimizer stops early near a variance boundary. Reference
            # fit used method="bfgs", gtol=1e-8, maxiter=300 to refine that estimate.
            zk.models.DynamicFactor(known="x", fit_kwargs={"maxiter": 300}),
            [-0.009882685, 0.430476965, 0.785674158, 0.895713940, 1.443401593, 1.885170261],
            [-1.054403378, -0.614043729, -0.258846536, -0.022359809, 0.525327392, 0.967095607],
        ),
    ],
)
def test_statsmodels_estimates(series, model, point, lower, tmp_path):
    if not model.multivariate:
        series = series.replace(frame=series.frame.filter(id="a"))
    fitted = zk.Forecaster({"m": model}).fit(series, 3)
    pred = fitted.predict(quantiles=[0.1, 0.5, 0.9]).sort("id", "t")
    # The latent factor optimizer approaches a variance boundary.
    tol = 0.0005 if isinstance(model, zk.models.DynamicFactor) else 0.0002
    np.testing.assert_allclose(pred["pred"], point, atol=tol)
    np.testing.assert_allclose(pred["q0.1"], lower, atol=tol)
    np.testing.assert_allclose(pred["q0.5"], pred["pred"])
    np.testing.assert_allclose(pred["q0.9"], 2 * np.asarray(point) - lower, atol=2 * tol)
    assert fitted.residuals()["residual"].is_finite().all()
    fitted.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).predict(h=1), fitted.predict(h=1))


def test_changed_future_covariate_and_cutoff(series):
    model = zk.models.ARDL(known="x", transforms=[zk.transforms.scale()])
    spec = zk.Forecaster({"m": model})
    fit = spec.fit(series, 3)
    future = pl.col("t") > 39
    revised = series.replace(
        frame=series.frame.with_columns(y=pl.when(future).then(1e8).otherwise("y"))
    )
    assert_frame_equal(fit.predict(), spec.forecast(revised, 3))
    scenario = series.replace(
        frame=series.frame.with_columns(x=pl.when(future).then(pl.col("x") + 3).otherwise("x"))
    )
    assert not fit.predict(data=scenario)["pred"].equals(fit.predict()["pred"])
    with pytest.raises(ValueError, match="Refit"):
        fit.predict(data=series.as_of(37))
    with pytest.raises(ValueError, match="finite known"):
        spec.fit(series.replace(frame=series.frame.with_columns(x=pl.lit(np.nan))), 3)


def test_sktime_clones_and_orders_series(series, tmp_path):
    naive = pytest.importorskip("sktime.forecasting.naive")
    estimator = naive.NaiveForecaster(sp=4, strategy="mean")
    spec = zk.Forecaster({"m": zk.models.Sktime(estimator)})
    fitted = spec.fit(series, 3, quantiles=zk.interval(0.8))
    assert not estimator.is_fitted
    pred = fitted.predict(where=pl.col("id") == "a")
    np.testing.assert_allclose(pred["pred"], [-0.202976943, -0.526845252, 0.679240565])
    np.testing.assert_allclose(pred["q0.9"], [1.044231317, 0.720363007, 1.926448824])
    assert_frame_equal(pred, fitted.predict().filter(id="a"))
    fitted.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).predict(), fitted.predict())
    with pytest.raises(ValueError, match="exogenous"):
        zk.models.Sktime(estimator, known="x")
    with pytest.raises(ValueError, match="multivariate"):
        zk.models.Sktime(estimator, multivariate=True)
    with pytest.raises(ValueError, match="dates"):
        zk.Forecaster({"m": zk.models.Sktime(estimator, calendar=True)}).fit(series, 3)


def test_sktime_joint_and_calendar(series):
    var = pytest.importorskip("sktime.forecasting.var_reduce")
    grid = series.frame.with_columns(t=pl.date(2020, 1, 1) + pl.duration(days=pl.col("t")))
    dated = zk.Panel(grid, keys="id", time="t", target="y", freq="1d").as_of(date(2020, 2, 9))
    model = zk.models.Sktime(var.VARReduce(lags=1), calendar=True, multivariate=True)
    spec = zk.Forecaster({"sktime": model, "native": zk.models.VAR()})
    fitted = spec.fit(dated, 3)
    residuals = fitted.residuals().filter(model="sktime")
    assert len(residuals) == 2 * 39
    assert residuals["residual"].is_finite().all()
    pred = fitted.predict(where=pl.col("id") == "b")
    np.testing.assert_allclose(
        pred.filter(model="sktime")["pred"], pred.filter(model="native")["pred"]
    )


def test_sktime_calendar_preserves_timezone_and_precision():
    pytest.importorskip("sktime")
    from zukunft.models.external.sktime import _index

    start = 1_700_000_000_000_000_001
    dates = pl.Series(range(start, start + 5), dtype=pl.Datetime("ns", "Europe/Berlin"))
    index = _index(dates, 0, True)
    assert str(index.tz) == "Europe/Berlin"
    assert index[0].value == start
    assert index.freq.nanos == 1


def test_sktime_irregular_calendar_index(series):
    naive = pytest.importorskip("sktime.forecasting.naive")
    months = series.frame.with_columns(
        t=pl.date(2020, 1, 15).dt.offset_by(pl.format("{}mo", pl.col("t")))
    )
    panel = zk.Panel(months, keys="id", time="t", target="y", freq="1mo")
    model = zk.models.Sktime(naive.NaiveForecaster(), calendar=True)
    with pytest.raises(ValueError, match="calendar=False"):
        zk.Forecaster({"m": model}).fit(panel, 1)


def test_sktime_known_inputs(series):
    compose = pytest.importorskip("sktime.forecasting.compose")
    from sklearn.linear_model import LinearRegression

    estimator = compose.make_reduction(LinearRegression(), window_length=3)
    model = zk.models.Sktime(estimator, known="x")
    fit = zk.Forecaster({"m": model}).fit(series, 3)
    scenario = series.replace(
        frame=series.frame.with_columns(
            x=pl.when(pl.col("t") > 39).then(pl.col("x") + 3).otherwise("x")
        )
    )
    assert not fit.predict()["pred"].equals(fit.predict(data=scenario)["pred"])


def test_sktime_decline_curve():
    arps = pytest.importorskip("sktime.forecasting.arps_dca")
    data = pl.DataFrame({"id": "rate", "n": range(16), "y": 80 * 0.9 ** np.arange(16)})
    panel = zk.Panel(data, keys="id", time="n", target="y", freq="1i")
    fc = zk.Forecaster({"decay": zk.models.Sktime(arps.ArpsExponential(random_state=7))})
    np.testing.assert_allclose(fc.forecast(panel, 3)["pred"], 80 * 0.9 ** np.arange(16, 19))


def test_sktime_fixed_horizon(series):
    compose = pytest.importorskip("sktime.forecasting.compose")
    from sklearn.linear_model import Ridge

    reduction = compose.make_reduction(Ridge(), strategy="direct", window_length=3)
    fit = zk.Forecaster({"m": zk.models.Sktime(reduction)}).fit(series, 3)
    assert fit.predict().height == 6
    with pytest.raises(ValueError, match="fitted horizon"):
        fit.predict(h=2)
    with pytest.raises(ValueError, match="fitted values"):
        fit.insample()


def test_external_local_per_series_cutoffs(series):
    naive = pytest.importorskip("sktime.forecasting.naive")
    cuts = pl.DataFrame({"id": ["a", "b"], "fold": 0, "cutoff": [35, 38]})
    spec = zk.Forecaster({"m": zk.models.Sktime(naive.NaiveForecaster())})
    result = zk.backtest(spec, series, cuts, h=1).sort("id")
    assert result["t"].to_list() == [36, 39]
    expected = (
        series.frame.collect()
        .join(cuts, on="id")
        .filter(pl.col("t") == pl.col("cutoff"))
        .sort("id")
    )
    np.testing.assert_array_equal(result["pred"], expected["y"])


@pytest.mark.parametrize("model", [zk.models.ARDL(known="x"), zk.models.VARMAX()])
def test_differenced_native_predictions(series, model):
    diff = model.replace(transforms=[zk.transforms.diff()])
    spec = zk.Forecaster({"m": diff}, uncertainty=zk.uncertainty.conformal(cv=2))
    predictions = spec.forecast(series, h=2, quantiles=[0.25, 0.75]).sort("id", "t")
    data = (
        series.frame.sort("id", "t")
        .with_columns(y=pl.col("y").diff().over("id"))
        .filter(pl.col("t") > 0)
    )
    changes = zk.Forecaster({"m": model}).forecast(series.replace(frame=data), h=2).sort("id", "t")
    anchors = series.frame.filter(t=39).collect().sort("id")["y"].to_numpy()
    expected = anchors[:, None] + changes["pred"].to_numpy().reshape(2, 2).cumsum(axis=1)
    np.testing.assert_allclose(predictions["pred"], expected.ravel())
    assert predictions["q0.25"].is_finite().all()


def test_sktime_arar_intervals():
    arar = pytest.importorskip("sktime.forecasting.arar")
    t = np.arange(82)
    y = 100 + 1.23 * t + 7 * np.sin(t * np.pi / 6) + np.random.default_rng(42).normal(size=len(t))
    frame = pl.DataFrame({"id": "s", "t": t, "y": y})
    panel = zk.Panel(frame, keys="id", target="y", time="t", freq="1i")
    fc = zk.Forecaster({"a": zk.models.Sktime(arar.ARARForecaster())})
    result = fc.forecast(panel, 3, quantiles=zk.interval(0.8))
    np.testing.assert_allclose(result["pred"], [193.498035624, 198.916601953, 203.632389714])
    np.testing.assert_allclose(result["q0.1"], [191.55010087, 196.55034903, 201.09122866])


def test_sktime_insample_propagates_unrelated_errors(series, monkeypatch):
    naive = pytest.importorskip("sktime.forecasting.naive")
    spec = zk.Forecaster({"m": zk.models.Sktime(naive.NaiveForecaster())})
    fitted = spec.fit(series, 3)

    def missing_label(self, **kwargs):
        raise KeyError("missing label")

    monkeypatch.setattr(naive.NaiveForecaster, "predict", missing_label)
    with pytest.raises(KeyError, match="missing label"):
        fitted.insample()


def test_sktime_output_order_and_missing_labels(series, monkeypatch):
    var = pytest.importorskip("sktime.forecasting.var_reduce")
    spec = zk.Forecaster({"joint": zk.models.Sktime(var.VARReduce(lags=1), multivariate=True)})
    fitted = spec.fit(series, 3)
    expected = fitted.predict()
    predict = var.VARReduce.predict

    def reverse_estimates(self, **kwargs):
        return predict(self, **kwargs).iloc[::-1, ::-1]

    monkeypatch.setattr(var.VARReduce, "predict", reverse_estimates)
    assert_frame_equal(fitted.predict(), expected)

    def rename_estimates(self, **kwargs):
        return predict(self, **kwargs).rename(columns={"y1": "y2"})

    monkeypatch.setattr(var.VARReduce, "predict", rename_estimates)
    with pytest.raises(ValueError, match="target names"):
        fitted.predict()
