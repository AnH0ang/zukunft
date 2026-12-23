"""Forecasts and 80% intervals from statsmodels 0.15.0."""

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


def test_native_local_per_series_cutoffs(series):
    cuts = pl.DataFrame({"id": ["a", "b"], "fold": 0, "cutoff": [35, 38]})
    spec = zk.Forecaster({"m": zk.models.SARIMAX(order=(0, 1, 0))})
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
