"""Trend extrapolation, seasonal means, and constrained smoothing."""

from datetime import date, datetime

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.mark.parametrize(
    "model",
    [
        zk.models.PolynomialTrend(degree=2, known="promo"),
        zk.models.SplineTrend(degree=3, extrapolation="linear", known="promo"),
    ],
)
def test_trends_keep_series_and_regressors_aligned(model, trend_panel, tmp_path):
    frame = trend_panel.frame.with_columns(promo=pl.col("t") % 2).with_columns(
        y=pl.col("y") + 5 * pl.col("promo")
    )
    panel = trend_panel.replace(frame=frame, known="promo")
    changed = panel.replace(
        frame=frame.reverse().with_columns(y=pl.when(pl.col("t") > 19).then(9999).otherwise("y"))
    )
    fc = zk.Forecaster({"trend": model})
    fitted = fc.fit(panel.as_of(19), h=4)
    forecast = fitted.predict()
    components = fitted.components()

    assert_frame_equal(fc.forecast(changed.as_of(19), h=4), forecast)
    np.testing.assert_allclose(
        forecast["pred"], frame.filter(pl.col("t").is_between(20, 23)).collect()["y"]
    )
    np.testing.assert_allclose(components["covariates"], [0, 5] * 8, atol=1e-10)
    np.testing.assert_allclose(components["trend"] + components["covariates"], forecast["pred"])
    np.testing.assert_allclose(fitted.residuals()["residual"], 0, atol=1e-10)
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)
    assert_frame_equal(restored.predict(), forecast)
    # Advance the origin without refitting. The original scaling and knots still apply.
    updated = restored.predict(data=changed.as_of(21), h=2)
    np.testing.assert_allclose(updated["pred"], forecast.filter(pl.col("t") > 21)["pred"])
    trimmed = changed.replace(frame=changed.frame.filter(pl.col("t") >= pl.col("id") + 2))
    np.testing.assert_allclose(
        restored.predict(data=trimmed.as_of(21), h=2)["pred"], updated["pred"]
    )


@pytest.mark.parametrize(
    "freq, times",
    [
        ("2i", range(11, 43, 2)),
        ("1mo", pl.date_range(date(2021, 1, 1), date(2022, 4, 1), "1mo", eager=True)),
        ("1d", pl.date_range(date(2021, 1, 1), date(2021, 1, 16), "1d", eager=True)),
        (
            "2h",
            pl.datetime_range(datetime(2021, 1, 1), datetime(2021, 1, 2, 6), "2h", eager=True),
        ),
    ],
)
def test_sliding_backtest_advances_trend_without_refitting(freq, times):
    frame = pl.DataFrame({"id": 0, "t": times, "y": range(16)})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq=freq)
    fc = zk.Forecaster(
        {
            "poly": zk.models.PolynomialTrend(),
            "spline": zk.models.SplineTrend(extrapolation="linear"),
        }
    )
    folds = zk.splits.sliding(h=1, history=8, folds=3)
    forecast = zk.backtest(fc, panel, folds, refit=False)
    np.testing.assert_allclose(forecast["pred"], forecast["actual"])


@pytest.mark.parametrize("start", [0, 26])
def test_trend_update_can_extend_or_replace_training_window(trend_panel, start):
    history = trend_panel.replace(frame=trend_panel.frame.filter(pl.col("t") >= 8))
    update = trend_panel.replace(frame=trend_panel.frame.filter(pl.col("t") >= start))
    fc = zk.Forecaster(
        {
            "poly": zk.models.PolynomialTrend(),
            "spline": zk.models.SplineTrend(degree=3, extrapolation="linear"),
        }
    )
    fitted = fc.fit(history.as_of(19), h=2)
    forecast = fitted.predict(data=update, quantiles=[0.1, 0.9])
    expected = (forecast["id"] + 1) * (forecast["t"] + 1)
    for column in ("pred", "q0.1", "q0.9"):
        np.testing.assert_allclose(forecast[column], expected)


def test_polynomial_without_intercept_uses_zero_based_time():
    model = zk.models.PolynomialTrend(with_intercept=False)
    frame = pl.DataFrame({"id": 0, "t": range(100, 105), "y": [99, 2, 4, 6, 8]})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    forecast = zk.Forecaster({"slope": model}).forecast(panel, h=2)
    np.testing.assert_allclose(forecast["pred"], [10, 12])


def test_seasonal_means_include_partial_cycle_and_count_each_phase():
    # Three observations for phase zero and two each for the others.
    frame = pl.DataFrame({"id": 0, "t": range(8), "y": [1, 10, 4, 3, 14, 8, 8, 999]})
    panel = zk.Panel(frame.reverse(), keys="id", time="t", target="y", freq="1i")
    model = zk.models.SeasonalAverage(season="3i")
    fitted = zk.Forecaster({"season": model}).fit(panel.as_of(6), h=4)
    forecast = fitted.predict(quantiles=[0.1, 0.9])
    assert forecast["pred"].to_list() == [12, 6, 4, 12]
    assert fitted.insample()["pred"].to_list() == [4, 12, 6, 4, 12, 6, 4]
    assert forecast["q0.9"][0] - 12 > forecast["q0.9"][2] - 4
    assert fitted.sample(n=5, seed=2).height == 20


@pytest.mark.parametrize(
    "model, changes, message",
    [
        (zk.models.PolynomialTrend(), {"degree": -1}, "non-negative"),
        (zk.models.PolynomialTrend(), {"degree": True}, "non-negative"),
        (zk.models.PolynomialTrend(), {"degree": 0, "with_intercept": False}, "intercept"),
        (zk.models.SplineTrend(), {"degree": 0}, "positive"),
        (zk.models.SplineTrend(), {"n_knots": 1}, "at least two"),
        (zk.models.SplineTrend(), {"extrapolation": "flat"}, "extrapolation"),
        (zk.models.AutoCES(), {"model": "S"}, "season > 1"),
        (zk.models.AutoCES(), {"model": "A"}, "model"),
        (zk.models.HoltWinters(), {"error_type": "X"}, "error_type"),
    ],
)
def test_invalid_replacements(model, changes, message):
    with pytest.raises(ValueError, match=message):
        model.replace(**changes)


@pytest.mark.parametrize(
    "model, message",
    [
        (zk.models.AutoCES("P", season=4), "two complete seasons"),
        (zk.models.Holt(error_type="M"), "strictly positive"),
        (zk.models.SplineTrend(degree=3), "need at least 7"),
        (zk.models.PolynomialTrend(known="price"), "linearly independent"),
    ],
)
def test_unsuitable_history(model, message):
    frame = pl.DataFrame({"id": 0, "t": range(5), "y": range(5), "price": range(5)})
    with pytest.raises(ValueError, match=message):
        model.fit_frame(frame, ["id"], "t", "y")
