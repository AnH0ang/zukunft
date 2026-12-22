"""Statistical forecasts, fitted values and model settings."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import models as m


def frame(n: int = 56) -> pl.DataFrame:
    t = np.arange(n)
    y = 10.0 + t * 0.14 + np.sin(t * 1.6) + np.random.default_rng(42).normal(size=n) * 0.3
    return pl.DataFrame({"id": ["A"] * n, "t": t, "y": y})


def future(n: int = 56) -> pl.DataFrame:
    return pl.DataFrame({"id": ["A"] * 5, "t": np.arange(n, n + 5)})


def test_seasonal_naive_sorts_each_series_before_fitting() -> None:
    data = pl.DataFrame(
        {
            "id": ["A", "B", "A", "B", "A", "B"],
            "t": [1, 2, 0, 0, 2, 1],
            "y": [2, 30, 1, 10, 3, 20],
        }
    )
    model = m.SeasonalNaive(season=2)
    state = model.fit_frame(data, ["id"], "t", "y")

    predictions = model.predict_frame(state, future(3).reverse(), ["id"], "t")
    fitted = model.insample_frame(state, data, ["id"], "t")

    assert predictions["pred"].to_list() == [2, 3, 2, 3, 2]
    assert fitted["pred"].to_list() == [None, None, 1, None, None, 10]


def test_update_holds_alpha() -> None:
    model = m.SimpleExponentialSmoothing()
    state = model.fit_frame(frame(), ["id"], "t", "y")
    new_data = pl.concat([frame(), future().with_columns(y=pl.lit(2.0))])
    update = model.update_frame(state, new_data, ["id"], "t", "y")
    a = state["params"][0][0]
    assert update["params"][0][0] == a
    expected = 2 + (state["levels"][0][0] - 2) * (1 - a) ** 5
    assert update["levels"][0][0] == pytest.approx(expected)


def test_constant_null() -> None:
    model = m.Constant(None)
    fit = model.fit_frame(frame(), ["id"], "t", "y")
    pred = model.predict_frame(fit, future(), ["id"], "t")
    assert pred["pred"].null_count() == 5


def test_autoregressive_known_impulse() -> None:
    model = m.AutoRegressive(known="x", lags=1)
    # Each observation is half the previous one plus x.
    data = pl.DataFrame(
        {
            "id": ["A"] * 6,
            "t": range(6),
            "x": [0, 1, 0, 2, 0, 1],
            "y": [2.0, 2, 1, 2.5, 1.25, 1.625],
        }
    )
    state = model.fit_frame(data, ["id"], "t", "y")
    impulse = future(6).with_columns(x=pl.Series([1, 0, 0, 0, 0]))

    pred = model.predict_frame(state, impulse, ["id"], "t")
    baseline = model.predict_frame(state, future(6).with_columns(x=pl.lit(0)), ["id"], "t")

    np.testing.assert_allclose(pred["pred"] - baseline["pred"], [1, 0.5, 0.25, 0.125, 0.0625])


def test_batch_rejects_missing_training_targets() -> None:
    bad = frame().with_columns(y=pl.when(pl.col("t") != 4).then(pl.col("y")))
    with pytest.raises(ValueError, match="impute missing history"):
        m.Naive().fit_batches(bad.lazy(), ["id"], "t", "y", size=16)


def test_training_requires_a_series_and_complete_history() -> None:
    with pytest.raises(ValueError, match="at least one series"):
        m.Naive().fit_batches(frame(0).lazy(), ["id"], "t", "y", size=3)
    with pytest.raises(ValueError, match=r"SeasonalNaive fit failed.*need at least 7"):
        m.SeasonalNaive(season=7).fit_frame(frame(3), ["id"], "t", "y")


def test_prediction_rejects_missing_or_damaged_state() -> None:
    model = m.Naive()
    state = model.fit_frame(frame(), ["id"], "t", "y")
    broken = state.with_columns(__state=pl.lit(b""))
    with pytest.raises(ValueError, match="Naive predict failed"):
        model.predict_grid(broken, future(), 5)
    with pytest.raises(ValueError, match="no fitted state for series"):
        model.predict_frame(state, future().with_columns(id=pl.lit("missing")), ["id"], "t")


def test_regression_components_add_up_to_the_forecast() -> None:
    model = m.ARIMA(known="price")
    df = frame().with_columns(price=pl.col("y") / 2)
    state = model.fit_frame(df, ["id"], "t", "y")
    data = future().with_columns(price=pl.col("t") / 10)

    components = model.predict_frame(state, data, ["id"], "t", components=True)
    point = model.predict_frame(state, data, ["id"], "t")

    np.testing.assert_allclose(components["covariates"], data["price"] * 2)
    total = components["seasonal"] + components["trend"] + components["covariates"]
    np.testing.assert_allclose(total, point["pred"])


def test_regression_requires_complete_known_values() -> None:
    model = m.ARIMA(known="price")
    data = frame().with_columns(price=pl.col("y") / 2)
    state = model.fit_frame(data, ["id"], "t", "y")
    missing = future().with_columns(price=pl.lit(None))

    with pytest.raises(ValueError, match="known regressors must be complete"):
        model.predict_frame(state, missing, ["id"], "t")


def test_constant_has_no_components() -> None:
    model = m.Constant(1)
    state = model.fit_frame(frame(), ["id"], "t", "y")
    with pytest.raises(ValueError, match="does not expose components"):
        model.predict_frame(state, future(), ["id"], "t", components=True)


@pytest.mark.parametrize(
    "model,settings",
    [
        (m.Naive, {"season": 0}),
        (m.Naive, {"season": [4, 7]}),
        (m.MSTL, {"season": [7, 7]}),
        (m.GARCH, {"q": -1}),
        (m.Constant, {"value": np.nan}),
        (m.Holt, {"phi": 2}),
        (m.Holt, {"initial_level": 1.0}),
        (m.HoltWinters, {"initial_level": 0.0, "initial_trend": np.nan}),
        (m.WindowAverage, {"window": 0}),
        (m.ARIMA, {"order": (-1, 0, 0)}),
        (m.ARIMA, {"seasonal_order": (1, 1, 1)}),
        (m.AutoRegressive, {"lags": []}),
        (m.AutoRegressive, {"lags": 0}),
    ],
)
def test_invalid_specs(model, settings) -> None:
    with pytest.raises(ValueError):
        model(**settings)


def test_duration_binding() -> None:
    assert m.SeasonalNaive(season="1w").bind("1d").season == 7
    assert m.TBATS(season=["1w", "2w"]).bind("1d").season == (7, 14)
    assert m.WindowAverage("1d").bind("6h").window == 4
    assert m.AutoRegressive(lags=[1, "2d"]).bind("12h").lags == (1, 4)
    assert m.AutoRegressive(lags="1d").bind("6h").lags == 4
    with pytest.raises(ValueError, match="whole"):
        m.SeasonalNaive(season="7h").bind("1d")


def test_deferred_croston_fitted_values() -> None:
    model = m.Croston(method="optimized")
    hist = frame(40).with_columns(y=pl.when(pl.col("t") % 4 == 0).then(pl.col("y")).otherwise(0.0))
    direct = model.fit_frame(hist, ["id"], "t", "y")
    delayed = model.fit_batches(hist.lazy(), ["id"], "t", "y", 1, defer_fitted=True)

    fitted = model.insample_frame(delayed, hist, ["id"], "t")

    assert delayed["fitted"].list.len().item() == 0
    assert_frame_equal(fitted, model.insample_frame(direct, hist, ["id"], "t"))


def test_fixed_start_update() -> None:
    model = m.HoltWinters(season=4, phi=0.92, gamma=0.3, initial_level=10, initial_trend=0.2)
    data = frame()
    state = model.fit_frame(data, ["id"], "t", "y")

    replayed = model.update_frame(state, data, ["id"], "t", "y")

    assert replayed["params"][0][4:6].to_list() == [model.initial_level, model.initial_trend]
    assert_frame_equal(state, replayed)
