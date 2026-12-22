"""Statistical forecasts, fitted values and model settings."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import models as m


@pytest.fixture
def history() -> pl.DataFrame:
    n = 56
    t = np.arange(n)
    y = 10.0 + t * 0.14 + np.sin(t * 1.6) + np.random.default_rng(42).normal(size=n) * 0.3
    return pl.DataFrame({"id": ["A"] * n, "t": t, "y": y})


def future_frame(start: int) -> pl.DataFrame:
    return pl.DataFrame({"id": ["A"] * 5, "t": np.arange(start, start + 5)})


@pytest.fixture
def future(history) -> pl.DataFrame:
    return future_frame(history.height)


@pytest.fixture
def fitted_naive(history):
    model = m.Naive()
    return model, model.fit_frame(history, ["id"], "t", "y")


@pytest.fixture
def fitted_regression(history):
    model = m.ARIMA(known="price")
    data = history.with_columns(price=pl.col("y") / 2)
    return model, model.fit_frame(data, ["id"], "t", "y")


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

    predictions = model.predict_frame(state, future_frame(3).reverse(), ["id"], "t")
    fitted = model.insample_frame(state, data, ["id"], "t")

    assert predictions["pred"].to_list() == [2, 3, 2, 3, 2]
    assert fitted["pred"].to_list() == [None, None, 1, None, None, 10]


def test_update_holds_alpha(history, future) -> None:
    model = m.SimpleExponentialSmoothing()
    state = model.fit_frame(history, ["id"], "t", "y")
    new_data = pl.concat([history, future.with_columns(y=pl.lit(2.0))])

    update = model.update_frame(state, new_data, ["id"], "t", "y")

    alpha = state["params"][0][0]
    expected = 2 + (state["levels"][0][0] - 2) * (1 - alpha) ** 5
    assert update["params"][0][0] == alpha
    assert update["levels"][0][0] == pytest.approx(expected)


def test_constant_null(history, future) -> None:
    model = m.Constant(None)
    fit = model.fit_frame(history, ["id"], "t", "y")

    pred = model.predict_frame(fit, future, ["id"], "t")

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
    future = future_frame(data.height)
    impulse = future.with_columns(x=pl.Series([1, 0, 0, 0, 0]))

    pred = model.predict_frame(state, impulse, ["id"], "t")
    baseline = model.predict_frame(state, future.with_columns(x=pl.lit(0)), ["id"], "t")

    np.testing.assert_allclose(pred["pred"] - baseline["pred"], [1, 0.5, 0.25, 0.125, 0.0625])


def test_batch_rejects_missing_training_targets(history) -> None:
    bad = history.with_columns(y=pl.when(pl.col("t") != 4).then(pl.col("y")))
    with pytest.raises(ValueError, match="impute missing history"):
        m.Naive().fit_batches(bad.lazy(), ["id"], "t", "y", size=16)


def test_batch_requires_at_least_one_series(history) -> None:
    with pytest.raises(ValueError, match="at least one series"):
        m.Naive().fit_batches(history.head(0).lazy(), ["id"], "t", "y", size=3)


def test_seasonal_naive_requires_a_full_season(history) -> None:
    with pytest.raises(ValueError, match=r"SeasonalNaive fit failed.*need at least 7"):
        m.SeasonalNaive(season=7).fit_frame(history.head(3), ["id"], "t", "y")


def test_prediction_rejects_damaged_state(fitted_naive, future) -> None:
    model, state = fitted_naive
    broken = state.with_columns(__state=pl.lit(b""))

    with pytest.raises(ValueError, match="Naive predict failed"):
        model.predict_grid(broken, future, 5)


def test_prediction_rejects_unknown_series(fitted_naive, future) -> None:
    model, state = fitted_naive
    unknown = future.with_columns(id=pl.lit("missing"))

    with pytest.raises(ValueError, match="no fitted state for series"):
        model.predict_frame(state, unknown, ["id"], "t")


def test_regression_components_add_up_to_the_forecast(fitted_regression, future) -> None:
    model, state = fitted_regression
    data = future.with_columns(price=pl.col("t") / 10)

    components = model.predict_frame(state, data, ["id"], "t", components=True)
    point = model.predict_frame(state, data, ["id"], "t")

    np.testing.assert_allclose(components["covariates"], data["price"] * 2)
    total = components["seasonal"] + components["trend"] + components["covariates"]
    np.testing.assert_allclose(total, point["pred"])


def test_regression_requires_complete_known_values(fitted_regression, future) -> None:
    model, state = fitted_regression
    missing = future.with_columns(price=pl.lit(None))

    with pytest.raises(ValueError, match="known regressors must be complete"):
        model.predict_frame(state, missing, ["id"], "t")


def test_constant_has_no_components(history, future) -> None:
    model = m.Constant(1)
    state = model.fit_frame(history, ["id"], "t", "y")

    with pytest.raises(ValueError, match="does not expose components"):
        model.predict_frame(state, future, ["id"], "t", components=True)


@pytest.mark.parametrize(
    "model, settings, error",
    [
        (m.Naive, {"season": 0}, "positive integer periods"),
        (m.Naive, {"season": [4, 7]}, "integer season"),
        (m.MSTL, {"season": [7, 7]}, "distinct periods"),
        (m.GARCH, {"q": -1}, "non-negative integer"),
        (m.Constant, {"value": np.nan}, "finite value"),
        (m.Holt, {"phi": 2}, "between 0 and 1"),
        (m.Holt, {"initial_level": 1.0}, "set both"),
        (m.HoltWinters, {"initial_level": 0.0, "initial_trend": np.nan}, "must be finite"),
        (m.WindowAverage, {"window": 0}, "positive integer"),
        (m.ARIMA, {"order": (-1, 0, 0)}, "three non-negative integers"),
        (m.ARIMA, {"seasonal_order": (1, 1, 1)}, "season > 1"),
        (m.AutoRegressive, {"lags": []}, "distinct positive integers"),
        (m.AutoRegressive, {"lags": 0}, "lags must be positive"),
    ],
    ids=lambda value: "+".join(value) if isinstance(value, dict) else None,
)
def test_invalid_specs(model, settings, error) -> None:
    with pytest.raises(ValueError, match=error):
        model(**settings)


@pytest.mark.parametrize(
    "model, freq, field, expected",
    [
        pytest.param(m.SeasonalNaive(season="1w"), "1d", "season", 7, id="weekly-season"),
        pytest.param(m.TBATS(season=["1w", "2w"]), "1d", "season", (7, 14), id="multiple-seasons"),
        pytest.param(m.WindowAverage("1d"), "6h", "window", 4, id="daily-window"),
        pytest.param(m.AutoRegressive(lags=[1, "2d"]), "12h", "lags", (1, 4), id="mixed-lags"),
        pytest.param(m.AutoRegressive(lags="1d"), "6h", "lags", 4, id="daily-lag"),
    ],
)
def test_duration_binding(model, freq, field, expected) -> None:
    assert getattr(model.bind(freq), field) == expected


def test_duration_binding_requires_whole_steps() -> None:
    with pytest.raises(ValueError, match="whole"):
        m.SeasonalNaive(season="7h").bind("1d")


def test_deferred_croston_fitted_values(history) -> None:
    model = m.Croston(method="optimized")
    hist = history.head(40).with_columns(
        y=pl.when(pl.col("t") % 4 == 0).then(pl.col("y")).otherwise(0.0)
    )
    direct = model.fit_frame(hist, ["id"], "t", "y")
    delayed = model.fit_batches(hist.lazy(), ["id"], "t", "y", 1, defer_fitted=True)

    fitted = model.insample_frame(delayed, hist, ["id"], "t")

    assert delayed["fitted"].list.len().item() == 0
    assert_frame_equal(fitted, model.insample_frame(direct, hist, ["id"], "t"))


def test_fixed_start_update(history) -> None:
    model = m.HoltWinters(season=4, phi=0.92, gamma=0.3, initial_level=10, initial_trend=0.2)
    state = model.fit_frame(history, ["id"], "t", "y")

    replayed = model.update_frame(state, history, ["id"], "t", "y")

    assert replayed["params"][0][4:6].to_list() == [model.initial_level, model.initial_trend]
    assert_frame_equal(state, replayed)
