import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal

from zukunft import models


@pytest.fixture
def history():
    t = np.arange(56)
    noise = np.random.default_rng(42).normal(scale=0.3, size=len(t))
    y = 10 + 0.14 * t + np.sin(1.6 * t) + noise
    return pl.DataFrame({"id": "A", "t": t, "y": y})


@pytest.fixture
def future(history):
    return pl.DataFrame({"id": "A", "t": range(len(history), len(history) + 5)})


@pytest.fixture
def fitted_naive(history):
    model = models.Naive()
    return model, model.fit_frame(history, ["id"], "t", "y")


@pytest.fixture
def fitted_arima(history):
    model = models.ARIMA(known="price")
    data = history.with_columns(price=pl.col("y") / 2)
    return model, model.fit_frame(data, ["id"], "t", "y")


def test_seasonal_naive_sorts_history_and_forecast_grid():
    data = pl.DataFrame(
        {
            "id": ["A", "B"] * 3,
            "t": [1, 2, 0, 0, 2, 1],
            "y": [2, 30, 1, 10, 3, 20],
        }
    )
    grid = pl.DataFrame({"id": "A", "t": range(3, 8)})
    model = models.SeasonalNaive(season=2)
    state = model.fit_frame(data, ["id"], "t", "y")

    forecast = model.predict_frame(state, grid.reverse(), ["id"], "t")
    fitted = model.insample_frame(state, data, ["id"], "t")

    expected = (
        data.select("id", "t")
        .sort("id", "t")
        .with_columns(pred=pl.Series([None, None, 1.0, None, None, 10.0]))
    )
    assert_frame_equal(forecast, grid.with_columns(pred=pl.Series([2.0, 3.0, 2.0, 3.0, 2.0])))
    assert_frame_equal(fitted, expected)


def test_exponential_smoothing_updates_level_with_fitted_alpha(history, future):
    model = models.SimpleExponentialSmoothing()
    state = model.fit_frame(history, ["id"], "t", "y")
    alpha = state["params"][0][0]
    level = state["levels"][0][0]
    data = pl.concat([history, future.with_columns(y=pl.lit(2.0))])

    updated = model.update_frame(state, data, ["id"], "t", "y")

    expected = 2 + (level - 2) * (1 - alpha) ** len(future)
    assert updated["params"][0][0] == alpha
    assert updated["levels"][0][0] == pytest.approx(expected)


def test_holt_winters_replays_with_fixed_initial_values(history):
    model = models.HoltWinters(season=4, phi=0.92, gamma=0.3, initial_level=10, initial_trend=0.2)
    state = model.fit_frame(history, ["id"], "t", "y")

    replayed = model.update_frame(state, history, ["id"], "t", "y")

    assert replayed["params"][0][4:6].to_list() == [10, 0.2]
    assert_frame_equal(replayed, state)


def test_autoregressive_impulse_halves_each_step():
    # y[t] = 0.5 * y[t-1] + x[t].
    data = pl.DataFrame(
        {
            "id": "A",
            "t": range(6),
            "x": [0, 1, 0, 2, 0, 1],
            "y": [2.0, 2, 1, 2.5, 1.25, 1.625],
        }
    )
    model = models.AutoRegressive(known="x", lags=1)
    state = model.fit_frame(data, ["id"], "t", "y")
    grid = pl.DataFrame({"id": "A", "t": range(6, 11), "x": [1, 0, 0, 0, 0]})

    impulse = model.predict_frame(state, grid, ["id"], "t")
    baseline = model.predict_frame(state, grid.with_columns(x=pl.lit(0)), ["id"], "t")

    assert_allclose(baseline["pred"], 1.625 * 0.5 ** np.arange(1, 6))
    assert_allclose(impulse["pred"] - baseline["pred"], [1, 0.5, 0.25, 0.125, 0.0625])


def test_arima_components_sum_to_forecast(fitted_arima, future):
    model, state = fitted_arima
    grid = future.with_columns(price=pl.col("t") / 10)

    parts = model.predict_frame(state, grid, ["id"], "t", components=True)
    forecast = model.predict_frame(state, grid, ["id"], "t")

    assert_allclose(parts["covariates"], grid["price"] * 2)
    assert_allclose(parts["seasonal"] + parts["trend"] + parts["covariates"], forecast["pred"])


def test_arima_requires_complete_regressors(fitted_arima, future):
    model, state = fitted_arima
    grid = future.with_columns(price=pl.lit(None))

    with pytest.raises(ValueError, match="known regressors must be complete"):
        model.predict_frame(state, grid, ["id"], "t")


def test_croston_can_defer_fitted_values_until_requested(history):
    intermittent = pl.when(pl.col("t") % 4 == 0).then(pl.col("y")).otherwise(0.0)
    data = history.head(40).with_columns(y=intermittent)
    model = models.Croston(method="optimized")
    eager = model.fit_frame(data, ["id"], "t", "y")
    deferred = model.fit_batches(data.lazy(), ["id"], "t", "y", 1, defer_fitted=True)

    result = model.insample_frame(deferred, data, ["id"], "t")

    assert deferred["fitted"].list.len().item() == 0
    assert_frame_equal(result, model.insample_frame(eager, data, ["id"], "t"))


def test_constant_none_fills_the_grid_with_nulls(history, future):
    model = models.Constant(None)
    state = model.fit_frame(history, ["id"], "t", "y")

    result = model.predict_frame(state, future, ["id"], "t")

    assert_frame_equal(result, future.with_columns(pred=pl.lit(None, dtype=pl.Float64)))


def test_constant_has_no_components(history, future):
    model = models.Constant(1)
    state = model.fit_frame(history, ["id"], "t", "y")

    with pytest.raises(ValueError, match="does not expose components"):
        model.predict_frame(state, future, ["id"], "t", components=True)


def test_fit_batches_rejects_missing_targets(history):
    incomplete = history.with_columns(y=pl.when(pl.col("t") != 4).then(pl.col("y")))
    with pytest.raises(ValueError, match="impute missing history"):
        models.Naive().fit_batches(incomplete.lazy(), ["id"], "t", "y", size=16)


def test_fit_batches_requires_at_least_one_series(history):
    with pytest.raises(ValueError, match="at least one series"):
        models.Naive().fit_batches(history.head(0).lazy(), ["id"], "t", "y", size=3)


def test_seasonal_naive_requires_a_full_season(history):
    model = models.SeasonalNaive(season=7)
    with pytest.raises(ValueError, match=r"SeasonalNaive fit failed.*need at least 7"):
        model.fit_frame(history.head(3), ["id"], "t", "y")


def test_predict_grid_rejects_corrupt_state(fitted_naive, future):
    model, state = fitted_naive
    broken = state.with_columns(__state=pl.lit(b""))
    with pytest.raises(ValueError, match="Naive predict failed"):
        model.predict_grid(broken, future, len(future))


def test_predict_frame_rejects_unknown_series(fitted_naive, future):
    model, state = fitted_naive
    unknown = future.with_columns(id=pl.lit("missing"))
    with pytest.raises(ValueError, match="no fitted state for series"):
        model.predict_frame(state, unknown, ["id"], "t")


@pytest.mark.parametrize(
    "model, freq, field, expected",
    [
        (models.SeasonalNaive(season="1w"), "1d", "season", 7),
        (models.TBATS(season=["1w", "2w"]), "1d", "season", (7, 14)),
        (models.WindowAverage("1d"), "6h", "window", 4),
        (models.AutoRegressive(lags=[1, "2d"]), "12h", "lags", (1, 4)),
        (models.AutoRegressive(lags="1d"), "6h", "lags", 4),
    ],
    ids=["seasonal-naive", "tbats", "window-average", "mixed-lags", "duration-lag"],
)
def test_bind_converts_durations_to_steps(model, freq, field, expected):
    bound = model.bind(freq)
    assert getattr(bound, field) == expected


def test_bind_requires_whole_steps():
    model = models.SeasonalNaive(season="7h")
    with pytest.raises(ValueError, match="whole"):
        model.bind("1d")


@pytest.mark.parametrize(
    "model, settings, error",
    [
        pytest.param(models.Naive, {"season": 0}, "positive", id="naive-zero-season"),
        pytest.param(
            models.Naive, {"season": [4, 7]}, "integer season", id="naive-multiple-seasons"
        ),
        pytest.param(
            models.MSTL, {"season": [7, 7]}, "distinct periods", id="mstl-repeated-period"
        ),
        pytest.param(models.GARCH, {"q": -1}, "non-negative", id="garch-negative-order"),
        pytest.param(models.Constant, {"value": np.nan}, "finite", id="constant-nan"),
        pytest.param(models.Holt, {"phi": 2}, "phi", id="holt-damping"),
        pytest.param(
            models.Holt,
            {"initial_level": 1.0},
            "both initial_level and initial_trend",
            id="holt-missing-trend",
        ),
        pytest.param(
            models.HoltWinters,
            {"initial_level": 0.0, "initial_trend": np.nan},
            "finite",
            id="holt-winters-nan",
        ),
        pytest.param(models.WindowAverage, {"window": 0}, "positive", id="empty-window"),
        pytest.param(
            models.ARIMA, {"order": (-1, 0, 0)}, "non-negative", id="arima-negative-order"
        ),
        pytest.param(
            models.ARIMA, {"seasonal_order": (1, 1, 1)}, "season > 1", id="arima-missing-season"
        ),
        pytest.param(models.AutoRegressive, {"lags": []}, "distinct", id="ar-empty-lags"),
        pytest.param(models.AutoRegressive, {"lags": 0}, "positive", id="ar-zero-lag"),
    ],
)
def test_invalid_model_settings(model, settings, error):
    with pytest.raises(ValueError, match=error):
        model(**settings)
