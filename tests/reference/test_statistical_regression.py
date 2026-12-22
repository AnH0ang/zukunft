"""Sparse autoregression (statsmodels 0.15.0) and AutoARIMA (StatsForecast 2.1.1)."""

import numpy as np
import polars as pl
import pytest

from zukunft import Forecaster, Panel, interval, models

KNOWN = ["price", "promo"]
HORIZON = 8


@pytest.fixture(scope="module")
def calendar():
    """72 observations and eight future dates with known prices and promotions."""
    rng = np.random.default_rng(42)
    price = rng.normal(size=80)
    promo = rng.integers(0, 2, size=80).astype(float)
    sales = 10 + np.arange(72) * 0.04 + 2 * price[:72] - 3 * promo[:72] + rng.normal(size=72)
    return pl.DataFrame(
        {
            "id": 1,
            "t": range(80),
            "price": price,
            "promo": promo,
            "y": sales.tolist() + [None] * HORIZON,
        }
    )


# Each forecast row gives the mean and limits of the central 80% interval.
@pytest.mark.parametrize(
    "model, expected",
    [
        (
            models.AutoRegressive(lags=[1, 4], known=KNOWN),
            [
                [6.37270126, 4.72459194, 8.02081057],
                [11.7578408, 10.0792678, 13.4364138],
                [12.1439975, 10.4642985, 13.8236964],
                [10.1661885, 8.48644759, 11.8459294],
                [10.3138824, 8.63043143, 11.9973334],
                [9.0276727, 7.34368001, 10.7116654],
                [12.6042044, 10.9201666, 14.2882422],
                [8.41911104, 6.73507021, 10.1031519],
            ],
        ),
        (
            models.AutoARIMA(season=4, known=KNOWN),
            [
                [7.41752345, 6.17237269, 8.66267421],
                [12.9174543, 11.3696369, 14.4652717],
                [13.8113317, 12.0845046, 15.5381587],
                [13.1366804, 11.3946053, 14.8787554],
                [13.1747871, 11.4272182, 14.9223559],
                [10.8852773, 9.1379482, 12.6326063],
                [14.5067116, 12.7598291, 16.2535941],
                [10.8926829, 9.13841156, 12.6469542],
            ],
        ),
    ],
    ids=["sparse-ar", "auto-arima"],
)
def test_joint_regression_orders_future_prices_and_promotions(calendar, model, expected):
    history = calendar.head(-HORIZON)
    future = calendar.tail(HORIZON).drop("y").reverse()
    state = model.fit_frame(history, ["id"], "t", "y")

    forecast = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])

    assert forecast["t"].to_list() == list(range(72, 80))
    mean, lower, upper = np.asarray(expected).T
    np.testing.assert_allclose(forecast["pred"], mean, rtol=1e-4)
    np.testing.assert_allclose(forecast["q0.1"], lower, rtol=1e-3)
    np.testing.assert_allclose(forecast["q0.9"], upper, rtol=1e-3)


@pytest.fixture
def auto_arima(calendar):
    panel = Panel(calendar, keys="id", time="t", target="y", freq="1i", known=KNOWN)
    forecaster = Forecaster({"auto": models.AutoARIMA(season=4, known=KNOWN)})
    fitted = forecaster.fit(panel, HORIZON, interval(0.8))
    return panel, fitted, fitted.predict()


def test_price_change_shifts_the_entire_interval(auto_arima):
    panel, fitted, baseline = auto_arima
    price = pl.when(pl.col("y").is_null()).then(pl.col("price") + 1).otherwise("price")
    changed = panel.replace(frame=panel.frame.with_columns(price=price))

    scenario = fitted.predict(data=changed)

    columns = ["pred", "q0.1", "q0.9"]
    shift = scenario.select(columns) - baseline.select(columns)
    np.testing.assert_allclose(shift, 1.96688502, rtol=1e-4, atol=0)


def test_observing_the_prediction_preserves_later_forecasts(auto_arima):
    panel, fitted, baseline = auto_arima
    first = pl.col("t") == baseline["t"][0]
    sales = pl.when(first).then(baseline["pred"][0]).otherwise("y")
    observed = panel.replace(frame=panel.frame.with_columns(y=sales))

    forecast = fitted.predict(h=HORIZON - 1, data=observed)

    assert forecast["t"].to_list() == baseline["t"][1:].to_list()
    np.testing.assert_allclose(forecast["pred"], baseline["pred"][1:], rtol=1e-10, atol=0)
