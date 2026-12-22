"""Sparse autoregression (statsmodels 0.15.0) and AutoARIMA (StatsForecast 2.1.1)."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft import models


@pytest.fixture
def calendar():
    """72 observations and eight future dates with known prices and promotions."""
    rng = np.random.default_rng(42)
    price = rng.normal(size=80)
    promo = rng.integers(0, 2, size=80).astype(float)
    y = 10 + np.arange(72) * 0.04 + 2 * price[:72] - 3 * promo[:72] + rng.normal(size=72)
    return pl.DataFrame(
        {"id": 1, "t": range(80), "price": price, "promo": promo, "y": y.tolist() + [None] * 8}
    )


# Each forecast row gives the mean and limits of the central 80% interval.
@pytest.mark.parametrize(
    "model, expected",
    [
        (
            models.AutoRegressive(lags=[1, 4], known=["price", "promo"]),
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
            models.AutoARIMA(season=4, known=["price", "promo"]),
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
    ids=["autoregressive", "auto-arima"],
)
def test_joint_regression(calendar, model, expected):
    state = model.fit_frame(calendar.head(72), ["id"], "t", "y")
    future = calendar.tail(8).drop("y").reverse()

    result = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])

    expected = np.asarray(expected)
    np.testing.assert_allclose(result["pred"], expected[:, 0], rtol=1e-4)
    np.testing.assert_allclose(result.select("q0.1", "q0.9"), expected[:, 1:], rtol=1e-3)


@pytest.fixture
def auto_arima(calendar):
    known = ["price", "promo"]
    panel = zk.Panel(calendar, keys="id", time="t", target="y", freq="1i", known=known)
    fc = zk.Forecaster({"auto": models.AutoARIMA(season=4, known=known)})
    return fc.fit(panel, 8, zk.interval(0.8)), panel


def test_autoarima_price_change_shifts_the_entire_interval(auto_arima) -> None:
    fitted, panel = auto_arima
    baseline = fitted.predict()
    price = pl.col("price")
    delta = pl.when(pl.col("y").is_null()).then(price + 1).otherwise(price)
    changed = panel.replace(frame=panel.frame.with_columns(price=delta))

    scenario = fitted.predict(data=changed)

    interval = ["pred", "q0.1", "q0.9"]
    shift = scenario.select(interval) - baseline.select(interval)
    np.testing.assert_allclose(shift, 1.96688502, rtol=1e-4, atol=0)


def test_autoarima_observing_the_predicted_value_preserves_later_forecasts(auto_arima) -> None:
    fitted, panel = auto_arima
    baseline = fitted.predict()
    updated = pl.when(pl.col("t") == 72).then(baseline["pred"][0]).otherwise("y")
    observed = panel.replace(frame=panel.frame.with_columns(y=updated))

    next_forecast = fitted.predict(h=len(baseline) - 1, data=observed)

    np.testing.assert_allclose(next_forecast["pred"], baseline["pred"][1:], rtol=1e-10, atol=0)
