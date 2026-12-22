"""StatsForecast 2.1.1 forecast, interval, likelihood and selection regressions."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft import models

DATA = Path(__file__).with_name("data")
THETA = {
    "Theta": "standard",
    "OptimizedTheta": "optimized",
    "DynamicTheta": "dynamic",
    "DynamicOptimizedTheta": "dynamic_optimized",
}
FAMILIES = [*THETA, "AutoTheta", "AutoCES", "Holt", "HoltWinters", "AutoETS"]
QUANTILES = {
    0.025: "lower95",
    0.1: "lower",
    0.25: "lower50",
    0.75: "upper50",
    0.9: "upper",
    0.975: "upper95",
}


def make_model(name: str, period: int):
    if name in THETA:
        return models.Theta(method=THETA[name], season=period)
    return getattr(models, name)(season=period)


def information_criterion(fit: dict, n: int) -> float:
    k = round(fit["aic"] / 2 + fit["loglik"])
    return fit["aic"] + 2 * k * (k + 1) / (n - k - 1)


def frames(cases: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    history = cases.select("series", "y").explode("y").with_row_index("t")
    future = cases.select("series", "pred").explode("pred").drop("pred").with_row_index("t")
    return history, future


@pytest.mark.parametrize("name", FAMILIES)
def test_statsforecast_optimized(name: str) -> None:
    cases = pl.read_parquet(DATA / "advanced.parquet").filter(
        pl.col("unsupported").is_null(), model=name
    )
    assert cases.height == {"Holt": 69, "HoltWinters": 63, "AutoETS": 69}.get(name, 70)
    choices = []
    for (period,), group in cases.group_by("season"):
        group = group.sort("series")
        model = make_model(name, period)
        history, future = frames(group)

        state = model.fit_frame(history, ["series"], "t", "y")
        forecast = model.predict_frame(state, future, ["series"], "t", list(QUANTILES))

        assert state["series"].equals(group["series"])
        np.testing.assert_allclose(forecast["pred"], group["pred"].explode(), rtol=1e-3)
        for q, column in QUANTILES.items():
            np.testing.assert_allclose(forecast[f"q{q}"], group[column].explode(), rtol=1e-3)
        for case, fit in zip(group.iter_rows(named=True), state.iter_rows(named=True), strict=True):
            if case["selected"] is not None:
                choices.append(fit["selected"] == case["selected"])
            if name in THETA or name == "AutoTheta":
                assert fit["levels"][4] == pytest.approx(case["mse"], rel=1e-6, abs=0)
            elif case["aicc"] is not None:
                assert fit["loglik"] >= case["loglik"] - abs(case["loglik"]) * 1e-6
                # A different model must improve the reference information criterion.
                tolerance = abs(case["aicc"]) * 1e-6 if fit["selected"] == case["selected"] else 0
                aicc = information_criterion(fit, len(case["y"]))
                assert aicc <= case["aicc"] + tolerance, case["series"]
    assert np.mean(choices) >= 0.95


def test_mstl_components() -> None:
    table = pl.read_parquet(DATA / "mstl.parquet")
    for (periods,), group in table.group_by("periods"):
        group = group.sort("series")
        model = models.MSTL(season=periods)
        history, future = frames(group)
        state = model.fit_frame(history, ["series"], "t", "y")

        forecast = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])
        parts = model.predict_frame(state, future, ["series"], "t", components=True)

        np.testing.assert_allclose(forecast["pred"], group["pred"].explode(), rtol=1e-3)
        np.testing.assert_allclose(forecast["q0.1"], group["lower"].explode(), rtol=1e-3)
        np.testing.assert_allclose(forecast["q0.9"], group["upper"].explode(), rtol=1e-3)
        np.testing.assert_allclose(parts["seasonal"], group["seasonal"].explode(), rtol=1e-3)
        np.testing.assert_allclose(parts["trend"], group["trend"].explode(), rtol=1e-3)


def test_auto_arima_orders_and_forecasts() -> None:
    table = pl.read_parquet(DATA / "auto_arima.parquet")
    agreement = []
    for (period,), group in table.group_by("season"):
        group = group.sort("series")
        model = models.AutoARIMA(season=period)
        history, future = frames(group)

        state = model.fit_frame(history, ["series"], "t", "y")
        forecast = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])

        assert state["series"].equals(group["series"])
        np.testing.assert_allclose(forecast["pred"], group["pred"].explode(), rtol=1e-3)
        np.testing.assert_allclose(forecast["q0.1"], group["lower"].explode(), rtol=1e-3)
        np.testing.assert_allclose(forecast["q0.9"], group["upper"].explode(), rtol=1e-3)
        for case, fit in zip(group.iter_rows(named=True), state.iter_rows(named=True), strict=True):
            p, d, q, sp, sd, sq = map(int, fit["levels"][:6])
            constant = len(fit["params"]) > p + q + sp + sq
            matched = [p, d, q, sp, sd, sq] == case["order"] and constant == case["constant"]
            agreement.append(matched)
            if not matched:
                n = len(case["y"]) - d - sd * period
                assert information_criterion(fit, n) <= case["aicc"], case["series"]
            elif np.isfinite(case["aic"]):
                assert fit["aic"] == pytest.approx(case["aic"], rel=1e-6, abs=0)
    assert np.mean(agreement) >= 0.95


@pytest.mark.parametrize(
    "order, seasonal, method, known",
    [
        ([2, 0, 1], [0, 0, 0], "ml", False),
        ([0, 0, 2], [0, 0, 0], "css-ml", True),
        ([1, 0, 0], [1, 0, 0], "css-ml", False),
        ([1, 1, 0], [0, 1, 1], "ml", True),
    ],
)
def test_arima_higher_orders(order, seasonal, method, known) -> None:
    cases = pl.read_parquet(DATA / "seasonal_arima.parquet")
    case = cases.filter(order=order, seasonal=seasonal, method=method, known=known)
    ref = case.row(0, named=True)
    data = (
        pl.DataFrame({"y": ref["y"], "x": ref["x"]})
        .with_row_index("t")
        .with_columns(series=pl.lit(1))
    )
    model = models.ARIMA(
        order=tuple(order),
        seasonal_order=tuple(seasonal),
        method=method,
        season=4,
        known=["x"] if known else [],
    )
    state = model.fit_frame(data, ["series"], "t", "y")
    fit = state.row(0, named=True)
    forecast = model.predict_frame(
        state, data.drop("y").head(len(ref["pred"])), ["series"], "t", [0.1, 0.9]
    )
    np.testing.assert_allclose(
        fit["params"] + fit["coefficients"], ref["params"], rtol=1e-4, atol=0.0
    )
    for col in ("aic", "loglik"):
        np.testing.assert_allclose(fit[col], ref[col], rtol=1e-4, atol=0.0)
    np.testing.assert_allclose(forecast["pred"], ref["pred"], rtol=1e-4, atol=0.0)
    np.testing.assert_allclose(forecast["q0.1"], ref["lower"], rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(forecast["q0.9"], ref["upper"], rtol=1e-3, atol=0.0)


@pytest.mark.parametrize(
    "model",
    [
        models.AutoRegressive(lags=[1, 4], known=["price", "promo"]),
        models.AutoARIMA(season=4, known=["price", "promo"]),
    ],
)
def test_joint_regression(model) -> None:
    cases = pl.read_parquet(DATA / "regression.parquet")
    row = cases.filter(model=type(model).__name__, period=4, known=True).row(0, named=True)
    data = (
        pl.DataFrame({"price": row["price"], "promo": row["promo"]})
        .with_row_index("t")
        .with_columns(id=pl.lit(1))
    )
    n = len(row["y"])
    history = data.head(n).with_columns(y=pl.Series(row["y"]))
    future = data.slice(n).reverse()
    state = model.fit_frame(history, ["id"], "t", "y")

    result = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])

    np.testing.assert_allclose(result["pred"], row["pred"], rtol=1e-4)
    np.testing.assert_allclose(result["q0.1"], row["lower"], rtol=1e-3)
    np.testing.assert_allclose(result["q0.9"], row["upper"], rtol=1e-3)


@pytest.fixture
def auto_arima():
    row = (
        pl.read_parquet(DATA / "regression.parquet")
        .filter(model="AutoARIMA", period=4, known=True)
        .row(0, named=True)
    )
    h = len(row["pred"])
    frame = (
        pl.DataFrame({"y": row["y"] + [None] * h, "price": row["price"], "promo": row["promo"]})
        .with_row_index("t")
        .with_columns(id=pl.lit(1))
    )
    known = ["price", "promo"]
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i", known=known)
    fc = zk.Forecaster({"auto": models.AutoARIMA(season=4, known=known)})
    fitted = fc.fit(panel, h, zk.interval(0.8))
    return fitted, panel, row


def test_autoarima_price_change_shifts_the_entire_interval(auto_arima) -> None:
    fitted, panel, row = auto_arima
    baseline = fitted.predict()
    price = pl.col("price")
    delta = pl.when(pl.col("y").is_null()).then(price + 1).otherwise(price)
    changed = panel.replace(frame=panel.frame.with_columns(price=delta))

    scenario = fitted.predict(data=changed)

    for column in ("pred", "q0.1", "q0.9"):
        np.testing.assert_allclose(
            scenario[column] - baseline[column], row["params"][-2], rtol=1e-4, atol=0
        )


def test_autoarima_observing_the_predicted_value_preserves_later_forecasts(auto_arima) -> None:
    fitted, panel, row = auto_arima
    baseline = fitted.predict()
    updated = pl.when(pl.col("t") == len(row["y"])).then(baseline["pred"][0]).otherwise("y")
    observed = panel.replace(frame=panel.frame.with_columns(y=updated))

    next_forecast = fitted.predict(h=len(baseline) - 1, data=observed)

    np.testing.assert_allclose(next_forecast["pred"], baseline["pred"][1:], rtol=1e-10, atol=0)
