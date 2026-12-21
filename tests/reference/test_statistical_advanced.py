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


@pytest.mark.parametrize("name", FAMILIES)
def test_statsforecast_optimized(name: str) -> None:
    rows = pl.read_parquet(DATA / "advanced.parquet").filter(pl.col("model") == name).sort("series")
    assert rows.height == 70
    unsupported = rows.filter(pl.col("unsupported").is_not_null())
    # StatsForecast rejects tiny samples and Holt-Winters with period one.
    assert unsupported.height == {"Holt": 1, "HoltWinters": 7, "AutoETS": 1}.get(name, 0)
    choices = []
    accuracy = {"m3": [], "m4": []}
    for (period,), group in rows.filter(pl.col("unsupported").is_null()).group_by("season"):
        group = group.sort("series")
        model = make_model(name, period)
        history = (
            group.select("series", "y")
            .explode("y")
            .with_columns(t=pl.int_range(pl.len()).over("series"))
        )
        future = group.select("series", pl.int_ranges(pl.col("h")).alias("t")).explode("t")
        state = model.fit_frame(history, ["series"], "t", "y")
        forecast = model.predict_frame(state, future, ["series"], "t", list(QUANTILES))
        outputs = {"pred": "pred", **{f"q{q}": column for q, column in QUANTILES.items()}}
        predictions = forecast.group_by("series", maintain_order=True).agg(*outputs)
        for r, fit, pred in zip(
            group.to_dicts(), state.to_dicts(), predictions.to_dicts(), strict=True
        ):
            assert r["series"] == fit["series"] == pred["series"]
            key = r["series"]
            for actual, expected in outputs.items():
                np.testing.assert_allclose(
                    pred[actual], r[expected], rtol=1e-3, atol=0.0, err_msg=f"{key} {actual}"
                )
            if r["loglik"] is not None:
                assert fit["loglik"] >= r["loglik"] - abs(r["loglik"]) * 1e-6, key
            if name in THETA or name == "AutoTheta":
                # The reference Theta implementation optimizes scaled squared
                # error and does not report a Gaussian log likelihood.
                np.testing.assert_allclose(
                    fit["levels"][4], r["mse"], rtol=1e-6, atol=0.0, err_msg=key
                )
            elif r["aicc"] is not None:
                # A deterministic fit can attain a strictly better score.
                assert (
                    information_criterion(fit, len(r["y"])) <= r["aicc"] + abs(r["aicc"]) * 1e-6
                ), key
            if r["selected"] is not None:
                matched = fit["selected"] == r["selected"]
                choices.append(matched)
                if not matched:
                    # Only allow alternative selections with a better AICc.
                    assert r["aicc"] is not None
                    assert information_criterion(fit, len(r["y"])) <= r["aicc"], key
            if r["target"] is not None:
                y = np.asarray(r["y"])
                scale = np.abs(y[period:] - y[:-period]).mean()
                target = np.asarray(r["target"])
                accuracy[key[:2]].append(
                    (
                        np.abs(target - pred["pred"]).mean() / scale,
                        np.abs(target - r["pred"]).mean() / scale,
                    )
                )
    assert np.mean(choices) >= 0.95
    for dataset, scores in accuracy.items():
        assert len(scores) > 0
        actual, reference = np.mean(scores, axis=0)
        assert actual == pytest.approx(reference, rel=0.01, abs=0.0), dataset


def test_mstl_components() -> None:
    table = pl.read_parquet(DATA / "mstl.parquet")
    assert table.height == 128
    for (periods,), group in table.group_by("periods"):
        group = group.sort("series")
        model = models.MSTL(season=periods)
        history = (
            group.select("series", "y")
            .explode("y")
            .with_columns(t=pl.int_range(pl.len()).over("series"))
        )
        future = group.select(
            "series", pl.int_ranges(pl.col("pred").list.len()).alias("t")
        ).explode("t")
        state = model.fit_frame(history, ["series"], "t", "y")
        forecast = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])
        parts = model.predict_frame(state, future, ["series"], "t", components=True)
        for actual, expected in [
            (forecast["pred"], "pred"),
            (forecast["q0.1"], "lower"),
            (forecast["q0.9"], "upper"),
            (parts["seasonal"], "seasonal"),
            (parts["trend"], "trend"),
        ]:
            np.testing.assert_allclose(
                actual,
                group[expected].explode(),
                rtol=1e-3,
                atol=0.0,
                err_msg=f"{periods} {expected}",
            )


def test_auto_arima_orders_and_holdouts() -> None:
    table = pl.read_parquet(DATA / "auto_arima.parquet")
    assert table.height == 70
    agreement = []
    accuracy = {"m3": [], "m4": []}
    for (period,), group in table.group_by("season"):
        group = group.sort("series")
        model = models.AutoARIMA(season=period)
        history = (
            group.select("series", "y")
            .explode("y")
            .with_columns(t=pl.int_range(pl.len()).over("series"))
        )
        future = group.select("series", pl.int_ranges(pl.col("h")).alias("t")).explode("t")
        state = model.fit_frame(history, ["series"], "t", "y")
        forecast = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])
        predictions = forecast.group_by("series", maintain_order=True).agg("pred", "q0.1", "q0.9")
        for r, fit, pred in zip(
            group.to_dicts(), state.to_dicts(), predictions.to_dicts(), strict=True
        ):
            assert r["series"] == fit["series"] == pred["series"]
            key = r["series"]
            p, d, q, sp, sd, sq = map(int, fit["levels"][:6])
            constant = len(fit["params"]) > p + q + sp + sq
            matched = [p, d, q, sp, sd, sq] == r["order"] and constant == r["constant"]
            agreement.append(matched)
            if not matched:
                assert information_criterion(fit, len(r["y"]) - d - sd * period) <= r["aicc"], key
            elif np.isfinite(r["aic"]):
                np.testing.assert_allclose(fit["aic"], r["aic"], rtol=1e-6, atol=0.0, err_msg=key)
            for col, expected in [("pred", "pred"), ("q0.1", "lower"), ("q0.9", "upper")]:
                np.testing.assert_allclose(
                    pred[col], r[expected], rtol=1e-3, atol=0.0, err_msg=f"{key} {col}"
                )
            if r["target"] is not None:
                y = np.asarray(r["y"])
                scale = np.abs(y[period:] - y[:-period]).mean()
                target = np.asarray(r["target"])
                accuracy[key[:2]].append(
                    (
                        np.abs(target - pred["pred"]).mean() / scale,
                        np.abs(target - r["pred"]).mean() / scale,
                    )
                )
    assert np.mean(agreement) >= 0.95
    for dataset, scores in accuracy.items():
        assert len(scores) == (4 if dataset == "m3" else 6)
        actual, reference = np.mean(scores, axis=0)
        assert actual == pytest.approx(reference, rel=0.01, abs=0.0), dataset


@pytest.mark.parametrize("i", range(28))
def test_arima_higher_orders(i: int) -> None:
    ref = pl.read_parquet(DATA / "seasonal_arima.parquet").row(i, named=True)
    data = (
        pl.DataFrame({"y": ref["y"], "x": ref["x"]})
        .with_row_index("t")
        .with_columns(series=pl.lit(1))
    )
    model = models.ARIMA(
        order=tuple(ref["order"]),
        seasonal_order=tuple(ref["seasonal"]),
        method=ref["method"],
        season=4,
        known=["x"] if ref["known"] else [],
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


@pytest.mark.parametrize("i", range(16))
def test_joint_regression(i: int) -> None:
    """Check recursive AR and automatic ARIMA with price and promotion calendars."""
    row = pl.read_parquet(DATA / "regression.parquet").row(i, named=True)
    data = (
        pl.DataFrame({"price": row["price"], "promo": row["promo"]})
        .with_row_index("t")
        .with_columns(id=pl.lit(1))
    )
    known = ["price", "promo"] if row["known"] else []
    n = len(row["y"])
    history = data.head(n).with_columns(y=pl.Series(row["y"]))
    model = (
        models.AutoRegressive(lags=row["lags"], known=known)
        if row["model"] == "AutoRegressive"
        else models.AutoARIMA(season=row["period"], known=known)
    )
    state = model.fit_frame(history, ["id"], "t", "y")
    fit = state.row(0, named=True)
    params = fit["params"]
    if row["model"] == "AutoRegressive":
        np.testing.assert_allclose(fit["fitted"][max(row["lags"]) :], row["fitted"], rtol=1e-8)
    else:
        params += fit["coefficients"]
        assert fit["levels"][:6] == row["order"]
        np.testing.assert_allclose(fit["aic"], row["aic"], rtol=1e-6)
    np.testing.assert_allclose(params, row["params"], rtol=1e-4, atol=0)
    np.testing.assert_allclose(fit["loglik"], row["loglik"], rtol=1e-6, atol=0)
    future = data.slice(n).reverse()
    result = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
    np.testing.assert_allclose(result["pred"], row["pred"], rtol=1e-4, atol=0)
    np.testing.assert_allclose(result["q0.1"], row["lower"], rtol=1e-3, atol=0)
    np.testing.assert_allclose(result["q0.9"], row["upper"], rtol=1e-3, atol=0)


def test_autoarima_new_data_and_counterfactual(tmp_path: Path) -> None:
    """Keep the original ARIMA parameters across persistence and future edits."""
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
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)
    baseline = restored.predict()
    assert baseline.equals(fitted.predict(data=panel))
    np.testing.assert_allclose(baseline["pred"], row["pred"], rtol=1e-4, atol=0)

    price = pl.col("price")
    delta = pl.when(pl.col("y").is_null()).then(price + 1).otherwise(price)
    changed = panel.replace(frame=panel.frame.with_columns(price=delta))
    scenario = restored.predict(data=changed)
    for column in ("pred", "q0.1", "q0.9"):
        np.testing.assert_allclose(
            scenario[column] - baseline[column], row["params"][-2], rtol=1e-4, atol=0
        )

    # Observing the one-step conditional mean contributes a zero innovation.
    # The remaining point forecasts then coincide with the previous horizon.
    updated = pl.when(pl.col("t") == len(row["y"])).then(baseline["pred"][0]).otherwise("y")
    observed = panel.replace(frame=panel.frame.with_columns(y=updated))
    next_forecast = restored.predict(h=h - 1, data=observed)
    np.testing.assert_allclose(next_forecast["pred"], baseline["pred"][1:], rtol=1e-10, atol=0)


def test_competition_inputs() -> None:
    """The offline panel must preserve every history, period and held-out value."""
    import json

    from zukunft.datasets.sources import SOURCES

    inputs = json.loads((DATA / "competition_inputs.json").read_text())
    actual = pl.read_parquet(DATA / "advanced.parquet").filter(
        pl.col("target").is_not_null(), model="AutoETS"
    )
    assert len(inputs) == actual.height == 10
    for series, y, season, target in actual.select("series", "y", "season", "target").iter_rows():
        sample = inputs[series]
        assert sample["sha256"] == SOURCES[series.rsplit("_", 1)[0]][1]
        assert sample["train"] == y
        assert sample["season"] == season
        assert sample["test"] == target
