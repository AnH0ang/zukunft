"""Exercise the numerical plugin, grouped ordering and state round trips."""

from importlib import import_module
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import models as m
from zukunft.models import statistical


def frame(n: int = 56) -> pl.DataFrame:
    t = np.arange(n)
    y = 10.0 + t * 0.14 + np.sin(t * 1.6) + np.random.default_rng(42).normal(size=n) * 0.3
    return pl.DataFrame({"id": ["A"] * n, "t": t, "y": y})


def future(n: int = 56) -> pl.DataFrame:
    return pl.DataFrame({"id": ["A"] * 5, "t": np.arange(n, n + 5)})


def test_smoothing_probe_and_group_expression_agree() -> None:
    probe = import_module("zukunft._kernels").smoothing
    data = frame(8)
    model = m.SimpleExponentialSmoothing(alpha=0.25)
    state = model.fit_frame(data, ["id"], "t", "y")
    forecast = model.predict_frame(state, future(8), ["id"], "t")
    expected = probe(data["y"].to_list(), 0.25)
    assert forecast["pred"].to_list() == [expected] * 5
    with pytest.raises(ValueError, match="finite values"):
        probe([1.0, np.nan], 0.25)


@pytest.mark.parametrize("name", statistical.__all__)
def test_roundtrip(name: str, tmp_path: Path) -> None:
    model = getattr(m, name)(season=4)
    df = frame()
    state = model.fit_frame(df.sample(fraction=1.0, shuffle=True, seed=1), ["id"], "t", "y")
    assert state.height == 1
    assert state["sigma"][0] >= 0
    assert state["fitted"].list.len().to_list() == [len(df)]
    original = model.predict_frame(state, future(), ["id"], "t", [0.1, 0.5, 0.9])
    assert original.shape == (5, 6)
    assert np.isfinite(original["pred"].to_numpy()).all()
    assert (original["q0.1"] <= original["q0.5"]).all()
    assert (original["q0.5"] <= original["q0.9"]).all()
    assert_frame_equal(original.select("pred"), original.select(pl.col("q0.5").alias("pred")))
    state.write_parquet(tmp_path / "model.parquet")
    saved = pl.read_parquet(tmp_path / "model.parquet")
    assert_frame_equal(original, model.predict_frame(saved, future(), ["id"], "t", [0.1, 0.5, 0.9]))


def test_seasonal_and_unsorted_group_order() -> None:
    a = frame(5)
    b = a.with_columns(id=pl.lit("B"), y=pl.col("y") * 10)
    data = pl.concat([b, a]).reverse()
    model = m.SeasonalNaive(season=2)
    state = model.fit_frame(data, ["id"], "t", "y")
    predictions = model.predict_frame(state, future(5).reverse(), ["id"], "t")
    np.testing.assert_array_equal(predictions["pred"], a["y"].to_numpy()[[3, 4, 3, 4, 3]])
    fit = model.insample_frame(state, data, ["id"], "t")
    assert fit["pred"].null_count() == 4
    np.testing.assert_allclose(fit["pred"].tail(3), b["y"].head(3))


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


@pytest.mark.parametrize(
    "model", [m.ARIMA(known=["x"]), m.AutoRegressive(known=["x"], lags=[1, 3])]
)
def test_regressor_scenario(model: statistical.Statistical) -> None:
    df = frame().with_columns(x=pl.col("y") * 0.5)
    state = model.fit_frame(df, ["id"], "t", "y")

    def at(x: float) -> np.ndarray:
        data = future().with_columns(x=pl.lit(x))
        return model.predict_frame(state, data, ["id"], "t")["pred"].to_numpy()

    np.testing.assert_allclose(at(4) - at(1), 6, atol=1e-8)


def test_autoregressive_known_impulse() -> None:
    model = m.AutoRegressive(known=["x"], lags=[1])
    x = np.arange(56) % 4
    y = [2.0]
    for v in x[1:]:
        y.append(0.5 * y[-1] + v)
    df = frame().with_columns(x=pl.Series(x), y=pl.Series(y))
    state = model.fit_frame(df, ["id"], "t", "y")
    data = future().with_columns(x=pl.Series([1, 0, 0, 0, 0]))
    impulse = model.predict_frame(state, data, ["id"], "t")
    baseline = model.predict_frame(state, data.with_columns(x=pl.lit(0)), ["id"], "t")
    np.testing.assert_allclose(impulse["pred"] - baseline["pred"], 0.5 ** np.arange(5))


@pytest.mark.parametrize(
    "model",
    [m.SeasonalNaive(season=4), m.Croston(method="optimized"), m.Constant(None), m.TSB()],
)
def test_batch_and_single_group_agree(model: statistical.Statistical) -> None:
    data = pl.concat([frame(21 + i).with_columns(id=pl.lit(i)) for i in range(7)]).sample(
        fraction=1.0, shuffle=True, seed=2
    )
    batched = model._fit_batches(data.lazy(), ["id"], "t", "y", size=2)
    assert_frame_equal(batched, model.fit_frame(data, ["id"], "t", "y"))
    future_rows = data.group_by("id").tail(3)
    pred = model.predict_frame(batched, future_rows, ["id"], "t")
    assert len(pred) == 21


def test_batch_rejects_missing_training_targets() -> None:
    bad = frame().with_columns(y=pl.when(pl.col("t") != 4).then(pl.col("y")))
    with pytest.raises(ValueError, match="impute missing history"):
        m.Naive()._fit_batches(bad.lazy(), ["id"], "t", "y", size=16)


def test_training_requires_a_series_and_complete_history() -> None:
    with pytest.raises(ValueError, match="at least one series"):
        m.Naive()._fit_batches(frame(0).lazy(), ["id"], "t", "y", size=3)
    with pytest.raises(ValueError, match="SeasonalNaive fit failed.*need at least 7"):
        m.SeasonalNaive(season=7).fit_frame(frame(3), ["id"], "t", "y")


def test_prediction_rejects_missing_or_damaged_state() -> None:
    model = m.Naive()
    state = model.fit_frame(frame(), ["id"], "t", "y")
    broken = state.with_columns(__state=pl.lit(b""))
    with pytest.raises(ValueError, match="Naive predict failed"):
        model._predict_grid(broken, future(), 5)
    with pytest.raises(ValueError, match="no fitted state for series"):
        model.predict_frame(state, future().with_columns(id=pl.lit("missing")), ["id"], "t")


def test_native_quantile_validation_precedes_simulation() -> None:
    model = m.AutoTheta()
    state = model.fit_frame(frame(), ["id"], "t", "y")
    for probabilities in [[-0.1], [1.01], [np.nan], [0.1, 0.1]]:
        with pytest.raises(ValueError, match="quantiles"):
            model.predict_frame(state, future(), ["id"], "t", probabilities)
    pred = model.predict_frame(state, future(), ["id"], "t", [0.9, 0.1])
    assert pred.columns[-2:] == ["q0.1", "q0.9"]


def test_regression_components_and_regressor_contract() -> None:
    model = m.ARIMA(known="price")
    assert model.known == ("price",)
    df = frame().with_columns(price=pl.col("y") / 2)
    state = model.fit_frame(df, ["id"], "t", "y")
    data = future().with_columns(price=pl.col("t") / 10)
    components = model.predict_frame(state, data, ["id"], "t", components=True)
    point = model.predict_frame(state, data, ["id"], "t")
    np.testing.assert_allclose(components["covariates"], data["price"] * 2)
    total = components.select(pl.sum_horizontal("seasonal", "trend", "covariates")).to_series()
    np.testing.assert_allclose(total, point["pred"])
    with pytest.raises(ValueError, match="known regressors must be complete"):
        model.predict_frame(state, data.with_columns(price=pl.lit(None)), ["id"], "t")
    with pytest.raises(ValueError, match="does not expose components"):
        m.Constant(1).predict_frame(state, data, ["id"], "t", components=True)


@pytest.mark.parametrize(
    "make",
    [
        lambda: m.Croston(method="bad"),
        lambda: m.Croston(alpha=1.1),
        lambda: m.TSB(alpha_d=-0.1),
        lambda: m.TSB(alpha_p=1.1),
        lambda: m.Theta(method="bad"),
        lambda: m.Naive(season=0),
        lambda: m.Naive(season=[4, 7]),
        lambda: m.MSTL(season=[7, 7]),
        lambda: m.ARCH(p=0),
        lambda: m.GARCH(q=-1),
        lambda: m.Constant(np.nan),
        lambda: m.Holt(alpha=-1),
        lambda: m.Holt(beta=-1),
        lambda: m.Holt(phi=2),
        lambda: m.Holt(initial_level=1.0),
        lambda: m.HoltWinters(gamma=2),
        lambda: m.HoltWinters(initial_level=0.0, initial_trend=np.nan),
        lambda: m.WindowAverage(0),
        lambda: m.AutoARIMA(max_models=0),
        lambda: m.MFLES(max_rounds=0),
        lambda: m.ARIMA(method="unknown"),
        lambda: m.ARIMA(order=(-1, 0, 0)),
        lambda: m.ARIMA(seasonal_order=(1, 1, 1)),
        lambda: m.AutoRegressive(lags=[]),
        lambda: m.AutoRegressive(lags=0),
    ],
)
def test_invalid_specs(make) -> None:
    with pytest.raises(ValueError):
        make()


def test_duration_binding() -> None:
    assert m.SeasonalNaive(season="1w").bind("1d").season == 7
    assert m.TBATS(season=["1w", "2w"]).bind("1d").season == (7, 14)
    assert m.WindowAverage("1d").bind("6h").window == 4
    assert m.AutoRegressive(lags=[1, "2d"]).bind("12h").lags == (1, 4)
    assert m.AutoRegressive(lags="1d").bind("6h").lags == 4
    with pytest.raises(ValueError, match="whole"):
        m.SeasonalNaive(season="7h").bind("1d")


def test_batch_kernels_require_an_exact_model_and_no_transforms() -> None:
    class CustomAverage(m.WindowAverage):
        pass

    assert m.WindowAverage(3)._batchable
    assert m.SeasonalWindowAverage(3, season=7)._batchable
    assert not CustomAverage(3)._batchable
    assert not m.Holt()._batchable
    assert not m.Naive(transforms=[object()])._batchable


def test_kernel_settings_preserve_model_parameters() -> None:
    autoregression = m.AutoRegressive(lags="1d")
    assert autoregression.bind("6h")._settings()["lags"] == [1, 2, 3, 4]
    assert autoregression.lags == "1d"
    assert m.ARCH(p=2)._settings()["order"] == [2, 0, 0]
    assert m.GARCH(p=2, q=3)._settings()["order"] == [2, 0, 3]
    assert m.AutoMFLES(test_size=9)._settings()["horizon"] == 9
    settings = m.TSB(alpha_d=0.2, alpha_p=0.7)._settings()
    assert (settings["alpha"], settings["beta"]) == (0.2, 0.7)
    assert "alpha_d" not in settings and "alpha_p" not in settings


def test_deferred_croston_fitted_values() -> None:
    model = m.Croston(method="optimized")
    hist = frame(40).with_columns(y=pl.when(pl.col("t") % 4 == 0).then(pl.col("y")).otherwise(0.0))
    direct = model.fit_frame(hist, ["id"], "t", "y")
    delayed = model._fit_batches(hist.lazy(), ["id"], "t", "y", 1, defer_fitted=True)
    assert delayed["fitted"].list.len().item() == 0
    assert_frame_equal(
        model._predict_grid(delayed, future(), 5), model._predict_grid(direct, future(), 5)
    )
    assert_frame_equal(
        model.insample_frame(delayed, hist, ["id"], "t"),
        model.insample_frame(direct, hist, ["id"], "t"),
    )
    assert_frame_equal(
        model.predict_frame(delayed, future(), ["id"], "t", [0.1, 0.9]),
        model.predict_frame(direct, future(), ["id"], "t", [0.1, 0.9]),
    )


@pytest.mark.parametrize(
    "model",
    [
        m.Holt(phi=0.95, initial_level=0, initial_trend=1),
        m.HoltWinters(season=4, phi=0.92, gamma=0.3, initial_level=10, initial_trend=0.2),
    ],
)
def test_fixed_start_update(model: m.Holt) -> None:
    data = frame()
    state = model.fit_frame(data, ["id"], "t", "y")
    params = state["params"][0]
    assert params[4:6].to_list() == [model.initial_level, model.initial_trend]
    assert params[0] > 0
    replayed = model.update_frame(state, data, ["id"], "t", "y")
    assert_frame_equal(state, replayed)
