"""Contract checks for bind errors, custom cutoffs, calibration and extensions."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def p():
    return zk.datasets.synthetic(3, length=40, h=2, freq="1i").panel


class Last:
    capabilities = zk.Capabilities(local=True, requires_h=False)

    def fit(self, y, X, **kwargs):
        if y.min() < 0:
            raise ValueError("negative inputs")
        return {"value": y[-1]}

    def predict(self, state, X, **kwargs):
        return pl.DataFrame({"pred": [state["value"]] * kwargs["h"]})


@pytest.mark.parametrize(
    "original, field, value",
    [
        (zk.adjustments.clip(lower=0), "lower", 1),
        (zk.adjustments.reconcile(zk.Hierarchy([], ["id"])), "nonnegative", True),
        (zk.splits.holdout(2), "gap", 1),
        (
            zk.Tuned(lambda trial: zk.Forecaster({"last": Last()}), 2, zk.metrics.mae()),
            "n_trials",
            2,
        ),
        (zk.models.Bag(zk.models.MLP()), "seeds", (3, 5)),
        (zk.models.Chronos("checkpoint"), "context", 32),
    ],
)
def test_replace_preserves_type_and_leaves_original_unchanged(original, field, value):
    previous = getattr(original, field)
    updated = original.replace(**{field: value})
    assert type(updated) is type(original)
    assert getattr(updated, field) == value
    assert getattr(original, field) == previous


def test_comparing_forecast_inputs_returns_booleans(p):
    batch = zk.Batch(p.frame.collect(), p.roles)
    assert (batch == zk.Batch(batch.frame, p.roles)) is True
    assert (p == p.replace()) is True
    assert (p == p.replace(frame=p.frame.head(1))) is False
    assert (zk.models.Ensemble("a") == zk.models.Ensemble("a")) is True
    assert (zk.metrics.pinball(0.1) == zk.metrics.pinball(0.9)) is False
    censored = zk.preprocessing.censor(when=pl.col("y") < 0)
    assert (censored == censored.replace(when=pl.col("y") < 0)) is True
    assert (censored == censored.replace(when=pl.col("y") > 0)) is False


def test_per_series_failure_is_isolated(p):
    p = p.replace(
        frame=p.frame.with_columns(
            pl.when(pl.col("id") == 1).then(-1.0).otherwise(pl.col("y").abs()).alias("y")
        )
    )
    f = zk.Forecaster({"a": Last()}, fallback=zk.models.Constant(5)).fit(p, 2)
    assert f.report()["status"].to_list() == ["fitted", "fallback", "fitted"]
    assert f.report()["reason"][1] == "negative inputs"
    assert f.predict(where=pl.col("id") == 1)["pred"].to_list() == [5.0, 5.0]
    assert f.predict(where=pl.col("id") == 0).height == 2
    with pytest.raises(ValueError, match="one-step"):
        f.insample()
    with pytest.raises(ValueError, match="importance"):
        f.importance()
    with pytest.raises(ValueError, match="components"):
        f.components()


def test_custom_cutoffs_mask_by_key(p):
    cuts = pl.DataFrame({"id": [0, 1, 2], "fold": [5] * 3, "cutoff": [30, 31, 32]})
    fc = zk.Forecaster({"a": zk.models.Naive()})
    pred = zk.backtest(fc, p, cuts.lazy(), h=1)
    assert pred["cutoff"].to_list() == [30, 31, 32]
    assert pred["time"].to_list() == [31, 32, 33]
    expected = (
        p.frame.collect().join(cuts, on="id").filter(pl.col("time") == pl.col("cutoff")).sort("id")
    )
    assert pred["pred"].to_list() == expected["y"].to_list()
    assert_frame_equal(
        zk.backtest(fc, p, 2, h=2, gap=1), zk.backtest(fc, p, zk.splits.expanding(2, 2, gap=1))
    )
    for cv in (cuts, 2):
        with pytest.raises(ValueError, match="h="):
            zk.backtest(fc, p, cv)
    with pytest.raises(ValueError, match="local"):
        zk.backtest(zk.Forecaster({"m": zk.models.MLP()}), p, cuts, h=2)
    with pytest.raises(ValueError, match="refit"):
        zk.backtest(fc, p, cuts, h=2, refit=0)
    with pytest.raises(ValueError, match="at least one fold"):
        zk.backtest(fc, p, cuts.head(0), h=2)
    with pytest.raises(ValueError, match="at least one target"):
        zk.splits.holdout(1).cutoffs(p.replace(frame=p.frame.head(0)))
    with pytest.raises(ValueError, match="positive"):
        zk.splits.expanding(0, 3)


def test_conformal_nominal_coverage():
    # A held-out draw from a constant-level signal with independent Gaussian noise.
    rng = np.random.default_rng(128)
    count = 600
    series = pl.DataFrame(
        {
            "id": np.repeat(np.arange(count), 30),
            "t": np.tile(np.arange(30), count),
            "y": 100 + rng.standard_normal(30 * count),
        }
    )
    p = zk.Panel(series, keys="id", time="t", target="y", freq="1i")
    fc = zk.Forecaster(
        {"level": zk.models.Constant(100)}, uncertainty=zk.uncertainty.conformal(cv=5)
    )
    bt = zk.backtest(fc, p, zk.splits.holdout(3), quantiles=zk.interval(0.8))
    coverage = zk.evaluate(bt, zk.metrics.coverage(0.1, 0.9), by=None).item()
    assert coverage == pytest.approx(0.8, abs=0.035)
    assert zk.evaluate(bt, pl.col("actual").mean().alias("level"), by=None).item() == pytest.approx(
        100, abs=0.1
    )


def test_conformal_transfer(p):
    fc = zk.Forecaster(
        {"constant": zk.models.Constant(5)}, uncertainty=zk.uncertainty.conformal(cv=5, by="id")
    )
    source = p.replace(frame=p.frame.filter(pl.col("id") != 1))
    fit = fc.fit(source, h=2, quantiles=[0.2, 0.8])
    with pytest.raises(ValueError, match="transfer"):
        fit.predict(data=p)
    with pytest.raises(ValueError, match="larger fit horizon"):
        fit.predict(h=3)
    with pytest.raises(ValueError, match="larger fit horizon"):
        fit.sample(2, h=3)
    can_transfer = fc.replace(uncertainty=fc.uncertainty.replace(transfer=True)).fit(
        source, 2, [0.2, 0.8]
    )
    assert can_transfer.predict(data=p)["q0.2"].null_count() == 0
    assert can_transfer.sample(4, data=p).height == 24


def test_training_frame_and_ensemble_variants(p):
    models = {
        "a": zk.models.Naive(transforms=[zk.transforms.scale(by="id")]),
        "b": zk.models.Constant(-2),
        "c": zk.models.Constant(20000),
    }
    median = zk.models.Ensemble("a", "b", "c", method="median")
    models.update(median=median, trimmed=median.replace(method="trimmed", trim=0.4))
    fc = zk.Forecaster(models)
    with pytest.raises(ValueError, match="median.*no training frame"):
        fc.training_frame(p, "median")
    assert fc.training_frame(p, "a").collect()["y"].mean() == pytest.approx(0, abs=1e-10)
    pred = fc.forecast(p, 2)
    for name in ("median", "trimmed"):
        assert pred.filter(pl.col("model") == name)["pred"].equals(
            pred.filter(pl.col("model") == "a")["pred"]
        )
    with pytest.raises(ValueError, match="distinct"):
        zk.models.Stack("a", "a", meta=None)
    assert zk.models.Stack("a", "b", meta=None).replace(cv=2).cv == 2


def test_malformed_specs_and_requests(p, monkeypatch):
    fc = zk.Forecaster({"a": zk.models.Naive()})
    f = fc.fit(p, 2)
    for build in (
        lambda: zk.recency(0),
        lambda: zk.Batch(p.frame.collect(), p.roles).windows(2, 0),
        lambda: zk.Forecaster({}),
        lambda: fc.replace(models={"a": zk.models.Naive(transforms=[zk.transforms.scale()] * 2)}),
        lambda: fc.replace(models={"a": zk.models.Ensemble("a")}),
        lambda: fc.replace(uncertainty=zk.uncertainty.quantile_regression()),
        lambda: fc.replace(models={"a": zk.models.MLP()}, uncertainty=zk.uncertainty.bootstrap()),
        lambda: fc.replace(
            adjustments=[
                zk.adjustments.reconcile(zk.Hierarchy([], ["id"])),
                zk.adjustments.clip(lower=0),
            ]
        ),
        lambda: fc.fit(p, 0),
        lambda: zk.models.Ensemble("a", "a"),
        lambda: zk.models.Ensemble("a", method="oops"),
        lambda: zk.models.Ensemble("a", trim=0.6),
        lambda: zk.uncertainty.conformal(method="unknown"),
        lambda: zk.uncertainty.bootstrap(0),
        lambda: zk.metrics.coverage(0.8, 0.2),
        lambda: zk.adjustments.clip(3, 2),
        lambda: zk.adjustments.multiplier().apply(f.predict()),
        lambda: f.predict(where=pl.col("y") > 0),
        lambda: f.sample(0),
        lambda: f.sample(2, errors="abc"),
        lambda: f.predict(data=p.replace(freq="2i")),
        lambda: f.sample(2, data=p.replace(freq="2i")),
        lambda: zk.scenarios.predict(f, {}),
        lambda: zk.scenarios.predict(f, {"base": {}}, models=["none"]),
        lambda: zk.scenarios.predict(f, {"bad": {"y": 2}}),
        lambda: zk.override(f.predict(), pl.DataFrame({"y": [1]})),
    ):
        with pytest.raises(ValueError):
            build()
    with pytest.raises(TypeError, match="Metric"):
        zk.objective(lambda _: fc, p, 1, [])
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "0")
    with pytest.raises(ValueError, match="ZUKUNFT_BATCH_SIZE"):
        fc.fit(p, 2)


def test_evaluation_errors(p):
    fc = zk.Forecaster({"a": zk.models.Naive()})
    bt = zk.backtest(fc, p, 1, h=2)
    with pytest.raises(ValueError, match="quantile"):
        zk.evaluate(bt, zk.metrics.pinball())
    with pytest.raises(TypeError, match="Metric"):
        zk.evaluate(bt, ["mae"])
    with pytest.raises(ValueError, match="inverse_error"):
        zk.weights(bt, zk.metrics.mae(), method="median")
