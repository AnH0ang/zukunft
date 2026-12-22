"""Aggregation and reconciliation across forecasting models."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk

STORES = zk.Hierarchy([], ["store"], ["store", "category"])
CROSSED = zk.Hierarchy([], ["region"], ["category"], ["store", "category"])


@pytest.fixture
def panel():
    df = pl.DataFrame(
        {
            "store": ["A"] * 26 + ["B"] * 26,
            "category": (["x"] * 13 + ["y"] * 13) * 2,
            "region": ["north"] * 26 + ["south"] * 26,
            "t": list(range(13)) * 4,
            "y": [i * i / 100 + 1 for i in range(52)],
            "price": [2.0, 3.0, 5.0, 4.0] * 13,
            "visits": list(range(52)),
        }
    )
    return zk.Panel(
        df,
        keys=["store", "category"],
        time="t",
        target="y",
        freq="1i",
        static=["region"],
        known=["price"],
        observed=["visits"],
    ).as_of(10)


@pytest.fixture
def levels(panel):
    return panel.aggregate(STORES, covariates={"price": "mean"})


def test_crossed_dimensions_include_static_columns(panel):
    grouped = panel.aggregate(CROSSED, covariates={"price": "mean", "visits": pl.max("visits")})

    total = grouped.frame.filter(t=2, level="total").collect()
    assert total.select("price", "visits", "region").row(0) == (3.5, 41, None)
    assert grouped.static == ()
    assert_frame_equal(CROSSED.matrix(grouped), CROSSED.matrix(panel), check_exact=True)


def test_unaggregated_covariates_are_only_required_at_the_bottom(panel):
    grouped = panel.aggregate(STORES)
    spec = zk.Forecaster({"x": zk.models.ARIMA(known=["price"])})

    roles = spec.inputs(grouped)

    assert roles.filter(column="price")["bottom_only"].item() is True


def test_missing_prices_are_reported_only_for_bottom_series(panel, naive_forecaster):
    frame = panel.frame.with_columns(price=pl.when(pl.col("t") != 12).then("price"))
    grouped = panel.replace(frame=frame).aggregate(STORES)
    fitted = naive_forecaster.fit(grouped, 2)

    missing = fitted.missing()

    assert missing["level"].to_list() == ["store/category"] * 4


def test_total_quantile_comes_from_reconciled_paths(levels):
    spec = zk.Forecaster(
        {"a": zk.models.Naive()},
        adjustments=[zk.adjustments.reconcile(STORES)],
        uncertainty=zk.uncertainty.native().replace(n=20),
    )
    fit = spec.fit(levels, h=1, quantiles=[0.9])
    totals = fit.sample(20).filter(level="total")["pred"]

    forecast = fit.predict().filter(level="total")

    assert forecast["q0.9"].item() == pytest.approx(totals.quantile(0.9, interpolation="linear"))


@pytest.mark.parametrize("method", ["bottom_up", "ols"])
def test_nonnegative_reconciliation_keeps_models_separate(levels, method):
    spec = zk.Forecaster({"a": zk.models.Constant(-2), "b": zk.models.Constant(1)})
    pred = spec.forecast(levels, 2)
    stage = zk.adjustments.reconcile(STORES, method, nonnegative=True)

    result = stage.apply(pred)

    assert_frame_equal(result, stage.apply(pred.lazy()).collect(), check_exact=True)
    assert (result.filter(model="a")["pred"] == 0).all()
    assert result.filter(model="b")["pred"].min() > 0


def test_missing_forecast_level_is_rejected(levels, naive_forecaster):
    pred = naive_forecaster.forecast(levels, 2)
    incomplete = pred.filter(pl.col("level") != "total")
    with pytest.raises(ValueError, match="every series"):
        zk.adjustments.reconcile(STORES).apply(incomplete)


def test_projection_keeps_shuffled_models_and_scenarios_independent():
    # OLS splits the discrepancy of six equally across the total and both leaves.
    nodes = pl.DataFrame(
        {
            "id": [None, 1, 2],
            "level": ["total", "id", "id"],
            "pred": [9.0, 1.0, 2.0],
            "expected": [7.0, 3.0, 4.0],
        }
    )
    groups = pl.DataFrame(
        {"model": ["a", "a", "b"], "scenario": ["base", "high", "base"], "scale": [1, 3, 2]}
    )
    rows = (
        nodes.join(groups, how="cross")
        .with_columns(pl.col("pred", "expected") * pl.col("scale"))
        .sample(fraction=1, shuffle=True, seed=3)
    )
    pred = rows.drop("scale", "expected")
    stage = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]), method="ols")

    result = stage.apply(pred)

    assert_frame_equal(result.drop("pred"), pred.drop("pred"), check_exact=True)
    assert result["pred"].to_list() == pytest.approx(rows["expected"].to_list())
    assert_frame_equal(result, stage.apply(pred.lazy()).collect(), check_exact=True)


def test_independent_conformal_paths_stay_coherent(panel):
    hier = zk.Hierarchy([], ["region"], panel.keys)
    grouped = panel.aggregate(hier, covariates={"price": "mean"})
    spec = zk.Forecaster(
        {"a": zk.models.Naive()},
        adjustments=[zk.adjustments.reconcile(hier, "ols")],
        uncertainty=zk.uncertainty.conformal(cv=2),
    )
    fit = spec.fit(grouped, h=2, quantiles=[0.2, 0.8])

    paths = fit.sample(15, dependence="independent")

    totals = paths.pivot(
        on="level", index=["sample", "step"], values="pred", aggregate_function="sum"
    )
    np.testing.assert_allclose(totals["region"], totals["total"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(totals["store/category"], totals["total"], atol=1e-10, rtol=0)


@pytest.mark.parametrize(
    "groups, message",
    [
        pytest.param((["id"], ["id"]), "unique levels", id="duplicate-level"),
        pytest.param(([], ["total"], ["id"]), "level labels", id="reserved-label"),
        pytest.param((["id", "id"],), "Duplicate column", id="duplicate-column"),
    ],
)
def test_invalid_hierarchy(groups, message):
    with pytest.raises(ValueError, match=message):
        zk.Hierarchy(*groups)


def test_weighted_aggregates(panel):
    weighted = panel.replace(frame=panel.frame.with_columns(w=pl.lit(2.5)), weight="w")

    grouped = weighted.aggregate(STORES, covariates={"w": "sum"})

    assert grouped.weight == "w"
    assert grouped.frame.filter(level="total").collect()["w"].to_list() == [10.0] * 13


def test_matrix_requires_the_original_hierarchy(levels):
    different = STORES.replace(levels=[[], ["store", "category"]])
    with pytest.raises(ValueError, match="created the aggregate"):
        different.matrix(levels)


@pytest.mark.parametrize(
    "hier, covariates, error",
    [
        (STORES, {"price": "bogus"}, "Unknown aggregation"),
        (STORES, {"store": "first"}, "non-grouping"),
        (zk.Hierarchy([], ["store"]), {}, "panel.keys"),
    ],
    ids=["unknown-function", "grouping-column", "missing-bottom-key"],
)
def test_invalid_aggregation(panel, hier, covariates, error):
    with pytest.raises(ValueError, match=error):
        panel.aggregate(hier, covariates=covariates)


@pytest.mark.parametrize(
    "hier, method, options, error",
    [
        (STORES, "missing", {}, "Unknown reconciliation"),
        (STORES, "top_down", {"shares": "missing"}, "shares"),
        (STORES, "middle_out", {"level": ["category"]}, "intermediate"),
        (CROSSED, "top_down", {}, "nested"),
    ],
    ids=["unknown-method", "invalid-shares", "missing-middle-level", "crossed-top-down"],
)
def test_invalid_reconciliation(hier, method, options, error):
    stage = zk.adjustments.reconcile(hier)

    with pytest.raises(ValueError, match=error):
        stage.replace(method=method, **options)


@pytest.mark.parametrize(
    "method, columns, error",
    [
        ("top_down", {}, "fitted history"),
        ("bottom_up", {"q0.1": [0.5]}, "sample paths"),
        ("bottom_up", {}, "level column"),
    ],
    ids=["missing-history", "quantiles-without-paths", "missing-level"],
)
def test_reconciliation_requires_valid_forecast_data(method, columns, error):
    frame = pl.DataFrame({"id": [1], "pred": [1.0], **columns})
    stage = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]), method)
    with pytest.raises(ValueError, match=error):
        stage.apply(frame)


def test_single_level_projection_is_identity():
    frame = pl.DataFrame({"id": [1, 2], "level": ["id", "id"], "pred": [7.0, 8.0]})
    stage = zk.adjustments.reconcile(zk.Hierarchy(["id"]), "ols")

    assert_frame_equal(stage.apply(frame), frame, check_exact=True)
    assert_frame_equal(stage.apply(frame.clear()), frame.clear(), check_exact=True)


@pytest.mark.parametrize("method", ["bottom_up", "ols"])
def test_reject_orphaned_aggregate_with_same_node_count(method):
    hier = zk.Hierarchy([], ["store"], ["store", "item"])
    frame = pl.DataFrame(
        {
            "store": [None, "other", "A"],
            "item": [None, None, "x"],
            "level": ["total", "store", "store/item"],
            "pred": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match="every series"):
        zk.adjustments.reconcile(hier, method).apply(frame)


@pytest.fixture
def single_store():
    rows = pl.DataFrame(
        {"store": 1, "category": [1, 1, 2, 2], "t": [0, 1] * 2, "y": [1.0, 2.0] * 2}
    )
    panel = zk.Panel(rows, keys=["store", "category"], time="t", target="y", freq="1i")
    return panel.aggregate(STORES)


def test_mint_handles_singular_covariance(single_store):
    # The only store is also the grand total, so both constraint errors move together.
    stage = zk.adjustments.reconcile(STORES, "mint_shrink")
    spec = zk.Forecaster({"m": zk.models.Constant(1)}, adjustments=[stage])

    pred = spec.forecast(single_store, 1)

    assert pred.group_by("level").agg(pl.sum("pred"))["pred"].to_list() == [2.0] * 3


def test_mint_rejects_a_single_aligned_error(single_store):
    stage = zk.adjustments.reconcile(STORES, "mint_shrink")
    spec = zk.Forecaster({"m": zk.models.Naive()}, adjustments=[stage])
    with pytest.raises(ValueError, match="two aligned residuals"):
        spec.forecast(single_store, 1)
