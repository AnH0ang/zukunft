"""Aggregation and reconciliation for two stores selling two categories each."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk

LEAVES = ["store", "category"]
STORES = zk.Hierarchy([], ["store"], LEAVES)
CROSSED = zk.Hierarchy([], ["region"], ["category"], LEAVES)


@pytest.fixture
def sales():
    stores = pl.DataFrame({"store": ["A", "B"], "region": ["north", "south"]})
    categories = pl.DataFrame({"category": ["x", "y"]})
    dates = pl.DataFrame({"t": range(13)})
    frame = (
        stores.join(categories, how="cross")
        .join(dates, how="cross")
        .with_columns(
            y=pl.Series([i**2 / 100 + 1 for i in range(52)]),
            price=pl.Series([2.0, 3.0, 5.0, 4.0] * 13),
            visits=pl.int_range(pl.len()),
        )
    )
    panel = zk.Panel(
        frame,
        keys=LEAVES,
        time="t",
        target="y",
        freq="1i",
        static="region",
        known="price",
        observed="visits",
    )
    return panel.as_of(10)


@pytest.fixture
def by_store(sales):
    return sales.aggregate(STORES, covariates={"price": "mean"})


@pytest.fixture
def crossed(sales):
    return sales.aggregate(CROSSED, covariates={"price": "mean", "visits": pl.max("visits")})


def test_crossed_groups_promote_static_columns_to_keys(sales, crossed):
    assert crossed.static == ()
    assert_frame_equal(CROSSED.matrix(crossed), CROSSED.matrix(sales), check_exact=True)


def test_grand_total_uses_each_covariate_reduction(crossed):
    total = crossed.frame.filter(t=2, level="total").collect()

    assert total.select("price", "visits", "region").rows() == [(3.5, 41, None)]


def test_weights_sum_across_all_leaves(sales):
    weighted = sales.replace(frame=sales.frame.with_columns(w=pl.lit(2.5)), weight="w")

    grouped = weighted.aggregate(STORES, covariates={"w": "sum"})

    assert grouped.weight == "w"
    assert grouped.frame.filter(level="total").collect()["w"].to_list() == [10.0] * 13


def test_unaggregated_prices_are_bottom_only(sales):
    forecaster = zk.Forecaster({"arima": zk.models.ARIMA(known=["price"])})

    inputs = forecaster.inputs(sales.aggregate(STORES))

    assert inputs.filter(column="price")["bottom_only"].item() is True


def test_missing_prices_are_reported_only_for_leaves(naive, sales):
    frame = sales.frame.with_columns(price=pl.when(pl.col("t") != 12).then("price"))
    grouped = sales.replace(frame=frame).aggregate(STORES)

    missing = naive.fit(grouped, 2).missing()

    assert missing.select("level", "t", "column").rows() == [("store/category", 12, "price")] * 4


def test_total_quantile_is_computed_from_reconciled_draws(naive, by_store):
    forecaster = naive.replace(
        adjustments=[zk.adjustments.reconcile(STORES)],
        uncertainty=zk.uncertainty.native().replace(n=20),
    )
    fitted = forecaster.fit(by_store, h=1, quantiles=[0.9])
    totals = fitted.sample(20).filter(level="total")["pred"]

    result = fitted.predict().filter(level="total")

    assert result["q0.9"].item() == pytest.approx(totals.quantile(0.9, interpolation="linear"))


def test_independent_conformal_draws_sum_to_each_total(naive, sales):
    hierarchy = zk.Hierarchy([], ["region"], LEAVES)
    grouped = sales.aggregate(hierarchy, covariates={"price": "mean"})
    forecaster = naive.replace(
        adjustments=[zk.adjustments.reconcile(hierarchy, "ols")],
        uncertainty=zk.uncertainty.conformal(cv=2),
    )
    fitted = forecaster.fit(grouped, h=2, quantiles=[0.2, 0.8])

    paths = fitted.sample(15, dependence="independent")

    sums = paths.pivot(
        on="level", index=["sample", "step"], values="pred", aggregate_function="sum"
    )
    assert sums.height == 15 * 2
    for level in ("region", "store/category"):
        np.testing.assert_allclose(sums[level], sums["total"], atol=1e-10, rtol=0)


@pytest.mark.parametrize("method", ["bottom_up", "ols"])
def test_nonnegative_reconciliation_keeps_models_separate(by_store, method):
    models = {"negative": zk.models.Constant(-2), "positive": zk.models.Constant(1)}
    forecasts = zk.Forecaster(models).forecast(by_store, 2)
    reconcile = zk.adjustments.reconcile(STORES, method, nonnegative=True)

    result = reconcile.apply(forecasts)

    assert_frame_equal(result, reconcile.apply(forecasts.lazy()).collect(), check_exact=True)
    assert (result.filter(model="negative")["pred"] == 0).all()
    assert result.filter(model="positive")["pred"].min() > 0


@pytest.fixture
def shuffled_forecasts():
    # OLS splits a discrepancy of six equally across the total and its two leaves.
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
        .drop("scale")
        .sample(fraction=1, shuffle=True, seed=3)
    )
    return rows.drop("expected"), rows.drop("pred").rename({"expected": "pred"})


def test_ols_preserves_row_order_and_separates_scenarios(shuffled_forecasts):
    forecasts, expected = shuffled_forecasts
    ols = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]), method="ols")

    result = ols.apply(forecasts)

    assert_frame_equal(result, expected, check_column_order=False, rel_tol=1e-6, abs_tol=1e-12)
    assert_frame_equal(result, ols.apply(forecasts.lazy()).collect(), check_exact=True)


@pytest.mark.parametrize("n", [0, 2], ids=["empty", "two-series"])
def test_single_level_projection_is_identity(n):
    frame = pl.DataFrame({"id": [1, 2], "level": ["id", "id"], "pred": [7.0, 8.0]}).head(n)
    ols = zk.adjustments.reconcile(zk.Hierarchy(["id"]), "ols")

    assert_frame_equal(ols.apply(frame), frame, check_exact=True)


@pytest.fixture
def single_store():
    frame = pl.DataFrame(
        {"store": 1, "category": [1, 1, 2, 2], "t": [0, 1] * 2, "y": [1.0, 2.0] * 2}
    )
    return zk.Panel(frame, keys=LEAVES, time="t", target="y", freq="1i").aggregate(STORES)


@pytest.fixture
def mint():
    return zk.adjustments.reconcile(STORES, "mint_shrink")


def test_mint_handles_singular_covariance(single_store, mint):
    # With one store, its total and the grand total have identical errors.
    forecaster = zk.Forecaster({"one": zk.models.Constant(1)}, adjustments=[mint])

    result = forecaster.forecast(single_store, 1)

    sums = result.group_by("level").agg(pl.sum("pred"))
    assert sums["pred"].to_list() == [2.0] * 3


def test_mint_needs_multiple_aligned_errors(naive, single_store, mint):
    with pytest.raises(ValueError, match="two aligned residuals"):
        naive.replace(adjustments=[mint]).forecast(single_store, 1)


def test_matrix_requires_the_original_hierarchy(by_store):
    different = STORES.replace(levels=[[], LEAVES])

    with pytest.raises(ValueError, match="created the aggregate"):
        different.matrix(by_store)


def test_reconciliation_requires_the_total(naive, by_store):
    forecasts = naive.forecast(by_store, 2).filter(pl.col("level") != "total")

    with pytest.raises(ValueError, match="every series"):
        zk.adjustments.reconcile(STORES).apply(forecasts)


@pytest.mark.parametrize("method", ["bottom_up", "ols"])
def test_reconciliation_rejects_an_orphan_even_with_correct_node_count(method):
    hierarchy = zk.Hierarchy([], ["store"], ["store", "item"])
    forecasts = pl.DataFrame(
        {
            "store": [None, "other", "A"],
            "item": [None, None, "x"],
            "level": ["total", "store", "store/item"],
            "pred": [1.0, 2.0, 3.0],
        }
    )

    with pytest.raises(ValueError, match="every series"):
        zk.adjustments.reconcile(hierarchy, method).apply(forecasts)


@pytest.mark.parametrize(
    "levels, error",
    [
        ((["id"], ["id"]), "unique levels"),
        (([], ["total"], ["id"]), "level labels"),
        ((["id", "id"],), "Duplicate column"),
    ],
    ids=["repeated-level", "reserved-label", "repeated-column"],
)
def test_invalid_hierarchy(levels, error):
    with pytest.raises(ValueError, match=error):
        zk.Hierarchy(*levels)


@pytest.mark.parametrize(
    "hierarchy, covariates, error",
    [
        (STORES, {"price": "bogus"}, "Unknown aggregation"),
        (STORES, {"store": "first"}, "non-grouping"),
        (zk.Hierarchy([], ["store"]), {}, r"panel\.keys"),
    ],
    ids=["unknown-reduction", "grouping-column", "missing-leaf-key"],
)
def test_invalid_aggregation(sales, hierarchy, covariates, error):
    with pytest.raises(ValueError, match=error):
        sales.aggregate(hierarchy, covariates=covariates)


@pytest.mark.parametrize(
    "hierarchy, method, options, error",
    [
        (STORES, "missing", {}, "Unknown reconciliation"),
        (STORES, "top_down", {"shares": "missing"}, "shares"),
        (STORES, "middle_out", {"level": ["category"]}, "intermediate"),
        (CROSSED, "top_down", {}, "nested"),
    ],
    ids=["unknown-method", "unknown-shares", "unknown-level", "crossed-top-down"],
)
def test_invalid_reconciliation(hierarchy, method, options, error):
    reconcile = zk.adjustments.reconcile(hierarchy)

    with pytest.raises(ValueError, match=error):
        reconcile.replace(method=method, **options)


@pytest.mark.parametrize(
    "method, columns, error",
    [
        ("top_down", {}, "fitted history"),
        ("bottom_up", {"q0.1": [0.5]}, "sample paths"),
        ("bottom_up", {}, "level column"),
    ],
    ids=["no-history", "quantiles", "no-level"],
)
def test_invalid_forecast_input(method, columns, error):
    forecasts = pl.DataFrame({"id": [1], "pred": [1.0], **columns})
    reconcile = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]), method)

    with pytest.raises(ValueError, match=error):
        reconcile.apply(forecasts)
