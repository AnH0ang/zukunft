"""Reconcile an incoherent forecast against HierarchicalForecast 1.5.3."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk

KEYS = ["store", "item", "level"]

# Each row gives the four leaves ax, ay, bx, by at one forecast step.
# Historical and forecast shares use proportion_averages and forecast_proportions.
# fmt: off
FORECASTS = [
    pytest.param("nested", "bottom_up", "historical", [
        [5, 14, 9, 12],
        [10, 15, 9, 16],
    ], id="nested-bottom_up"),
    pytest.param("nested", "ols", "historical", [
        [4.380952381, 13.38095238, 10.04761905, 13.04761905],
        [12.23809524, 17.23809524, 7.904761905, 14.9047619],
    ], id="nested-ols"),
    pytest.param("nested", "wls_struct", "historical", [
        [4.625, 13.625, 9.875, 12.875],
        [11.58333333, 16.58333333, 8.083333333, 15.08333333],
    ], id="nested-wls_struct"),
    pytest.param("nested", "wls_var", "historical", [
        [4.613131296, 13.30770864, 9.651757753, 13.37093872],
        [11.62534494, 17.90851199, 8.301316068, 14.53035449],
    ], id="nested-wls_var"),
    pytest.param("nested", "mint_shrink", "historical", [
        [4.367469136, 13.12812088, 9.93455945, 12.9401484],
        [12.28454771, 18.70481711, 8.422853992, 15.97190831],
    ], id="nested-mint_shrink"),
    pytest.param("nested", "top_down", "historical", [
        [7.272727273, 10.90909091, 9.090909091, 12.72727273],
        [9.818181818, 14.72727273, 12.27272727, 17.18181818],
    ], id="nested-top_down_historical"),
    pytest.param("nested", "middle_out", "historical", [
        [7.2, 10.8, 10.41666667, 14.58333333],
        [12, 18, 8.333333333, 11.66666667],
    ], id="nested-middle_out_historical"),
    pytest.param("nested", "top_down", "forecast", [
        [4.406364749, 12.3378213, 9.966777409, 13.28903654],
        [12.96, 19.44, 7.776, 13.824],
    ], id="nested-top_down_forecast"),
    pytest.param("nested", "middle_out", "forecast", [
        [4.736842105, 13.26315789, 10.71428571, 14.28571429],
        [12, 18, 7.2, 12.8],
    ], id="nested-middle_out_forecast"),
    pytest.param("crossed", "mint_shrink", "historical", [
        [4.525648948, 12.63028408, 10.72611982, 12.48367828],
        [13.21135337, 17.23313706, 10.13583721, 14.08339722],
    ], id="crossed-mint_shrink"),
]
# fmt: on


def _long(table, *columns):
    return (
        table.select(*KEYS, *columns)
        .explode(*columns)
        .with_columns(
            pl.col("level").cast(pl.Categorical),
            t=pl.int_range(pl.len()).over(KEYS),
            model=pl.lit("test"),
        )
    )


@pytest.fixture
def hierarchy(layout):
    if layout == "crossed":
        return zk.Hierarchy([], ["store"], ["item"], ["store", "item"])
    return zk.Hierarchy([], ["store"], ["store", "item"])


@pytest.fixture
def nodes(layout):
    """Two base forecasts and six correlated residuals with unequal variances per node."""
    stores = [
        (None, None, "total", [40, 54], [1, -2, 3, -4, 2, 1]),
        ("a", None, "store", [18, 30], [1, -1, 2, -1, 1, 2]),
        ("b", None, "store", [25, 20], [2, -3, 4, -3, 1, 1]),
    ]
    items = [
        (None, "x", "item", [20, 24], [3, -4, 3, -2, 1, 3]),
        (None, "y", "item", [26, 31], [1, -1, 2, -1, 2, 1]),
    ]
    leaves = [
        ("a", "x", "store/item", [5, 10], [1, -1, 3, -2, 0, 2]),
        ("a", "y", "store/item", [14, 15], [2, -3, 2, -4, 1, 0]),
        ("b", "x", "store/item", [9, 9], [1, 1, 3, -4, 1, 1]),
        ("b", "y", "store/item", [12, 16], [1, -2, 4, -6, 2, 0]),
    ]
    rows = stores + items + leaves if layout == "crossed" else stores + leaves
    return pl.DataFrame(rows, schema=[*KEYS, "pred", "residual"], orient="row").with_columns(
        pl.col("pred", "residual").cast(pl.List(pl.Float64))
    )


@pytest.fixture
def fitted(hierarchy, nodes):
    leaves = nodes.filter(level="store/item").with_columns(
        history=pl.Series(
            [
                [3, 5, 4, 8, 2, 2],
                [5, 7, 6, 9, 6, 3],
                [7, 4, 2, 5, 4, 8],
                [6, 9, 9, 4, 8, 6],
            ]
        )
    )
    history = _long(leaves, "history").select("store", "item", "t", "history")
    panel = zk.Panel(history, keys=["store", "item"], time="t", target="history", freq="1i")
    aggregated = panel.aggregate(hierarchy)
    return SimpleNamespace(
        panel=aggregated, _history=aggregated, residuals=lambda: _long(nodes, "residual")
    )


@pytest.fixture
def forecasts(nodes, layout, expected):
    ax, ay, bx, by = np.asarray(expected).T
    totals = [ax + ay + bx + by, ax + ay, bx + by]
    if layout == "crossed":
        totals.extend([ax + bx, ay + by])
    rows = nodes.with_columns(expected=pl.Series(np.vstack([*totals, ax, ay, bx, by]).tolist()))
    future = _long(rows, "pred", "expected").with_columns(t=pl.col("t") + 6, cutoff=pl.lit(5))
    return future.sample(fraction=1, shuffle=True, seed=30)


@pytest.mark.parametrize("layout, method, shares, expected", FORECASTS)
def test_reconcile_matches_hierarchicalforecast(hierarchy, fitted, forecasts, method, shares):
    stage = zk.adjustments.reconcile(hierarchy, method=method, shares=shares, level=["store"])
    pred = forecasts.drop("expected")

    result = stage.apply(pred, fitted=fitted)

    assert_frame_equal(result.drop("pred"), pred.drop("pred"), check_exact=True)
    np.testing.assert_allclose(result["pred"], forecasts["expected"], rtol=1e-8, atol=0)
