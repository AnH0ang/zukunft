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
NESTED = {
    "bottom_up": [
        [5, 14, 9, 12],
        [10, 15, 9, 16],
    ],
    "ols": [
        [4.380952381, 13.38095238, 10.04761905, 13.04761905],
        [12.23809524, 17.23809524, 7.904761905, 14.9047619],
    ],
    "wls_struct": [
        [4.625, 13.625, 9.875, 12.875],
        [11.58333333, 16.58333333, 8.083333333, 15.08333333],
    ],
    "wls_var": [
        [4.613131296, 13.30770864, 9.651757753, 13.37093872],
        [11.62534494, 17.90851199, 8.301316068, 14.53035449],
    ],
    "mint_shrink": [
        [4.367469136, 13.12812088, 9.93455945, 12.9401484],
        [12.28454771, 18.70481711, 8.422853992, 15.97190831],
    ],
    "top_down_historical": [
        [7.272727273, 10.90909091, 9.090909091, 12.72727273],
        [9.818181818, 14.72727273, 12.27272727, 17.18181818],
    ],
    "middle_out_historical": [
        [7.2, 10.8, 10.41666667, 14.58333333],
        [12, 18, 8.333333333, 11.66666667],
    ],
    "top_down_forecast": [
        [4.406364749, 12.3378213, 9.966777409, 13.28903654],
        [12.96, 19.44, 7.776, 13.824],
    ],
    "middle_out_forecast": [
        [4.736842105, 13.26315789, 10.71428571, 14.28571429],
        [12, 18, 7.2, 12.8],
    ],
}
CROSSED = {
    "mint_shrink": [
        [4.525648948, 12.63028408, 10.72611982, 12.48367828],
        [13.21135337, 17.23313706, 10.13583721, 14.08339722],
    ],
}


def long_format(table: pl.DataFrame, *columns: str) -> pl.DataFrame:
    return (
        table.select(*KEYS, *columns)
        .explode(*columns)
        .with_columns(
            pl.col("level").cast(pl.Categorical),
            pl.int_range(pl.len()).over(KEYS).alias("t"),
            pl.lit("test").alias("model"),
        )
    )


@pytest.fixture
def reconciliation_data(layout, name):
    # Each row has base forecasts and correlated residuals with unequal variances.
    nodes = [
        (None, None, "total", [40, 54], [1, -2, 3, -4, 2, 1]),
        ("a", None, "store", [18, 30], [1, -1, 2, -1, 1, 2]),
        ("b", None, "store", [25, 20], [2, -3, 4, -3, 1, 1]),
    ]
    levels = [[], ["store"]]
    expected = CROSSED if layout == "crossed" else NESTED
    ax, ay, bx, by = np.array(expected[name]).T
    totals = [ax + ay + bx + by, ax + ay, bx + by]
    if layout == "crossed":
        levels.append(["item"])
        nodes.extend(
            [
                (None, "x", "item", [20, 24], [3, -4, 3, -2, 1, 3]),
                (None, "y", "item", [26, 31], [1, -1, 2, -1, 2, 1]),
            ]
        )
        totals.extend([ax + bx, ay + by])
    nodes.extend(
        [
            ("a", "x", "store/item", [5, 10], [1, -1, 3, -2, 0, 2]),
            ("a", "y", "store/item", [14, 15], [2, -3, 2, -4, 1, 0]),
            ("b", "x", "store/item", [9, 9], [1, 1, 3, -4, 1, 1]),
            ("b", "y", "store/item", [12, 16], [1, -2, 4, -6, 2, 0]),
        ]
    )
    data = pl.DataFrame(nodes, schema=[*KEYS, "pred", "residual"], orient="row").with_columns(
        pl.Series("expected", [v.tolist() for v in [*totals, ax, ay, bx, by]]),
        pl.col("pred").cast(pl.List(pl.Float64)),
        pl.col("residual").cast(pl.List(pl.Float64)),
    )
    bottom = data.filter(pl.col("level") == "store/item").with_columns(
        pl.Series(
            "history",
            [
                [3, 5, 4, 8, 2, 2],
                [5, 7, 6, 9, 6, 3],
                [7, 4, 2, 5, 4, 8],
                [6, 9, 9, 4, 8, 6],
            ],
        )
    )
    hier = zk.Hierarchy(*levels, ["store", "item"])
    history = long_format(bottom, "history").select("store", "item", "t", "history")
    panel = zk.Panel(
        history, keys=["store", "item"], time="t", target="history", freq="1i"
    ).aggregate(hier)
    fitted = SimpleNamespace(
        panel=panel, _history=panel, residuals=lambda: long_format(data, "residual")
    )
    future = long_format(data, "pred", "expected").with_columns(t=pl.col("t") + 6, cutoff=pl.lit(5))
    return hier, fitted, future.sample(fraction=1, shuffle=True, seed=30)


@pytest.mark.parametrize(
    "layout, name", [("nested", name) for name in NESTED] + [("crossed", name) for name in CROSSED]
)
def test_reconciliation(reconciliation_data, name) -> None:
    hier, fitted, future = reconciliation_data
    method, shares = name, "historical"
    if name.startswith(("top_down", "middle_out")):
        method, shares = name.rsplit("_", 1)
    stage = zk.adjustments.reconcile(hier, method=method, shares=shares, level=["store"])
    pred = future.drop("expected")

    result = stage.apply(pred, fitted=fitted)

    assert_frame_equal(result.drop("pred"), pred.drop("pred"), check_exact=True)
    np.testing.assert_allclose(result["pred"], future["expected"], rtol=1e-8, atol=0.0)
