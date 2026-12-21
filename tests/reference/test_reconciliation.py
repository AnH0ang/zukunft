"""Compare projections, residual weighting and share allocations with HierarchicalForecast."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import zukunft as zk

DATA = Path(__file__).with_name("data")
KEYS = ["store", "item", "level"]
COMMON = ("bottom_up", "ols", "wls_struct", "wls_var", "mint_shrink")
NESTED = (
    "top_down_historical",
    "middle_out_historical",
    "top_down_forecast",
    "middle_out_forecast",
)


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


@pytest.mark.parametrize(
    "crossed,name", [(False, m) for m in COMMON + NESTED] + [(True, m) for m in COMMON]
)
def test_reconciliation(crossed: bool, name: str) -> None:
    data = pl.read_parquet(DATA / "hierarchy.parquet").filter(pl.col("crossed") == crossed)
    levels = [[], ["store"]]
    if crossed:
        levels.append(["item"])
    hier = zk.Hierarchy(*levels, ["store", "item"])
    history = long_format(data, "history", "residual")
    bottom = history.filter(pl.col("level") == "store/item").select("store", "item", "t", "history")
    panel = zk.Panel(
        bottom, keys=["store", "item"], time="t", target="history", freq="1i"
    ).aggregate(hier)
    actual = long_format(data, "pred", name).with_columns(cutoff=pl.lit(history["t"].max()))
    fitted = SimpleNamespace(panel=panel, _history=panel, residuals=lambda: history)
    method, shares = name, "historical"
    if name in NESTED:
        method, shares = name.rsplit("_", 1)
    stage = zk.adjustments.reconcile(hier, method=method, shares=shares, level=["store"])
    scrambled = actual.sample(fraction=1, shuffle=True, seed=30)
    pred = scrambled.drop(name)
    result = stage.apply(pred, fitted=fitted)
    assert result.drop("pred").equals(pred.drop("pred"))
    np.testing.assert_allclose(result["pred"], scrambled[name], rtol=1e-8, atol=0.0)
