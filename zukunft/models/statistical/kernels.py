"""Translate statistical settings and forecast requests into Polars expressions."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist
from typing import TYPE_CHECKING, Literal

import polars as pl
from polars.plugins import register_plugin_function

from zukunft.frames import qname
from zukunft.frames.plugins import PLUGIN_PATH

if TYPE_CHECKING:
    from .base import Statistical

type KernelName = Literal["fit_model", "predict_model", "fit_batch", "predict_batch", "propagate"]
type Settings = dict[str, float | str | Sequence[float | str] | None]


def kernel_expr(name: KernelName, args: list[pl.Expr], settings: Settings) -> pl.Expr:
    """Declare the output shape for each kernel at the Polars boundary."""
    return register_plugin_function(
        plugin_path=PLUGIN_PATH,
        args=args,
        function_name=name,
        kwargs=settings,
        returns_scalar=name in ("fit_model", "predict_model"),
        is_elementwise=name in ("fit_batch", "predict_batch"),
    )


def forecast_plan(
    model: Statistical,
    state: pl.DataFrame,
    future: pl.DataFrame,
    keys: Sequence[str],
    time: str,
    levels: tuple[float, ...],
    components: bool,
) -> pl.LazyFrame:
    """Align the kernel's lists of forecasts with each series' ordered timestamps."""
    states = state.lazy().select(*keys, "__state")
    if model.batchable:
        # Batched kernels consume one state and one horizon per series.
        args = [pl.col("__state"), pl.col(time).list.len().cast(pl.UInt32)]
        expr = kernel_expr("predict_batch", args, model.settings())
        grouped = (
            future.lazy()
            .group_by(*keys)
            .agg(pl.col(time).sort())
            .join(states, on=keys, how="left", nulls_equal=True)
            .select(*keys, time, expr.alias("__result"))
        )
        native: list[str] = []
        quantiles = [
            (pl.col("pred") + NormalDist().inv_cdf(q) * pl.col("__sd")).alias(qname(q))
            for q in levels
        ]
    else:
        # Grouped kernels read future regressors in time order and return quantiles directly.
        args = [
            pl.col("__state"),
            *(pl.col(c).cast(pl.Float64).sort_by(time) for c in model.known),
        ]
        settings = {**model.settings(), "quantiles": list(levels)}
        expr = kernel_expr("predict_model", args, settings)
        grouped = (
            future.lazy()
            .join(states, on=keys, how="left", nulls_equal=True)
            .group_by(*keys)
            .agg(pl.col(time).sort(), expr.alias("__result"))
        )
        native = [f"__q_{i}" for i in range(len(levels))]
        quantiles = [pl.col(name).alias(qname(q)) for name, q in zip(native, levels, strict=True)]

    rows = grouped.unnest("__result").explode(
        time, "pred", "__sd", "seasonal", "covariates", *native
    )
    if components:
        trend = pl.col("pred") - pl.col("seasonal") - pl.col("covariates")
        return rows.select(*keys, time, trend.alias("trend"), "seasonal", "covariates")
    return rows.select(*keys, time, "pred", *quantiles)
