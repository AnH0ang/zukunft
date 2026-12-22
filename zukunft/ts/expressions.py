"""Normalize inputs and build named Polars expressions for calculator parameters."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import polars as pl

from ..base.expressions import numerical

Column = str | pl.Expr
ParamValue = float | str | Sequence[float] | None
type Params[V: ParamValue = ParamValue] = Mapping[str, V] | Sequence[Mapping[str, V]] | None


def input_expr(x: Column) -> pl.Expr:
    """Cast the input to floating point and remove null observations."""
    return (pl.col(x) if isinstance(x, str) else x).cast(pl.Float64).drop_nulls()


def feature_alias(x: Column, name: str, **params: ParamValue) -> str:
    """Name a feature using its source column, calculator and sorted parameters."""
    base = x if isinstance(x, str) else x.meta.output_name()
    return f"{base}__{name}" + "".join(f"__{k}_{v}" for k, v in sorted(params.items()))


def kernel_expr(
    x: Column, name: str, params: Params, **kwargs: ParamValue
) -> pl.Expr | list[pl.Expr]:
    """Build one named reduction per parameter mapping, applying shared defaults."""

    def one(opts: Mapping[str, ParamValue]) -> pl.Expr:
        args = {**kwargs, **opts}
        y = input_expr(x)
        expr = numerical(y, "calculate", kind=name, params=json.dumps(args))
        return expr.alias(feature_alias(x, name, **args))

    if params is None or isinstance(params, Mapping):
        return one(params or {})
    return [one(opts) for opts in params]
