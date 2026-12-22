"""Normalize inputs and build named Polars expressions for calculator parameters."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import polars as pl

from zukunft.frames.plugins import numerical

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


def calculate(x: Column, name: str, **params: ParamValue) -> pl.Expr:
    """Pass the same parameters to the Rust calculator and its output name."""
    expr = numerical(input_expr(x), "calculate", kind=name, params=json.dumps(params))
    return expr.alias(feature_alias(x, name, **params))


def kernel_expr(
    x: Column, name: str, params: Params, **kwargs: ParamValue
) -> pl.Expr | list[pl.Expr]:
    """Build one reduction per mapping, overriding shared defaults."""
    if params is None:
        return calculate(x, name, **kwargs)
    if isinstance(params, Mapping):
        return calculate(x, name, **{**kwargs, **params})
    return [calculate(x, name, **{**kwargs, **opts}) for opts in params]
