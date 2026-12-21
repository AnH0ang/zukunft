"""Normalize inputs and build named Polars expressions for calculator parameters."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from ..base.expressions import numerical

Column = str | pl.Expr
Params = Mapping[str, Any] | Sequence[Mapping[str, Any]] | None


def input_expr(x: Column) -> pl.Expr:
    """Cast the input to floating point and remove null observations."""
    return (pl.col(x) if isinstance(x, str) else x).cast(pl.Float64).drop_nulls()


def feature_alias(x: Column, name: str, **params: Any) -> str:
    """Name a feature using its source column, calculator and sorted parameters."""
    base = x if isinstance(x, str) else x.meta.output_name()
    return f"{base}__{name}" + "".join(f"__{k}_{v}" for k, v in sorted(params.items()))


def kernel_expr(x: Column, name: str, params: Params, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
    """Build one named reduction per parameter mapping, applying shared defaults."""

    def one(opts: Mapping[str, Any]) -> pl.Expr:
        args = {**kwargs, **opts}
        y = input_expr(x)
        expr = numerical(y, "calculate", kind=name, params=json.dumps(args))
        return expr.alias(feature_alias(x, name, **args))

    if params is None or isinstance(params, Mapping):
        return one(params or {})
    return [one(opts) for opts in params]
