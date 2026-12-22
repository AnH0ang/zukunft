"""Polars plugin location and numerical expressions shared by transforms and calculators."""

from pathlib import Path
from typing import TypedDict, Unpack

import polars as pl

# The compiled extension is installed alongside the top-level package initializer.
PLUGIN_PATH = Path(__file__).resolve().parents[1]


class KernelArgs(TypedDict, total=False):
    """Keyword arguments accepted by the numerical kernels."""

    kind: str
    params: str
    max_diffs: int
    season: int


def numerical(
    expr: pl.Expr, function: str, *, scalar: bool = True, **kwargs: Unpack[KernelArgs]
) -> pl.Expr:
    """Build a Polars expression backed by a compiled numerical kernel."""
    return pl.plugins.register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name=function,
        args=expr.cast(pl.Float64),
        kwargs=dict(kwargs) if kwargs else None,
        returns_scalar=scalar,
    )
