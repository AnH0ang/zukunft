"""Resolve a compiled numerical expression from the installed extension."""

from pathlib import Path
from typing import Any

import polars as pl


def numerical(expr: pl.Expr, function: str, *, scalar: bool = True, **kwargs: Any) -> pl.Expr:
    return pl.plugins.register_plugin_function(
        plugin_path=Path(__file__).resolve().parent,
        function_name=function,
        args=expr.cast(pl.Float64),
        kwargs=kwargs or None,
        returns_scalar=scalar,
    )
