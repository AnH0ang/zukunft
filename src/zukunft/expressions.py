"""Resolve a compiled numerical expression from the installed extension."""

from pathlib import Path
from typing import Any

import polars as pl

PLUGIN_PATH = Path(__file__).resolve().parent


def numerical(expr: pl.Expr, function: str, *, scalar: bool = True, **kwargs: Any) -> pl.Expr:
    """Build a Polars expression backed by a compiled numerical kernel."""
    return pl.plugins.register_plugin_function(
        plugin_path=PLUGIN_PATH,
        function_name=function,
        args=expr.cast(pl.Float64),
        kwargs=kwargs or None,
        returns_scalar=scalar,
    )
