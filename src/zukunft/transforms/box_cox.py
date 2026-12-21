"""Box-Cox transforms with fixed or fitted powers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from ..base.expressions import numerical
from ..base.frames import names
from ..panel import Names, Panel
from .base import BasePointTransform, state_prefix


@dataclass(frozen=True)
class BoxCox(BasePointTransform):
    """Transform positive values using a fixed or estimated power."""

    kind = "boxcox"
    lmbda: float | None

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Determine the power for each selected column and group."""
        cols = self.input_columns(panel)
        aggs = []
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            power = (
                pl.lit(float(self.lmbda))
                if self.lmbda is not None
                else numerical(x.drop_nulls(), "boxcox_lambda")
            )
            aggs.append(power.alias(state_prefix(col, cols) + "lambda"))
        return self.aggregate(panel, aggs)

    def map_value(self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool) -> pl.Expr:
        """Apply or reverse the power transform, using logarithms near zero power."""
        power = pl.col(prefix + "lambda")
        if reverse:
            return (
                pl.when(power.abs() < 1e-10).then(x.exp()).otherwise((1 + power * x).pow(1 / power))
            )
        value = pl.when(power.abs() < 1e-10).then(x.log()).otherwise((x.pow(power) - 1) / power)
        return pl.when(x <= 0).then(float("nan")).otherwise(value)


def boxcox(
    lmbda: float | None = None,
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    name: str = "boxcox",
) -> BoxCox:
    """Apply the Box-Cox power transform to positive data.

    Parameters
    ----------
    lmbda
        Box-Cox power. Leave unset to estimate it from history.
    by
        Columns sharing fitted parameters. The default uses all series together.
    on
        Column names or selector. The default is the target.
    name
        Unique stage name.

    Returns
    -------
    Stage
        An invertible power transform.

    Examples
    --------
    >>> stage = boxcox(by="store")
    """
    return BoxCox(name, lmbda, by=tuple(names(by)), on=on)
