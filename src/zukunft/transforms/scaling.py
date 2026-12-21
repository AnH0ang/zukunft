"""Fixed and rolling rescaling of numeric columns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from ..base.frames import names
from ..features import rolling_scale
from ..panel import Length, Names, Panel, steps
from .base import BasePointTransform, state_prefix


@dataclass(frozen=True)
class Scale(BasePointTransform):
    """Center and rescale numeric inputs with fixed or rolling statistics."""

    kind = "scale"
    _numeric_only = True
    method: str
    window: Length | None

    def __post_init__(self) -> None:
        """Validate the scaling method and any trailing window."""
        if self.method not in {"standard", "minmax", "robust", "robust_mad", "mean_abs"}:
            raise ValueError(
                "scale method must be standard, minmax, robust, robust_mad or mean_abs."
            )
        if self.window is not None and (
            self.method != "mean_abs"
            or self.on is not None
            or (isinstance(self.window, int) and self.window < 1)
        ):
            raise ValueError("scale window requires mean_abs on the target and a positive length.")

    @property
    def needs_history(self) -> bool:
        """Whether inversion requires a rolling divisor for each historical row."""
        return self.window is not None

    def group_keys(self, p: Panel) -> tuple[str, ...]:
        """Use per-series windows or the requested groups for fixed scaling."""
        return p.keys if self.window is not None else self.by

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Estimate centers and divisors and mark missing or zero divisors."""
        cols = self.input_columns(panel)
        aggs = []
        for col in cols:
            x = pl.col(col).cast(pl.Float64)
            if self.window is not None:
                x = x.tail(steps(self.window, panel.freq))
            if self.method == "standard":
                center, divisor = x.mean(), x.std(ddof=0)
            elif self.method == "minmax":
                center, divisor = x.min(), x.max() - x.min()
            elif self.method == "robust":
                center = x.median()
                divisor = x.quantile(0.75, "linear") - x.quantile(0.25, "linear")
            elif self.method == "robust_mad":
                center, divisor = x.median(), (x - x.median()).abs().median()
            else:
                center, divisor = pl.lit(0.0), x.abs().mean()
            zero = (divisor == 0).fill_null(True)
            prefix = state_prefix(col, cols)
            aggs.extend(
                [
                    center.alias(prefix + "center"),
                    pl.when(zero).then(1.0).otherwise(divisor).alias(prefix + "scale"),
                    zero.alias(prefix + "zero_variance"),
                ]
            )
        return self.aggregate(panel, aggs)

    def map_value(self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool) -> pl.Expr:
        """Apply or reverse the fitted affine transformation."""
        scale_value = pl.col(prefix + "scale")
        center = pl.col(prefix + "center")
        return x * scale_value + center if reverse else (x - center) / scale_value

    def apply(self, panel: Panel, state: pl.LazyFrame) -> Panel:
        """Scale the panel and retain raw target history for rolling windows."""
        if self.window is None:
            return super().apply(panel, state)
        n = steps(self.window, panel.freq)
        raw = f"_zk_mean_abs_{n}"
        if raw in panel.frame.collect_schema():
            raise pl.exceptions.DuplicateError(
                f"{self.name} needs {raw!r} for target history, but that column already exists."
            )
        scale_value = rolling_scale(panel, panel.target, n, 1)
        frame = panel.frame.with_columns(
            pl.col(panel.target).alias(raw),
            (pl.col(panel.target) / scale_value).alias(panel.target),
        )
        return panel.replace(frame=frame.sort(*panel.keys, panel.time))

    def invert_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Restore forecasts using historical or cutoff-specific divisors."""
        if self.window is None:
            return super().invert_frame(p, frame, state, values)
        n = steps(self.window, p.freq)
        rolling = rolling_scale(p, p.target, n, 1)
        divisors = p.frame.select(*p.keys, p.time, rolling.alias("_zk_rolling"))
        frame = frame.join(divisors, on=[*p.keys, p.time], how="left", nulls_equal=True)
        frame = frame.join(
            p.cutoffs().rename({"cutoff": "_zk_cut"}), on=p.keys, how="left", nulls_equal=True
        )
        factor = (
            pl.when(pl.col(p.time) > pl.col("_zk_cut"))
            .then(pl.col("_zk_scale"))
            .otherwise(pl.col("_zk_rolling"))
        )
        return frame.with_columns(pl.col(c) * factor for c in values)


def scale(
    method: str = "standard",
    *,
    by: str | Sequence[str] | None = None,
    on: Names | None = None,
    window: Length | None = None,
    name: str = "scale",
) -> Scale:
    """Normalize numeric columns over the training history.

    Parameters
    ----------
    method
        standard, minmax, robust, robust_mad or mean_abs.
    by
        Columns sharing fitted parameters. The default uses all series together.
    on
        Column names or selector. The default is the target.
    window
        Optional trailing target window for the 'mean_abs' method.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A linear rescaling with unit divisor for constant groups.

    Examples
    --------
    >>> stage = scale("robust", by=["store", "sku"])
    """
    return Scale(name, method, window, by=tuple(names(by)), on=on)
